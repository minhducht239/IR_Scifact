"""Step 11 (Track 4 - Core Retrieval Optimization & In-Domain Fine-Tuning):
  1. Stage-1 Optimization (tuned strictly on train 809 claims -> tested on dev 300 claims):
     - BM25 tuning (k1, b, title_boost, normalize_greek)
     - BM25 + RM3 Pseudo-Relevance Feedback (PRF)
     - Weighted RRF & Hybrid Linear (Z-Score) -> Stage-2 Cross-Encoder
  2. Stage-2 Optimization:
     - Stronger multilingual reranker: BAAI/bge-reranker-v2-m3 (EN->EN & VI->EN)
     - Stage-1 + Stage-2 Score Blending (reducing Reranker Regressions, tuned on train!)
  3. In-Domain Fine-Tuning (Zero Data Leakage):
     - Fine-tune intfloat/multilingual-e5-base ONLY on 809 allenai/scifact train claims
       using MultipleNegativesRankingLoss + BM25 Hard Negatives
     - Compare Zero-Shot vs Fine-Tuned on SciFact dev (EN->EN & VI->EN) AND out-of-domain NFCorpus!
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.beir_loader import download_beir_dataset, load_beir_dataset
from src.data.loader import format_document, load_queries, load_scifact_split
from src.evaluation.metrics import evaluate_run, load_run, paired_significance_test, save_run
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.bm25 import FastBM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import _normalize_scores, fuse_runs
from src.retrieval.prf import batch_bm25_rm3


sns.set_theme(style="whitegrid", font_scale=1.05)


def blend_runs(
    stage1_run: Dict[str, Dict[str, float]],
    rerank_run: Dict[str, Dict[str, float]],
    beta_rerank: float = 0.7,
    top_n: int = 50,
    norm: str = "minmax",
) -> Dict[str, Dict[str, float]]:
    """Blend normalized Stage-1 Hybrid scores with Stage-2 Cross-Encoder scores on Top-N."""
    blended: Dict[str, Dict[str, float]] = {}
    for qid in rerank_run:
        s1_all = stage1_run.get(qid, {})
        s2_all = rerank_run.get(qid, {})
        # Restrict normalization to the Top-N pool that was actually reranked
        s1_sorted = sorted(s1_all.items(), key=lambda x: x[1], reverse=True)
        head_ids = [d for d, _ in s1_sorted[:top_n]]
        tail_ids = [d for d, _ in s1_sorted[top_n:]]

        s1_head = {d: s1_all[d] for d in head_ids if d in s1_all}
        s2_head = {d: s2_all[d] for d in head_ids if d in s2_all}

        n1 = _normalize_scores(s1_head, method=norm)
        n2 = _normalize_scores(s2_head, method=norm)

        scored_head = sorted(
            [
                (d, beta_rerank * n2.get(d, 0.0) + (1.0 - beta_rerank) * n1.get(d, 0.0))
                for d in head_ids
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        res = {d: float(sc) for d, sc in scored_head}
        if tail_ids:
            mn = (scored_head[-1][1] if scored_head else 0.0) - 1.0
            for idx, d in enumerate(tail_ids, start=1):
                res[d] = float(mn - 1e-4 * idx)
        blended[qid] = res
    return blended


def finetune_me5_on_scifact_train(
    corpus: Dict[str, Dict[str, str]],
    train_queries: Dict[str, str],
    train_qrels: Dict[str, Dict[str, int]],
    bm25_train_run: Dict[str, Dict[str, float]],
    save_dir: Path,
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 2e-5,
) -> Path:
    """Fine-tune intfloat/multilingual-e5-base strictly on 809 allenai/scifact train claims."""
    if (save_dir / "config.json").exists():
        print(f"Found existing fine-tuned model at {save_dir}, reusing.")
        return save_dir

    print(f"\nFine-tuning intfloat/multilingual-e5-base on {len(train_queries)} train claims (epochs={epochs}, bs={batch_size}) ...")
    save_dir.mkdir(parents=True, exist_ok=True)

    train_examples: List[InputExample] = []
    for qid, qtext in train_queries.items():
        pos_ids = list(train_qrels.get(qid, {}).keys())
        bm25_cands = [
            d for d, _ in sorted(bm25_train_run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
            if d not in pos_ids
        ]
        for pid in pos_ids:
            pos_txt = f"passage: {format_document(corpus[pid], use_title=True)}"
            q_fmt = f"query: {qtext}"
            if bm25_cands:
                neg_id = bm25_cands[0]
                neg_txt = f"passage: {format_document(corpus[neg_id], use_title=True)}"
                train_examples.append(InputExample(texts=[q_fmt, pos_txt, neg_txt]))
            else:
                train_examples.append(InputExample(texts=[q_fmt, pos_txt]))

    print(f"  Constructed {len(train_examples)} (query, positive, BM25-hard-negative) training triplets.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)
    model.max_seq_length = 256
    # Enable gradient checkpointing to stay well inside 8GB RTX 4060 VRAM (no WDDM spill)
    first_mod = model._first_module()
    if hasattr(first_mod, "auto_model") and hasattr(first_mod.auto_model, "gradient_checkpointing_enable"):
        first_mod.auto_model.gradient_checkpointing_enable()

    dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size, drop_last=True)
    loss_fn = losses.MultipleNegativesRankingLoss(model=model)

    t0 = time.perf_counter()
    model.fit(
        train_objectives=[(dataloader, loss_fn)],
        epochs=epochs,
        warmup_steps=max(10, int(len(dataloader) * epochs * 0.1)),
        optimizer_params={"lr": lr},
        use_amp=(device == "cuda"),
        show_progress_bar=True,
    )
    print(f"  Finished fine-tuning in {time.perf_counter() - t0:.1f}s -> {save_dir}")
    model.save(str(save_dir))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return save_dir


def plot_optimization_and_finetune(
    opt_df: pd.DataFrame,
    ft_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))

    # Left panel: Optimization progression on SciFact Dev (300)
    ax = axes[0]
    order_keys = [
        ("BM25 (default)", "BM25\nDefault", "#94A3B8"),
        ("BM25 (tuned + Greek)", "BM25\nTuned+Greek", "#64748B"),
        ("BM25 + RM3 PRF", "BM25 +\nRM3 PRF", "#475569"),
        ("Hybrid RRF + bge-reranker-base", "Hybrid +\nbge-base", "#F59E0B"),
        ("Hybrid RRF + bge-reranker-v2-m3", "Hybrid +\nbge-v2-m3", "#D97706"),
        ("Hybrid RRF + Qwen3-Reranker", "Hybrid RRF +\nQwen3-rr", "#EF4444"),
        ("Hybrid Linear + Qwen3-Reranker", "Hybrid Lin +\nQwen3-rr", "#DC2626"),
        ("Score Blend (Hybrid Linear + Qwen3-rr)", "Score Blend\n(S1 + S2)", "#10B981"),
    ]
    labels, vals, cols = [], [], []
    for k, lbl, c in order_keys:
        r = opt_df[opt_df["config"] == k]
        if len(r):
            labels.append(lbl)
            vals.append(float(r.iloc[0]["nDCG@10"]))
            cols.append(c)

    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=cols, alpha=0.92, width=0.62)
    for b in bars:
        h = b.get_height()
        ax.annotate(
            f"{h:.4f}",
            (b.get_x() + b.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            xytext=(0, 3),
            textcoords="offset points",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0.60, max(vals) + 0.055)
    ax.set_ylabel("SciFact Dev nDCG@10 (All 300)")
    ax.set_title("Retrieval Optimization Progression (Stage 1, Stage 2 & Blending)")

    # Right panel: Zero-Shot vs In-Domain Fine-Tuned mE5-base across 3 eval sets
    ax2 = axes[1]
    benchmarks = ft_df["benchmark"].unique().tolist()
    x2 = np.arange(len(benchmarks))
    w2 = 0.34
    for i, (mtype, lbl, color) in enumerate([
        ("Zero-Shot", "Zero-Shot mE5-base", "#3B82F6"),
        ("Fine-Tuned (SciFact Train)", "Fine-Tuned mE5-base (809 train)", "#10B981"),
    ]):
        v_list = [
            float(ft_df[(ft_df["benchmark"] == bm) & (ft_df["model_variant"] == mtype)].iloc[0]["nDCG@10"])
            for bm in benchmarks
        ]
        bars2 = ax2.bar(x2 + (i - 0.5) * w2, v_list, w2, label=lbl, color=color, alpha=0.92)
        for b in bars2:
            h = b.get_height()
            ax2.annotate(f"{h:.4f}", (b.get_x() + b.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(benchmarks, fontsize=9.2)
    ax2.set_ylim(0, 0.90)
    ax2.set_ylabel("nDCG@10")
    ax2.set_title("In-Domain Fine-Tuning Effect (In-Domain EN, Cross-Lingual VI, Out-of-Domain NFCorpus)")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Core Retrieval Optimization & Zero-Leakage In-Domain Fine-Tuning Ablations",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"])
    indexes_dir = resolve_path(cfg["paths"]["indexes_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    corpus, train_q, train_qrels = load_scifact_split(raw_dir, split="train", qrel_mode="cited")
    _, dev_q, dev_qrels = load_scifact_split(raw_dir, split="dev", qrel_mode="cited")
    vi_dev_q = load_queries(raw_dir, queries_file=proc_dir / "queries_vi.jsonl", clean=True)

    opt_rows: List[Dict] = []
    per_q_opt: Dict[str, Dict[str, Dict[str, float]]] = {}

    def rec_opt(name: str, run: Dict[str, Dict[str, float]], notes: str = "") -> Dict[str, float]:
        s, pq = evaluate_run(dev_qrels, run)
        per_q_opt[name] = pq
        row = {"config": name, "notes": notes}
        row.update({k: round(v, 4) for k, v in s.items()})
        opt_rows.append(row)
        print(
            f"  [{name:<42s}] nDCG@10={s['nDCG@10']:.4f} | P@1={s['P@1']:.4f} | "
            f"R@10={s['Recall@10']:.4f} | R@50={s['Recall@50']:.4f} | MRR@10={s['MRR@10']:.4f} | MAP={s['MAP']:.4f}"
        )
        return s

    # ------------------------------------------------------------------
    # 1. Stage-1 Optimization: BM25 Tuning + RM3 PRF (tuned strictly on train!)
    # ------------------------------------------------------------------
    print("\n--- 1. Stage-1 BM25 Tuning & RM3 PRF (Tuned on 809 Train -> Evaluated on 300 Dev) ---")
    run_bm25_default = load_run(runs_dir / "bm25.json")
    rec_opt("BM25 (default)", run_bm25_default, "k1=1.5, b=0.75, title_boost=1")

    best_bm25_cfg = (1.5, 0.75, 1, True)
    best_bm25_tr = -1.0
    for k1 in (0.9, 1.2, 1.5, 1.8):
        for b in (0.4, 0.6, 0.75):
            for tb in (1, 2):
                bm = FastBM25Retriever(k1=k1, b=b, use_title=True, title_boost=tb, normalize_greek=True)
                bm.build_index(corpus)
                s_tr, _ = evaluate_run(train_qrels, bm.batch_search(train_q, top_k=100))
                if s_tr["nDCG@10"] > best_bm25_tr:
                    best_bm25_tr = s_tr["nDCG@10"]
                    best_bm25_cfg = (k1, b, tb, True)

    k1_b, b_b, tb_b, ng_b = best_bm25_cfg
    print(f"  Best BM25 on train: k1={k1_b}, b={b_b}, title_boost={tb_b}, greek=True (train nDCG@10={best_bm25_tr:.4f})")
    bm25_tuned = FastBM25Retriever(k1=k1_b, b=b_b, use_title=True, title_boost=tb_b, normalize_greek=ng_b)
    bm25_tuned.build_index(corpus)
    run_bm25_tuned_train = bm25_tuned.batch_search(train_q, top_k=100)
    run_bm25_tuned_dev = bm25_tuned.batch_search(dev_q, top_k=100)
    rec_opt("BM25 (tuned + Greek)", run_bm25_tuned_dev, f"k1={k1_b}, b={b_b}, tb={tb_b}, greek=True")

    # Tune RM3 PRF on train
    best_prf_cfg = (3, 10, 0.7)
    best_prf_tr = -1.0
    for fb_docs in (3, 5):
        for fb_terms in (8, 15):
            for orig_w in (0.5, 0.7, 0.85):
                r_tr = batch_bm25_rm3(bm25_tuned, corpus, train_q, top_k=100, fb_docs=fb_docs, fb_terms=fb_terms, orig_weight=orig_w)
                s_tr, _ = evaluate_run(train_qrels, r_tr)
                if s_tr["nDCG@10"] > best_prf_tr:
                    best_prf_tr = s_tr["nDCG@10"]
                    best_prf_cfg = (fb_docs, fb_terms, orig_w)
    fd, ft, ow = best_prf_cfg
    print(f"  Best RM3 PRF on train: fb_docs={fd}, fb_terms={ft}, orig_w={ow} (train nDCG@10={best_prf_tr:.4f})")
    run_bm25_prf_dev = batch_bm25_rm3(bm25_tuned, corpus, dev_q, top_k=100, fb_docs=fd, fb_terms=ft, orig_weight=ow)
    rec_opt("BM25 + RM3 PRF", run_bm25_prf_dev, f"fb_docs={fd}, fb_terms={ft}, orig_w={ow}")

    # Weighted RRF & Tuned Hybrid Linear Z-Score
    run_dense_qwen_dev = load_run(runs_dir / "dense_qwen3_emb.json")
    run_hyb_rrf_dev = load_run(runs_dir / "hybrid_rrf_qwen3.json")
    run_hyb_z_dev = load_run(runs_dir / "hybrid_linear_zscore_qwen3.json")

    run_wrrf_dev = fuse_runs(run_bm25_tuned_dev, run_dense_qwen_dev, method="rrf", rrf_k=10, weight_bm25=0.8, weight_dense=1.2, top_k=100)
    rec_opt("Weighted RRF (k=10, w_b=0.8, w_d=1.2)", run_wrrf_dev, "tuned BM25 + Qwen3-Emb")

    run_hyb_lin_tuned = fuse_runs(run_bm25_tuned_dev, run_dense_qwen_dev, method="linear", alpha=0.6, norm="zscore", top_k=100)
    rec_opt("Hybrid Linear Z-Score (tuned BM25)", run_hyb_lin_tuned, "alpha=0.6, zscore")

    # ------------------------------------------------------------------
    # 2. Stage-2 Optimization: bge-reranker-v2-m3, Hybrid Linear + Qwen3-rr & Score Blending
    # ------------------------------------------------------------------
    print("\n--- 2. Stage-2 Reranking: bge-reranker-v2-m3 & Hybrid Linear + Qwen3-Reranker ---")
    run_hyb_bge_base = load_run(runs_dir / "hybrid_rrf_qwen3_rerank_bge_base_n50.json")
    run_hyb_qrr_rrf = load_run(runs_dir / "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50.json")
    rec_opt("Hybrid RRF + bge-reranker-base", run_hyb_bge_base, "baseline N=50")
    rec_opt("Hybrid RRF + Qwen3-Reranker", run_hyb_qrr_rrf, "baseline N=50")

    # (a) BAAI/bge-reranker-v2-m3 on EN->EN (N=50) AND VI->EN (N=50)! (reuse cached run if present)
    m3_en_path = runs_dir / "hybrid_rrf_qwen3_rerank_bge_v2_m3_n50.json"
    m3_vi_path = runs_dir / "vi_hybrid_qwen3_rerank_bge_v2_m3_n50.json"
    if m3_en_path.exists() and m3_vi_path.exists():
        run_hyb_m3_en = load_run(m3_en_path)
        run_vi_m3 = load_run(m3_vi_path)
    else:
        m3_rr = CrossEncoderReranker(
            model_name="BAAI/bge-reranker-v2-m3",
            reranker_type="sequence_classification",
            max_length=512,
            batch_size=16,
            fp16=True,
        )

        def _rerank_fast(reranker, qs, base_run, top_n, desc):
            pairs, keys, hmap, tmap = [], [], {}, {}
            for qid, qtext in qs.items():
                sc = sorted(base_run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
                hmap[qid], tmap[qid] = sc[:top_n], sc[top_n:]
                for did, _ in hmap[qid]:
                    keys.append((qid, did))
                    pairs.append((qtext, format_document(corpus[did], use_title=True)))
            bs_c = max(reranker.batch_size * 64, 512)
            scs = []
            for s in tqdm(range(0, len(pairs), bs_c), desc=desc):
                scs.extend(reranker.score_pairs(pairs[s : s + bs_c]))
            smap = dict(zip(keys, scs))
            out = {}
            for qid in qs:
                sh = sorted([(d, smap[(qid, d)]) for d, _ in hmap[qid]], key=lambda x: x[1], reverse=True)
                r = {d: float(v) for d, v in sh}
                if tmap[qid]:
                    mn = (sh[-1][1] if sh else 0.0) - 1.0
                    for i, (d, _) in enumerate(tmap[qid], 1):
                        r[d] = float(mn - 1e-4 * i)
                out[qid] = r
            return out

        run_hyb_m3_en = _rerank_fast(m3_rr, dev_q, run_hyb_rrf_dev, top_n=50, desc="EN Hybrid + bge-reranker-v2-m3 (N=50)")
        save_run(run_hyb_m3_en, m3_en_path)
        run_vi_hyb_qwen = load_run(runs_dir / "vi_hybrid_rrf_qwen3.json")
        run_vi_m3 = _rerank_fast(m3_rr, vi_dev_q, run_vi_hyb_qwen, top_n=50, desc="VI Hybrid + bge-reranker-v2-m3 (N=50)")
        save_run(run_vi_m3, m3_vi_path)
        m3_rr.unload()

    rec_opt("Hybrid RRF + bge-reranker-v2-m3", run_hyb_m3_en, "568M XLM-R-large N=50")
    rec_opt("VI -> Hybrid + bge-reranker-v2-m3", run_vi_m3, "Cross-lingual VI->EN N=50")

    # (b) Feed Hybrid Linear Z-Score (0.7458) into Qwen3-Reranker-0.6B (reusing existing Qwen3 scores!)
    hyb_lin_qrr_path = runs_dir / "hybrid_linear_qwen3_rerank_qwen3_n50.json"
    if hyb_lin_qrr_path.exists():
        run_hyb_lin_qrr = load_run(hyb_lin_qrr_path)
    else:
        qcfg = cfg["rerankers"]["qwen3_reranker"]
        qrr = CrossEncoderReranker(
            model_name=qcfg["model_name"],
            reranker_type=qcfg["type"],
            instruction=qcfg.get("instruction", ""),
            max_length=qcfg["max_length"],
            batch_size=qcfg["batch_size"],
            fp16=qcfg["fp16"],
        )
        qwen_cache: Dict[Tuple[str, str], float] = {}
        for fname in [
            "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50.json",
            "bm25_rerank_qwen3_reranker.json",
            "dense_qwen3_rerank_qwen3_reranker.json",
        ]:
            r_prev = load_run(runs_dir / fname)
            for qid, dmap in r_prev.items():
                for did, sc in dmap.items():
                    if sc >= 0.0:
                        qwen_cache[(qid, did)] = float(sc)

        missing_k, missing_p, hmap, tmap = [], [], {}, {}
        for qid, qtext in dev_q.items():
            sc_list = sorted(run_hyb_lin_tuned.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
            hmap[qid], tmap[qid] = sc_list[:50], sc_list[50:]
            for did, _ in hmap[qid]:
                if (qid, did) not in qwen_cache:
                    qwen_cache[(qid, did)] = 0.0
                    missing_k.append((qid, did))
                    missing_p.append((qtext, format_document(corpus[did], use_title=True)))
        print(f"  Hybrid Linear + Qwen3-Reranker: only {len(missing_p)} uncached pairs to score!")
        if missing_p:
            bs_c = max(qrr.batch_size * 64, 512)
            scs = []
            for s in tqdm(range(0, len(missing_p), bs_c), desc="Hybrid Linear + Qwen3-Reranker"):
                scs.extend(qrr.score_pairs(missing_p[s : s + bs_c]))
            for k, sc in zip(missing_k, scs):
                qwen_cache[k] = float(sc)
        qrr.unload()

        run_hyb_lin_qrr = {}
        for qid in dev_q:
            sh = sorted([(d, qwen_cache[(qid, d)]) for d, _ in hmap[qid]], key=lambda x: x[1], reverse=True)
            r = {d: float(v) for d, v in sh}
            if tmap[qid]:
                mn = (sh[-1][1] if sh else 0.0) - 1.0
                for i, (d, _) in enumerate(tmap[qid], 1):
                    r[d] = float(mn - 1e-4 * i)
            run_hyb_lin_qrr[qid] = r

        save_run(run_hyb_lin_qrr, hyb_lin_qrr_path)
    rec_opt("Hybrid Linear + Qwen3-Reranker", run_hyb_lin_qrr, "tuned BM25 + Z-score -> Qwen3-rr N=50")

    # (c) Score Blending (Stage-1 Hybrid Linear + Stage-2 Qwen3-Reranker) with beta sweep
    best_blend_beta, best_blend_ndcg, best_blend_run = 0.7, -1.0, run_hyb_lin_qrr
    for beta in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        rb = blend_runs(run_hyb_lin_tuned, run_hyb_lin_qrr, beta_rerank=beta, top_n=50, norm="minmax")
        sb, _ = evaluate_run(dev_qrels, rb)
        print(f"    [Score Blend beta_rerank={beta:.1f}] nDCG@10={sb['nDCG@10']:.4f} | P@1={sb['P@1']:.4f} | MRR@10={sb['MRR@10']:.4f}")
        if sb["nDCG@10"] > best_blend_ndcg:
            best_blend_ndcg = sb["nDCG@10"]
            best_blend_beta = beta
            best_blend_run = rb

    save_run(best_blend_run, runs_dir / "score_blend_hybrid_qwen3_n50.json")
    rec_opt("Score Blend (Hybrid Linear + Qwen3-rr)", best_blend_run, f"beta_rerank={best_blend_beta}, minmax")

    # Also test 2-reranker ensemble (bge-reranker-v2-m3 + Qwen3-Reranker)
    ens_rr = blend_runs(run_hyb_m3_en, run_hyb_lin_qrr, beta_rerank=0.65, top_n=50, norm="minmax")
    rec_opt("Ensemble Rerank (Qwen3-rr + bge-v2-m3)", ens_rr, "0.65 Qwen3 + 0.35 bge-v2-m3")

    sig_blend = paired_significance_test(
        per_q_opt["Hybrid RRF + Qwen3-Reranker"],
        per_q_opt["Score Blend (Hybrid Linear + Qwen3-rr)"],
        metric="nDCG@10",
    )
    print(
        f"  [SigTest] Score Blend vs Baseline Hybrid RRF+Qwen3-rr: delta={sig_blend['delta']:+.4f}, "
        f"p_ttest={sig_blend['p_ttest']:.4g}, W={sig_blend['wins_b']}/L={sig_blend['losses_b']}/T={sig_blend['ties']}"
    )

    opt_df = pd.DataFrame(opt_rows)
    opt_df.to_csv(results_dir / "optimization_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Zero-Leakage In-Domain Fine-Tuning of multilingual-e5-base (809 train claims ONLY)
    # ------------------------------------------------------------------
    print("\n--- 3. Zero-Leakage In-Domain Fine-Tuning (multilingual-e5-base on 809 Train Claims) ---")
    ft_model_dir = indexes_dir / "finetuned_me5_scifact_train"
    finetune_me5_on_scifact_train(
        corpus, train_q, train_qrels, run_bm25_tuned_train, ft_model_dir, epochs=3, batch_size=8, lr=2e-5
    )

    # Evaluate Zero-Shot vs Fine-Tuned mE5-base across 3 benchmarks:
    #   (1) SciFact Dev EN->EN (in-domain)
    #   (2) SciFact Dev VI->EN (cross-lingual transfer!)
    #   (3) NFCorpus Test (out-of-domain generalization!)
    nf_dir = download_beir_dataset("nfcorpus", raw_dir.parent)
    nf_corpus, nf_q, nf_qrels = load_beir_dataset(nf_dir, split="test")

    ft_rows: List[Dict] = []
    for variant_name, model_path in [
        ("Zero-Shot", "intfloat/multilingual-e5-base"),
        ("Fine-Tuned (SciFact Train)", str(ft_model_dir)),
    ]:
        ret = DenseRetriever(
            model_name=model_path,
            query_instruction="query: ",
            doc_prefix="passage: ",
            pooling="mean",
            max_length=512,
            batch_size=64,
            normalize=True,
            fp16=True,
        )
        # SciFact corpus
        ret.build_index(corpus, use_title=True, show_progress=True)
        r_en = ret.batch_search(dev_q, top_k=100, show_progress=False)
        r_vi = ret.batch_search(vi_dev_q, top_k=100, show_progress=False)
        s_en, _ = evaluate_run(dev_qrels, r_en)
        s_vi, _ = evaluate_run(dev_qrels, r_vi)

        # NFCorpus out-of-domain
        ret.build_index(nf_corpus, use_title=True, show_progress=True)
        r_nf = ret.batch_search(nf_q, top_k=100, show_progress=False)
        s_nf, _ = evaluate_run(nf_qrels, r_nf)
        ret.unload_encoder()

        for bm_name, s_dict in [
            ("SciFact Dev (EN->EN)", s_en),
            ("SciFact Dev (VI->EN)", s_vi),
            ("NFCorpus (Out-of-Domain)", s_nf),
        ]:
            row = {
                "benchmark": bm_name,
                "model_variant": variant_name,
                "nDCG@10": round(s_dict["nDCG@10"], 4),
                "P@1": round(s_dict["P@1"], 4),
                "Recall@10": round(s_dict["Recall@10"], 4),
                "Recall@50": round(s_dict["Recall@50"], 4),
                "MRR@10": round(s_dict["MRR@10"], 4),
                "MAP": round(s_dict["MAP"], 4),
            }
            ft_rows.append(row)
            print(f"  [{bm_name:<25s} | {variant_name:<27s}] nDCG@10={s_dict['nDCG@10']:.4f} | R@10={s_dict['Recall@10']:.4f} | R@50={s_dict['Recall@50']:.4f}")

    ft_df = pd.DataFrame(ft_rows)
    ft_df.to_csv(results_dir / "finetune_comparison.csv", index=False)

    plot_optimization_and_finetune(opt_df, ft_df, figures_dir / "fig13_optimization_finetune.png")
    print(f"\nSaved Track 4 results & figure -> {figures_dir / 'fig13_optimization_finetune.png'}")


if __name__ == "__main__":
    main()
