"""Step 9 (Track 2 - Multi-Dataset Generalization & 5-Fold CV):
Evaluates zero-shot retrieval generalization across:
  - allenai/scifact (dev: 300 claims, and Full train+dev: 1,109 claims)
  - allenai/scifact Official 5-Fold Cross-Validation (tuning Hybrid Linear alpha across 5 folds)
  - BEIR NFCorpus (3,633 docs, 323 queries, graded relevance 0/1/2)
  - BEIR SCIDOCS (25,657 docs, 1,000 queries)
"""

from __future__ import annotations

import json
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
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.beir_loader import download_beir_dataset, load_beir_dataset
from src.data.loader import clean_text, format_document, load_scifact_split
from src.evaluation.metrics import evaluate_run, paired_significance_test
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.bm25 import FastBM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import fuse_runs


sns.set_theme(style="whitegrid", font_scale=1.05)


def _rerank_run_fast(
    reranker: CrossEncoderReranker,
    queries: Dict[str, str],
    base_run: Dict[str, Dict[str, float]],
    corpus: Dict[str, Dict[str, str]],
    top_n: int,
    desc: str,
) -> Tuple[Dict[str, Dict[str, float]], float]:
    pairs: List[Tuple[str, str]] = []
    keys: List[Tuple[str, str]] = []
    head_map, tail_map = {}, {}

    for qid, qtext in queries.items():
        scands = sorted(base_run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
        head, tail = scands[:top_n], scands[top_n:]
        head_map[qid], tail_map[qid] = head, tail
        for did, _ in head:
            keys.append((qid, did))
            pairs.append((qtext, format_document(corpus[did], use_title=True)))

    t0 = time.perf_counter()
    bs_chunk = max(reranker.batch_size * 64, 512)
    all_sc: List[float] = []
    for s in tqdm(range(0, len(pairs), bs_chunk), desc=desc):
        all_sc.extend(reranker.score_pairs(pairs[s : s + bs_chunk]))
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(queries))

    score_map = dict(zip(keys, all_sc))
    out: Dict[str, Dict[str, float]] = {}
    for qid in queries:
        head, tail = head_map[qid], tail_map[qid]
        shead = sorted(
            [(did, score_map[(qid, did)]) for did, _ in head],
            key=lambda x: x[1],
            reverse=True,
        )
        res = {did: float(sc) for did, sc in shead}
        if tail:
            min_sc = (shead[-1][1] if shead else 0.0) - 1.0
            for idx, (did, _) in enumerate(tail, start=1):
                res[did] = float(min_sc - 1e-4 * idx)
        out[qid] = res
    return out, lat_ms


def _load_or_build_dense(
    ds_key: str,
    model_key: str,
    mcfg: Dict,
    corpus: Dict[str, Dict[str, str]],
    indexes_dir: Path,
) -> DenseRetriever:
    idx_dir = indexes_dir / f"{ds_key}_{model_key}"
    ret = DenseRetriever(
        model_name=mcfg["model_name"],
        query_instruction=mcfg["query_instruction"],
        doc_prefix=mcfg["doc_prefix"],
        pooling=mcfg["pooling"],
        max_length=mcfg["max_length"],
        batch_size=64 if model_key == "me5_base" else 16,
        normalize=mcfg["normalize"],
        fp16=mcfg["fp16"],
    )
    if (idx_dir / "faiss.index").exists():
        ret.load_index(idx_dir)
    else:
        embs = ret.build_index(corpus, use_title=True, show_progress=True)
        ret.save_index(idx_dir, embeddings=embs)
    return ret


def evaluate_dataset_suite(
    ds_name: str,
    ds_key: str,
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    qrels: Dict[str, Dict[str, int]],
    cfg: Dict,
    indexes_dir: Path,
    dense_keys: List[str],
    qwen_rerank_n: int = 20,
    bge_rerank_n: int = 50,
    reuse_scifact_indexes: bool = False,
) -> Tuple[List[Dict], Dict[str, Dict[str, Dict[str, float]]]]:
    print(f"\n================ DATASET: {ds_name} (corpus={len(corpus):,}, queries={len(queries):,}) ================")
    eval_cfg = cfg["evaluation"]
    top_k = eval_cfg["top_k_retrieve"]
    rows: List[Dict] = []
    per_q_map: Dict[str, Dict[str, Dict[str, float]]] = {}

    def rec(method: str, run: Dict[str, Dict[str, float]], lat_ms: float) -> None:
        summary, pq = evaluate_run(
            qrels,
            run,
            ndcg_ks=eval_cfg["ndcg_ks"],
            precision_ks=eval_cfg["precision_ks"],
            recall_ks=eval_cfg["recall_ks"],
            mrr_k=eval_cfg["mrr_k"],
            map_k=eval_cfg["map_k"],
        )
        per_q_map[method] = pq
        row = {
            "dataset": ds_name,
            "corpus_size": len(corpus),
            "num_queries": len(queries),
            "method": method,
            "latency_ms_per_query": round(lat_ms, 2),
        }
        row.update({k: round(v, 4) for k, v in summary.items()})
        rows.append(row)
        print(
            f"  [{ds_name:<16s} | {method:<32s}] nDCG@10={summary['nDCG@10']:.4f} | "
            f"P@1={summary['P@1']:.4f} | R@10={summary['Recall@10']:.4f} | "
            f"R@50={summary['Recall@50']:.4f} | MRR@10={summary['MRR@10']:.4f} | MAP={summary['MAP']:.4f}"
        )

    # 1. FastBM25
    bm25 = FastBM25Retriever(
        k1=cfg["bm25"]["k1"], b=cfg["bm25"]["b"], use_title=True, normalize_greek=True
    )
    bm25.build_index(corpus)
    t0 = time.perf_counter()
    run_bm25 = bm25.batch_search(queries, top_k=top_k)
    lat_bm25 = (time.perf_counter() - t0) * 1000.0 / len(queries)
    rec("BM25", run_bm25, lat_bm25)

    # 2. Dense models
    dense_runs: Dict[str, Dict[str, Dict[str, float]]] = {}
    dense_lats: Dict[str, float] = {}
    for dk in dense_keys:
        mcfg = cfg["dense_models"][dk]
        if reuse_scifact_indexes:
            ret = DenseRetriever(
                model_name=mcfg["model_name"],
                query_instruction=mcfg["query_instruction"],
                doc_prefix=mcfg["doc_prefix"],
                pooling=mcfg["pooling"],
                max_length=mcfg["max_length"],
                batch_size=64 if dk == "me5_base" else 16,
                normalize=mcfg["normalize"],
                fp16=mcfg["fp16"],
            )
            ret.load_index(indexes_dir / dk)
        else:
            ret = _load_or_build_dense(ds_key, dk, mcfg, corpus, indexes_dir)

        _ = ret.search(next(iter(queries.values())), top_k=top_k)
        t0 = time.perf_counter()
        run_d = ret.batch_search(queries, top_k=top_k, show_progress=True)
        lat_d = (time.perf_counter() - t0) * 1000.0 / len(queries)
        dense_runs[dk] = run_d
        dense_lats[dk] = lat_d
        short_d = mcfg["model_name"].split("/")[-1]
        rec(f"Dense ({short_d})", run_d, lat_d)
        ret.unload_encoder()

    # Primary dense key for hybrid + rerank (prefer qwen3_emb if available, else me5_base)
    primary_dk = "qwen3_emb" if "qwen3_emb" in dense_runs else dense_keys[0]
    run_dense_main = dense_runs[primary_dk]
    lat_dense_main = dense_lats[primary_dk]

    # 3. Hybrid RRF & Linear
    t0 = time.perf_counter()
    run_rrf = fuse_runs(run_bm25, run_dense_main, method="rrf", rrf_k=60, top_k=top_k)
    lat_fuse = (time.perf_counter() - t0) * 1000.0 / len(queries)
    lat_hyb = lat_bm25 + lat_dense_main + lat_fuse
    rec("Hybrid RRF (k=60)", run_rrf, lat_hyb)

    run_lin = fuse_runs(run_bm25, run_dense_main, method="linear", alpha=0.6, norm="minmax", top_k=top_k)
    rec("Hybrid Linear (α=0.6)", run_lin, lat_hyb)

    # 4. Cross-Encoder Reranking (bge-reranker-base & Qwen3-Reranker-0.6B)
    bcfg = cfg["rerankers"]["bge_base"]
    bge = CrossEncoderReranker(
        model_name=bcfg["model_name"],
        reranker_type=bcfg["type"],
        max_length=bcfg["max_length"],
        batch_size=bcfg["batch_size"],
        fp16=bcfg["fp16"],
    )
    run_bge, lat_bge = _rerank_run_fast(
        bge, queries, run_rrf, corpus, top_n=bge_rerank_n, desc=f"{ds_name} bge-reranker (N={bge_rerank_n})"
    )
    rec(f"Hybrid + bge-reranker (N={bge_rerank_n})", run_bge, lat_hyb + lat_bge)
    bge.unload()

    qcfg = cfg["rerankers"]["qwen3_reranker"]
    qrr = CrossEncoderReranker(
        model_name=qcfg["model_name"],
        reranker_type=qcfg["type"],
        instruction=qcfg.get("instruction", ""),
        max_length=qcfg["max_length"],
        batch_size=qcfg["batch_size"],
        fp16=qcfg["fp16"],
    )
    run_qrr, lat_qrr = _rerank_run_fast(
        qrr, queries, run_rrf, corpus, top_n=qwen_rerank_n, desc=f"{ds_name} Qwen3-Reranker (N={qwen_rerank_n})"
    )
    rec(f"Hybrid + Qwen3-Reranker (N={qwen_rerank_n})", run_qrr, lat_hyb + lat_qrr)
    qrr.unload()

    # Significance test: Hybrid + Qwen3-Reranker vs BM25
    sig = paired_significance_test(
        per_q_map["BM25"], per_q_map[f"Hybrid + Qwen3-Reranker (N={qwen_rerank_n})"], metric="nDCG@10"
    )
    print(
        f"  [SigTest {ds_name}] Hybrid+Qwen3-rr vs BM25: delta={sig['delta']:+.4f}, "
        f"p_ttest={sig['p_ttest']:.3g}, W={sig['wins_b']}/L={sig['losses_b']}/T={sig['ties']}"
    )

    return rows, per_q_map


def run_scifact_5fold_cv(
    raw_dir: Path,
    corpus: Dict[str, Dict[str, str]],
    cfg: Dict,
    indexes_dir: Path,
) -> pd.DataFrame:
    """Run official allenai/scifact 5-fold cross-validation tuning Hybrid Linear alpha per fold."""
    print("\n================ OFFICIAL allenai/scifact 5-FOLD CROSS-VALIDATION ================")
    cv_dir = raw_dir / "cross_validation"

    bm25 = FastBM25Retriever(k1=1.5, b=0.75, use_title=True, normalize_greek=True)
    bm25.build_index(corpus)

    mcfg = cfg["dense_models"]["qwen3_emb"]
    dense = DenseRetriever(
        model_name=mcfg["model_name"],
        query_instruction=mcfg["query_instruction"],
        doc_prefix=mcfg["doc_prefix"],
        pooling=mcfg["pooling"],
        max_length=mcfg["max_length"],
        batch_size=32,
        normalize=mcfg["normalize"],
        fp16=mcfg["fp16"],
    )
    dense.load_index(indexes_dir / "qwen3_emb")

    def _load_fold_file(p: Path):
        qs, qr = {}, {}
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                qid = str(row["id"])
                cited = [str(d) for d in row.get("cited_doc_ids", [])]
                if cited:
                    qs[qid] = clean_text(row["claim"])
                    qr[qid] = {d: 1 for d in cited}
        return qs, qr

    # Precompute BM25 & Dense once for all unique claims across folds
    all_qs: Dict[str, str] = {}
    for fold in range(1, 6):
        for fname in (f"claims_train_{fold}.jsonl", f"claims_dev_{fold}.jsonl"):
            qs, _ = _load_fold_file(cv_dir / f"fold_{fold}" / fname)
            all_qs.update(qs)

    run_bm25_all = bm25.batch_search(all_qs, top_k=100)
    run_dense_all = dense.batch_search(all_qs, top_k=100, show_progress=True)
    dense.unload_encoder()

    alphas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    fold_rows: List[Dict] = []

    for fold in range(1, 6):
        tr_qs, tr_qr = _load_fold_file(cv_dir / f"fold_{fold}" / f"claims_train_{fold}.jsonl")
        dv_qs, dv_qr = _load_fold_file(cv_dir / f"fold_{fold}" / f"claims_dev_{fold}.jsonl")

        tr_b = {q: run_bm25_all[q] for q in tr_qs}
        tr_d = {q: run_dense_all[q] for q in tr_qs}
        dv_b = {q: run_bm25_all[q] for q in dv_qs}
        dv_d = {q: run_dense_all[q] for q in dv_qs}

        best_alpha, best_tr_ndcg = 0.6, -1.0
        for a in alphas:
            f_tr = fuse_runs(tr_b, tr_d, method="linear", alpha=a, norm="minmax", top_k=100)
            s_tr, _ = evaluate_run(tr_qr, f_tr)
            if s_tr["nDCG@10"] > best_tr_ndcg:
                best_tr_ndcg = s_tr["nDCG@10"]
                best_alpha = a

        s_bm25, _ = evaluate_run(dv_qr, dv_b)
        s_dense, _ = evaluate_run(dv_qr, dv_d)
        s_rrf, _ = evaluate_run(dv_qr, fuse_runs(dv_b, dv_d, method="rrf", rrf_k=60, top_k=100))
        s_lin, _ = evaluate_run(
            dv_qr, fuse_runs(dv_b, dv_d, method="linear", alpha=best_alpha, norm="minmax", top_k=100)
        )

        fold_rows.append(
            {
                "fold": f"fold_{fold}",
                "n_dev": len(dv_qs),
                "tuned_alpha": best_alpha,
                "BM25_nDCG@10": round(s_bm25["nDCG@10"], 4),
                "Dense_Qwen3_nDCG@10": round(s_dense["nDCG@10"], 4),
                "Hybrid_RRF_nDCG@10": round(s_rrf["nDCG@10"], 4),
                "Hybrid_Linear_nDCG@10": round(s_lin["nDCG@10"], 4),
                "Hybrid_Linear_Recall@50": round(s_lin["Recall@50"], 4),
            }
        )
        print(
            f"  [Fold {fold}, n={len(dv_qs)}] alpha*={best_alpha} | BM25={s_bm25['nDCG@10']:.4f} | "
            f"Dense={s_dense['nDCG@10']:.4f} | RRF={s_rrf['nDCG@10']:.4f} | Linear={s_lin['nDCG@10']:.4f}"
        )

    cv_df = pd.DataFrame(fold_rows)
    mean_row = {
        "fold": "MEAN ± STD",
        "n_dev": int(cv_df["n_dev"].sum()),
        "tuned_alpha": round(float(cv_df["tuned_alpha"].mean()), 2),
    }
    for col in ["BM25_nDCG@10", "Dense_Qwen3_nDCG@10", "Hybrid_RRF_nDCG@10", "Hybrid_Linear_nDCG@10", "Hybrid_Linear_Recall@50"]:
        mean_row[col] = f"{cv_df[col].mean():.4f} ± {cv_df[col].std():.4f}"
    print(f"  [5-Fold Summary] {mean_row}")
    return pd.concat([cv_df, pd.DataFrame([mean_row])], ignore_index=True)


def plot_multidataset(df: pd.DataFrame, out_path: Path) -> None:
    datasets_order = ["SciFact (Dev 300)", "SciFact-Full (1,109)", "NFCorpus (Graded)", "SCIDOCS (1,000q)"]
    methods_map = [
        ("BM25", "BM25", "#64748B"),
        ("Dense", "Dense (Primary)", "#3B82F6"),
        ("Hybrid RRF (k=60)", "Hybrid RRF", "#10B981"),
        ("Hybrid Linear (α=0.6)", "Hybrid Linear", "#059669"),
        ("Hybrid + bge-reranker", "Hybrid + bge-rr", "#F59E0B"),
        ("Hybrid + Qwen3-Reranker", "Hybrid + Qwen3-rr", "#EF4444"),
    ]

    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    x = np.arange(len(datasets_order))
    w = 0.13

    for i, (m_prefix, label, color) in enumerate(methods_map):
        vals = []
        for ds in datasets_order:
            sub = df[df["dataset"] == ds]
            if m_prefix == "Dense":
                # Pick Qwen3-Embedding if present, else mE5-base
                r = sub[sub["method"].str.contains("Qwen3-Embedding", na=False)]
                if len(r) == 0:
                    r = sub[sub["method"].str.startswith("Dense", na=False)]
            else:
                r = sub[sub["method"].str.startswith(m_prefix, na=False)]
            vals.append(float(r.iloc[0]["nDCG@10"]) if len(r) else 0.0)
        bars = ax.bar(x + (i - 2.5) * w, vals, w, label=label, color=color, alpha=0.92)
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.3f}",
                    (b.get_x() + b.get_width() / 2, h),
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    xytext=(0, 2),
                    textcoords="offset points",
                    rotation=90,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(datasets_order, fontsize=10)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("nDCG@10")
    ax.set_title("Zero-Shot Generalization Across Scientific IR Benchmarks (SciFact, NFCorpus Graded 0/1/2, SCIDOCS)")
    ax.legend(loc="upper right", ncol=3, fontsize=8.8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    indexes_dir = resolve_path(cfg["paths"]["indexes_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict] = []
    cache_dir = results_dir / "multidataset_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _run_or_load(cache_name: str, fn):
        cp = cache_dir / f"{cache_name}.csv"
        if cp.exists():
            print(f"Loading cached dataset metrics from {cp} ...")
            return pd.read_csv(cp).to_dict(orient="records")
        rows_out, _ = fn()
        pd.DataFrame(rows_out).to_csv(cp, index=False)
        return rows_out

    # 1. SciFact Dev (300) + SciFact-Full (train + dev = 1,109 claims)
    scifact_corpus, train_q, train_qrels = load_scifact_split(raw_dir, split="train", qrel_mode="cited")
    _, dev_q, dev_qrels = load_scifact_split(raw_dir, split="dev", qrel_mode="cited")

    all_rows.extend(
        _run_or_load(
            "scifact_dev",
            lambda: evaluate_dataset_suite(
                "SciFact (Dev 300)",
                "scifact",
                scifact_corpus,
                dev_q,
                dev_qrels,
                cfg,
                indexes_dir,
                dense_keys=["me5_base", "qwen3_emb"],
                qwen_rerank_n=20,
                bge_rerank_n=50,
                reuse_scifact_indexes=True,
            ),
        )
    )

    full_q = {**train_q, **dev_q}
    full_qrels = {**train_qrels, **dev_qrels}
    all_rows.extend(
        _run_or_load(
            "scifact_full",
            lambda: evaluate_dataset_suite(
                "SciFact-Full (1,109)",
                "scifact",
                scifact_corpus,
                full_q,
                full_qrels,
                cfg,
                indexes_dir,
                dense_keys=["me5_base", "qwen3_emb"],
                qwen_rerank_n=20,
                bge_rerank_n=50,
                reuse_scifact_indexes=True,
            ),
        )
    )

    # 2. Official allenai/scifact 5-Fold Cross-Validation
    cv_csv = results_dir / "scifact_5fold_cv.csv"
    if not cv_csv.exists():
        cv_df = run_scifact_5fold_cv(raw_dir, scifact_corpus, cfg, indexes_dir)
        cv_df.to_csv(cv_csv, index=False)
    else:
        print(f"5-fold CV already saved at {cv_csv}, skipping.")

    # 3. BEIR NFCorpus (3,633 docs, 323 queries, graded relevance 0/1/2)
    nf_dir = download_beir_dataset("nfcorpus", raw_dir.parent)
    nf_corpus, nf_q, nf_qrels = load_beir_dataset(nf_dir, split="test")
    all_rows.extend(
        _run_or_load(
            "nfcorpus",
            lambda: evaluate_dataset_suite(
                "NFCorpus (Graded)",
                "nfcorpus",
                nf_corpus,
                nf_q,
                nf_qrels,
                cfg,
                indexes_dir,
                dense_keys=["me5_base", "qwen3_emb"],
                qwen_rerank_n=20,
                bge_rerank_n=50,
                reuse_scifact_indexes=False,
            ),
        )
    )

    # 4. BEIR SCIDOCS (25,657 docs, 1,000 queries) — uses mE5-base for fast 25.6K encoding + both rerankers!
    sd_dir = download_beir_dataset("scidocs", raw_dir.parent)
    sd_corpus, sd_q, sd_qrels = load_beir_dataset(sd_dir, split="test")
    all_rows.extend(
        _run_or_load(
            "scidocs",
            lambda: evaluate_dataset_suite(
                "SCIDOCS (1,000q)",
                "scidocs",
                sd_corpus,
                sd_q,
                sd_qrels,
                cfg,
                indexes_dir,
                dense_keys=["me5_base"],
                qwen_rerank_n=20,
                bge_rerank_n=50,
                reuse_scifact_indexes=False,
            ),
        )
    )

    df = pd.DataFrame(all_rows)
    out_csv = results_dir / "multidataset_summary.csv"
    df.to_csv(out_csv, index=False)
    plot_multidataset(df, figures_dir / "fig11_multidataset.png")
    print(f"\nSaved multi-dataset summary -> {out_csv}")
    print(f"Saved 5-fold CV -> {results_dir / 'scifact_5fold_cv.csv'}")
    print(f"Saved figure -> {figures_dir / 'fig11_multidataset.png'}")


if __name__ == "__main__":
    main()
