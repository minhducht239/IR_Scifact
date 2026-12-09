"""Step 5: Cross-lingual evaluation — Vietnamese queries on English SciFact corpus (VI -> EN)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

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
from src.data.loader import load_scifact_split
from src.data.translate_vi import translate_queries_to_vi
from src.evaluation.metrics import evaluate_run, save_run
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import fuse_runs


sns.set_theme(style="whitegrid", font_scale=1.05)


def plot_crosslingual(vi_df: pd.DataFrame, en_df: pd.DataFrame, out_path: Path) -> None:
    pairs = [
        ("BM25", "bm25", "vi_bm25"),
        ("Dense\n(mE5-base)", "dense_me5_base", "vi_dense_me5_base"),
        ("Dense\n(Qwen3-Emb)", "dense_qwen3_emb", "vi_dense_qwen3_emb"),
        ("Hybrid RRF\n(BM25+Qwen3)", "hybrid_rrf_qwen3", "vi_hybrid_rrf_qwen3"),
        ("Dense +\nbge-reranker", "hybrid_rrf_qwen3_rerank_bge_base_n50", "vi_dense_qwen3_rerank_bge"),
        ("Dense +\nQwen3-Reranker", "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50", "vi_dense_qwen3_rerank_qwen3"),
    ]
    labels, en_vals, vi_vals = [], [], []
    for label, en_k, vi_k in pairs:
        r_en = en_df[en_df["save_key"] == en_k]
        r_vi = vi_df[vi_df["save_key"] == vi_k]
        if len(r_en) and len(r_vi):
            labels.append(label)
            en_vals.append(float(r_en.iloc[0]["nDCG@10"]))
            vi_vals.append(float(r_vi.iloc[0]["nDCG@10"]))

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(x - w / 2, en_vals, w, label="EN → EN (Monolingual)", color="#2563EB", alpha=0.9)
    b2 = ax.bar(x + w / 2, vi_vals, w, label="VI → EN (Cross-lingual)", color="#10B981", alpha=0.9)

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.3f}",
                (b.get_x() + b.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=8.5,
                xytext=(0, 3),
                textcoords="offset points",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("nDCG@10")
    ax.set_title("Cross-Lingual Retrieval Performance: English vs Vietnamese Queries on English SciFact Corpus")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"])
    indexes_dir = resolve_path(cfg["paths"]["indexes_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    eval_cfg = cfg["evaluation"]
    hyb_cfg = cfg["hybrid"]
    top_k = eval_cfg["top_k_retrieve"]
    rerank_n = eval_cfg["rerank_top_n"]

    corpus, test_queries_en, test_qrels = load_scifact_split(raw_dir, split="test")
    vi_path = proc_dir / "queries_vi.jsonl"
    test_queries_vi = translate_queries_to_vi(test_queries_en, vi_path)
    n_test = len(test_queries_vi)

    print(f"Loaded/translated {n_test} Vietnamese queries -> {vi_path}")
    print("Sample EN -> VI translations:")
    for qid in list(test_queries_vi.keys())[:3]:
        print(f"  [{qid}] EN: {test_queries_en[qid]}")
        print(f"       VI: {test_queries_vi[qid]}")

    rows: List[Dict] = []

    def record(name: str, save_key: str, run: Dict[str, Dict[str, float]], lat_ms: float) -> None:
        summary, _ = evaluate_run(
            test_qrels,
            run,
            ndcg_ks=eval_cfg["ndcg_ks"],
            precision_ks=eval_cfg["precision_ks"],
            recall_ks=eval_cfg["recall_ks"],
            mrr_k=eval_cfg["mrr_k"],
            map_k=eval_cfg["map_k"],
        )
        save_run(run, runs_dir / f"{save_key}.json")
        row = {"config": name, "save_key": save_key, "latency_ms_per_query": round(lat_ms, 2)}
        row.update({k: round(v, 4) for k, v in summary.items()})
        rows.append(row)
        print(
            f"  [{name}] nDCG@10={summary['nDCG@10']:.4f} | P@1={summary['P@1']:.4f} | "
            f"R@10={summary['Recall@10']:.4f} | R@50={summary['Recall@50']:.4f} | "
            f"MRR@10={summary['MRR@10']:.4f} | MAP={summary['MAP']:.4f}"
        )

    # 1. BM25 (VI query directly on EN corpus)
    bm25 = BM25Retriever.load(indexes_dir / "bm25")
    t0 = time.perf_counter()
    run_vi_bm25 = bm25.batch_search(test_queries_vi, top_k=top_k)
    lat_bm25 = (time.perf_counter() - t0) * 1000 / n_test
    record("VI -> BM25 (Direct Lexical)", "vi_bm25", run_vi_bm25, lat_bm25)

    # 2. Multilingual Dense Retrievers
    dense_runs_vi: Dict[str, Dict[str, Dict[str, float]]] = {}
    dense_lats_vi: Dict[str, float] = {}
    for model_key in ("me5_base", "qwen3_emb"):
        mcfg = cfg["dense_models"][model_key]
        ret = DenseRetriever(
            model_name=mcfg["model_name"],
            query_instruction=mcfg["query_instruction"],
            doc_prefix=mcfg["doc_prefix"],
            pooling=mcfg["pooling"],
            max_length=mcfg["max_length"],
            batch_size=mcfg["batch_size"],
            normalize=mcfg["normalize"],
            fp16=mcfg["fp16"],
        )
        ret.load_index(indexes_dir / model_key)
        _ = ret.search(next(iter(test_queries_vi.values())), top_k=top_k)
        t0 = time.perf_counter()
        run_d = ret.batch_search(test_queries_vi, top_k=top_k, show_progress=True)
        lat_d = (time.perf_counter() - t0) * 1000 / n_test
        dense_runs_vi[model_key] = run_d
        dense_lats_vi[model_key] = lat_d
        record(
            f"VI -> Dense ({mcfg['model_name'].split('/')[-1]})",
            f"vi_dense_{model_key}",
            run_d,
            lat_d,
        )
        ret.unload_encoder()

    # 3. Hybrid RRF (VI BM25 + Multilingual Dense)
    run_vi_hyb_me5 = fuse_runs(
        run_vi_bm25, dense_runs_vi["me5_base"], method="rrf", rrf_k=hyb_cfg["rrf_k"], top_k=top_k
    )
    record("VI -> Hybrid RRF (BM25 + mE5-base)", "vi_hybrid_rrf_me5", run_vi_hyb_me5, lat_bm25 + dense_lats_vi["me5_base"])

    run_vi_hyb_qwen = fuse_runs(
        run_vi_bm25, dense_runs_vi["qwen3_emb"], method="rrf", rrf_k=hyb_cfg["rrf_k"], top_k=top_k
    )
    record("VI -> Hybrid RRF (BM25 + Qwen3-Emb)", "vi_hybrid_rrf_qwen3", run_vi_hyb_qwen, lat_bm25 + dense_lats_vi["qwen3_emb"])

    # 4. Cross-lingual Reranking (bge-reranker-base & Qwen3-Reranker-0.6B) with pair-score cache
    def _rerank_cached(reranker, queries, base_run, top_n, cache, desc):
        missing_keys, missing_pairs = [], []
        head_map, tail_map = {}, {}
        for qid, qtext in queries.items():
            scands = sorted(base_run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
            head, tail = scands[:top_n], scands[top_n:]
            head_map[qid], tail_map[qid] = head, tail
            for did, _ in head:
                key = (qid, did)
                if key not in cache:
                    cache[key] = 0.0
                    missing_keys.append(key)
                    d = corpus[did]
                    doc_text = f"{d['title']}\n{d['text']}" if d["title"] else d["text"]
                    missing_pairs.append((qtext, doc_text))
        t0 = time.perf_counter()
        if missing_pairs:
            print(f"  Scoring {len(missing_pairs)} unique VI->EN pairs for {desc} ...")
            bs_chunk = max(reranker.batch_size * 64, 512)
            all_sc = []
            for s in tqdm(range(0, len(missing_pairs), bs_chunk), desc=desc):
                all_sc.extend(reranker.score_pairs(missing_pairs[s : s + bs_chunk]))
            for key, sc in zip(missing_keys, all_sc):
                cache[key] = float(sc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_pair = elapsed_ms / len(missing_pairs) if missing_pairs else None
        out = {}
        for qid in queries:
            head, tail = head_map[qid], tail_map[qid]
            shead = sorted([(did, cache[(qid, did)]) for did, _ in head], key=lambda x: x[1], reverse=True)
            res = {did: float(sc) for did, sc in shead}
            if tail:
                min_sc = (shead[-1][1] if shead else 0.0) - 1.0
                for idx, (did, _) in enumerate(tail, start=1):
                    res[did] = float(min_sc - 1e-4 * idx)
            out[qid] = res
        return out, ms_per_pair

    for r_key, rcfg in cfg["rerankers"].items():
        short_r = rcfg["model_name"].split("/")[-1]
        reranker = CrossEncoderReranker(
            model_name=rcfg["model_name"],
            reranker_type=rcfg["type"],
            instruction=rcfg.get("instruction", ""),
            max_length=rcfg["max_length"],
            batch_size=rcfg["batch_size"],
            fp16=rcfg["fp16"],
        )
        cache: Dict[tuple, float] = {}

        # Rerank Qwen3-Emb candidates first (establish ms_per_pair)
        run_qwen_rr, ms_pp = _rerank_cached(
            reranker, test_queries_vi, dense_runs_vi["qwen3_emb"], rerank_n, cache, f"VI Dense(Qwen3)+{short_r}"
        )
        ms_pp = ms_pp or 0.0
        record(
            f"VI -> Dense (Qwen3-Emb) + {short_r}",
            f"vi_dense_qwen3_rerank_{'bge' if r_key == 'bge_base' else 'qwen3'}",
            run_qwen_rr,
            dense_lats_vi["qwen3_emb"] + ms_pp * rerank_n,
        )

        # Rerank mE5-base candidates
        run_me5_rr, _ = _rerank_cached(
            reranker, test_queries_vi, dense_runs_vi["me5_base"], rerank_n, cache, f"VI Dense(mE5)+{short_r}"
        )
        record(
            f"VI -> Dense (mE5-base) + {short_r}",
            f"vi_dense_me5_rerank_{'bge' if r_key == 'bge_base' else 'qwen3'}",
            run_me5_rr,
            dense_lats_vi["me5_base"] + ms_pp * rerank_n,
        )

        # Rerank Hybrid (BM25 + Qwen3-Emb) candidates
        if r_key == "qwen3_reranker":
            run_hyb_rr, _ = _rerank_cached(
                reranker, test_queries_vi, run_vi_hyb_qwen, rerank_n, cache, f"VI Hybrid(Qwen3)+{short_r}"
            )
            record(
                f"VI -> Hybrid (BM25 + Qwen3-Emb) + {short_r}",
                "vi_hybrid_qwen3_rerank_qwen3",
                run_hyb_rr,
                lat_bm25 + dense_lats_vi["qwen3_emb"] + ms_pp * rerank_n,
            )

        reranker.unload()

    vi_df = pd.DataFrame(rows)
    vi_df.to_csv(results_dir / "vietnamese_metrics.csv", index=False)

    en_metrics_path = results_dir / "metrics_summary.csv"
    if en_metrics_path.exists():
        en_df = pd.read_csv(en_metrics_path)
        plot_crosslingual(vi_df, en_df, figures_dir / "fig6_crosslingual_vi_en.png")
        print(f"Saved cross-lingual chart -> {figures_dir / 'fig6_crosslingual_vi_en.png'}")

    print(f"Saved Vietnamese evaluation metrics -> {results_dir / 'vietnamese_metrics.csv'}")


if __name__ == "__main__":
    main()
