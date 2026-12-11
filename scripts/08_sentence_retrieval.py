"""Step 8: Sentence-Level Evidence Retrieval on official allenai/scifact (188 verifiable dev claims).

Evaluates:
  1. Oracle Abstract Upper Bound (gold abstract -> rank evidence sentences)
  2. End-to-End 2-Stage Pipeline (Stage 1-2 Top-K Abstracts -> Stage 3 Sentence Ranking)
     comparing BM25, Dense (mE5, Qwen3-Emb), bge-reranker-base, and Qwen3-Reranker-0.6B.
"""

from __future__ import annotations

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.loader import load_claims_metadata, load_corpus
from src.evaluation.metrics import evaluate_run, load_run
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.dense import DenseRetriever
from src.retrieval.sentence_retriever import (
    build_sentence_qrels,
    rank_sentences_bm25,
    rank_sentences_cross_encoder,
    rank_sentences_dense,
)


sns.set_theme(style="whitegrid", font_scale=1.05)


def _top_k_docs(run: Dict[str, Dict[str, float]], qids: List[str], k: int) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for qid in qids:
        ranked = sorted(run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
        out[qid] = [did for did, _ in ranked[:k]]
    return out


def plot_sentence_retrieval(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left panel: Oracle vs End-to-End (Top-5 Abstracts) across sentence rankers
    ax = axes[0]
    rankers = [
        ("BM25 (sentence)", "BM25"),
        ("Dense (mE5-base)", "Dense\n(mE5)"),
        ("Dense (Qwen3-Emb)", "Dense\n(Qwen3)"),
        ("Cross-Encoder (bge-reranker-base)", "bge-\nreranker"),
        ("Cross-Encoder (Qwen3-Reranker-0.6B)", "Qwen3-\nReranker"),
    ]
    x = np.arange(len(rankers))
    w = 0.25
    modes = [
        ("Oracle Gold Abstract", "Oracle Abstract (Upper Bound)", "#10B981"),
        ("E2E Top-5 (Hybrid+Qwen3-rr)", "E2E Top-5 Abstracts (Hybrid+Qwen3-rr)", "#2563EB"),
        ("E2E Top-5 (BM25)", "E2E Top-5 Abstracts (BM25 Stage-1)", "#94A3B8"),
    ]
    for i, (m_key, m_lbl, color) in enumerate(modes):
        vals = []
        for r_key, _ in rankers:
            row = df[(df["setting"] == m_key) & (df["sentence_ranker"] == r_key)]
            vals.append(float(row.iloc[0]["nDCG@5"]) if len(row) else 0.0)
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m_lbl, color=color, alpha=0.9)
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.3f}",
                    (b.get_x() + b.get_width() / 2, h),
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    xytext=(0, 2),
                    textcoords="offset points",
                    rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in rankers], fontsize=9.2)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Sentence nDCG@5")
    ax.set_title("Sentence Evidence Retrieval: Oracle vs End-to-End (Top-5 Abstracts)")
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)

    # Right panel: End-to-End Top-K abstract depth trade-off (K = 1, 3, 5, 10) for Qwen3-Reranker
    ax2 = axes[1]
    ks = [1, 3, 5, 10]
    for r_key, lbl, color, marker in [
        ("Dense (Qwen3-Emb)", "Dense (Qwen3-Emb)", "#3B82F6", "^"),
        ("Cross-Encoder (bge-reranker-base)", "bge-reranker-base", "#F59E0B", "s"),
        ("Cross-Encoder (Qwen3-Reranker-0.6B)", "Qwen3-Reranker-0.6B", "#EF4444", "*"),
    ]:
        ndcgs, recs = [], []
        for k in ks:
            row = df[
                (df["setting"] == f"E2E Top-{k} (Hybrid+Qwen3-rr)")
                & (df["sentence_ranker"] == r_key)
            ]
            if len(row):
                ndcgs.append(float(row.iloc[0]["nDCG@5"]))
                recs.append(float(row.iloc[0]["Recall@5"]))
        if len(ndcgs) == len(ks):
            ax2.plot(ks, ndcgs, marker=marker, color=color, linewidth=2.2, markersize=8, label=f"{lbl} (nDCG@5)")
            ax2.plot(ks, recs, marker=marker, color=color, linewidth=1.6, linestyle="--", alpha=0.75, label=f"{lbl} (Recall@5)")
            for k_v, y_v in zip(ks, ndcgs):
                ax2.annotate(
                    f"{y_v:.3f}",
                    (k_v, y_v),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=7.8,
                    color=color,
                )

    ax2.set_xticks(ks)
    ax2.set_xlabel("Number of Stage-1/2 Candidate Abstracts Passed to Sentence Stage (Top-K)")
    ax2.set_ylabel("Sentence Score")
    ax2.set_ylim(0.35, 0.90)
    ax2.set_title("Effect of Abstract Candidate Pool (Top-K) on End-to-End Sentence Retrieval")
    ax2.legend(loc="lower right", fontsize=8.0, ncol=2, frameon=True)
    ax2.grid(True, alpha=0.35)

    fig.suptitle(
        "Official allenai/scifact (188 Verifiable Dev Claims): Two-Stage Sentence-Level Evidence Retrieval",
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
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus(raw_dir, clean=True)
    dev_meta = load_claims_metadata(raw_dir, split="dev", clean=True)
    sent_qrels = build_sentence_qrels(dev_meta)
    verifiable_qids = sorted(sent_qrels.keys())
    queries = {qid: dev_meta[qid]["claim"] for qid in verifiable_qids}

    total_ev_sents = sum(len(v) for v in sent_qrels.values())
    print(
        f"Loaded {len(verifiable_qids)} verifiable dev claims with {total_ev_sents} gold evidence sentences."
    )

    # Candidate abstract pools
    oracle_docs = {qid: dev_meta[qid]["evidence_doc_ids"] for qid in verifiable_qids}
    best_abs_run = load_run(runs_dir / "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50.json")
    bm25_abs_run = load_run(runs_dir / "bm25.json")

    settings: Dict[str, Dict[str, List[str]]] = {
        "Oracle Gold Abstract": oracle_docs,
        "E2E Top-1 (Hybrid+Qwen3-rr)": _top_k_docs(best_abs_run, verifiable_qids, 1),
        "E2E Top-3 (Hybrid+Qwen3-rr)": _top_k_docs(best_abs_run, verifiable_qids, 3),
        "E2E Top-5 (Hybrid+Qwen3-rr)": _top_k_docs(best_abs_run, verifiable_qids, 5),
        "E2E Top-10 (Hybrid+Qwen3-rr)": _top_k_docs(best_abs_run, verifiable_qids, 10),
        "E2E Top-5 (BM25)": _top_k_docs(bm25_abs_run, verifiable_qids, 5),
    }

    rows: List[Dict] = []

    def record(setting: str, ranker_name: str, sent_run: Dict[str, Dict[str, float]], lat_ms: float) -> None:
        summary, _ = evaluate_run(
            sent_qrels,
            sent_run,
            ndcg_ks=(3, 5, 10),
            precision_ks=(1, 3, 5),
            recall_ks=(3, 5, 10),
            mrr_k=10,
            map_k=100,
        )
        avg_cands = float(np.mean([len(sent_run.get(q, {})) for q in verifiable_qids]))
        row = {
            "setting": setting,
            "sentence_ranker": ranker_name,
            "avg_cand_sentences": round(avg_cands, 1),
            "latency_ms_per_query": round(lat_ms, 2),
            "nDCG@3": round(summary["nDCG@3"], 4),
            "nDCG@5": round(summary["nDCG@5"], 4),
            "nDCG@10": round(summary["nDCG@10"], 4),
            "P@1": round(summary["P@1"], 4),
            "P@3": round(summary["P@3"], 4),
            "Recall@3": round(summary["Recall@3"], 4),
            "Recall@5": round(summary["Recall@5"], 4),
            "Recall@10": round(summary["Recall@10"], 4),
            "MRR@10": round(summary["MRR@10"], 4),
            "MAP": round(summary["MAP"], 4),
        }
        rows.append(row)
        print(
            f"  [{setting:<28s} | {ranker_name:<35s}] "
            f"nDCG@5={summary['nDCG@5']:.4f} | P@1={summary['P@1']:.4f} | "
            f"R@3={summary['Recall@3']:.4f} | R@5={summary['Recall@5']:.4f} | MRR@10={summary['MRR@10']:.4f}"
        )

    # 1. Sentence BM25
    print("\n--- 1. Sentence BM25 ---")
    for st_name, cand_docs in settings.items():
        t0 = time.perf_counter()
        run_b = rank_sentences_bm25(queries, cand_docs, corpus, include_title_context=False)
        lat = (time.perf_counter() - t0) * 1000.0 / len(verifiable_qids)
        record(st_name, "BM25 (sentence)", run_b, lat)

    # 2. Sentence Dense Bi-Encoders (mE5-base & Qwen3-Embedding-0.6B)
    for model_key, label in [
        ("me5_base", "Dense (mE5-base)"),
        ("qwen3_emb", "Dense (Qwen3-Emb)"),
    ]:
        print(f"\n--- 2. {label} ---")
        mcfg = cfg["dense_models"][model_key]
        ret = DenseRetriever(
            model_name=mcfg["model_name"],
            query_instruction=mcfg["query_instruction"],
            doc_prefix=mcfg["doc_prefix"],
            pooling=mcfg["pooling"],
            max_length=256,
            batch_size=64 if model_key == "me5_base" else 32,
            normalize=mcfg["normalize"],
            fp16=mcfg["fp16"],
        )
        for st_name, cand_docs in settings.items():
            t0 = time.perf_counter()
            run_d = rank_sentences_dense(
                queries, cand_docs, corpus, ret, include_title_context=True
            )
            lat = (time.perf_counter() - t0) * 1000.0 / len(verifiable_qids)
            record(st_name, label, run_d, lat)

        # Quick ablation: raw sentence without title context on E2E Top-5
        if model_key == "qwen3_emb":
            t0 = time.perf_counter()
            run_d_notitle = rank_sentences_dense(
                queries, settings["E2E Top-5 (Hybrid+Qwen3-rr)"], corpus, ret, include_title_context=False
            )
            lat = (time.perf_counter() - t0) * 1000.0 / len(verifiable_qids)
            record("E2E Top-5 (Hybrid+Qwen3-rr)", "Dense (Qwen3-Emb, no title)", run_d_notitle, lat)

        ret.unload_encoder()

    # 3. Sentence Cross-Encoders (bge-reranker-base & Qwen3-Reranker-0.6B) with pair-score cache!
    for r_key, label, max_len, bs in [
        ("bge_base", "Cross-Encoder (bge-reranker-base)", 256, 64),
        ("qwen3_reranker", "Cross-Encoder (Qwen3-Reranker-0.6B)", 256, 32),
    ]:
        print(f"\n--- 3. {label} ---")
        rcfg = cfg["rerankers"][r_key]
        rr = CrossEncoderReranker(
            model_name=rcfg["model_name"],
            reranker_type=rcfg["type"],
            instruction=(
                "Given a scientific claim, judge whether the sentence provides "
                "direct evidence that supports or refutes the claim."
            ),
            max_length=max_len,
            batch_size=bs,
            fp16=rcfg["fp16"],
        )
        cache: Dict[Tuple[str, str], float] = {}
        # Run E2E Top-10 first so cache covers Top-1, Top-3, Top-5 and most of Oracle & BM25!
        order_settings = [
            "E2E Top-10 (Hybrid+Qwen3-rr)",
            "E2E Top-5 (Hybrid+Qwen3-rr)",
            "E2E Top-3 (Hybrid+Qwen3-rr)",
            "E2E Top-1 (Hybrid+Qwen3-rr)",
            "Oracle Gold Abstract",
            "E2E Top-5 (BM25)",
        ]
        ms_pp = 0.0
        for st_name in order_settings:
            before = len(cache)
            t0 = time.perf_counter()
            run_r = rank_sentences_cross_encoder(
                queries,
                settings[st_name],
                corpus,
                rr,
                include_title_context=True,
                score_cache=cache,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            new_pairs = len(cache) - before
            if ms_pp == 0.0 and new_pairs > 0:
                ms_pp = dt_ms / new_pairs
            avg_cands = float(np.mean([len(run_r.get(q, {})) for q in verifiable_qids]))
            record(st_name, label, run_r, ms_pp * avg_cands)

        rr.unload()

    df = pd.DataFrame(rows)
    out_csv = results_dir / "sentence_retrieval_metrics.csv"
    df.to_csv(out_csv, index=False)
    plot_sentence_retrieval(df, figures_dir / "fig10_sentence_retrieval.png")
    print(f"\nSaved sentence retrieval metrics -> {out_csv}")
    print(f"Saved figure -> {figures_dir / 'fig10_sentence_retrieval.png'}")


if __name__ == "__main__":
    main()
