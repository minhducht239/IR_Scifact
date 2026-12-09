"""Step 4: Generate error analysis report and publication-ready charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.loader import load_scifact_split
from src.evaluation.error_analysis import (
    build_query_diagnostic_table,
    generate_error_analysis_report,
)
from src.evaluation.metrics import load_run


sns.set_theme(style="whitegrid", font_scale=1.05)


def plot_main_comparison(main_df: pd.DataFrame, out_path: Path) -> None:
    keys_order = [
        "bm25",
        "dense_me5_base",
        "dense_qwen3_emb",
        "hybrid_rrf_qwen3",
        "hybrid_linear_minmax_qwen3",
        "hybrid_rrf_qwen3_rerank_bge_base_n50",
        "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50",
    ]
    short_labels = {
        "bm25": "BM25",
        "dense_me5_base": "Dense\n(mE5-base)",
        "dense_qwen3_emb": "Dense\n(Qwen3-Emb)",
        "hybrid_rrf_qwen3": "Hybrid RRF\n(BM25+Qwen3)",
        "hybrid_linear_minmax_qwen3": "Hybrid Linear\n(Min-Max)",
        "hybrid_rrf_qwen3_rerank_bge_base_n50": "Hybrid +\nbge-reranker",
        "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50": "Hybrid +\nQwen3-Reranker",
    }
    sub = main_df[main_df["save_key"].isin(keys_order)].copy()
    sub["order"] = sub["save_key"].map({k: i for i, k in enumerate(keys_order)})
    sub = sub.sort_values("order")
    labels = [short_labels[k] for k in sub["save_key"]]

    metrics = ["nDCG@10", "Recall@10", "MRR@10", "MAP"]
    x = np.arange(len(labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(13, 5.8))
    colors = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6"]
    for i, (m, c) in enumerate(zip(metrics, colors)):
        vals = sub[m].values
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=m, color=c, alpha=0.9)
        for b in bars:
            h = b.get_height()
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
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, min(1.05, sub[metrics].max().max() + 0.14))
    ax.set_ylabel("Score")
    ax.set_title("SciFact (Test, 300 claims): Comparison Across Retrieval & Reranking Stages")
    ax.legend(loc="upper left", ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_recall_curve(main_df: pd.DataFrame, out_path: Path) -> None:
    ks = [5, 10, 20, 50, 100]
    cols = [f"Recall@{k}" for k in ks]
    configs = [
        ("bm25", "BM25", "#64748B", "--", "o"),
        ("dense_me5_base", "Dense (mE5-base)", "#06B6D4", "-.", "s"),
        ("dense_qwen3_emb", "Dense (Qwen3-Emb-0.6B)", "#3B82F6", "-", "^"),
        ("hybrid_rrf_qwen3", "Hybrid RRF (BM25 + Qwen3)", "#10B981", "-", "D"),
        ("hybrid_rrf_qwen3_rerank_bge_base_n50", "Hybrid + bge-reranker", "#F59E0B", "-", "v"),
        ("hybrid_rrf_qwen3_rerank_qwen3_reranker_n50", "Hybrid + Qwen3-Reranker", "#EF4444", "-", "*"),
    ]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for key, label, color, ls, marker in configs:
        row = main_df[main_df["save_key"] == key]
        if len(row) == 0:
            continue
        ys = [float(row.iloc[0][c]) for c in cols]
        ax.plot(ks, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.1, markersize=7)

    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Top-k (log scale)")
    ax.set_ylabel("Recall@k")
    ax.set_ylim(0.5, 1.01)
    ax.set_title("Recall@k Curve Across Retrieval Configurations (SciFact Test)")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_fusion_alpha(alpha_df: pd.DataFrame, rrf_ndcg: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(alpha_df["alpha_dense"], alpha_df["train_nDCG@10"], marker="o", label="Linear Fusion (Train nDCG@10)", color="#6366F1", linewidth=2)
    ax.plot(alpha_df["alpha_dense"], alpha_df["test_nDCG@10"], marker="s", label="Linear Fusion (Test nDCG@10)", color="#2563EB", linewidth=2)
    ax.axhline(rrf_ndcg, color="#EF4444", linestyle="--", linewidth=1.8, label=f"Hybrid RRF k=60 (Test nDCG@10={rrf_ndcg:.4f})")
    ax.set_xlabel("Dense Weight α  (Score = α·Dense + (1-α)·BM25)")
    ax.set_ylabel("nDCG@10")
    ax.set_title("Hybrid Fusion Ablation: Linear Score Weight α vs Reciprocal Rank Fusion")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_rerank_topn(ablation_df: pd.DataFrame, ns: list[int], out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(8.5, 5.0))

    for r_key, label, color in [
        ("bge_base", "bge-reranker-base", "#F59E0B"),
        ("qwen3_reranker", "Qwen3-Reranker-0.6B", "#EF4444"),
    ]:
        ndcgs, lats = [], []
        for n in ns:
            row = ablation_df[ablation_df["save_key"] == f"hybrid_rrf_qwen3_rerank_{r_key}_n{n}"]
            if len(row):
                ndcgs.append(float(row.iloc[0]["nDCG@10"]))
                lats.append(float(row.iloc[0]["latency_ms_per_query"]))
        if len(ndcgs) == len(ns):
            ax1.plot(ns, ndcgs, marker="o", linewidth=2.2, color=color, label=f"{label} (nDCG@10)")
            for n, y, lat in zip(ns, ndcgs, lats):
                ax1.annotate(
                    f"{y:.4f}\n({lat:.0f}ms)",
                    (n, y),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8.5,
                    color=color,
                )

    ax1.set_xticks(ns)
    ax1.set_xlabel("Candidate Pool Size Reranked (Top-N)")
    ax1.set_ylabel("nDCG@10")
    ax1.set_title("Cross-Encoder Quality vs Latency Trade-off by Rerank Depth (Top-N)")
    ax1.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_error_breakdown(diag_df: pd.DataFrame, stage_map: dict, out_path: Path) -> None:
    stages = [
        ("BM25", stage_map["bm25"]),
        ("Dense (Qwen3)", stage_map["dense"]),
        ("Hybrid RRF", stage_map["hybrid"]),
        ("Hybrid + Reranker", stage_map["rerank"]),
    ]
    buckets = {"Rank 1 (Hit@1)": [], "Rank 2–10": [], "Rank 11–100": [], "Missed (>100)": []}
    labels = []
    for label, key in stages:
        labels.append(label)
        r = diag_df[f"rank_{key}"]
        n = len(r)
        buckets["Rank 1 (Hit@1)"].append((r == 1).sum() / n * 100)
        buckets["Rank 2–10"].append(((r >= 2) & (r <= 10)).sum() / n * 100)
        buckets["Rank 11–100"].append(((r >= 11) & (r <= 100)).sum() / n * 100)
        buckets["Missed (>100)"].append((r > 100).sum() / n * 100)

    fig, ax = plt.subplots(figsize=(9, 5.0))
    bottom = np.zeros(len(labels))
    colors = ["#10B981", "#3B82F6", "#F59E0B", "#EF4444"]
    for (bname, vals), c in zip(buckets.items(), colors):
        arr = np.array(vals)
        bars = ax.bar(labels, arr, bottom=bottom, label=bname, color=c, alpha=0.9, width=0.55)
        for idx, v in enumerate(arr):
            if v >= 4.0:
                ax.text(
                    idx,
                    bottom[idx] + v / 2,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=9,
                )
        bottom += arr

    ax.set_ylabel("Percentage of Test Queries (%)")
    ax.set_ylim(0, 105)
    ax.set_title("First-Relevant Document Rank Distribution Across Pipeline Stages")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    corpus, test_queries, test_qrels = load_scifact_split(raw_dir, split="test")
    main_df = pd.read_csv(results_dir / "metrics_summary.csv")
    ablation_df = pd.read_csv(results_dir / "ablation_sensitivity.csv")
    alpha_df = pd.read_csv(results_dir / "ablation_alpha_sweep.csv")
    with open(results_dir / "per_query_metrics.json", "r", encoding="utf-8") as f:
        per_query_metrics = json.load(f)

    # Pick the strongest reranker automatically for error analysis
    qwen_rr_key = "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50"
    bge_rr_key = "hybrid_rrf_qwen3_rerank_bge_base_n50"
    qwen_ndcg = float(main_df.loc[main_df["save_key"] == qwen_rr_key, "nDCG@10"].iloc[0])
    bge_ndcg = float(main_df.loc[main_df["save_key"] == bge_rr_key, "nDCG@10"].iloc[0])
    best_rr_key = qwen_rr_key if qwen_ndcg >= bge_ndcg else bge_rr_key

    stage_names = {
        "bm25": "bm25",
        "dense": "dense_qwen3_emb",
        "hybrid": "hybrid_rrf_qwen3",
        "rerank": best_rr_key,
    }
    runs = {k: load_run(runs_dir / f"{k}.json") for k in stage_names.values()}

    diag_df = build_query_diagnostic_table(
        test_queries, corpus, test_qrels, runs, per_query_metrics
    )
    diag_df.to_csv(results_dir / "query_diagnostics.csv", index=False)

    report = generate_error_analysis_report(
        diag_df,
        corpus,
        runs,
        stage_names=stage_names,
        output_md=results_dir / "error_analysis.md",
        top_examples=6,
    )
    print(f"Generated error analysis report ({len(report)} chars) -> {results_dir / 'error_analysis.md'}")

    # Generate charts
    plot_main_comparison(main_df, figures_dir / "fig1_main_comparison.png")
    plot_recall_curve(main_df, figures_dir / "fig2_recall_curve.png")
    rrf_ndcg = float(main_df.loc[main_df["save_key"] == "hybrid_rrf_qwen3", "nDCG@10"].iloc[0])
    plot_fusion_alpha(alpha_df, rrf_ndcg, figures_dir / "fig3_fusion_ablation.png")
    plot_rerank_topn(ablation_df, cfg["evaluation"]["rerank_top_n_ablation"], figures_dir / "fig4_rerank_topn_tradeoff.png")
    plot_error_breakdown(diag_df, stage_names, figures_dir / "fig5_error_breakdown.png")
    print(f"Saved 5 figures to {figures_dir}")


if __name__ == "__main__":
    main()
