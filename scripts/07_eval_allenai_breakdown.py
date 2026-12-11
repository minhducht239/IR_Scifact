"""Step 7: Evaluate retrieval systems broken down by official allenai/scifact label groups:
  - All 300 dev claims (cited_doc_ids)
  - Verifiable 188 dev claims (evidence doc_ids)
  - SUPPORT (124 claims) vs CONTRADICT (64 claims) vs NEI (112 claims)
Also benchmarks BM25 Greek-symbol normalization ablation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.loader import load_claims_metadata, load_corpus, load_qrels
from src.evaluation.metrics import evaluate_run, load_run
from src.retrieval.bm25 import FastBM25Retriever


sns.set_theme(style="whitegrid", font_scale=1.05)


def plot_label_breakdown(df: pd.DataFrame, out_path: Path) -> None:
    en_configs = [
        ("BM25", "BM25"),
        ("Dense (mE5-base)", "Dense\n(mE5)"),
        ("Dense (Qwen3-Emb)", "Dense\n(Qwen3)"),
        ("Hybrid RRF (k=60)", "Hybrid\nRRF"),
        ("Hybrid Linear (Z-Score)", "Hybrid\nLinear"),
        ("Hybrid + bge-reranker", "Hybrid +\nbge-rr"),
        ("Hybrid + Qwen3-Reranker", "Hybrid +\nQwen3-rr"),
    ]
    slices = [
        ("SUPPORT (124)", "#10B981"),
        ("CONTRADICT (64)", "#F59E0B"),
        ("NEI (112)", "#EF4444"),
        ("All 300 (cited)", "#2563EB"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    # Left panel: nDCG@10 across label groups for EN -> EN
    ax = axes[0]
    x = np.arange(len(en_configs))
    w = 0.20
    for i, (sl_name, color) in enumerate(slices):
        vals = []
        for cfg_name, _ in en_configs:
            row = df[(df["config"] == cfg_name) & (df["slice"] == sl_name)]
            vals.append(float(row.iloc[0]["nDCG@10"]) if len(row) else 0.0)
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=sl_name, color=color, alpha=0.9)
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}",
                (b.get_x() + b.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=7.2,
                xytext=(0, 2),
                textcoords="offset points",
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in en_configs], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("nDCG@10")
    ax.set_title("EN → EN Performance by allenai/scifact Claim Label Group")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True)

    # Right panel: Evidence (188) vs All Cited (300) for EN -> EN & VI -> EN
    ax2 = axes[1]
    comp_configs = [
        ("BM25", "EN\nBM25"),
        ("Dense (Qwen3-Emb)", "EN Dense\n(Qwen3)"),
        ("Hybrid RRF (k=60)", "EN Hybrid\nRRF"),
        ("Hybrid + Qwen3-Reranker", "EN Hybrid +\nQwen3-rr"),
        ("VI -> Dense (Qwen3-Emb)", "VI Dense\n(Qwen3)"),
        ("VI -> Hybrid + Qwen3-Reranker", "VI Hybrid +\nQwen3-rr"),
    ]
    x2 = np.arange(len(comp_configs))
    w2 = 0.34
    for i, (sl_name, lbl, color) in enumerate([
        ("All 300 (cited)", "All 300 (cited_doc_ids)", "#3B82F6"),
        ("Evidence 188 (verifiable)", "Verifiable 188 (evidence docs)", "#8B5CF6"),
    ]):
        vals = []
        for cfg_name, _ in comp_configs:
            row = df[(df["config"] == cfg_name) & (df["slice"] == sl_name)]
            vals.append(float(row.iloc[0]["nDCG@10"]) if len(row) else 0.0)
        bars = ax2.bar(x2 + (i - 0.5) * w2, vals, w2, label=lbl, color=color, alpha=0.9)
        for b in bars:
            h = b.get_height()
            ax2.annotate(
                f"{h:.3f}",
                (b.get_x() + b.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 3),
                textcoords="offset points",
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in comp_configs], fontsize=9)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("nDCG@10")
    ax2.set_title("Cited Ground Truth (300) vs Verifiable Evidence Only (188)")
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)

    fig.suptitle(
        "Official allenai/scifact (Dev Split): Retrieval Analysis by Claim Type & Evidence Ground Truth",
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
    qrels_cited = load_qrels(raw_dir, split="dev", qrel_mode="cited")
    qrels_evidence = load_qrels(raw_dir, split="dev", qrel_mode="evidence")

    qrels_support = {
        qid: qrels_evidence[qid]
        for qid, m in dev_meta.items()
        if m["label_group"] == "SUPPORT" and qid in qrels_evidence
    }
    qrels_contradict = {
        qid: qrels_evidence[qid]
        for qid, m in dev_meta.items()
        if m["label_group"] == "CONTRADICT" and qid in qrels_evidence
    }
    qrels_nei = {
        qid: qrels_cited[qid]
        for qid, m in dev_meta.items()
        if m["label_group"] == "NEI" and qid in qrels_cited
    }

    slices = {
        "All 300 (cited)": qrels_cited,
        "Evidence 188 (verifiable)": qrels_evidence,
        "SUPPORT (124)": qrels_support,
        "CONTRADICT (64)": qrels_contradict,
        "NEI (112)": qrels_nei,
    }
    print("Loaded allenai/scifact dev slices:", {k: len(v) for k, v in slices.items()})

    # Also compute BM25 + Greek-symbol normalization run cleanly
    dev_queries = {qid: m["claim"] for qid, m in dev_meta.items()}
    bm25_greek = FastBM25Retriever(normalize_greek=True)
    bm25_greek.build_index(corpus)
    run_bm25_greek = bm25_greek.batch_search(dev_queries, top_k=100)

    systems = [
        ("BM25", load_run(runs_dir / "bm25.json")),
        ("BM25 (+Greek Norm)", run_bm25_greek),
        ("Dense (mE5-base)", load_run(runs_dir / "dense_me5_base.json")),
        ("Dense (Qwen3-Emb)", load_run(runs_dir / "dense_qwen3_emb.json")),
        ("Hybrid RRF (k=60)", load_run(runs_dir / "hybrid_rrf_qwen3.json")),
        ("Hybrid Linear (Z-Score)", load_run(runs_dir / "hybrid_linear_zscore_qwen3.json")),
        ("Hybrid + bge-reranker", load_run(runs_dir / "hybrid_rrf_qwen3_rerank_bge_base_n50.json")),
        ("Hybrid + Qwen3-Reranker", load_run(runs_dir / "hybrid_rrf_qwen3_rerank_qwen3_reranker_n50.json")),
        ("VI -> Dense (mE5-base)", load_run(runs_dir / "vi_dense_me5_base.json")),
        ("VI -> Dense (Qwen3-Emb)", load_run(runs_dir / "vi_dense_qwen3_emb.json")),
        ("VI -> Hybrid + Qwen3-Reranker", load_run(runs_dir / "vi_hybrid_qwen3_rerank_qwen3.json")),
    ]

    rows: List[Dict] = []
    for cfg_name, run in systems:
        for sl_name, sl_qrels in slices.items():
            summary, _ = evaluate_run(sl_qrels, run)
            row = {
                "config": cfg_name,
                "slice": sl_name,
                "num_queries": len(sl_qrels),
                "nDCG@10": round(summary["nDCG@10"], 4),
                "P@1": round(summary["P@1"], 4),
                "Recall@10": round(summary["Recall@10"], 4),
                "Recall@50": round(summary["Recall@50"], 4),
                "MRR@10": round(summary["MRR@10"], 4),
                "MAP": round(summary["MAP"], 4),
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = results_dir / "allenai_label_breakdown.csv"
    df.to_csv(out_csv, index=False)

    print("\n=== nDCG@10 Pivot Table (allenai/scifact dev) ===")
    pivot = df.pivot(index="config", columns="slice", values="nDCG@10")[
        ["All 300 (cited)", "Evidence 188 (verifiable)", "SUPPORT (124)", "CONTRADICT (64)", "NEI (112)"]
    ]
    print(pivot.to_string())

    # Check missed (>100) composition for Hybrid + Qwen3-Reranker
    best_run = systems[7][1]
    missed_by_lbl = {"SUPPORT": 0, "CONTRADICT": 0, "NEI": 0}
    for qid, rels in qrels_cited.items():
        ranked = [d for d, _ in sorted(best_run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)[:100]]
        if not any(d in rels for d in ranked):
            missed_by_lbl[dev_meta[qid]["label_group"]] += 1
    print(f"\nMissed (>Top-100) breakdown for Hybrid + Qwen3-Reranker: {missed_by_lbl} (total={sum(missed_by_lbl.values())})")

    plot_label_breakdown(df, figures_dir / "fig9_label_breakdown.png")
    print(f"Saved breakdown CSV -> {out_csv}")
    print(f"Saved figure -> {figures_dir / 'fig9_label_breakdown.png'}")


if __name__ == "__main__":
    main()
