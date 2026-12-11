"""Step 6 (Member 1 - Corpus Scaling & ANN):
Evaluate retrieval degradation across corpus scales (5K -> 25K -> 50K -> 100K abstracts)
and benchmark FAISS Exact (Flat) vs ANN (IVF-Flat, HNSW, IVF-PQ) indexing trade-offs.
"""

from __future__ import annotations

import argparse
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
from src.data.distractors import download_trec_covid, load_biomedical_distractors
from src.data.loader import format_document, load_scifact_split
from src.evaluation.metrics import evaluate_run
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.ann_index import (
    benchmark_faiss_search,
    build_flat_index,
    build_hnsw_index,
    build_ivf_flat_index,
    build_ivf_pq_index,
    compute_ann_recall,
)
from src.retrieval.bm25 import FastBM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import fuse_runs


sns.set_theme(style="whitegrid", font_scale=1.05)


def _rerank_cached(
    reranker: CrossEncoderReranker,
    queries: Dict[str, str],
    base_run: Dict[str, Dict[str, float]],
    corpus: Dict[str, Dict[str, str]],
    top_n: int,
    score_cache: Dict[Tuple[str, str], float],
    desc: str,
) -> Tuple[Dict[str, Dict[str, float]], float]:
    """Pointwise reranking with (qid, doc_id) cache across corpus scales."""
    missing_keys: List[Tuple[str, str]] = []
    missing_pairs: List[Tuple[str, str]] = []
    head_map: Dict[str, List[Tuple[str, float]]] = {}
    tail_map: Dict[str, List[Tuple[str, float]]] = {}

    for qid, qtext in queries.items():
        scands = sorted(base_run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
        head, tail = scands[:top_n], scands[top_n:]
        head_map[qid], tail_map[qid] = head, tail
        for did, _ in head:
            key = (qid, did)
            if key not in score_cache:
                score_cache[key] = 0.0
                missing_keys.append(key)
                missing_pairs.append((qtext, format_document(corpus[did], use_title=True)))

    t0 = time.perf_counter()
    if missing_pairs:
        print(f"    Scoring {len(missing_pairs)} new (query, doc) pairs for {desc} ...")
        bs_chunk = max(reranker.batch_size * 64, 512)
        all_sc: List[float] = []
        for s in tqdm(range(0, len(missing_pairs), bs_chunk), desc=desc):
            all_sc.extend(reranker.score_pairs(missing_pairs[s : s + bs_chunk]))
        for key, sc in zip(missing_keys, all_sc):
            score_cache[key] = float(sc)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_pair = elapsed_ms / len(missing_pairs) if missing_pairs else 0.0

    out: Dict[str, Dict[str, float]] = {}
    for qid in queries:
        head, tail = head_map[qid], tail_map[qid]
        shead = sorted(
            [(did, score_cache[(qid, did)]) for did, _ in head],
            key=lambda x: x[1],
            reverse=True,
        )
        res = {did: float(sc) for did, sc in shead}
        if tail:
            min_sc = (shead[-1][1] if shead else 0.0) - 1.0
            for idx, (did, _) in enumerate(tail, start=1):
                res[did] = float(min_sc - 1e-4 * idx)
        out[qid] = res
    return out, ms_per_pair


def plot_corpus_scaling(scaling_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.6))

    all_series = [
        ("BM25", "#64748B", "--", "o"),
        ("Dense", "#3B82F6", "-", "^"),
        ("Hybrid RRF (k=60)", "#10B981", "-", "D"),
        ("Hybrid Linear (α=0.6)", "#059669", "-.", "s"),
        ("Hybrid + bge-reranker (N=50)", "#F59E0B", "-", "v"),
        ("Hybrid + Qwen3-Reranker (N=20)", "#EF4444", "-", "*"),
    ]
    stage1_series = [
        ("BM25", "#64748B", "--", "o"),
        ("Dense", "#3B82F6", "-", "^"),
        ("Hybrid RRF (k=60)", "#10B981", "-", "D"),
        ("Hybrid Linear (α=0.6)", "#059669", "-.", "s"),
    ]
    scales = sorted(scaling_df["corpus_size"].unique())
    scale_labels = [f"{s//1000}K" if s >= 10000 else f"{s/1000:.1f}K" for s in scales]

    # Left panel: nDCG@10 across all 6 pipeline configs
    ax = axes[0]
    label_offsets_end = {
        "Hybrid + Qwen3-Reranker (N=20)": (6, 0),
        "Hybrid Linear (α=0.6)": (6, 4),
        "Hybrid RRF (k=60)": (6, -3),
        "Hybrid + bge-reranker (N=50)": (6, -11),
        "Dense": (6, 0),
        "BM25": (6, 0),
    }
    for method, color, ls, marker in all_series:
        sub = scaling_df[scaling_df["method"] == method].sort_values("corpus_size")
        if len(sub) == 0:
            continue
        ax.plot(
            sub["corpus_size"],
            sub["nDCG@10"],
            label=method,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2.2,
            markersize=7.5,
        )
        x_end, y_end = sub["corpus_size"].iloc[-1], sub["nDCG@10"].iloc[-1]
        dx, dy = label_offsets_end.get(method, (6, 0))
        ax.annotate(
            f"{y_end:.3f}",
            (x_end, y_end),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="left",
            va="center",
            fontsize=8.2,
            color=color,
            fontweight="bold",
        )
    ax.set_xscale("log")
    ax.set_xticks(scales)
    ax.set_xticklabels(scale_labels)
    ax.set_xlim(scales[0] * 0.88, scales[-1] * 1.42)
    ax.set_xlabel("Corpus Size (# Scientific Abstracts, log scale)")
    ax.set_ylabel("nDCG@10")
    ax.set_title("nDCG@10 Degradation vs Corpus Scale (All Stages)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.6, frameon=True)

    # Right panel: Recall@50 across Stage-1 retrievers (clear view of candidate coverage)
    ax2 = axes[1]
    for method, color, ls, marker in stage1_series:
        sub = scaling_df[scaling_df["method"] == method].sort_values("corpus_size")
        if len(sub) == 0:
            continue
        ax2.plot(
            sub["corpus_size"],
            sub["Recall@50"],
            label=method,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2.3,
            markersize=8,
        )
        x_s, y_s = sub["corpus_size"].iloc[0], sub["Recall@50"].iloc[0]
        x_e, y_e = sub["corpus_size"].iloc[-1], sub["Recall@50"].iloc[-1]
        ax2.annotate(
            f"{y_s:.3f}",
            (x_s, y_s),
            textcoords="offset points",
            xytext=(-4, 6 if method != "Hybrid Linear (α=0.6)" else -13),
            ha="center",
            fontsize=8.2,
            color=color,
            fontweight="bold",
        )
        ax2.annotate(
            f"{y_e:.3f}",
            (x_e, y_e),
            textcoords="offset points",
            xytext=(6, 0),
            ha="left",
            va="center",
            fontsize=8.2,
            color=color,
            fontweight="bold",
        )
    ax2.set_xscale("log")
    ax2.set_xticks(scales)
    ax2.set_xticklabels(scale_labels)
    ax2.set_xlim(scales[0] * 0.85, scales[-1] * 1.38)
    ax2.set_xlabel("Corpus Size (# Scientific Abstracts, log scale)")
    ax2.set_ylabel("Recall@50")
    ax2.set_title("Stage-1 Candidate Recall@50 vs Corpus Scale")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=9, frameon=True)

    fig.suptitle(
        "SciFact Retrieval Scalability (5.2K → 100K Biomedical Abstracts, 300 Test Claims)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ann_tradeoff(ann_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.5))

    # Panel 1: nDCG@10 vs Latency (log scale)
    ax = axes[0]
    flat_row = ann_df[ann_df["index_type"] == "Flat (Exact)"].iloc[0]
    ax.axhline(
        flat_row["nDCG@10"],
        color="#1E293B",
        linestyle=":",
        linewidth=1.5,
        label=f"Exact Flat nDCG@10 ({flat_row['nDCG@10']:.4f})",
    )
    ax.scatter(
        [flat_row["search_latency_ms_per_query"]],
        [flat_row["nDCG@10"]],
        color="#1E293B",
        marker="X",
        s=150,
        zorder=5,
        label=f"Flat Exact ({flat_row['search_latency_ms_per_query']:.1f} ms/q)",
    )

    for idx_type, color, marker in [
        ("IVF-Flat", "#2563EB", "o"),
        ("HNSW", "#10B981", "s"),
        ("IVF-PQ", "#F59E0B", "^"),
    ]:
        sub = ann_df[ann_df["index_type"] == idx_type].sort_values("search_latency_ms_per_query")
        if len(sub) == 0:
            continue
        ax.plot(
            sub["search_latency_ms_per_query"],
            sub["nDCG@10"],
            marker=marker,
            color=color,
            linewidth=2.2,
            markersize=7,
            label=idx_type,
        )
        for _, r in sub.iterrows():
            short_p = str(r["params"]).split(",")[-1].strip()
            dy = 7 if idx_type == "HNSW" else (-12 if idx_type == "IVF-Flat" else 6)
            ax.annotate(
                short_p,
                (r["search_latency_ms_per_query"], r["nDCG@10"]),
                textcoords="offset points",
                xytext=(3, dy),
                fontsize=7.6,
                color=color,
            )

    ax.set_xscale("log")
    ax.set_ylim(0.29, 0.65)
    ax.set_xlabel("Single-Query Search Latency (ms/query, log scale)")
    ax.set_ylabel("SciFact nDCG@10 (at 100K Corpus)")
    ax.set_title("ANN Quality vs Search Latency Trade-off (100K Vectors)")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(True, which="both", alpha=0.35)

    # Panel 2: Index RAM Footprint (MB) & Build Time (s)
    ax2 = axes[1]
    summary_idx = (
        ann_df.groupby("index_type", sort=False)
        .agg({"index_ram_mb": "first", "build_time_s": "first", "ann_recall@10": "max"})
        .reset_index()
    )
    x = np.arange(len(summary_idx))
    colors = ["#1E293B", "#2563EB", "#10B981", "#F59E0B"]
    bars = ax2.bar(x, summary_idx["index_ram_mb"], color=colors[: len(summary_idx)], alpha=0.9, width=0.55)
    for b, (_, r) in zip(bars, summary_idx.iterrows()):
        h = b.get_height()
        ax2.annotate(
            f"{h:.1f} MB\n(build {r['build_time_s']:.1f}s)",
            (b.get_x() + b.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=8.5,
            xytext=(0, 3),
            textcoords="offset points",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(summary_idx["index_type"], fontsize=10)
    ax2.set_ylim(0, summary_idx["index_ram_mb"].max() * 1.25)
    ax2.set_ylabel("Serialized FAISS Index RAM (MB)")
    ax2.set_title("FAISS Index Memory Footprint & Build Time (100K Vectors)")

    fig.suptitle(
        "FAISS Exact (Flat) vs Approximate Nearest Neighbor (IVF-Flat, HNSW, IVF-PQ) at 100K Scale",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Corpus Scaling & FAISS ANN Benchmark")
    parser.add_argument(
        "--dense-key",
        type=str,
        default="me5_base",
        choices=["me5_base", "qwen3_emb"],
        help="Dense embedding model key from configs/config.yaml (default: me5_base for fast 100K scaling)",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[5183, 25000, 50000, 100000],
        help="Corpus sizes to benchmark (default: 5183 25000 50000 100000)",
    )
    parser.add_argument(
        "--qwen-rerank-topn",
        type=int,
        default=20,
        help="Candidate pool size for Qwen3-Reranker-0.6B across scales (default: 20)",
    )
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    indexes_dir = resolve_path(cfg["paths"]["indexes_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = cfg["evaluation"]
    hyb_cfg = cfg["hybrid"]
    top_k = eval_cfg["top_k_retrieve"]
    dense_key = args.dense_key
    mcfg = cfg["dense_models"][dense_key]

    # 1. Load SciFact base corpus & test split
    scifact_corpus, test_queries, test_qrels = load_scifact_split(raw_dir, split="test")
    n_scifact = len(scifact_corpus)
    max_scale = max(args.scales)
    needed_distractors = max(0, max_scale - n_scifact)
    print(f"SciFact base: {n_scifact} docs, {len(test_queries)} test queries.")
    print(f"Target scales: {args.scales} (need {needed_distractors} biomedical distractors).")

    # 2. Download & prepare TREC-COVID distractors
    tc_dir = download_trec_covid(raw_dir.parent)
    distractors = load_biomedical_distractors(
        tc_dir, scifact_corpus, max_distractors=needed_distractors, min_words=30, seed=42
    )
    if len(distractors) < needed_distractors:
        raise RuntimeError(
            f"Only found {len(distractors)} valid distractors, needed {needed_distractors}."
        )

    # Build unified ordered doc_id list & full corpus dict (strictly nested 5K ⊂ 25K ⊂ 50K ⊂ 100K)
    base_idx_dir = indexes_dir / dense_key
    with open(base_idx_dir / "doc_ids.json", "r", encoding="utf-8") as f:
        scifact_doc_ids: List[str] = json.load(f)
    scifact_embs = np.load(base_idx_dir / "embeddings.npy").astype(np.float32)

    full_corpus: Dict[str, Dict[str, str]] = dict(scifact_corpus)
    distractor_ids: List[str] = []
    for did, doc in distractors:
        full_corpus[did] = doc
        distractor_ids.append(did)

    all_doc_ids = scifact_doc_ids + distractor_ids

    # 3. Encode (or load cached) distractor embeddings ONCE
    scale_cache_dir = indexes_dir / f"scaling_{dense_key}_{max_scale}"
    scale_cache_dir.mkdir(parents=True, exist_ok=True)
    dist_emb_path = scale_cache_dir / "distractor_embeddings.npy"
    dist_ids_path = scale_cache_dir / "distractor_ids.json"

    dense_ret = DenseRetriever(
        model_name=mcfg["model_name"],
        query_instruction=mcfg["query_instruction"],
        doc_prefix=mcfg["doc_prefix"],
        pooling=mcfg["pooling"],
        max_length=mcfg["max_length"],
        batch_size=64 if dense_key == "me5_base" else 32,
        normalize=mcfg["normalize"],
        fp16=mcfg["fp16"],
    )

    if dist_emb_path.exists() and dist_ids_path.exists():
        print(f"Loading cached distractor embeddings from {dist_emb_path} ...")
        distractor_embs = np.load(dist_emb_path).astype(np.float32)
    else:
        print(
            f"Encoding {len(distractor_ids)} biomedical distractors using {mcfg['model_name']} ..."
        )
        dist_texts = [
            f"{mcfg['doc_prefix']}{format_document(full_corpus[did], use_title=True)}"
            for did in distractor_ids
        ]
        t0 = time.perf_counter()
        distractor_embs = dense_ret.encode_texts(dist_texts, show_progress=True)
        print(
            f"Encoded {len(distractor_ids)} distractors in {time.perf_counter() - t0:.1f}s "
            f"(shape={distractor_embs.shape})."
        )
        np.save(dist_emb_path, distractor_embs)
        with open(dist_ids_path, "w", encoding="utf-8") as f:
            json.dump(distractor_ids, f)

    # Encode test queries once (and measure query encoding time)
    qids = list(test_queries.keys())
    qtexts = [test_queries[q] for q in qids]
    _ = dense_ret.encode_queries(qtexts[:4], show_progress=False)
    t0 = time.perf_counter()
    q_embs = dense_ret.encode_queries(qtexts, show_progress=False)
    q_enc_ms = (time.perf_counter() - t0) * 1000.0 / len(qids)
    dense_ret.unload_encoder()

    all_embs = np.vstack([scifact_embs, distractor_embs]).astype(np.float32)
    assert len(all_doc_ids) == all_embs.shape[0]

    # ------------------------------------------------------------------
    # PART A: Corpus Scaling Benchmark (5K -> 25K -> 50K -> 100K)
    # ------------------------------------------------------------------
    print("\n================ PART A: CORPUS SCALING BENCHMARK ================")
    scaling_rows: List[Dict] = []
    hybrid_runs_by_scale: Dict[int, Dict[str, Dict[str, float]]] = {}
    hybrid_lats_by_scale: Dict[int, float] = {}

    def _record_scale(scale: int, method: str, run: Dict[str, Dict[str, float]], lat_ms: float) -> None:
        summary, _ = evaluate_run(
            test_qrels,
            run,
            ndcg_ks=eval_cfg["ndcg_ks"],
            precision_ks=eval_cfg["precision_ks"],
            recall_ks=eval_cfg["recall_ks"],
            mrr_k=eval_cfg["mrr_k"],
            map_k=eval_cfg["map_k"],
        )
        row = {
            "corpus_size": scale,
            "dense_model": mcfg["model_name"].split("/")[-1],
            "method": method,
            "latency_ms_per_query": round(lat_ms, 2),
        }
        row.update({k: round(v, 4) for k, v in summary.items()})
        scaling_rows.append(row)
        print(
            f"  [N={scale:>6d} | {method:<32s}] nDCG@10={summary['nDCG@10']:.4f} | "
            f"P@1={summary['P@1']:.4f} | R@10={summary['Recall@10']:.4f} | "
            f"R@50={summary['Recall@50']:.4f} | MRR@10={summary['MRR@10']:.4f} | {lat_ms:.2f} ms/q"
        )

    for scale in args.scales:
        print(f"\n--- Scale: {scale:,} abstracts ---")
        sub_doc_ids = all_doc_ids[:scale]
        sub_embs = np.ascontiguousarray(all_embs[:scale])
        sub_corpus = {did: full_corpus[did] for did in sub_doc_ids}

        # 1. FastBM25
        bm25 = FastBM25Retriever(
            k1=cfg["bm25"]["k1"],
            b=cfg["bm25"]["b"],
            use_title=cfg["bm25"]["use_title"],
            title_boost=cfg["bm25"]["title_boost"],
        )
        t0 = time.perf_counter()
        bm25.build_index(sub_corpus)
        bm25_build_s = time.perf_counter() - t0
        _ = bm25.search(qtexts[0], top_k=top_k)
        t0 = time.perf_counter()
        run_bm25 = bm25.batch_search(test_queries, top_k=top_k)
        lat_bm25 = (time.perf_counter() - t0) * 1000.0 / len(qids)
        print(f"    FastBM25 build={bm25_build_s:.2f}s, search={lat_bm25:.2f} ms/q")
        _record_scale(scale, "BM25", run_bm25, lat_bm25)

        # 2. Dense (Exact FAISS IndexFlatIP)
        flat_idx, _, _ = build_flat_index(sub_embs)
        run_dense, _, lat_faiss = benchmark_faiss_search(
            flat_idx, q_embs, qids, sub_doc_ids, top_k=top_k
        )
        lat_dense = q_enc_ms + lat_faiss
        _record_scale(scale, "Dense", run_dense, lat_dense)

        # 3. Hybrid RRF (k=60)
        t0 = time.perf_counter()
        run_rrf = fuse_runs(
            run_bm25, run_dense, method="rrf", rrf_k=hyb_cfg["rrf_k"], top_k=top_k
        )
        lat_fuse = (time.perf_counter() - t0) * 1000.0 / len(qids)
        lat_hyb = lat_bm25 + lat_dense + lat_fuse
        _record_scale(scale, "Hybrid RRF (k=60)", run_rrf, lat_hyb)

        # 4. Hybrid Linear Min-Max (alpha=0.6)
        run_lin = fuse_runs(
            run_bm25, run_dense, method="linear", alpha=0.6, norm="minmax", top_k=top_k
        )
        _record_scale(scale, "Hybrid Linear (α=0.6)", run_lin, lat_hyb)

        hybrid_runs_by_scale[scale] = run_rrf
        hybrid_lats_by_scale[scale] = lat_hyb

    # 5. Cross-Encoder Reranking across all scales (using pair-score cache!)
    print("\n--- Stage 2 Reranking across Corpus Scales ---")
    # (a) bge-reranker-base (N=50)
    bge_cfg = cfg["rerankers"]["bge_base"]
    bge_rr = CrossEncoderReranker(
        model_name=bge_cfg["model_name"],
        reranker_type=bge_cfg["type"],
        max_length=bge_cfg["max_length"],
        batch_size=bge_cfg["batch_size"],
        fp16=bge_cfg["fp16"],
    )
    bge_cache: Dict[Tuple[str, str], float] = {}
    bge_ms_pp = 0.0
    for scale in args.scales:
        run_bge, ms_pp = _rerank_cached(
            bge_rr,
            test_queries,
            hybrid_runs_by_scale[scale],
            full_corpus,
            top_n=50,
            score_cache=bge_cache,
            desc=f"bge-reranker (scale={scale}, N=50)",
        )
        if bge_ms_pp == 0.0 and ms_pp > 0:
            bge_ms_pp = ms_pp
        _record_scale(
            scale,
            "Hybrid + bge-reranker (N=50)",
            run_bge,
            hybrid_lats_by_scale[scale] + bge_ms_pp * 50,
        )
    bge_rr.unload()

    # (b) Qwen3-Reranker-0.6B (N=20 by default for fast scaling across 4 scales)
    qwen_cfg = cfg["rerankers"]["qwen3_reranker"]
    qwen_rr = CrossEncoderReranker(
        model_name=qwen_cfg["model_name"],
        reranker_type=qwen_cfg["type"],
        instruction=qwen_cfg.get("instruction", ""),
        max_length=qwen_cfg["max_length"],
        batch_size=qwen_cfg["batch_size"],
        fp16=qwen_cfg["fp16"],
    )
    qwen_cache: Dict[Tuple[str, str], float] = {}
    qwen_ms_pp = 0.0
    qn = args.qwen_rerank_topn
    for scale in args.scales:
        run_qwen, ms_pp = _rerank_cached(
            qwen_rr,
            test_queries,
            hybrid_runs_by_scale[scale],
            full_corpus,
            top_n=qn,
            score_cache=qwen_cache,
            desc=f"Qwen3-Reranker (scale={scale}, N={qn})",
        )
        if qwen_ms_pp == 0.0 and ms_pp > 0:
            qwen_ms_pp = ms_pp
        _record_scale(
            scale,
            f"Hybrid + Qwen3-Reranker (N={qn})",
            run_qwen,
            hybrid_lats_by_scale[scale] + qwen_ms_pp * qn,
        )
    qwen_rr.unload()

    scaling_df = pd.DataFrame(scaling_rows)
    scaling_csv = results_dir / "scaling_metrics.csv"
    scaling_df.to_csv(scaling_csv, index=False)
    print(f"\nSaved corpus scaling metrics -> {scaling_csv}")

    # ------------------------------------------------------------------
    # PART B: FAISS Exact (Flat) vs ANN (IVF-Flat, HNSW, IVF-PQ) at max_scale
    # ------------------------------------------------------------------
    print(f"\n================ PART B: FAISS EXACT VS ANN AT N={max_scale:,} ================")
    max_embs = np.ascontiguousarray(all_embs[:max_scale])
    max_doc_ids = all_doc_ids[:max_scale]
    ann_rows: List[Dict] = []

    # 1. Exact Flat baseline
    flat_idx, flat_build_s, flat_ram_mb = build_flat_index(max_embs)
    flat_run, flat_indices, flat_lat_ms = benchmark_faiss_search(
        flat_idx, q_embs, qids, max_doc_ids, top_k=top_k
    )
    flat_sum, _ = evaluate_run(test_qrels, flat_run)

    def _record_ann(
        idx_type: str,
        params: str,
        build_s: float,
        ram_mb: float,
        lat_ms: float,
        ann_indices: np.ndarray,
        run: Dict[str, Dict[str, float]],
    ) -> None:
        ev, _ = evaluate_run(test_qrels, run)
        rec10 = compute_ann_recall(flat_indices, ann_indices, k=10)
        rec50 = compute_ann_recall(flat_indices, ann_indices, k=50)
        speedup = flat_lat_ms / max(lat_ms, 1e-6)
        row = {
            "corpus_size": max_scale,
            "dim": int(max_embs.shape[1]),
            "index_type": idx_type,
            "params": params,
            "build_time_s": round(build_s, 3),
            "index_ram_mb": round(ram_mb, 2),
            "search_latency_ms_per_query": round(lat_ms, 4),
            "speedup_vs_flat": round(speedup, 2),
            "ann_recall@10": round(rec10, 4),
            "ann_recall@50": round(rec50, 4),
            "nDCG@10": round(ev["nDCG@10"], 4),
            "P@1": round(ev["P@1"], 4),
            "Recall@10": round(ev["Recall@10"], 4),
            "Recall@50": round(ev["Recall@50"], 4),
            "MRR@10": round(ev["MRR@10"], 4),
            "MAP": round(ev["MAP"], 4),
        }
        ann_rows.append(row)
        print(
            f"  [{idx_type:<12s} | {params:<24s}] lat={lat_ms:6.3f} ms ({speedup:5.2f}x) | "
            f"RAM={ram_mb:6.1f} MB | ANN-R@10={rec10:.4f} | nDCG@10={ev['nDCG@10']:.4f} | R@50={ev['Recall@50']:.4f}"
        )

    _record_ann("Flat (Exact)", "exact", flat_build_s, flat_ram_mb, flat_lat_ms, flat_indices, flat_run)

    # 2. IVF-Flat
    nlist = 256 if max_scale >= 50000 else 128
    ivf_idx, ivf_build_s, ivf_ram_mb = build_ivf_flat_index(max_embs, nlist=nlist)
    for nprobe in [1, 2, 4, 8, 16, 32, 64]:
        ivf_idx.nprobe = nprobe
        run_ivf, idx_ivf, lat_ivf = benchmark_faiss_search(
            ivf_idx, q_embs, qids, max_doc_ids, top_k=top_k
        )
        _record_ann(
            "IVF-Flat", f"nlist={nlist}, nprobe={nprobe}", ivf_build_s, ivf_ram_mb, lat_ivf, idx_ivf, run_ivf
        )

    # 3. HNSW
    hnsw_idx, hnsw_build_s, hnsw_ram_mb = build_hnsw_index(max_embs, m=32, ef_construction=100)
    for ef_s in [16, 32, 64, 128, 256]:
        hnsw_idx.hnsw.efSearch = ef_s
        run_hnsw, idx_hnsw, lat_hnsw = benchmark_faiss_search(
            hnsw_idx, q_embs, qids, max_doc_ids, top_k=top_k
        )
        _record_ann(
            "HNSW", f"M=32, efS={ef_s}", hnsw_build_s, hnsw_ram_mb, lat_hnsw, idx_hnsw, run_hnsw
        )

    # 4. IVF-PQ (RAM compression)
    pq_idx, pq_build_s, pq_ram_mb = build_ivf_pq_index(max_embs, nlist=nlist, m_subquantizers=64, nbits=8)
    for nprobe in [4, 16, 64]:
        pq_idx.nprobe = nprobe
        run_pq, idx_pq, lat_pq = benchmark_faiss_search(
            pq_idx, q_embs, qids, max_doc_ids, top_k=top_k
        )
        _record_ann(
            "IVF-PQ", f"nlist={nlist}, m=64, np={nprobe}", pq_build_s, pq_ram_mb, lat_pq, idx_pq, run_pq
        )

    ann_df = pd.DataFrame(ann_rows)
    ann_csv = results_dir / "ann_tradeoff.csv"
    ann_df.to_csv(ann_csv, index=False)
    print(f"\nSaved FAISS ANN benchmark -> {ann_csv}")

    # ------------------------------------------------------------------
    # PART C: Generate Figures
    # ------------------------------------------------------------------
    plot_corpus_scaling(scaling_df, figures_dir / "fig7_corpus_scaling.png")
    plot_ann_tradeoff(ann_df, figures_dir / "fig8_ann_tradeoff.png")
    print(
        f"Saved figures:\n  - {figures_dir / 'fig7_corpus_scaling.png'}\n  - {figures_dir / 'fig8_ann_tradeoff.png'}"
    )


if __name__ == "__main__":
    main()
