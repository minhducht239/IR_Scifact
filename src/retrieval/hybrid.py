"""Hybrid retrieval fusion methods: Reciprocal Rank Fusion (RRF) & Score Normalization."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


def _sort_run(doc_scores: Dict[str, float]) -> List[Tuple[str, float]]:
    return sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)


def rrf_fuse_single(
    bm25_scores: Dict[str, float],
    dense_scores: Dict[str, float],
    k: int = 60,
    top_k: int = 100,
    weight_bm25: float = 1.0,
    weight_dense: float = 1.0,
) -> Dict[str, float]:
    """Reciprocal Rank Fusion for a single query."""
    fused: Dict[str, float] = {}

    for rank, (doc_id, _) in enumerate(_sort_run(bm25_scores), start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + weight_bm25 / (k + rank)

    for rank, (doc_id, _) in enumerate(_sort_run(dense_scores), start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + weight_dense / (k + rank)

    top_items = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return dict(top_items)


def _normalize_scores(doc_scores: Dict[str, float], method: str = "minmax") -> Dict[str, float]:
    if not doc_scores:
        return {}
    vals = np.array(list(doc_scores.values()), dtype=np.float64)
    if method == "minmax":
        lo, hi = float(vals.min()), float(vals.max())
        if hi - lo < 1e-12:
            return {d: 1.0 for d in doc_scores}
        return {d: (float(s) - lo) / (hi - lo) for d, s in doc_scores.items()}
    elif method == "zscore":
        mean, std = float(vals.mean()), float(vals.std())
        if std < 1e-12:
            return {d: 0.0 for d in doc_scores}
        return {d: (float(s) - mean) / std for d, s in doc_scores.items()}
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def linear_fuse_single(
    bm25_scores: Dict[str, float],
    dense_scores: Dict[str, float],
    alpha: float = 0.6,
    norm: str = "minmax",
    top_k: int = 100,
) -> Dict[str, float]:
    """Weighted linear combination after score normalization: alpha * dense + (1 - alpha) * bm25."""
    bm25_norm = _normalize_scores(bm25_scores, method=norm)
    dense_norm = _normalize_scores(dense_scores, method=norm)

    # For zscore, default missing doc to min observed zscore rather than 0
    bm25_default = min(bm25_norm.values(), default=0.0) if norm == "zscore" else 0.0
    dense_default = min(dense_norm.values(), default=0.0) if norm == "zscore" else 0.0

    all_docs = set(bm25_norm.keys()) | set(dense_norm.keys())
    fused: Dict[str, float] = {}
    for did in all_docs:
        s_b = bm25_norm.get(did, bm25_default)
        s_d = dense_norm.get(did, dense_default)
        fused[did] = alpha * s_d + (1.0 - alpha) * s_b

    top_items = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return dict(top_items)


def fuse_runs(
    bm25_run: Dict[str, Dict[str, float]],
    dense_run: Dict[str, Dict[str, float]],
    method: str = "rrf",
    rrf_k: int = 60,
    alpha: float = 0.6,
    norm: str = "minmax",
    top_k: int = 100,
    weight_bm25: float = 1.0,
    weight_dense: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """Fuse batch runs across all queries."""
    qids = sorted(set(bm25_run.keys()) | set(dense_run.keys()))
    fused_run: Dict[str, Dict[str, float]] = {}
    for qid in qids:
        b = bm25_run.get(qid, {})
        d = dense_run.get(qid, {})
        if method == "rrf":
            fused_run[qid] = rrf_fuse_single(
                b, d, k=rrf_k, top_k=top_k, weight_bm25=weight_bm25, weight_dense=weight_dense
            )
        elif method == "linear":
            fused_run[qid] = linear_fuse_single(
                b, d, alpha=alpha, norm=norm, top_k=top_k
            )
        else:
            raise ValueError(f"Unsupported fusion method: {method}")
    return fused_run
