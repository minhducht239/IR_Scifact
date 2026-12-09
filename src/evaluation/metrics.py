"""Standard IR evaluation metrics (nDCG@k, Precision@k, Recall@k, MRR, MAP) and significance tests.

Implements TREC / BEIR standard definitions:
  - nDCG@k: DCG@k / IDCG@k with linear gains (2^rel - 1 = 1 for binary relevance) and log2(rank + 1) discount.
  - Precision@k: (# relevant in top k) / k
  - Recall@k: (# relevant in top k) / (total relevant for query)
  - MRR / MRR@k: reciprocal rank of first relevant doc (0 if none)
  - MAP / MAP@k: mean of Average Precision across all queries
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def _ranked_doc_ids(doc_scores: Dict[str, float]) -> List[str]:
    return [did for did, _ in sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)]


def ndcg_at_k(ranked_docs: List[str], rels: Dict[str, int], k: int) -> float:
    if not rels:
        return 0.0
    dcg = 0.0
    for idx, did in enumerate(ranked_docs[:k], start=1):
        rel = rels.get(did, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 1)
    ideal_rels = sorted([r for r in rels.values() if r > 0], reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(idx + 1) for idx, r in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(ranked_docs: List[str], rels: Dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for did in ranked_docs[:k] if rels.get(did, 0) > 0)
    return hits / k


def recall_at_k(ranked_docs: List[str], rels: Dict[str, int], k: int) -> float:
    total_rel = sum(1 for r in rels.values() if r > 0)
    if total_rel == 0:
        return 0.0
    hits = sum(1 for did in ranked_docs[:k] if rels.get(did, 0) > 0)
    return hits / total_rel


def reciprocal_rank(ranked_docs: List[str], rels: Dict[str, int], k: int | None = None) -> float:
    docs = ranked_docs[:k] if k is not None else ranked_docs
    for idx, did in enumerate(docs, start=1):
        if rels.get(did, 0) > 0:
            return 1.0 / idx
    return 0.0


def average_precision(ranked_docs: List[str], rels: Dict[str, int], k: int | None = None) -> float:
    total_rel = sum(1 for r in rels.values() if r > 0)
    if total_rel == 0:
        return 0.0
    docs = ranked_docs[:k] if k is not None else ranked_docs
    hits = 0
    prec_sum = 0.0
    for idx, did in enumerate(docs, start=1):
        if rels.get(did, 0) > 0:
            hits += 1
            prec_sum += hits / idx
    return prec_sum / total_rel


def evaluate_run(
    qrels: Dict[str, Dict[str, int]],
    run: Dict[str, Dict[str, float]],
    ndcg_ks: Sequence[int] = (5, 10),
    precision_ks: Sequence[int] = (1, 5, 10),
    recall_ks: Sequence[int] = (5, 10, 20, 50, 100),
    mrr_k: int = 10,
    map_k: int = 100,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Compute aggregate and per-query IR metrics.

    Returns:
      - summary: {metric_name: mean_value}
      - per_query: {qid: {metric_name: value}}
    """
    per_query: Dict[str, Dict[str, float]] = {}

    for qid, rels in qrels.items():
        ranked = _ranked_doc_ids(run.get(qid, {}))
        qm: Dict[str, float] = {}
        for k in ndcg_ks:
            qm[f"nDCG@{k}"] = ndcg_at_k(ranked, rels, k)
        for k in precision_ks:
            qm[f"P@{k}"] = precision_at_k(ranked, rels, k)
        for k in recall_ks:
            qm[f"Recall@{k}"] = recall_at_k(ranked, rels, k)
        qm[f"MRR@{mrr_k}"] = reciprocal_rank(ranked, rels, k=mrr_k)
        qm["MRR"] = reciprocal_rank(ranked, rels, k=None)
        qm[f"MAP@{map_k}"] = average_precision(ranked, rels, k=map_k)
        qm["MAP"] = average_precision(ranked, rels, k=None)
        per_query[qid] = qm

    metric_names = list(next(iter(per_query.values())).keys()) if per_query else []
    summary = {
        m: float(np.mean([per_query[qid][m] for qid in per_query]))
        for m in metric_names
    }
    return summary, per_query


def paired_significance_test(
    per_query_a: Dict[str, Dict[str, float]],
    per_query_b: Dict[str, Dict[str, float]],
    metric: str = "nDCG@10",
) -> Dict[str, float]:
    """Paired two-sided t-test and Wilcoxon signed-rank test comparing system B vs system A."""
    qids = sorted(set(per_query_a.keys()) & set(per_query_b.keys()))
    a = np.array([per_query_a[q][metric] for q in qids], dtype=np.float64)
    b = np.array([per_query_b[q][metric] for q in qids], dtype=np.float64)
    diff = b - a

    t_stat, p_ttest = stats.ttest_rel(b, a)
    if np.allclose(diff, 0.0):
        p_wilcoxon = 1.0
    else:
        _, p_wilcoxon = stats.wilcoxon(diff, zero_method="wilcox")

    return {
        "metric": metric,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": float(diff.mean()),
        "t_stat": float(t_stat) if not np.isnan(t_stat) else 0.0,
        "p_ttest": float(p_ttest) if not np.isnan(p_ttest) else 1.0,
        "p_wilcoxon": float(p_wilcoxon),
        "wins_b": int((diff > 1e-9).sum()),
        "losses_b": int((diff < -1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
    }


def save_run(run: Dict[str, Dict[str, float]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(run, f)


def load_run(path: str | Path) -> Dict[str, Dict[str, float]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
