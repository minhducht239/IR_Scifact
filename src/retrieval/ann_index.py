"""FAISS Exact vs ANN Vector Indexing module for corpus scaling benchmarks.

Supports:
  - Flat (IndexFlatIP): exact cosine similarity on L2-normalized vectors
  - IVF-Flat (IndexIVFFlat): inverted file index with configurable nlist / nprobe
  - HNSW (IndexHNSWFlat): hierarchical navigable small-world graph with M / efConstruction / efSearch
  - IVF-PQ (IndexIVFPQ): inverted file + product quantization for compact RAM footprint
"""

from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import faiss
import numpy as np


def get_index_ram_mb(index: faiss.Index) -> float:
    """Return exact serialized FAISS index memory footprint in MB."""
    arr = faiss.serialize_index(index)
    return float(arr.nbytes) / 1e6


def build_flat_index(embeddings: np.ndarray) -> Tuple[faiss.Index, float, float]:
    """Build exact IndexFlatIP."""
    t0 = time.perf_counter()
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    build_s = time.perf_counter() - t0
    ram_mb = get_index_ram_mb(index)
    return index, build_s, ram_mb


def build_ivf_flat_index(
    embeddings: np.ndarray,
    nlist: int | None = None,
) -> Tuple[faiss.Index, float, float]:
    """Build IndexIVFFlat with METRIC_INNER_PRODUCT."""
    n_docs, dim = embeddings.shape
    if nlist is None:
        # Standard FAISS heuristic: ~sqrt(N) to 4*sqrt(N), capped so every centroid has >=40 points
        nlist = max(16, min(int(round(2.0 * np.sqrt(n_docs))), n_docs // 40))

    t0 = time.perf_counter()
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(embeddings)
    index.add(embeddings)
    build_s = time.perf_counter() - t0
    ram_mb = get_index_ram_mb(index)
    return index, build_s, ram_mb


def build_hnsw_index(
    embeddings: np.ndarray,
    m: int = 32,
    ef_construction: int = 100,
) -> Tuple[faiss.Index, float, float]:
    """Build IndexHNSWFlat with METRIC_INNER_PRODUCT."""
    dim = embeddings.shape[1]
    t0 = time.perf_counter()
    index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(embeddings)
    build_s = time.perf_counter() - t0
    ram_mb = get_index_ram_mb(index)
    return index, build_s, ram_mb


def build_ivf_pq_index(
    embeddings: np.ndarray,
    nlist: int | None = None,
    m_subquantizers: int = 64,
    nbits: int = 8,
) -> Tuple[faiss.Index, float, float]:
    """Build IndexIVFPQ with METRIC_INNER_PRODUCT for RAM-compressed ANN search."""
    n_docs, dim = embeddings.shape
    if nlist is None:
        nlist = max(16, min(int(round(2.0 * np.sqrt(n_docs))), n_docs // 40))
    # Ensure dim is divisible by m_subquantizers
    while dim % m_subquantizers != 0 and m_subquantizers > 1:
        m_subquantizers //= 2

    t0 = time.perf_counter()
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFPQ(
        quantizer, dim, nlist, m_subquantizers, nbits, faiss.METRIC_INNER_PRODUCT
    )
    index.train(embeddings)
    index.add(embeddings)
    build_s = time.perf_counter() - t0
    ram_mb = get_index_ram_mb(index)
    return index, build_s, ram_mb


def benchmark_faiss_search(
    index: faiss.Index,
    query_embeddings: np.ndarray,
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    top_k: int = 100,
    warmup_queries: int = 10,
) -> Tuple[Dict[str, Dict[str, float]], np.ndarray, float]:
    """Measure realistic single-query search latency (ms/query) and return run dict + top-k indices."""
    k = min(top_k, len(doc_ids))
    # Warmup
    for i in range(min(warmup_queries, len(query_embeddings))):
        index.search(query_embeddings[i : i + 1], k)

    all_scores = np.empty((len(query_embeddings), k), dtype=np.float32)
    all_indices = np.empty((len(query_embeddings), k), dtype=np.int64)

    t0 = time.perf_counter()
    for i in range(len(query_embeddings)):
        sc, idx = index.search(query_embeddings[i : i + 1], k)
        all_scores[i] = sc[0]
        all_indices[i] = idx[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_query = elapsed_ms / max(1, len(query_embeddings))

    run: Dict[str, Dict[str, float]] = {}
    for i, qid in enumerate(query_ids):
        run[qid] = {
            doc_ids[int(idx)]: float(sc)
            for idx, sc in zip(all_indices[i], all_scores[i])
            if idx >= 0
        }
    return run, all_indices, ms_per_query


def compute_ann_recall(
    exact_indices: np.ndarray,
    ann_indices: np.ndarray,
    k: int = 10,
) -> float:
    """Compute Recall@k of an ANN index relative to exact IndexFlatIP Top-k neighbors."""
    k_eff = min(k, exact_indices.shape[1], ann_indices.shape[1])
    recalls: List[float] = []
    for exact_row, ann_row in zip(exact_indices[:, :k_eff], ann_indices[:, :k_eff]):
        exact_set = set(int(x) for x in exact_row if x >= 0)
        ann_set = set(int(x) for x in ann_row if x >= 0)
        if exact_set:
            recalls.append(len(exact_set & ann_set) / len(exact_set))
    return float(np.mean(recalls)) if recalls else 0.0
