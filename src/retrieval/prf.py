"""Pseudo-Relevance Feedback (RM3-style Query Expansion) on top of FastBM25Retriever."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

from src.data.loader import format_document
from src.retrieval.bm25 import FastBM25Retriever, tokenize


def bm25_rm3_search(
    bm25: FastBM25Retriever,
    corpus: Dict[str, Dict[str, str]],
    query: str,
    top_k: int = 100,
    fb_docs: int = 5,
    fb_terms: int = 10,
    orig_weight: float = 0.6,
) -> List[Tuple[str, float]]:
    """RM3 pseudo-relevance feedback query expansion over FastBM25 inverted index."""
    init_hits = bm25.search(query, top_k=max(fb_docs, top_k))
    if not init_hits:
        return []

    q_toks = tokenize(query, remove_stopwords=bm25.remove_stopwords, normalize_greek=bm25.normalize_greek)
    if not q_toks:
        return init_hits[:top_k]

    # Original query language model P(w | Q)
    q_counts = Counter(q_toks)
    q_len = float(len(q_toks))
    p_orig = {t: c / q_len for t, c in q_counts.items()}

    # Pseudo-relevant feedback model P(w | F) weighted by softmax/normalized BM25 scores
    fb_hits = init_hits[:fb_docs]
    score_sum = sum(max(sc, 0.0) for _, sc in fb_hits)
    if score_sum <= 1e-12:
        return init_hits[:top_k]

    term_weights: Dict[str, float] = {}
    for did, sc in fb_hits:
        doc_w = max(sc, 0.0) / score_sum
        d_text = format_document(corpus[did], use_title=bm25.use_title, title_boost=1)
        d_toks = tokenize(d_text, remove_stopwords=bm25.remove_stopwords, normalize_greek=bm25.normalize_greek)
        if not d_toks:
            continue
        d_counts = Counter(d_toks)
        d_len = float(len(d_toks))
        for t, c in d_counts.items():
            if len(t) <= 1 or t.isdigit():
                continue
            term_weights[t] = term_weights.get(t, 0.0) + doc_w * (c / d_len)

    # Keep top fb_terms and normalize
    top_fb = sorted(term_weights.items(), key=lambda x: x[1], reverse=True)[:fb_terms]
    fb_sum = sum(w for _, w in top_fb)
    if fb_sum <= 1e-12:
        return init_hits[:top_k]
    p_fb = {t: w / fb_sum for t, w in top_fb}

    # Interpolated RM3 query weights
    all_terms = set(p_orig.keys()) | set(p_fb.keys())
    rm3_weights = {
        t: orig_weight * p_orig.get(t, 0.0) + (1.0 - orig_weight) * p_fb.get(t, 0.0)
        for t in all_terms
    }

    # Score directly over FastBM25 CSC matrix
    import numpy as np

    scores = np.zeros(len(bm25.doc_ids), dtype=np.float32)
    indptr = bm25.weight_csc.indptr
    indices = bm25.weight_csc.indices
    data = bm25.weight_csc.data
    for term, w in rm3_weights.items():
        t_idx = bm25.vocab.get(term)
        if t_idx is None:
            continue
        start, end = indptr[t_idx], indptr[t_idx + 1]
        scores[indices[start:end]] += float(w) * data[start:end]

    nonzero = np.flatnonzero(scores > 0)
    if len(nonzero) == 0:
        return []
    k = min(top_k, len(nonzero))
    nz_scores = scores[nonzero]
    if len(nonzero) > k:
        part = np.argpartition(nz_scores, -k)[-k:]
        part = part[np.argsort(nz_scores[part])[::-1]]
        top_idx = nonzero[part]
    else:
        top_idx = nonzero[np.argsort(nz_scores)[::-1]]

    return [(bm25.doc_ids[int(i)], float(scores[i])) for i in top_idx]


def batch_bm25_rm3(
    bm25: FastBM25Retriever,
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    top_k: int = 100,
    fb_docs: int = 5,
    fb_terms: int = 10,
    orig_weight: float = 0.6,
) -> Dict[str, Dict[str, float]]:
    return {
        qid: dict(
            bm25_rm3_search(
                bm25,
                corpus,
                qtext,
                top_k=top_k,
                fb_docs=fb_docs,
                fb_terms=fb_terms,
                orig_weight=orig_weight,
            )
        )
        for qid, qtext in queries.items()
    }
