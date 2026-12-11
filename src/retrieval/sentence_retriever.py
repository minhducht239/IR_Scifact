"""Stage-3 Sentence-Level Evidence Retrieval on official allenai/scifact.

Given a claim and a set of candidate abstracts (either Top-K retrieved abstracts or Oracle
gold abstracts), ranks individual sentences to retrieve the exact evidence_sentences.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.bm25 import FastBM25Retriever
from src.retrieval.dense import DenseRetriever


def make_sentence_id(doc_id: str, sent_idx: int) -> str:
    return f"{doc_id}::s{sent_idx}"


def build_sentence_qrels(claims_meta: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Build sentence-level qrels {qid: {'<doc_id>::s<idx>': 1}} for verifiable claims."""
    qrels: Dict[str, Dict[str, int]] = {}
    for qid, m in claims_meta.items():
        ev_sents = m.get("evidence_sentences") or {}
        rel_map: Dict[str, int] = {}
        for did, idx_list in ev_sents.items():
            for idx in idx_list:
                rel_map[make_sentence_id(did, int(idx))] = 1
        if rel_map:
            qrels[qid] = rel_map
    return qrels


def collect_candidate_sentences(
    candidate_doc_ids: List[str],
    corpus: Dict[str, Dict[str, Any]],
    include_title_context: bool = True,
) -> List[Tuple[str, str]]:
    """Expand candidate doc_ids into [(sent_id, text_for_scoring), ...]."""
    out: List[Tuple[str, str]] = []
    for did in candidate_doc_ids:
        doc = corpus.get(did)
        if not doc:
            continue
        title = doc.get("title", "").strip()
        sents = doc.get("sentences") or []
        for idx, sent in enumerate(sents):
            if not sent.strip():
                continue
            sid = make_sentence_id(did, idx)
            if include_title_context and title:
                text = f"{title}: {sent}"
            else:
                text = sent
            out.append((sid, text))
    return out


def rank_sentences_bm25(
    queries: Dict[str, str],
    cand_docs_by_qid: Dict[str, List[str]],
    corpus: Dict[str, Dict[str, Any]],
    include_title_context: bool = False,
    normalize_greek: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Rank candidate sentences per query using BM25 computed over the full sentence pool."""
    # Build sentence-level corpus over all candidate docs referenced across queries
    all_doc_ids = sorted({d for docs in cand_docs_by_qid.values() for d in docs})
    sent_corpus: Dict[str, Dict[str, str]] = {}
    for did in all_doc_ids:
        doc = corpus.get(did)
        if not doc:
            continue
        title = doc.get("title", "").strip()
        for idx, sent in enumerate(doc.get("sentences") or []):
            sid = make_sentence_id(did, idx)
            sent_corpus[sid] = {
                "title": title if include_title_context else "",
                "text": sent,
            }

    bm25 = FastBM25Retriever(
        k1=1.5, b=0.75, use_title=include_title_context, normalize_greek=normalize_greek
    )
    bm25.build_index(sent_corpus)

    run: Dict[str, Dict[str, float]] = {}
    for qid, qtext in queries.items():
        allowed = set()
        for did in cand_docs_by_qid.get(qid, []):
            doc = corpus.get(did)
            if doc:
                for idx in range(len(doc.get("sentences") or [])):
                    allowed.add(make_sentence_id(did, idx))
        if not allowed:
            run[qid] = {}
            continue
        # Score all sentences via FastBM25 and filter to allowed candidate sentences
        hits = bm25.search(qtext, top_k=len(sent_corpus))
        filtered = {sid: sc for sid, sc in hits if sid in allowed}
        # Ensure zero-score candidates still appear at the tail in deterministic order
        for sid in sorted(allowed):
            if sid not in filtered:
                filtered[sid] = 0.0
        run[qid] = filtered
    return run


def rank_sentences_dense(
    queries: Dict[str, str],
    cand_docs_by_qid: Dict[str, List[str]],
    corpus: Dict[str, Dict[str, Any]],
    dense_retriever: DenseRetriever,
    include_title_context: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Rank candidate sentences per query using bi-encoder cosine similarity."""
    qids = list(queries.keys())
    q_embs = dense_retriever.encode_queries([queries[q] for q in qids], show_progress=False)

    # Deduplicate all unique candidate sentences across queries so each sentence is encoded once
    unique_sids: List[str] = []
    unique_texts: List[str] = []
    seen = set()
    cands_per_q: Dict[str, List[str]] = {}

    for qid in qids:
        pairs = collect_candidate_sentences(
            cand_docs_by_qid.get(qid, []),
            corpus,
            include_title_context=include_title_context,
        )
        cands_per_q[qid] = [sid for sid, _ in pairs]
        for sid, txt in pairs:
            if sid not in seen:
                seen.add(sid)
                unique_sids.append(sid)
                unique_texts.append(f"{dense_retriever.doc_prefix}{txt}")

    sid_to_idx = {sid: i for i, sid in enumerate(unique_sids)}
    s_embs = dense_retriever.encode_texts(unique_texts, show_progress=True)

    run: Dict[str, Dict[str, float]] = {}
    for qi, qid in enumerate(qids):
        sids = cands_per_q[qid]
        if not sids:
            run[qid] = {}
            continue
        idxs = [sid_to_idx[sid] for sid in sids]
        sims = (s_embs[idxs] @ q_embs[qi]).astype(np.float32)
        order = np.argsort(sims)[::-1]
        run[qid] = {sids[int(j)]: float(sims[int(j)]) for j in order}
    return run


def rank_sentences_cross_encoder(
    queries: Dict[str, str],
    cand_docs_by_qid: Dict[str, List[str]],
    corpus: Dict[str, Dict[str, Any]],
    reranker: CrossEncoderReranker,
    include_title_context: bool = True,
    score_cache: Dict[Tuple[str, str], float] | None = None,
) -> Dict[str, Dict[str, float]]:
    """Rank candidate sentences per query using a Cross-Encoder with optional pair-score cache."""
    cache = score_cache if score_cache is not None else {}
    missing_keys: List[Tuple[str, str]] = []
    missing_pairs: List[Tuple[str, str]] = []
    cands_per_q: Dict[str, List[str]] = {}

    for qid, qtext in queries.items():
        pairs = collect_candidate_sentences(
            cand_docs_by_qid.get(qid, []),
            corpus,
            include_title_context=include_title_context,
        )
        cands_per_q[qid] = [sid for sid, _ in pairs]
        for sid, txt in pairs:
            key = (qid, sid)
            if key not in cache:
                cache[key] = 0.0
                missing_keys.append(key)
                missing_pairs.append((qtext, txt))

    if missing_pairs:
        print(
            f"  Scoring {len(missing_pairs)} unique (claim, sentence) pairs with "
            f"{reranker.model_name.split('/')[-1]} ..."
        )
        scores = reranker.score_pairs(missing_pairs)
        for key, sc in zip(missing_keys, scores):
            cache[key] = float(sc)

    run: Dict[str, Dict[str, float]] = {}
    for qid in queries:
        sids = cands_per_q[qid]
        scored = sorted(
            [(sid, cache[(qid, sid)]) for sid in sids],
            key=lambda x: x[1],
            reverse=True,
        )
        run[qid] = {sid: float(sc) for sid, sc in scored}
    return run
