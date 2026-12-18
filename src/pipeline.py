"""Unified SearchPipeline combining FastBM25, Dense, Hybrid Fusion, Cross-Encoder Reranking,
and Stage-3 Sentence-Level Evidence Retrieval on official allenai/scifact.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

from src.config import load_config, resolve_path
from src.data.loader import format_document, load_corpus
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.bm25 import FastBM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import linear_fuse_single, rrf_fuse_single
from src.retrieval.sentence_retriever import collect_candidate_sentences
from src.verification.stance import NLIStanceClassifier


class SciFactSearchPipeline:
    """Interactive and programmatic search pipeline with lazy model loading."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        self.cfg = load_config(config_path)
        self.raw_dir = resolve_path(self.cfg["paths"]["raw_data_dir"])
        self.indexes_dir = resolve_path(self.cfg["paths"]["indexes_dir"])

        self.corpus = load_corpus(self.raw_dir, clean=True)
        self.bm25: Optional[FastBM25Retriever] = None
        self.dense_retrievers: Dict[str, DenseRetriever] = {}
        self.rerankers: Dict[str, CrossEncoderReranker] = {}
        self.verifier: Optional[NLIStanceClassifier] = None

    def get_bm25(self) -> FastBM25Retriever:
        if self.bm25 is None:
            bcfg = self.cfg["bm25"]
            self.bm25 = FastBM25Retriever(
                k1=bcfg["k1"],
                b=bcfg["b"],
                use_title=bcfg["use_title"],
                title_boost=bcfg["title_boost"],
                normalize_greek=True,
            )
            self.bm25.build_index(self.corpus)
        return self.bm25

    def get_dense(self, model_key: str = "qwen3_emb") -> DenseRetriever:
        if model_key not in self.dense_retrievers:
            mcfg = self.cfg["dense_models"][model_key]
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
            idx_dir = self.indexes_dir / model_key
            if not (idx_dir / "faiss.index").exists():
                raise FileNotFoundError(
                    f"Dense index not found at {idx_dir}. Run scripts/02_build_indexes.py first."
                )
            ret.load_index(idx_dir)
            self.dense_retrievers[model_key] = ret
        return self.dense_retrievers[model_key]

    def get_reranker(self, reranker_key: str = "qwen3_reranker") -> CrossEncoderReranker:
        if reranker_key not in self.rerankers:
            rcfg = self.cfg["rerankers"][reranker_key]
            self.rerankers[reranker_key] = CrossEncoderReranker(
                model_name=rcfg["model_name"],
                reranker_type=rcfg["type"],
                instruction=rcfg.get("instruction", ""),
                max_length=rcfg["max_length"],
                batch_size=rcfg["batch_size"],
                fp16=rcfg["fp16"],
            )
        return self.rerankers[reranker_key]

    def get_verifier(self) -> NLIStanceClassifier:
        if self.verifier is None:
            vcfg = self.cfg.get("verifier", {})
            self.verifier = NLIStanceClassifier(
                model_name=vcfg.get(
                    "model_name",
                    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
                ),
                max_length=vcfg.get("max_length", 512),
                batch_size=vcfg.get("batch_size", 32),
                fp16=vcfg.get("fp16", True),
            )
        return self.verifier

    def search(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        dense_key: str = "qwen3_emb",
        reranker_key: str = "qwen3_reranker",
        fusion_method: str = "rrf",
        rrf_k: int = 60,
        alpha: float = 0.6,
        candidate_pool: int = 100,
        rerank_top_n: int = 20,
        top_k: int = 5,
        with_evidence_sentences: bool = False,
        evidence_top_k_abstracts: int = 3,
        evidence_top_k_sentences: int = 3,
        with_label_prediction: bool = False,
        relevance_threshold: Optional[float] = None,
    ) -> Dict:
        """Run end-to-end retrieval and optionally Stage-3 sentence evidence ranking."""
        t0 = time.perf_counter()
        bm25_scores: Dict[str, float] = {}
        dense_scores: Dict[str, float] = {}
        stage1_scores: Dict[str, float] = {}

        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            bm25 = self.get_bm25()
            bm25_scores = dict(bm25.search(query, top_k=candidate_pool))

        if mode in ("dense", "dense_rerank", "hybrid", "hybrid_rerank"):
            dense = self.get_dense(dense_key)
            dense_scores = dict(dense.search(query, top_k=candidate_pool))

        if mode == "bm25":
            stage1_scores = bm25_scores
        elif mode in ("dense", "dense_rerank"):
            stage1_scores = dense_scores
        elif mode in ("hybrid", "hybrid_rerank"):
            if fusion_method == "rrf":
                stage1_scores = rrf_fuse_single(
                    bm25_scores, dense_scores, k=rrf_k, top_k=candidate_pool
                )
            else:
                stage1_scores = linear_fuse_single(
                    bm25_scores, dense_scores, alpha=alpha, norm="minmax", top_k=candidate_pool
                )
        else:
            raise ValueError(f"Unknown search mode: {mode}")

        stage1_ranks = {
            did: rank
            for rank, (did, _) in enumerate(
                sorted(stage1_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
        }
        bm25_ranks = {
            did: rank
            for rank, (did, _) in enumerate(
                sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
        }
        dense_ranks = {
            did: rank
            for rank, (did, _) in enumerate(
                sorted(dense_scores.items(), key=lambda x: x[1], reverse=True), start=1
            )
        }

        t_stage1 = (time.perf_counter() - t0) * 1000.0
        t_rerank = 0.0
        final_scores = stage1_scores

        if mode in ("hybrid_rerank", "dense_rerank") and stage1_scores:
            tr0 = time.perf_counter()
            reranker = self.get_reranker(reranker_key)
            final_scores = reranker.rerank_single(
                query, stage1_scores, self.corpus, top_n=rerank_top_n
            )
            t_rerank = (time.perf_counter() - tr0) * 1000.0

        ranked_final = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        hits: List[Dict] = []
        for rank, (did, score) in enumerate(ranked_final, start=1):
            doc = self.corpus[did]
            s1_rank = stage1_ranks.get(did)
            hits.append(
                {
                    "rank": rank,
                    "doc_id": did,
                    "title": doc["title"],
                    "text": doc["text"],
                    "sentences": doc.get("sentences", []),
                    "final_score": float(score),
                    "bm25_score": bm25_scores.get(did),
                    "bm25_rank": bm25_ranks.get(did),
                    "dense_score": dense_scores.get(did),
                    "dense_rank": dense_ranks.get(did),
                    "stage1_score": stage1_scores.get(did),
                    "stage1_rank": s1_rank,
                    "rank_delta": (s1_rank - rank) if s1_rank is not None else 0,
                }
            )

        t_sent = 0.0
        evidence_sentences: List[Dict] = []
        if with_evidence_sentences and hits:
            ts0 = time.perf_counter()
            evidence_sentences = self.rank_evidence_sentences(
                query=query,
                hits=hits[:evidence_top_k_abstracts],
                mode=mode,
                dense_key=dense_key,
                reranker_key=reranker_key,
                top_k_sentences=evidence_top_k_sentences,
            )
            t_sent = (time.perf_counter() - ts0) * 1000.0

        t_verify = 0.0
        verdict: Optional[Dict] = None
        if with_label_prediction and hits:
            tv0 = time.perf_counter()
            verifier = self.get_verifier()
            tau_rel = (
                float(relevance_threshold)
                if relevance_threshold is not None
                else float(self.cfg.get("verifier", {}).get("relevance_threshold", 0.50))
            )
            use_gate = "rerank" in mode
            for h in hits:
                doc_text = format_document(self.corpus[h["doc_id"]], use_title=True)
                h["stance"] = verifier.verify_from_evidence(
                    claim=query,
                    evidence_text=doc_text,
                    relevance_score=h["final_score"] if use_gate else None,
                    relevance_threshold=tau_rel if use_gate else 0.0,
                )

            top1 = hits[0]
            # Prefer Top-1 abstract's Stage-3 evidence sentences if available, else full Top-1 abstract
            top1_sents = [
                ev for ev in evidence_sentences if ev["doc_id"] == top1["doc_id"]
            ]
            if top1_sents:
                ordered_sents = sorted(top1_sents, key=lambda x: x["sent_idx"])
                ev_text = f"{top1['title']}. " + " ".join(
                    e["sentence"] for e in ordered_sents
                )
            else:
                ev_text = format_document(self.corpus[top1["doc_id"]], use_title=True)

            verdict = verifier.verify_from_evidence(
                claim=query,
                evidence_text=ev_text,
                relevance_score=top1["final_score"] if use_gate else None,
                relevance_threshold=tau_rel if use_gate else 0.0,
            )
            verdict["doc_id"] = top1["doc_id"]
            verdict["title"] = top1["title"]
            t_verify = (time.perf_counter() - tv0) * 1000.0

        return {
            "query": query,
            "mode": mode,
            "dense_key": dense_key,
            "reranker_key": reranker_key if "rerank" in mode else None,
            "latency_stage1_ms": round(t_stage1, 2),
            "latency_rerank_ms": round(t_rerank, 2),
            "latency_sentence_ms": round(t_sent, 2),
            "latency_verify_ms": round(t_verify, 2),
            "latency_total_ms": round(t_stage1 + t_rerank + t_sent + t_verify, 2),
            "verdict": verdict,
            "hits": hits,
            "evidence_sentences": evidence_sentences,
        }

    def rank_evidence_sentences(
        self,
        query: str,
        hits: List[Dict],
        mode: str = "hybrid_rerank",
        dense_key: str = "qwen3_emb",
        reranker_key: str = "qwen3_reranker",
        top_k_sentences: int = 3,
    ) -> List[Dict]:
        """Stage-3 sentence evidence ranking using official allenai/scifact pre-split sentences + title context."""
        doc_rank_map = {h["doc_id"]: h["rank"] for h in hits}
        cand_doc_ids = [h["doc_id"] for h in hits]
        cand_pairs = collect_candidate_sentences(
            cand_doc_ids, self.corpus, include_title_context=True
        )
        if not cand_pairs:
            return []

        if "rerank" in mode:
            reranker = self.get_reranker(reranker_key)
            scores = reranker.score_pairs([(query, txt) for _, txt in cand_pairs])
            scorer_label = reranker_key
        elif mode != "bm25":
            dense = self.get_dense(dense_key)
            q_emb = dense.encode_queries([query], show_progress=False)
            s_embs = dense.encode_texts(
                [f"{dense.doc_prefix}{txt}" for _, txt in cand_pairs], show_progress=False
            )
            scores = (s_embs @ q_emb.T).reshape(-1).tolist()
            scorer_label = dense_key
        else:
            from src.retrieval.bm25 import tokenize

            q_toks = set(tokenize(query, normalize_greek=True))
            scores = [
                len(q_toks & set(tokenize(txt, normalize_greek=True))) / max(1, len(q_toks))
                for _, txt in cand_pairs
            ]
            scorer_label = "bm25"

        ranked = sorted(
            zip(cand_pairs, scores), key=lambda x: x[1], reverse=True
        )[:top_k_sentences]

        results: List[Dict] = []
        for (sid, _), sc in ranked:
            did, s_part = sid.split("::s")
            s_idx = int(s_part)
            doc = self.corpus[did]
            raw_sent = doc["sentences"][s_idx] if s_idx < len(doc.get("sentences", [])) else ""
            results.append(
                {
                    "doc_id": did,
                    "doc_rank": doc_rank_map.get(did, 0),
                    "sent_idx": s_idx,
                    "title": doc["title"],
                    "sentence": raw_sent,
                    "score": float(sc),
                    "scorer": scorer_label,
                }
            )
        return results
