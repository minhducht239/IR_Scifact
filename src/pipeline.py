"""Unified SearchPipeline combining BM25, Dense, Hybrid Fusion, and Cross-Encoder Reranking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

from src.config import load_config, resolve_path
from src.data.loader import load_corpus
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import linear_fuse_single, rrf_fuse_single


class SciFactSearchPipeline:
    """Interactive and programmatic search pipeline with lazy model loading."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        self.cfg = load_config(config_path)
        self.raw_dir = resolve_path(self.cfg["paths"]["raw_data_dir"])
        self.indexes_dir = resolve_path(self.cfg["paths"]["indexes_dir"])

        self.corpus = load_corpus(self.raw_dir)
        self.bm25: Optional[BM25Retriever] = None
        self.dense_retrievers: Dict[str, DenseRetriever] = {}
        self.rerankers: Dict[str, CrossEncoderReranker] = {}

    def get_bm25(self) -> BM25Retriever:
        if self.bm25 is None:
            bm25_dir = self.indexes_dir / "bm25"
            if (bm25_dir / "bm25_index.pkl").exists():
                self.bm25 = BM25Retriever.load(bm25_dir)
            else:
                bcfg = self.cfg["bm25"]
                self.bm25 = BM25Retriever(
                    k1=bcfg["k1"],
                    b=bcfg["b"],
                    use_title=bcfg["use_title"],
                    title_boost=bcfg["title_boost"],
                )
                self.bm25.build_index(self.corpus)
                self.bm25.save(bm25_dir)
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

    def get_reranker(self, reranker_key: str = "bge_base") -> CrossEncoderReranker:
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

    def search(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        dense_key: str = "qwen3_emb",
        reranker_key: str = "bge_base",
        fusion_method: str = "rrf",
        rrf_k: int = 60,
        alpha: float = 0.6,
        candidate_pool: int = 100,
        rerank_top_n: int = 50,
        top_k: int = 10,
    ) -> Dict:
        """Run end-to-end retrieval and return ranked results with per-stage metadata."""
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

        return {
            "query": query,
            "mode": mode,
            "dense_key": dense_key,
            "reranker_key": reranker_key if "rerank" in mode else None,
            "latency_stage1_ms": round(t_stage1, 2),
            "latency_rerank_ms": round(t_rerank, 2),
            "latency_total_ms": round(t_stage1 + t_rerank, 2),
            "hits": hits,
        }
