"""Sparse lexical retrieval using BM25 with biomedical-friendly tokenization."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from src.data.loader import format_document


# Standard lightweight English stopword list (keeps negation words like "no", "not", "without"
# minimal or removes pure function words that add BM25 noise).
ENGLISH_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "he", "in", "is", "it", "its", "of", "on", "that",
        "the", "to", "was", "were", "will", "with", "this", "these", "those",
        "or", "but", "if", "into", "than", "then", "there", "their", "they",
        "we", "our", "can", "could", "may", "might", "also", "been", "being",
        "such", "which", "while", "when", "where", "who", "whom", "during",
        "between", "through", "about", "after", "before", "both", "each",
    }
)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-+][a-z0-9]+)*")


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize scientific text while preserving biomedical terms and also emitting sub-tokens."""
    lowered = text.lower()
    raw_tokens = TOKEN_RE.findall(lowered)
    tokens: List[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in ENGLISH_STOPWORDS:
            continue
        tokens.append(tok)
        # Also emit hyphen-split parts (e.g. "il-6" -> "il", "6"; "t-cell" -> "t", "cell")
        # so queries with either "IL-6" or "IL 6" match cleanly.
        if "-" in tok:
            for part in tok.split("-"):
                if part and (not remove_stopwords or part not in ENGLISH_STOPWORDS):
                    tokens.append(part)
    return tokens


class BM25Retriever:
    """BM25Okapi retriever with disk caching."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        use_title: bool = True,
        title_boost: int = 1,
        remove_stopwords: bool = True,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.use_title = use_title
        self.title_boost = title_boost
        self.remove_stopwords = remove_stopwords
        self.doc_ids: List[str] = []
        self.bm25: BM25Okapi | None = None

    def build_index(self, corpus: Dict[str, Dict[str, str]]) -> None:
        self.doc_ids = list(corpus.keys())
        tokenized_corpus = [
            tokenize(
                format_document(
                    corpus[did],
                    use_title=self.use_title,
                    title_boost=self.title_boost,
                ),
                remove_stopwords=self.remove_stopwords,
            )
            for did in self.doc_ids
        ]
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)

    def save(self, index_dir: str | Path) -> Path:
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "bm25_index.pkl"
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "k1": self.k1,
                    "b": self.b,
                    "use_title": self.use_title,
                    "title_boost": self.title_boost,
                    "remove_stopwords": self.remove_stopwords,
                    "doc_ids": self.doc_ids,
                    "bm25": self.bm25,
                },
                f,
            )
        return path

    @classmethod
    def load(cls, index_dir: str | Path) -> "BM25Retriever":
        path = Path(index_dir) / "bm25_index.pkl"
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(
            k1=state["k1"],
            b=state["b"],
            use_title=state["use_title"],
            title_boost=state["title_boost"],
            remove_stopwords=state.get("remove_stopwords", True),
        )
        obj.doc_ids = state["doc_ids"]
        obj.bm25 = state["bm25"]
        return obj

    def search(self, query: str, top_k: int = 100) -> List[Tuple[str, float]]:
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built or loaded.")
        q_tokens = tokenize(query, remove_stopwords=self.remove_stopwords)
        if not q_tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
        k = min(top_k, len(self.doc_ids))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.doc_ids[i], float(scores[i])) for i in top_idx if scores[i] > 0]

    def batch_search(
        self, queries: Dict[str, str], top_k: int = 100
    ) -> Dict[str, Dict[str, float]]:
        results: Dict[str, Dict[str, float]] = {}
        for qid, qtext in queries.items():
            hits = self.search(qtext, top_k=top_k)
            results[qid] = {doc_id: score for doc_id, score in hits}
        return results
