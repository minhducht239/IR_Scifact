"""Sparse lexical retrieval using BM25 with biomedical-friendly tokenization."""

from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from scipy import sparse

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

GREEK_TO_ASCII = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "ζ": "zeta",
    "η": "eta",
    "θ": "theta",
    "κ": "kappa",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "π": "pi",
    "ρ": "rho",
    "σ": "sigma",
    "τ": "tau",
    "φ": "phi",
    "ω": "omega",
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-+][a-z0-9]+)*")


def tokenize(
    text: str, remove_stopwords: bool = True, normalize_greek: bool = False
) -> List[str]:
    """Tokenize scientific text while preserving biomedical terms and also emitting sub-tokens."""
    lowered = text.lower()
    if normalize_greek:
        for ch, name in GREEK_TO_ASCII.items():
            if ch in lowered:
                lowered = lowered.replace(ch, name)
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


class FastBM25Retriever:
    """High-speed sparse-matrix BM25Okapi retriever designed for 25K–500K+ corpora.

    Uses a SciPy CSC inverted index matrix W[doc, term] so each query only touches
    postings lists for query terms (~2-5 ms/query even on 100K documents).
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        use_title: bool = True,
        title_boost: int = 1,
        remove_stopwords: bool = True,
        epsilon: float = 0.25,
        normalize_greek: bool = False,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.use_title = use_title
        self.title_boost = title_boost
        self.remove_stopwords = remove_stopwords
        self.epsilon = epsilon
        self.normalize_greek = normalize_greek

        self.doc_ids: List[str] = []
        self.vocab: Dict[str, int] = {}
        self.weight_csc: sparse.csc_matrix | None = None

    def build_index(self, corpus: Dict[str, Dict[str, str]]) -> None:
        self.doc_ids = list(corpus.keys())
        n_docs = len(self.doc_ids)

        vocab: Dict[str, int] = {}
        rows: List[int] = []
        cols: List[int] = []
        tfs: List[float] = []
        doc_lens = np.empty(n_docs, dtype=np.float32)

        for d_idx, did in enumerate(self.doc_ids):
            text = format_document(
                corpus[did], use_title=self.use_title, title_boost=self.title_boost
            )
            toks = tokenize(
                text,
                remove_stopwords=self.remove_stopwords,
                normalize_greek=self.normalize_greek,
            )
            doc_lens[d_idx] = float(len(toks))
            counts = Counter(toks)
            for term, tf in counts.items():
                t_idx = vocab.get(term)
                if t_idx is None:
                    t_idx = len(vocab)
                    vocab[term] = t_idx
                rows.append(d_idx)
                cols.append(t_idx)
                tfs.append(float(tf))

        n_terms = len(vocab)
        avgdl = float(doc_lens.mean()) if n_docs > 0 else 1.0

        row_arr = np.asarray(rows, dtype=np.int32)
        col_arr = np.asarray(cols, dtype=np.int32)
        tf_arr = np.asarray(tfs, dtype=np.float32)

        # Document frequency per term
        df_arr = np.bincount(col_arr, minlength=n_terms).astype(np.float64)
        # Robertson / Okapi IDF matching rank_bm25.BM25Okapi
        idf = np.log((n_docs - df_arr + 0.5) / (df_arr + 0.5))
        avg_idf = float(idf.mean()) if n_terms > 0 else 0.0
        idf = np.where(idf < 0.0, self.epsilon * avg_idf, idf).astype(np.float32)

        dl_norm = self.k1 * (1.0 - self.b + self.b * (doc_lens[row_arr] / max(avgdl, 1e-6)))
        weights = idf[col_arr] * (tf_arr * (self.k1 + 1.0)) / (tf_arr + dl_norm)

        self.vocab = vocab
        self.weight_csc = sparse.csc_matrix(
            (weights, (row_arr, col_arr)), shape=(n_docs, n_terms), dtype=np.float32
        )

    def search(self, query: str, top_k: int = 100) -> List[Tuple[str, float]]:
        if self.weight_csc is None:
            raise RuntimeError("FastBM25 index not built.")
        q_tokens = tokenize(
            query,
            remove_stopwords=self.remove_stopwords,
            normalize_greek=self.normalize_greek,
        )
        if not q_tokens:
            return []
        q_counts = Counter(q_tokens)
        n_docs = len(self.doc_ids)
        scores = np.zeros(n_docs, dtype=np.float32)

        indptr = self.weight_csc.indptr
        indices = self.weight_csc.indices
        data = self.weight_csc.data

        for term, q_tf in q_counts.items():
            t_idx = self.vocab.get(term)
            if t_idx is None:
                continue
            start, end = indptr[t_idx], indptr[t_idx + 1]
            if q_tf == 1:
                scores[indices[start:end]] += data[start:end]
            else:
                scores[indices[start:end]] += q_tf * data[start:end]

        nonzero = np.flatnonzero(scores > 0)
        if len(nonzero) == 0:
            return []
        k = min(top_k, len(nonzero))
        nz_scores = scores[nonzero]
        if len(nonzero) > k:
            part = np.argpartition(nz_scores, -k)[-k:]
            part = part[np.argsort(nz_scores[part])[::-1]]
            top_doc_idx = nonzero[part]
        else:
            order = np.argsort(nz_scores)[::-1]
            top_doc_idx = nonzero[order]

        return [(self.doc_ids[int(i)], float(scores[i])) for i in top_doc_idx]

    def batch_search(
        self, queries: Dict[str, str], top_k: int = 100
    ) -> Dict[str, Dict[str, float]]:
        results: Dict[str, Dict[str, float]] = {}
        for qid, qtext in queries.items():
            hits = self.search(qtext, top_k=top_k)
            results[qid] = {doc_id: score for doc_id, score in hits}
        return results
