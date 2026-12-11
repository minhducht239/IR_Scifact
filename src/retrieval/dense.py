"""Dense bi-encoder retrieval with FAISS exact cosine search and disk caching.

Supports:
  - Qwen/Qwen3-Embedding-0.6B (last-token pooling, left padding, instruction query prompt)
  - intfloat/multilingual-e5-base (mean pooling, 'query: ' / 'passage: ' prefixes)
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.data.loader import format_document


def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


def _mean_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    masked = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return masked.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)[..., None]


class DenseRetriever:
    """Bi-encoder retriever backed by FAISS IndexFlatIP on L2-normalized vectors."""

    def __init__(
        self,
        model_name: str,
        query_instruction: str = "",
        doc_prefix: str = "",
        pooling: str = "mean",
        max_length: int = 512,
        batch_size: int = 16,
        normalize: bool = True,
        fp16: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.doc_prefix = doc_prefix
        self.pooling = pooling
        self.max_length = max_length
        self.batch_size = batch_size
        self.normalize = normalize
        self.fp16 = fp16
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = None
        self.model = None
        self.doc_ids: List[str] = []
        self.index: faiss.Index | None = None

    def _load_encoder(self) -> None:
        if self.model is not None:
            return
        padding_side = "left" if self.pooling == "last_token" else "right"
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, padding_side=padding_side
        )
        dtype = torch.float16 if (self.fp16 and self.device == "cuda") else torch.float32
        self.model = AutoModel.from_pretrained(self.model_name, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

    def unload_encoder(self) -> None:
        """Free GPU VRAM when switching between models."""
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode_texts(
        self, texts: List[str], batch_size: int | None = None, show_progress: bool = False
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        self._load_encoder()
        bs = batch_size or self.batch_size

        # Length-sorted dynamic batching minimizes padding waste while preserving exact output order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        sorted_embs: List[np.ndarray] = []

        iterator = range(0, len(sorted_texts), bs)
        if show_progress:
            iterator = tqdm(iterator, desc=f"Encoding ({self.model_name.split('/')[-1]})")

        for start in iterator:
            batch_texts = sorted_texts[start : start + bs]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = self.model(**encoded)
            hidden = outputs.last_hidden_state
            if self.pooling == "last_token":
                emb = _last_token_pool(hidden, encoded["attention_mask"])
            else:
                emb = _mean_pool(hidden, encoded["attention_mask"])
            if self.normalize:
                emb = F.normalize(emb.float(), p=2, dim=1)
            else:
                emb = emb.float()
            sorted_embs.append(emb.cpu().numpy().astype(np.float32))

        stacked = np.vstack(sorted_embs)
        out = np.empty_like(stacked)
        out[order] = stacked
        return out

    def encode_queries(
        self, queries: List[str], show_progress: bool = False
    ) -> np.ndarray:
        formatted = [f"{self.query_instruction}{q}" for q in queries]
        return self.encode_texts(formatted, show_progress=show_progress)

    def build_index(
        self,
        corpus: Dict[str, Dict[str, str]],
        use_title: bool = True,
        show_progress: bool = True,
    ) -> np.ndarray:
        self.doc_ids = list(corpus.keys())
        texts = [
            f"{self.doc_prefix}{format_document(corpus[did], use_title=use_title)}"
            for did in self.doc_ids
        ]
        embeddings = self.encode_texts(texts, show_progress=show_progress)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        return embeddings

    def save_index(self, index_dir: str | Path, embeddings: np.ndarray | None = None) -> Path:
        if self.index is None:
            raise RuntimeError("FAISS index not built.")
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out / "faiss.index"))
        with open(out / "doc_ids.json", "w", encoding="utf-8") as f:
            json.dump(self.doc_ids, f)
        meta = {
            "model_name": self.model_name,
            "query_instruction": self.query_instruction,
            "doc_prefix": self.doc_prefix,
            "pooling": self.pooling,
            "max_length": self.max_length,
            "normalize": self.normalize,
            "num_docs": len(self.doc_ids),
            "dim": self.index.d,
        }
        with open(out / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        if embeddings is not None:
            np.save(out / "embeddings.npy", embeddings)
        return out

    def load_index(self, index_dir: str | Path) -> None:
        in_dir = Path(index_dir)
        self.index = faiss.read_index(str(in_dir / "faiss.index"))
        with open(in_dir / "doc_ids.json", "r", encoding="utf-8") as f:
            self.doc_ids = json.load(f)

    def search(self, query: str, top_k: int = 100) -> List[Tuple[str, float]]:
        if self.index is None:
            raise RuntimeError("FAISS index not built or loaded.")
        q_emb = self.encode_queries([query], show_progress=False)
        k = min(top_k, len(self.doc_ids))
        scores, indices = self.index.search(q_emb, k)
        return [
            (self.doc_ids[int(idx)], float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]

    def batch_search(
        self,
        queries: Dict[str, str],
        top_k: int = 100,
        show_progress: bool = True,
    ) -> Dict[str, Dict[str, float]]:
        if self.index is None:
            raise RuntimeError("FAISS index not built or loaded.")
        qids = list(queries.keys())
        qtexts = [queries[qid] for qid in qids]
        q_embs = self.encode_queries(qtexts, show_progress=show_progress)
        k = min(top_k, len(self.doc_ids))
        scores_mat, indices_mat = self.index.search(q_embs, k)

        results: Dict[str, Dict[str, float]] = {}
        for i, qid in enumerate(qids):
            results[qid] = {
                self.doc_ids[int(idx)]: float(score)
                for idx, score in zip(indices_mat[i], scores_mat[i])
                if idx >= 0
            }
        return results
