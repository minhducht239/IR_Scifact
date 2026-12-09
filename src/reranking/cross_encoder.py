"""Unified Cross-Encoder Reranker supporting BGE (SeqCls) and Qwen3-Reranker (CausalLM yes/no)."""

from __future__ import annotations

import gc
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.data.loader import format_document


QWEN3_PREFIX = (
    '<|im_start|>system\n'
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    '<|im_start|>user\n'
)
QWEN3_SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


class CrossEncoderReranker:
    """Reranker wrapper for both standard sequence-classification and Qwen3 causal rerankers."""

    def __init__(
        self,
        model_name: str,
        reranker_type: str = "sequence_classification",
        instruction: str = (
            "Given a scientific claim, judge whether the abstract provides "
            "relevant evidence that supports or refutes the claim."
        ),
        max_length: int = 512,
        batch_size: int = 16,
        fp16: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.reranker_type = reranker_type
        self.instruction = instruction
        self.max_length = max_length
        self.batch_size = batch_size
        self.fp16 = fp16
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = None
        self.model = None
        self._prefix_tokens: List[int] = []
        self._suffix_tokens: List[int] = []
        self._token_true_id: int = -1
        self._token_false_id: int = -1

    def _load(self) -> None:
        if self.model is not None:
            return
        dtype = torch.float16 if (self.fp16 and self.device == "cuda") else torch.float32

        if self.reranker_type == "sequence_classification":
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, torch_dtype=dtype
            )
            self.model.to(self.device)
            self.model.eval()
        elif self.reranker_type == "qwen3_causal":
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, padding_side="left"
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, torch_dtype=dtype
            )
            self.model.to(self.device)
            self.model.eval()

            self._token_false_id = self.tokenizer.convert_tokens_to_ids("no")
            self._token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
            self._prefix_tokens = self.tokenizer.encode(
                QWEN3_PREFIX, add_special_tokens=False
            )
            self._suffix_tokens = self.tokenizer.encode(
                QWEN3_SUFFIX, add_special_tokens=False
            )
        else:
            raise ValueError(f"Unsupported reranker_type: {self.reranker_type}")

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def score_pairs(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """Score a list of (query, doc_text) pairs with length-sorted dynamic batching."""
        if not pairs:
            return []
        self._load()

        # Sort by approximate text length so batches have minimal padding overhead
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        sorted_pairs = [pairs[i] for i in order]
        sorted_scores: List[float] = []

        if self.reranker_type == "sequence_classification":
            for start in range(0, len(sorted_pairs), self.batch_size):
                batch = sorted_pairs[start : start + self.batch_size]
                queries = [p[0] for p in batch]
                docs = [p[1] for p in batch]
                enc = self.tokenizer(
                    queries,
                    docs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                if logits.ndim == 2 and logits.shape[1] == 1:
                    batch_scores = logits.squeeze(-1).float().cpu().tolist()
                elif logits.ndim == 2 and logits.shape[1] >= 2:
                    batch_scores = logits[:, -1].float().cpu().tolist()
                else:
                    batch_scores = logits.view(-1).float().cpu().tolist()
                sorted_scores.extend(batch_scores)
        else:
            # Official Qwen3-Reranker causal LM yes/no logit scoring
            # Use logits_to_keep=1 + use_cache=False to avoid materializing full-seq vocab logits!
            body_max_len = self.max_length - len(self._prefix_tokens) - len(self._suffix_tokens)
            for start in range(0, len(sorted_pairs), self.batch_size):
                batch = sorted_pairs[start : start + self.batch_size]
                formatted = [
                    f"<Instruct>: {self.instruction}\n<Query>: {q}\n<Document>: {d}"
                    for q, d in batch
                ]
                tokenized = self.tokenizer(
                    formatted,
                    padding=False,
                    truncation="longest_first",
                    return_attention_mask=False,
                    max_length=body_max_len,
                )
                input_ids_list = [
                    self._prefix_tokens + ids + self._suffix_tokens
                    for ids in tokenized["input_ids"]
                ]
                padded = self.tokenizer.pad(
                    {"input_ids": input_ids_list},
                    padding=True,
                    return_tensors="pt",
                )
                padded = {k: v.to(self.device) for k, v in padded.items()}
                try:
                    logits = self.model(
                        **padded, use_cache=False, logits_to_keep=1
                    ).logits[:, -1, :]
                except TypeError:
                    logits = self.model(**padded, use_cache=False).logits[:, -1, :]
                true_vec = logits[:, self._token_true_id].float()
                false_vec = logits[:, self._token_false_id].float()
                pair_logits = torch.stack([false_vec, true_vec], dim=1)
                probs = F.log_softmax(pair_logits, dim=1)[:, 1].exp()
                sorted_scores.extend(probs.cpu().tolist())

        # Restore original order
        scores = [0.0] * len(pairs)
        for orig_idx, sc in zip(order, sorted_scores):
            scores[orig_idx] = sc
        return scores

    def rerank_single(
        self,
        query: str,
        candidates: Dict[str, float],
        corpus: Dict[str, Dict[str, str]],
        top_n: int = 50,
        use_title: bool = True,
    ) -> Dict[str, float]:
        """Rerank top_n candidates for a single query while preserving tail order if > top_n."""
        sorted_cands = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        head = sorted_cands[:top_n]
        tail = sorted_cands[top_n:]

        pairs = [
            (query, format_document(corpus[did], use_title=use_title))
            for did, _ in head
        ]
        head_scores = self.score_pairs(pairs)
        reranked_head = sorted(
            zip([did for did, _ in head], head_scores),
            key=lambda x: x[1],
            reverse=True,
        )

        # Keep tail below minimum reranked score so Recall@100 stays fair if top_n < 100
        result: Dict[str, float] = {did: float(s) for did, s in reranked_head}
        if tail:
            min_score = (reranked_head[-1][1] if reranked_head else 0.0) - 1.0
            for idx, (did, _) in enumerate(tail, start=1):
                result[did] = float(min_score - 1e-4 * idx)
        return result

    def rerank_run(
        self,
        queries: Dict[str, str],
        run: Dict[str, Dict[str, float]],
        corpus: Dict[str, Dict[str, str]],
        top_n: int = 50,
        use_title: bool = True,
        show_progress: bool = True,
    ) -> Dict[str, Dict[str, float]]:
        """Rerank an entire run dictionary."""
        reranked: Dict[str, Dict[str, float]] = {}
        iterator = queries.items()
        if show_progress:
            iterator = tqdm(
                list(iterator),
                desc=f"Reranking ({self.model_name.split('/')[-1]}, N={top_n})",
            )
        for qid, qtext in iterator:
            cands = run.get(qid, {})
            reranked[qid] = self.rerank_single(
                qtext, cands, corpus, top_n=top_n, use_title=use_title
            )
        return reranked
