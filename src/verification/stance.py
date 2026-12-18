"""Multilingual NLI Stance Classifier (SUPPORT / CONTRADICT / NEI) for Stage-4 Claim Verification.

Uses a pretrained multilingual NLI Cross-Encoder (default:
`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`) that natively supports both
English and Vietnamese claims against English scientific abstracts/evidence sentences.
"""

from __future__ import annotations

import gc
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


LABELS = ("SUPPORT", "CONTRADICT", "NEI")


class NLIStanceClassifier:
    """Zero-shot / relevance-gated 3-way stance verifier (SUPPORT / CONTRADICT / NEI)."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        max_length: int = 512,
        batch_size: int = 32,
        fp16: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.fp16 = fp16
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = None
        self.model = None
        self._idx_entail: int = 0
        self._idx_neutral: int = 1
        self._idx_contra: int = 2

    def _load(self) -> None:
        if self.model is not None:
            return
        dtype = torch.float16 if (self.fp16 and self.device == "cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, torch_dtype=dtype
        )
        self.model.to(self.device)
        self.model.eval()

        # Dynamically map model label IDs -> (entailment, neutral, contradiction)
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        for idx, name in id2label.items():
            if "entail" in name or "support" in name:
                self._idx_entail = idx
            elif "contra" in name or "refut" in name:
                self._idx_contra = idx
            elif "neut" in name or "nei" in name:
                self._idx_neutral = idx

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def predict_pairs(
        self,
        pairs: List[Tuple[str, str]],
    ) -> List[Dict]:
        """Classify (premise_evidence, hypothesis_claim) pairs into SUPPORT / CONTRADICT / NEI.

        Note on NLI convention:
          - premise = retrieved scientific evidence (title + evidence sentences / abstract)
          - hypothesis = scientific claim (English or Vietnamese)
        """
        if not pairs:
            return []
        self._load()

        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        sorted_pairs = [pairs[i] for i in order]
        sorted_preds: List[Dict] = []

        for start in range(0, len(sorted_pairs), self.batch_size):
            batch = sorted_pairs[start : start + self.batch_size]
            premises = [p[0] for p in batch]
            hypotheses = [p[1] for p in batch]
            enc = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits.float()
            probs = F.softmax(logits, dim=-1).cpu().tolist()

            for pr in probs:
                p_sup = float(pr[self._idx_entail])
                p_con = float(pr[self._idx_contra])
                p_nei = float(pr[self._idx_neutral])
                prob_map = {
                    "SUPPORT": round(p_sup, 4),
                    "CONTRADICT": round(p_con, 4),
                    "NEI": round(p_nei, 4),
                }
                best_label = max(prob_map, key=prob_map.get)
                sorted_preds.append(
                    {
                        "label": best_label,
                        "confidence": prob_map[best_label],
                        "probs": prob_map,
                    }
                )

        results: List[Optional[Dict]] = [None] * len(pairs)
        for orig_idx, pred in zip(order, sorted_preds):
            results[orig_idx] = pred
        return results  # type: ignore[return-value]

    def verify_from_evidence(
        self,
        claim: str,
        evidence_text: str,
        relevance_score: Optional[float] = None,
        relevance_threshold: float = 0.0,
        nei_margin: float = 0.0,
    ) -> Dict:
        """Predict stance for a single claim given retrieved evidence text.

        If `relevance_score` is provided and `< relevance_threshold`, returns `NEI`
        because the retriever/reranker judged no sufficiently relevant evidence exists.
        """
        if not evidence_text.strip():
            return {
                "label": "NEI",
                "confidence": 1.0,
                "probs": {"SUPPORT": 0.0, "CONTRADICT": 0.0, "NEI": 1.0},
                "gated_by_relevance": True,
                "relevance_score": relevance_score,
                "model_name": self.model_name,
            }

        pred = self.predict_pairs([(evidence_text, claim)])[0]
        gated = False
        if relevance_score is not None and relevance_score < relevance_threshold:
            gated = True
            pred = {
                "label": "NEI",
                "confidence": round(max(pred["probs"]["NEI"], 1.0 - relevance_score), 4),
                "probs": pred["probs"],
            }
        elif nei_margin > 0.0 and pred["label"] != "NEI":
            if pred["confidence"] < nei_margin:
                pred = {
                    "label": "NEI",
                    "confidence": pred["probs"]["NEI"],
                    "probs": pred["probs"],
                }

        pred["gated_by_relevance"] = gated
        pred["relevance_score"] = (
            round(float(relevance_score), 4) if relevance_score is not None else None
        )
        pred["model_name"] = self.model_name
        return pred
