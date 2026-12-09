"""Translate SciFact English claims into Vietnamese locally on GPU/CPU for cross-lingual IR evaluation.

Uses facebook/nllb-200-distilled-600M (Meta NLLB-200 neural machine translation) with batching
and disk caching, ensuring 100% reproducibility offline on both Local and Google Colab.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


DEFAULT_MT_MODEL = "facebook/nllb-200-distilled-600M"


@torch.inference_mode()
def translate_queries_to_vi(
    queries: Dict[str, str],
    output_path: str | Path,
    model_name: str = DEFAULT_MT_MODEL,
    batch_size: int = 32,
) -> Dict[str, str]:
    """Translate English queries to Vietnamese locally and cache in JSONL."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    translated: Dict[str, str] = {}
    if out.exists():
        with open(out, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    translated[str(row["_id"])] = row["text"]

    missing_ids = [qid for qid in queries if qid not in translated]
    if not missing_ids:
        return {qid: translated[qid] for qid in queries}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Translating {len(missing_ids)} claims EN -> VI locally using {model_name} on {device} ...")

    tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()

    vie_bos_id = tokenizer.convert_tokens_to_ids("vie_Latn")

    with open(out, "a", encoding="utf-8") as f:
        for start in tqdm(range(0, len(missing_ids), batch_size), desc="Translating EN -> VI (NLLB)"):
            batch_ids = missing_ids[start : start + batch_size]
            batch_en = [queries[qid] for qid in batch_ids]
            enc = tokenizer(
                batch_en,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            gen_ids = model.generate(
                **enc,
                forced_bos_token_id=vie_bos_id,
                max_new_tokens=256,
                num_beams=4,
                early_stopping=True,
            )
            decoded: List[str] = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

            for qid, en_text, raw_vi in zip(batch_ids, batch_en, decoded):
                vi_text = raw_vi.strip()
                translated[qid] = vi_text
                record = {"_id": qid, "text": vi_text, "en_text": en_text}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {qid: translated[qid] for qid in queries}
