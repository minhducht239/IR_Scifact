"""Download and prepare biomedical distractor abstracts (BEIR TREC-COVID) for SciFact corpus scaling."""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from tqdm import tqdm


TREC_COVID_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip"
)


def download_trec_covid(raw_parent_dir: str | Path, url: str = TREC_COVID_URL) -> Path:
    """Download and extract BEIR TREC-COVID (171,332 biomedical abstracts) if not present."""
    parent = Path(raw_parent_dir)
    tc_dir = parent / "trec-covid"
    corpus_file = tc_dir / "corpus.jsonl"
    if corpus_file.exists():
        return tc_dir

    parent.mkdir(parents=True, exist_ok=True)
    zip_path = parent / "trec-covid.zip"

    print(f"Downloading BEIR TREC-COVID distractors from {url} ...")
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(zip_path, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc="trec-covid.zip"
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=16384):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    print(f"Extracting {zip_path} to {parent} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(parent)

    if zip_path.exists():
        zip_path.unlink()

    if not corpus_file.exists():
        raise FileNotFoundError(f"Expected {corpus_file} after extraction.")
    return tc_dir


def load_biomedical_distractors(
    trec_covid_dir: str | Path,
    scifact_corpus: Dict[str, Dict[str, str]],
    max_distractors: int = 95000,
    min_words: int = 30,
    seed: int = 42,
) -> List[Tuple[str, Dict[str, str]]]:
    """Load deduplicated biomedical abstracts from TREC-COVID as hard distractors.

    Returns a deterministic list of (doc_id, {'title': ..., 'text': ...}) prefixed with 'tc_'
    so IDs never collide with SciFact ground-truth corpus IDs.
    """
    existing_titles = {
        d["title"].strip().lower()
        for d in scifact_corpus.values()
        if d.get("title", "").strip()
    }
    seen_titles = set(existing_titles)

    candidates: List[Tuple[str, Dict[str, str]]] = []
    corpus_path = Path(trec_covid_dir) / "corpus.jsonl"

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            if len(text.split()) < min_words:
                continue
            norm_title = title.lower()
            if norm_title and norm_title in seen_titles:
                continue
            if norm_title:
                seen_titles.add(norm_title)
            did = f"tc_{row['_id']}"
            candidates.append((did, {"title": title, "text": text}))

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:max_distractors]
    print(
        f"Prepared {len(selected)} biomedical distractors from {len(candidates)} valid TREC-COVID abstracts "
        f"(min_words={min_words}, seed={seed})."
    )
    return selected
