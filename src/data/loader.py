"""Download and load the BEIR SciFact dataset (corpus, queries, qrels)."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import requests
from tqdm import tqdm


BEIR_SCIFACT_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
)


def download_scifact(raw_data_dir: str | Path, url: str = BEIR_SCIFACT_URL) -> Path:
    """Download and extract BEIR SciFact if not already present."""
    data_dir = Path(raw_data_dir)
    corpus_file = data_dir / "corpus.jsonl"
    if corpus_file.exists():
        return data_dir

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir.parent / "scifact.zip"

    print(f"Downloading BEIR SciFact from {url} ...")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(zip_path, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc="scifact.zip"
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    print(f"Extracting {zip_path} to {data_dir.parent} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir.parent)

    if zip_path.exists():
        zip_path.unlink()

    if not corpus_file.exists():
        raise FileNotFoundError(
            f"Expected {corpus_file} after extraction, please check archive structure."
        )
    return data_dir


def load_corpus(data_dir: str | Path) -> Dict[str, Dict[str, str]]:
    """Load corpus.jsonl -> {doc_id: {'title': str, 'text': str}}."""
    corpus_path = Path(data_dir) / "corpus.jsonl"
    corpus: Dict[str, Dict[str, str]] = {}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_id = str(row["_id"])
            corpus[doc_id] = {
                "title": (row.get("title") or "").strip(),
                "text": (row.get("text") or "").strip(),
            }
    return corpus


def load_queries(data_dir: str | Path, queries_file: str | Path | None = None) -> Dict[str, str]:
    """Load queries.jsonl -> {query_id: query_text}."""
    path = Path(queries_file) if queries_file else Path(data_dir) / "queries.jsonl"
    queries: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = (row.get("text") or "").strip()
    return queries


def load_qrels(data_dir: str | Path, split: str = "test") -> Dict[str, Dict[str, int]]:
    """Load qrels/<split>.tsv -> {query_id: {doc_id: relevance_int}}."""
    qrels_path = Path(data_dir) / "qrels" / f"{split}.tsv"
    qrels: Dict[str, Dict[str, int]] = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(row["score"])
            if score > 0:
                qrels.setdefault(qid, {})[did] = score
    return qrels


def load_scifact_split(
    data_dir: str | Path, split: str = "test", queries_file: str | Path | None = None
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str], Dict[str, Dict[str, int]]]:
    """Load corpus, filtered queries for `split`, and qrels for `split`."""
    corpus = load_corpus(data_dir)
    all_queries = load_queries(data_dir, queries_file=queries_file)
    qrels = load_qrels(data_dir, split=split)
    split_queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return corpus, split_queries, qrels


def format_document(doc: Dict[str, str], use_title: bool = True, title_boost: int = 1) -> str:
    """Format a corpus document for indexing/encoding."""
    title = doc.get("title", "").strip()
    text = doc.get("text", "").strip()
    if use_title and title:
        title_part = " ".join([title] * max(1, title_boost))
        return f"{title_part}\n{text}" if text else title_part
    return text
