"""Generic BEIR dataset downloader and loader for zero-shot multi-dataset evaluation.

Supports NFCorpus, SCIDOCS, TREC-COVID, and any standard BEIR zip archive.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import requests
from tqdm import tqdm

from src.data.loader import clean_text


BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


def download_beir_dataset(dataset_name: str, raw_parent_dir: str | Path) -> Path:
    """Download and extract a standard BEIR dataset (with Hugging Face BeIR/* fallback)."""
    parent = Path(raw_parent_dir)
    ds_dir = parent / dataset_name
    if (ds_dir / "corpus.jsonl").exists() and (ds_dir / "qrels" / "test.tsv").exists():
        return ds_dir

    parent.mkdir(parents=True, exist_ok=True)
    zip_path = parent / f"{dataset_name}.zip"
    url = f"{BEIR_BASE_URL}/{dataset_name}.zip"

    try:
        print(f"Downloading BEIR/{dataset_name} from {url} ...")
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(zip_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=f"{dataset_name}.zip"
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
        if (ds_dir / "corpus.jsonl").exists():
            return ds_dir
    except Exception as e:
        print(f"Direct BEIR zip download failed ({e}); falling back to Hugging Face BeIR/{dataset_name} ...")
        if zip_path.exists():
            zip_path.unlink()

    # Fallback: Hugging Face BeIR/<dataset_name> + BeIR/<dataset_name>-qrels
    from datasets import load_dataset

    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "qrels").mkdir(parents=True, exist_ok=True)

    corpus_ds = load_dataset(f"BeIR/{dataset_name}", "corpus")["corpus"]
    with open(ds_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
        for row in corpus_ds:
            f.write(
                json.dumps(
                    {"_id": str(row["_id"]), "title": row.get("title") or "", "text": row.get("text") or ""},
                    ensure_ascii=False,
                )
                + "\n"
            )

    queries_ds = load_dataset(f"BeIR/{dataset_name}", "queries")["queries"]
    with open(ds_dir / "queries.jsonl", "w", encoding="utf-8") as f:
        for row in queries_ds:
            f.write(
                json.dumps({"_id": str(row["_id"]), "text": row.get("text") or ""}, ensure_ascii=False)
                + "\n"
            )

    qrels_ds = load_dataset(f"BeIR/{dataset_name}-qrels")["test"]
    with open(ds_dir / "qrels" / "test.tsv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["query-id", "corpus-id", "score"])
        for row in qrels_ds:
            writer.writerow([str(row["query-id"]), str(row["corpus-id"]), int(row["score"])])

    print(f"Downloaded BEIR/{dataset_name} from Hugging Face -> {ds_dir}")
    return ds_dir


def load_beir_dataset(
    ds_dir: str | Path, split: str = "test", clean: bool = True
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str], Dict[str, Dict[str, int]]]:
    """Load BEIR corpus, split queries, and graded qrels (retaining score > 0, including 1 and 2)."""
    path = Path(ds_dir)
    corpus: Dict[str, Dict[str, str]] = {}
    with open(path / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = str(row["_id"])
            title = clean_text(row.get("title") or "") if clean else (row.get("title") or "").strip()
            text = clean_text(row.get("text") or "") if clean else (row.get("text") or "").strip()
            corpus[did] = {"title": title, "text": text}

    all_queries: Dict[str, str] = {}
    with open(path / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["_id"])
            qtext = clean_text(row.get("text") or "") if clean else (row.get("text") or "").strip()
            all_queries[qid] = qtext

    qrels: Dict[str, Dict[str, int]] = {}
    with open(path / "qrels" / f"{split}.tsv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(float(row["score"]))
            if score > 0:
                qrels.setdefault(qid, {})[did] = score

    split_queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return corpus, split_queries, qrels
