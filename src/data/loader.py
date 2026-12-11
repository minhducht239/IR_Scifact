"""Download and load the official allenai/scifact dataset (corpus, claims, evidence, labels).

Source: https://huggingface.co/datasets/allenai/scifact
Official release archive referenced by allenai/scifact/scifact.py:
  https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz

Supports both:
  - Native allenai/scifact format (doc_id, title, abstract: list[str], structured,
    cited_doc_ids, evidence, SUPPORT/CONTRADICT/NEI labels, evidence_sentences, 5-fold CV)
  - Legacy BEIR format fallback if pointed to a BEIR directory.
"""

from __future__ import annotations

import csv
import html
import json
import re
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests
from tqdm import tqdm


ALLENAI_SCIFACT_URL = (
    "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
)

_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Light, lossless text normalization (HTML unescape + collapse stray newlines/spaces).

    Preserves case, punctuation, Greek/math symbols, and biomedical entity names.
    """
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", html.unescape(text)).strip()


def download_scifact(
    raw_data_dir: str | Path, url: str = ALLENAI_SCIFACT_URL
) -> Path:
    """Download and extract the official allenai/scifact data.tar.gz if not present."""
    data_dir = Path(raw_data_dir)
    corpus_file = data_dir / "corpus.jsonl"
    claims_dev = data_dir / "claims_dev.jsonl"
    if corpus_file.exists() and claims_dev.exists():
        return data_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir.parent / "allenai_scifact_data.tar.gz"

    print(f"Downloading official allenai/scifact from {url} ...")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(tar_path, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc="allenai_scifact.tar.gz"
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    print(f"Extracting {tar_path} into {data_dir} ...")
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            # Skip macOS resource fork files (._*)
            if Path(member.name).name.startswith("._"):
                continue
            # Strip leading "data/" prefix from tarball paths
            rel = member.name
            if rel == "data":
                continue
            if rel.startswith("data/"):
                rel = rel[len("data/") :]
            target = data_dir / rel
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with open(target, "wb") as out_f:
                        out_f.write(src.read())

    if tar_path.exists():
        tar_path.unlink()

    if not corpus_file.exists() or not claims_dev.exists():
        raise FileNotFoundError(
            f"Expected corpus.jsonl and claims_dev.jsonl inside {data_dir}."
        )
    return data_dir


def load_corpus(data_dir: str | Path, clean: bool = True) -> Dict[str, Dict[str, Any]]:
    """Load corpus.jsonl -> {doc_id: {'title': str, 'text': str, 'sentences': list[str], 'structured': bool}}."""
    corpus_path = Path(data_dir) / "corpus.jsonl"
    corpus: Dict[str, Dict[str, Any]] = {}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if "doc_id" in row:
                # Native allenai/scifact format
                doc_id = str(row["doc_id"])
                raw_title = row.get("title") or ""
                raw_sents = row.get("abstract") or []
                if clean:
                    title = clean_text(raw_title)
                    sents = [clean_text(s) for s in raw_sents]
                else:
                    title = raw_title.strip()
                    sents = [s.strip() for s in raw_sents]
                text = " ".join(s for s in sents if s).strip()
                corpus[doc_id] = {
                    "title": title,
                    "text": text,
                    "sentences": sents,
                    "structured": bool(row.get("structured", False)),
                }
            else:
                # Legacy BEIR format fallback
                doc_id = str(row["_id"])
                raw_title = row.get("title") or ""
                raw_text = row.get("text") or ""
                title = clean_text(raw_title) if clean else raw_title.strip()
                text = clean_text(raw_text) if clean else raw_text.strip()
                corpus[doc_id] = {
                    "title": title,
                    "text": text,
                    "sentences": [text] if text else [],
                    "structured": False,
                }
    return corpus


def _resolve_allenai_split_file(data_dir: Path, split: str) -> Path:
    """Map split names cleanly: 'test' aliases labeled 'dev' split (matching BEIR eval convention)."""
    if split in ("dev", "validation", "test"):
        return data_dir / "claims_dev.jsonl"
    if split == "train":
        return data_dir / "claims_train.jsonl"
    if split == "test_unlabeled":
        return data_dir / "claims_test.jsonl"
    raise ValueError(f"Unsupported SciFact split: {split}")


def load_claims_metadata(
    data_dir: str | Path, split: str = "dev", clean: bool = True
) -> Dict[str, Dict[str, Any]]:
    """Load full allenai/scifact claim metadata including evidence, labels, and sentence indices."""
    path = _resolve_allenai_split_file(Path(data_dir), split)
    if not path.exists():
        raise FileNotFoundError(
            f"Native allenai/scifact file not found at {path}. Run scripts/01_download_data.py."
        )

    meta: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["id"])
            raw_claim = row.get("claim") or ""
            claim = clean_text(raw_claim) if clean else raw_claim.strip()
            cited = [str(d) for d in row.get("cited_doc_ids", [])]
            raw_ev = row.get("evidence") or {}

            ev_doc_ids: List[str] = []
            ev_sentences: Dict[str, List[int]] = {}
            labels_seen = set()

            for doc_id_str, rationales in raw_ev.items():
                did = str(doc_id_str)
                ev_doc_ids.append(did)
                sent_set = set()
                for rat in rationales:
                    lbl = rat.get("label")
                    if lbl:
                        labels_seen.add(lbl)
                    for s_idx in rat.get("sentences", []):
                        sent_set.add(int(s_idx))
                ev_sentences[did] = sorted(sent_set)

            if not labels_seen:
                label_group = "NEI"
            elif labels_seen == {"SUPPORT"}:
                label_group = "SUPPORT"
            elif labels_seen == {"CONTRADICT"}:
                label_group = "CONTRADICT"
            else:
                label_group = "MIXED"

            meta[qid] = {
                "id": qid,
                "claim": claim,
                "cited_doc_ids": cited,
                "evidence": raw_ev,
                "evidence_doc_ids": ev_doc_ids,
                "evidence_sentences": ev_sentences,
                "label_group": label_group,
            }
    return meta


def load_queries(
    data_dir: str | Path,
    split: str = "dev",
    queries_file: str | Path | None = None,
    clean: bool = True,
) -> Dict[str, str]:
    """Load queries either from an explicit JSONL file (e.g. queries_vi.jsonl) or allenai/scifact split."""
    if queries_file is not None:
        queries: Dict[str, str] = {}
        with open(Path(queries_file), "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                qid = str(row.get("_id", row.get("id")))
                raw = row.get("text", row.get("claim", "")) or ""
                queries[qid] = clean_text(raw) if clean else raw.strip()
        return queries

    dpath = Path(data_dir)
    if (dpath / "claims_dev.jsonl").exists():
        meta = load_claims_metadata(dpath, split=split, clean=clean)
        return {qid: m["claim"] for qid, m in meta.items()}

    # Legacy BEIR fallback
    queries = {}
    with open(dpath / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            raw = row.get("text") or ""
            queries[str(row["_id"])] = clean_text(raw) if clean else raw.strip()
    return queries


def load_qrels(
    data_dir: str | Path,
    split: str = "dev",
    qrel_mode: str = "cited",
) -> Dict[str, Dict[str, int]]:
    """Build relevance judgments {query_id: {doc_id: 1}}.

    qrel_mode:
      - "cited": uses cited_doc_ids across all 300 dev / 809 train claims (matches BEIR standard).
      - "evidence": uses only docs with annotated evidence rationales (188 dev / 505 train claims).
    """
    dpath = Path(data_dir)
    if (dpath / "claims_dev.jsonl").exists():
        meta = load_claims_metadata(dpath, split=split, clean=False)
        qrels: Dict[str, Dict[str, int]] = {}
        for qid, m in meta.items():
            doc_ids = m["cited_doc_ids"] if qrel_mode == "cited" else m["evidence_doc_ids"]
            if doc_ids:
                qrels[qid] = {did: 1 for did in doc_ids}
        return qrels

    # Legacy BEIR fallback
    beir_split = "test" if split in ("dev", "validation", "test") else split
    qrels_path = dpath / "qrels" / f"{beir_split}.tsv"
    qrels = {}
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
    data_dir: str | Path,
    split: str = "dev",
    queries_file: str | Path | None = None,
    qrel_mode: str = "cited",
    clean: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], Dict[str, Dict[str, int]]]:
    """Load corpus, filtered queries for `split`, and qrels for `split`."""
    corpus = load_corpus(data_dir, clean=clean)
    all_queries = load_queries(data_dir, split=split, queries_file=queries_file, clean=clean)
    qrels = load_qrels(data_dir, split=split, qrel_mode=qrel_mode)
    split_queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return corpus, split_queries, qrels


def format_document(doc: Dict[str, Any], use_title: bool = True, title_boost: int = 1) -> str:
    """Format a corpus document for indexing/encoding."""
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()
    if use_title and title:
        title_part = " ".join([title] * max(1, title_boost))
        return f"{title_part}\n{text}" if text else title_part
    return text
