"""Step 1: Download BEIR SciFact dataset and print/save EDA statistics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.loader import download_scifact, load_scifact_split
from src.evaluation.error_analysis import lexical_overlap


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    download_scifact(raw_dir, url=cfg["dataset"]["beir_url"])

    corpus, train_q, train_qrels = load_scifact_split(raw_dir, split="train")
    _, test_q, test_qrels = load_scifact_split(raw_dir, split="test")

    title_lens = [len(d["title"].split()) for d in corpus.values()]
    text_lens = [len(d["text"].split()) for d in corpus.values()]
    test_q_lens = [len(q.split()) for q in test_q.values()]
    rel_counts_test = [len(v) for v in test_qrels.values()]

    overlaps = []
    for qid, qtext in test_q.items():
        for did in test_qrels[qid]:
            if did in corpus:
                overlaps.append(
                    lexical_overlap(qtext, f"{corpus[did]['title']} {corpus[did]['text']}")
                )

    summary = {
        "num_corpus_docs": len(corpus),
        "avg_title_words": round(float(np.mean(title_lens)), 2),
        "avg_abstract_words": round(float(np.mean(text_lens)), 2),
        "median_abstract_words": round(float(np.median(text_lens)), 2),
        "num_train_queries": len(train_q),
        "num_train_qrels": sum(len(v) for v in train_qrels.values()),
        "num_test_queries": len(test_q),
        "num_test_qrels": sum(len(v) for v in test_qrels.values()),
        "avg_relevant_per_test_query": round(float(np.mean(rel_counts_test)), 3),
        "max_relevant_per_test_query": int(np.max(rel_counts_test)),
        "avg_test_query_words": round(float(np.mean(test_q_lens)), 2),
        "avg_query_gold_lexical_overlap": round(float(np.mean(overlaps)), 4),
    }

    out_path = results_dir / "eda_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== SciFact Dataset EDA Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"Saved EDA summary to {out_path}")


if __name__ == "__main__":
    main()
