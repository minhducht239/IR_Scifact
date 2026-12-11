"""Step 1: Download official allenai/scifact dataset and compute full EDA summary."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.loader import (
    download_scifact,
    load_claims_metadata,
    load_scifact_split,
)
from src.evaluation.error_analysis import lexical_overlap


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    url = cfg["dataset"].get("allenai_url") or cfg["dataset"].get("beir_url")
    download_scifact(raw_dir, url=url)

    corpus, train_q, train_qrels = load_scifact_split(raw_dir, split="train", qrel_mode="cited")
    _, dev_q, dev_qrels_cited = load_scifact_split(raw_dir, split="dev", qrel_mode="cited")
    _, _, dev_qrels_ev = load_scifact_split(raw_dir, split="dev", qrel_mode="evidence")

    train_meta = load_claims_metadata(raw_dir, split="train")
    dev_meta = load_claims_metadata(raw_dir, split="dev")
    test_unlabeled_meta = load_claims_metadata(raw_dir, split="test_unlabeled")

    title_lens = [len(d["title"].split()) for d in corpus.values()]
    text_lens = [len(d["text"].split()) for d in corpus.values()]
    sent_counts = [len(d["sentences"]) for d in corpus.values()]
    structured_cnt = sum(1 for d in corpus.values() if d.get("structured"))
    dev_q_lens = [len(q.split()) for q in dev_q.values()]
    rel_counts_dev = [len(v) for v in dev_qrels_cited.values()]

    dev_label_counts = Counter(m["label_group"] for m in dev_meta.values())
    train_label_counts = Counter(m["label_group"] for m in train_meta.values())

    ev_sent_counts = [
        sum(len(s_list) for s_list in m["evidence_sentences"].values())
        for m in dev_meta.values()
        if m["evidence_sentences"]
    ]

    overlaps_all, overlaps_ev, overlaps_nei = [], [], []
    for qid, qtext in dev_q.items():
        lbl = dev_meta[qid]["label_group"]
        for did in dev_qrels_cited[qid]:
            if did in corpus:
                ov = lexical_overlap(qtext, f"{corpus[did]['title']} {corpus[did]['text']}")
                overlaps_all.append(ov)
                if lbl == "NEI":
                    overlaps_nei.append(ov)
                else:
                    overlaps_ev.append(ov)

    summary = {
        "dataset_source": "allenai/scifact (https://huggingface.co/datasets/allenai/scifact)",
        "num_corpus_docs": len(corpus),
        "num_structured_abstracts": structured_cnt,
        "avg_title_words": round(float(np.mean(title_lens)), 2),
        "avg_abstract_words": round(float(np.mean(text_lens)), 2),
        "median_abstract_words": round(float(np.median(text_lens)), 2),
        "avg_sentences_per_abstract": round(float(np.mean(sent_counts)), 2),
        "num_train_claims": len(train_q),
        "train_label_distribution": dict(train_label_counts),
        "num_dev_claims": len(dev_q),
        "dev_label_distribution": dict(dev_label_counts),
        "num_test_unlabeled_claims": len(test_unlabeled_meta),
        "num_dev_cited_qrels": sum(len(v) for v in dev_qrels_cited.values()),
        "num_dev_evidence_claims": len(dev_qrels_ev),
        "num_dev_evidence_qrels": sum(len(v) for v in dev_qrels_ev.values()),
        "avg_evidence_sentences_per_verifiable_claim": round(float(np.mean(ev_sent_counts)), 2),
        "avg_relevant_per_dev_query": round(float(np.mean(rel_counts_dev)), 3),
        "max_relevant_per_dev_query": int(np.max(rel_counts_dev)),
        "avg_dev_query_words": round(float(np.mean(dev_q_lens)), 2),
        "avg_lexical_overlap_all_300": round(float(np.mean(overlaps_all)), 4),
        "avg_lexical_overlap_verifiable_188": round(float(np.mean(overlaps_ev)), 4),
        "avg_lexical_overlap_nei_112": round(float(np.mean(overlaps_nei)), 4),
    }

    out_path = results_dir / "eda_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Official allenai/scifact EDA Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"Saved EDA summary to {out_path}")


if __name__ == "__main__":
    main()
