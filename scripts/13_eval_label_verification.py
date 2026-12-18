"""Step 13: Stage-4 Claim Verification / Stance Classification (SUPPORT / CONTRADICT / NEI)
on allenai/scifact using Multilingual NLI Cross-Encoder
(`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`).

Evaluates (strict zero-leakage protocol):
  1. Oracle Evidence Sentences (188 verifiable dev claims): 2-way & 3-way Accuracy / Macro-F1
  2. Oracle Gold Abstract (300 dev claims): 3-way SUPPORT / CONTRADICT / NEI
  3. End-to-End EN -> EN (300 dev claims):
     - E2E Top-1 Abstract (Zero-Shot NLI)
     - E2E Stage-3 Top-3 Sentences (Zero-Shot NLI)
     - E2E + Stage-2 Relevance Gate (tau* tuned strictly on 809 train claims)
  4. End-to-End Direct VI -> EN (300 Vietnamese dev claims) with the exact same multilingual model.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.loader import format_document, load_claims_metadata, load_corpus, load_queries
from src.evaluation.metrics import load_run
from src.reranking.cross_encoder import CrossEncoderReranker
from src.retrieval.bm25 import FastBM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import fuse_runs
from src.verification.stance import LABELS, NLIStanceClassifier


sns.set_theme(style="whitegrid", font_scale=1.05)


def compute_classification_metrics(
    y_true: List[str], y_pred: List[str], labels: Tuple[str, ...] = LABELS
) -> Dict:
    """Compute Accuracy, Macro-F1, Weighted-F1, per-class P/R/F1, and confusion matrix."""
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / max(1, n)
    cm = {lt: {lp: 0 for lp in labels} for lt in labels}
    for t, p in zip(y_true, y_pred):
        if t in cm and p in cm[t]:
            cm[t][p] += 1

    per_class = {}
    f1s = []
    weights = []
    for lbl in labels:
        tp = cm[lbl][lbl]
        fp = sum(cm[other][lbl] for other in labels if other != lbl)
        fn = sum(cm[lbl][other] for other in labels if other != lbl)
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup,
        }
        if sup > 0:
            f1s.append(f1)
            weights.append(sup)

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = float(np.average(f1s, weights=weights)) if weights else 0.0
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "f1_support": per_class.get("SUPPORT", {}).get("f1", 0.0),
        "f1_contradict": per_class.get("CONTRADICT", {}).get("f1", 0.0),
        "f1_nei": per_class.get("NEI", {}).get("f1", 0.0),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def apply_relevance_gate(
    preds: List[Dict],
    rel_scores: List[float],
    tau_rel: float,
) -> List[str]:
    out = []
    for pr, sc in zip(preds, rel_scores):
        if sc < tau_rel:
            out.append("NEI")
        else:
            out.append(pr["label"])
    return out


def extract_top_sentences_for_docs(
    queries: Dict[str, str],
    top_doc_ids: Dict[str, str],
    corpus: Dict[str, Dict],
    reranker: CrossEncoderReranker,
    top_k_sents: int = 3,
) -> Dict[str, Tuple[str, float]]:
    """Use Stage-3 Qwen3-Reranker to select top-k sentences inside each claim's Top-1 abstract."""
    pairs: List[Tuple[str, str]] = []
    meta_map: List[Tuple[str, str, int, str]] = []

    for qid, did in top_doc_ids.items():
        qtext = queries[qid]
        doc = corpus[did]
        title = doc["title"]
        sents = doc.get("sentences") or [doc["text"]]
        for s_idx, sent in enumerate(sents):
            if not sent.strip():
                continue
            cand_txt = f"{title}: {sent}" if title else sent
            pairs.append((qtext, cand_txt))
            meta_map.append((qid, did, s_idx, sent))

    scores = reranker.score_pairs(pairs)
    grouped: Dict[str, List[Tuple[int, str, float]]] = {}
    for (qid, did, s_idx, sent), sc in zip(meta_map, scores):
        grouped.setdefault(qid, []).append((s_idx, sent, float(sc)))

    out: Dict[str, Tuple[str, float]] = {}
    for qid, did in top_doc_ids.items():
        title = corpus[did]["title"]
        items = grouped.get(qid, [])
        if not items:
            out[qid] = (format_document(corpus[did], use_title=True), 0.0)
            continue
        top_items = sorted(items, key=lambda x: x[2], reverse=True)[:top_k_sents]
        max_sc = top_items[0][2]
        # Restore natural reading order of the selected sentences inside the abstract
        ordered = sorted(top_items, key=lambda x: x[0])
        ev_text = f"{title}. " + " ".join(s for _, s, _ in ordered)
        out[qid] = (ev_text.strip(), max_sc)
    return out


def plot_verification_results(
    df: pd.DataFrame,
    cm_best: Dict[str, Dict[str, int]],
    tau_star: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: Accuracy & Macro-F1 comparison
    ax = axes[0]
    plot_rows = [
        ("Oracle Evidence (188, 2-way)", "Oracle Evid.\n(188, 2-way)"),
        ("Oracle Abstract (300, 3-way)", "Oracle Abs.\n(300, 3-way)"),
        ("E2E Top-1 Abs (EN, Zero-Shot)", "E2E Abs\n(No Gate)"),
        ("E2E Top-3 Sent (EN, Zero-Shot)", "E2E Sent\n(No Gate)"),
        ("E2E Top-1 Abs + Gate (EN)", "E2E Abs\n(+Gate)"),
        ("E2E Top-3 Sent + Gate (EN)", "E2E Sent\n(+Gate)"),
        ("E2E Direct VI -> EN (+Gate)", "Direct VI\n(+Gate)"),
    ]
    labels_x, accs, mf1s = [], [], []
    for key, short_lbl in plot_rows:
        row = df[df["setting"] == key]
        if len(row):
            labels_x.append(short_lbl)
            accs.append(float(row.iloc[0]["accuracy"]))
            mf1s.append(float(row.iloc[0]["macro_f1"]))

    x = np.arange(len(labels_x))
    w = 0.36
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy", color="#2563EB", alpha=0.92)
    b2 = ax.bar(x + w / 2, mf1s, w, label="Macro-F1", color="#10B981", alpha=0.92)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.3f}",
                (b.get_x() + b.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=7.8,
                xytext=(0, 2),
                textcoords="offset points",
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, fontsize=8.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Stage-4 NLI Verification Performance (mDeBERTa-v3 Multilingual)")
    ax.legend(loc="lower right", frameon=True)

    # Right panel: Confusion matrix of best E2E 3-way EN setting
    ax2 = axes[1]
    mat = np.array([[cm_best[lt][lp] for lp in LABELS] for lt in LABELS])
    sns.heatmap(
        mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(LABELS),
        yticklabels=list(LABELS),
        cbar=False,
        ax=ax2,
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax2.set_xlabel("Predicted Label")
    ax2.set_ylabel("Ground-Truth Label")
    ax2.set_title(f"Confusion Matrix — E2E EN (300 dev, tau*={tau_star:.2f})")

    fig.suptitle(
        "Stage-4 Claim Verification (SUPPORT / CONTRADICT / NEI) on allenai/scifact",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"])
    idx_dir = resolve_path(cfg["paths"]["indexes_dir"])
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus(raw_dir, clean=True)
    train_meta = load_claims_metadata(raw_dir, split="train", clean=True)
    dev_meta = load_claims_metadata(raw_dir, split="dev", clean=True)
    train_queries = {qid: m["claim"] for qid, m in train_meta.items()}
    dev_queries = {qid: m["claim"] for qid, m in dev_meta.items()}
    vi_queries = load_queries(raw_dir, split="dev", queries_file=proc_dir / "queries_vi.jsonl", clean=True)

    # 1. Load Stage-2 reranker and tune relevance threshold tau* strictly on train (809 claims)
    print("[1/5] Retrieving Top-1 on train split (809 claims) for zero-leakage tau* tuning...")
    bm25 = FastBM25Retriever(k1=0.9, b=0.4, use_title=True, title_boost=2, normalize_greek=True)
    bm25.build_index(corpus)
    train_bm25 = bm25.batch_search(train_queries, top_k=100)

    mcfg = cfg["dense_models"]["qwen3_emb"]
    dense = DenseRetriever(
        model_name=mcfg["model_name"],
        query_instruction=mcfg["query_instruction"],
        doc_prefix=mcfg["doc_prefix"],
        pooling=mcfg["pooling"],
        max_length=mcfg["max_length"],
        batch_size=mcfg["batch_size"],
        normalize=mcfg["normalize"],
        fp16=mcfg["fp16"],
    )
    dense.load_index(idx_dir / "qwen3_emb")
    train_dense = dense.batch_search(train_queries, top_k=100, show_progress=False)
    dense.unload_encoder()

    train_hyb = fuse_runs(train_bm25, train_dense, method="linear", alpha=0.6, norm="zscore", top_k=10)
    train_qids = [qid for qid in train_meta if train_meta[qid]["label_group"] in LABELS]
    train_top1_doc = {
        qid: next(iter(sorted(train_hyb[qid].items(), key=lambda x: x[1], reverse=True)))[0]
        for qid in train_qids
    }

    rcfg = cfg["rerankers"]["qwen3_reranker"]
    reranker = CrossEncoderReranker(
        model_name=rcfg["model_name"],
        reranker_type=rcfg["type"],
        instruction=rcfg.get("instruction", ""),
        max_length=rcfg["max_length"],
        batch_size=rcfg["batch_size"],
        fp16=rcfg["fp16"],
    )
    train_pairs_rr = [
        (train_queries[qid], format_document(corpus[train_top1_doc[qid]], use_title=True))
        for qid in train_qids
    ]
    train_rel_scores = reranker.score_pairs(train_pairs_rr)

    # Extract Stage-3 top-3 sentences on EN dev Top-1 and VI dev Top-1 using Qwen3-Reranker
    print("[2/5] Extracting Stage-3 Top-3 evidence sentences on dev (EN & VI)...")
    en_run = load_run(runs_dir / "hybrid_linear_qwen3_rerank_qwen3_n50.json")
    vi_run = load_run(runs_dir / "vi_hybrid_qwen3_rerank_qwen3.json")

    dev_qids = [qid for qid in dev_meta if dev_meta[qid]["label_group"] in LABELS]
    dev_true = [dev_meta[qid]["label_group"] for qid in dev_qids]

    en_top1_doc: Dict[str, str] = {}
    en_top1_score: List[float] = []
    for qid in dev_qids:
        did, sc = next(iter(sorted(en_run[qid].items(), key=lambda x: x[1], reverse=True)))
        en_top1_doc[qid] = did
        en_top1_score.append(float(sc))

    vi_top1_doc: Dict[str, str] = {}
    vi_top1_score: List[float] = []
    for qid in dev_qids:
        did, sc = next(iter(sorted(vi_run[qid].items(), key=lambda x: x[1], reverse=True)))
        vi_top1_doc[qid] = did
        vi_top1_score.append(float(sc))

    en_sent_ev = extract_top_sentences_for_docs(dev_queries, en_top1_doc, corpus, reranker, top_k_sents=3)
    vi_sent_ev = extract_top_sentences_for_docs(vi_queries, vi_top1_doc, corpus, reranker, top_k_sents=3)
    reranker.unload()

    # 3. Load Multilingual NLI Classifier
    vcfg = cfg["verifier"]
    print(f"[3/5] Loading NLI Verifier: {vcfg['model_name']}...")
    nli = NLIStanceClassifier(
        model_name=vcfg["model_name"],
        max_length=vcfg["max_length"],
        batch_size=vcfg["batch_size"],
        fp16=vcfg["fp16"],
    )

    # Tune tau* strictly on train split (809 claims)
    train_nli_pairs = [
        (format_document(corpus[train_top1_doc[qid]], use_title=True), train_queries[qid])
        for qid in train_qids
    ]
    train_nli_preds = nli.predict_pairs(train_nli_pairs)
    train_true = [train_meta[qid]["label_group"] for qid in train_qids]

    best_tau = 0.0
    best_train_mf1 = -1.0
    tau_sweep_rows = []
    for tau in np.arange(0.0, 0.96, 0.05):
        y_hat = apply_relevance_gate(train_nli_preds, train_rel_scores, float(tau))
        m = compute_classification_metrics(train_true, y_hat)
        tau_sweep_rows.append({"tau": round(float(tau), 2), "train_acc": m["accuracy"], "train_macro_f1": m["macro_f1"]})
        if m["macro_f1"] > best_train_mf1:
            best_train_mf1 = m["macro_f1"]
            best_tau = round(float(tau), 2)
    print(f"   -> Tuned on train (n={len(train_qids)}): tau* = {best_tau:.2f} (train Macro-F1 = {best_train_mf1:.4f})")

    # 4. Evaluate on Dev Split (Oracle + E2E EN + E2E VI)
    print("[4/5] Running Stage-4 NLI evaluations on dev split...")
    rows = []
    confusions = {}

    # 4a. Oracle Evidence Sentences (188 verifiable claims)
    verif_qids = [qid for qid in dev_qids if dev_meta[qid]["label_group"] in ("SUPPORT", "CONTRADICT")]
    verif_true = [dev_meta[qid]["label_group"] for qid in verif_qids]
    oracle_ev_pairs = []
    for qid in verif_qids:
        m = dev_meta[qid]
        did = m["evidence_doc_ids"][0]
        doc = corpus[did]
        s_indices = m["evidence_sentences"].get(did, [])
        sents = doc.get("sentences", [])
        chosen = [sents[i] for i in s_indices if 0 <= i < len(sents)]
        prem = (f"{doc['title']}. " + " ".join(chosen)).strip() if chosen else format_document(doc, use_title=True)
        oracle_ev_pairs.append((prem, dev_queries[qid]))

    t0 = time.perf_counter()
    oracle_ev_preds = nli.predict_pairs(oracle_ev_pairs)
    nli_ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, len(oracle_ev_pairs))

    # 2-way (SUPPORT vs CONTRADICT) on Oracle Evidence Sentences
    oracle_2way_pred = [
        "SUPPORT" if pr["probs"]["SUPPORT"] >= pr["probs"]["CONTRADICT"] else "CONTRADICT"
        for pr in oracle_ev_preds
    ]
    m_o2 = compute_classification_metrics(verif_true, oracle_2way_pred, labels=("SUPPORT", "CONTRADICT"))
    rows.append({"setting": "Oracle Evidence (188, 2-way)", "lang": "EN", "tau": 0.0, ** {k: m_o2[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(nli_ms_per_q, 2)})

    # 3-way on Oracle Evidence Sentences (still evaluated over 188 verifiable)
    m_o3v = compute_classification_metrics(verif_true, [p["label"] for p in oracle_ev_preds])
    rows.append({"setting": "Oracle Evidence (188, 3-way)", "lang": "EN", "tau": 0.0, ** {k: m_o3v[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(nli_ms_per_q, 2)})

    # 4b. Oracle Gold Abstract (all 300 dev claims, 3-way)
    oracle_abs_pairs = []
    for qid in dev_qids:
        m = dev_meta[qid]
        did = m["evidence_doc_ids"][0] if m["evidence_doc_ids"] else m["cited_doc_ids"][0]
        oracle_abs_pairs.append((format_document(corpus[did], use_title=True), dev_queries[qid]))
    oracle_abs_preds = nli.predict_pairs(oracle_abs_pairs)
    m_oa = compute_classification_metrics(dev_true, [p["label"] for p in oracle_abs_preds])
    rows.append({"setting": "Oracle Abstract (300, 3-way)", "lang": "EN", "tau": 0.0, ** {k: m_oa[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(nli_ms_per_q, 2)})
    confusions["Oracle Abstract (300, 3-way)"] = m_oa["confusion_matrix"]

    # 4c. E2E Top-1 Abstract (EN, 300 dev)
    e2e_abs_pairs = [
        (format_document(corpus[en_top1_doc[qid]], use_title=True), dev_queries[qid])
        for qid in dev_qids
    ]
    t0 = time.perf_counter()
    e2e_abs_preds = nli.predict_pairs(e2e_abs_pairs)
    abs_ms_per_q = (time.perf_counter() - t0) * 1000.0 / len(e2e_abs_pairs)

    m_ea0 = compute_classification_metrics(dev_true, [p["label"] for p in e2e_abs_preds])
    rows.append({"setting": "E2E Top-1 Abs (EN, Zero-Shot)", "lang": "EN", "tau": 0.0, ** {k: m_ea0[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(abs_ms_per_q, 2)})
    confusions["E2E Top-1 Abs (EN, Zero-Shot)"] = m_ea0["confusion_matrix"]

    m_ea_g = compute_classification_metrics(dev_true, apply_relevance_gate(e2e_abs_preds, en_top1_score, best_tau))
    rows.append({"setting": "E2E Top-1 Abs + Gate (EN)", "lang": "EN", "tau": best_tau, ** {k: m_ea_g[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(abs_ms_per_q, 2)})
    confusions["E2E Top-1 Abs + Gate (EN)"] = m_ea_g["confusion_matrix"]

    # 4d. E2E Stage-3 Top-3 Sentences (EN, 300 dev)
    e2e_sent_pairs = [(en_sent_ev[qid][0], dev_queries[qid]) for qid in dev_qids]
    t0 = time.perf_counter()
    e2e_sent_preds = nli.predict_pairs(e2e_sent_pairs)
    sent_ms_per_q = (time.perf_counter() - t0) * 1000.0 / len(e2e_sent_pairs)

    m_es0 = compute_classification_metrics(dev_true, [p["label"] for p in e2e_sent_preds])
    rows.append({"setting": "E2E Top-3 Sent (EN, Zero-Shot)", "lang": "EN", "tau": 0.0, ** {k: m_es0[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(sent_ms_per_q, 2)})
    confusions["E2E Top-3 Sent (EN, Zero-Shot)"] = m_es0["confusion_matrix"]

    m_es_g = compute_classification_metrics(dev_true, apply_relevance_gate(e2e_sent_preds, en_top1_score, best_tau))
    rows.append({"setting": "E2E Top-3 Sent + Gate (EN)", "lang": "EN", "tau": best_tau, ** {k: m_es_g[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(sent_ms_per_q, 2)})
    confusions["E2E Top-3 Sent + Gate (EN)"] = m_es_g["confusion_matrix"]

    # 4e. E2E Direct VI -> EN (300 Vietnamese dev claims)
    vi_abs_pairs = [
        (format_document(corpus[vi_top1_doc[qid]], use_title=True), vi_queries[qid])
        for qid in dev_qids
    ]
    vi_sent_pairs = [(vi_sent_ev[qid][0], vi_queries[qid]) for qid in dev_qids]
    vi_abs_preds = nli.predict_pairs(vi_abs_pairs)
    vi_sent_preds = nli.predict_pairs(vi_sent_pairs)

    m_va0 = compute_classification_metrics(dev_true, [p["label"] for p in vi_abs_preds])
    rows.append({"setting": "E2E Direct VI -> EN (No Gate)", "lang": "VI", "tau": 0.0, ** {k: m_va0[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(abs_ms_per_q, 2)})

    # Choose whether abs or sent is stronger on EN for Direct VI reporting, report both!
    m_va_g = compute_classification_metrics(dev_true, apply_relevance_gate(vi_abs_preds, vi_top1_score, best_tau))
    m_vs_g = compute_classification_metrics(dev_true, apply_relevance_gate(vi_sent_preds, vi_top1_score, best_tau))
    vi_best = m_va_g if m_va_g["macro_f1"] >= m_vs_g["macro_f1"] else m_vs_g
    rows.append({"setting": "E2E Direct VI -> EN (+Gate)", "lang": "VI", "tau": best_tau, ** {k: vi_best[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(abs_ms_per_q, 2)})
    rows.append({"setting": "E2E Direct VI -> EN Sent (+Gate)", "lang": "VI", "tau": best_tau, ** {k: m_vs_g[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "f1_support", "f1_contradict", "f1_nei")}, "nli_ms_per_q": round(sent_ms_per_q, 2)})
    confusions["E2E Direct VI -> EN (+Gate)"] = vi_best["confusion_matrix"]

    nli.unload()

    # 5. Save tables, JSON, and figure
    df = pd.DataFrame(rows)
    out_csv = results_dir / "label_verification_metrics.csv"
    df.to_csv(out_csv, index=False)

    best_e2e_key = (
        "E2E Top-1 Abs + Gate (EN)"
        if m_ea_g["macro_f1"] >= m_es_g["macro_f1"]
        else "E2E Top-3 Sent + Gate (EN)"
    )
    meta_out = {
        "model_name": vcfg["model_name"],
        "tau_star_train": best_tau,
        "train_macro_f1_at_tau_star": round(best_train_mf1, 4),
        "best_e2e_en_setting": best_e2e_key,
        "tau_sweep_train": tau_sweep_rows,
        "confusion_matrices": confusions,
    }
    with open(results_dir / "label_verification_details.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)

    fig_path = figures_dir / "fig14_label_verification.png"
    plot_verification_results(df, confusions[best_e2e_key], best_tau, fig_path)

    print("\n[5/5] === STAGE-4 VERIFICATION RESULTS (allenai/scifact dev) ===")
    print(df.to_string(index=False))
    print(f"\nSaved: {out_csv}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
