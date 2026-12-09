"""Automated error analysis comparing BM25, Dense, Hybrid, and Cross-Encoder Reranking."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.retrieval.bm25 import tokenize


def get_first_relevant_rank(
    doc_scores: Dict[str, float], rels: Dict[str, int]
) -> Tuple[int | None, str | None]:
    """Return 1-indexed rank of the highest-ranked relevant doc, or (None, None)."""
    ranked = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
    for rank, (did, _) in enumerate(ranked, start=1):
        if rels.get(did, 0) > 0:
            return rank, did
    return None, None


def lexical_overlap(query: str, doc_text: str) -> float:
    q_toks = set(tokenize(query))
    if not q_toks:
        return 0.0
    d_toks = set(tokenize(doc_text))
    return len(q_toks & d_toks) / len(q_toks)


def build_query_diagnostic_table(
    queries: Dict[str, str],
    corpus: Dict[str, Dict[str, str]],
    qrels: Dict[str, Dict[str, int]],
    runs: Dict[str, Dict[str, Dict[str, float]]],
    per_query_metrics: Dict[str, Dict[str, Dict[str, float]]],
) -> pd.DataFrame:
    """Create per-query diagnostic DataFrame across all key pipeline stages."""
    rows: List[Dict] = []
    for qid, qtext in queries.items():
        rels = qrels.get(qid, {})
        rel_ids = list(rels.keys())
        first_rel_doc = corpus.get(rel_ids[0], {"title": "", "text": ""}) if rel_ids else {"title": "", "text": ""}
        overlap = max(
            (
                lexical_overlap(qtext, f"{corpus[d]['title']} {corpus[d]['text']}")
                for d in rel_ids
                if d in corpus
            ),
            default=0.0,
        )

        row: Dict = {
            "qid": qid,
            "query": qtext,
            "num_relevant": len(rel_ids),
            "rel_doc_ids": ",".join(rel_ids),
            "rel_title_sample": first_rel_doc["title"],
            "query_len_words": len(qtext.split()),
            "lexical_overlap": round(overlap, 4),
        }
        for name, run in runs.items():
            rank, _ = get_first_relevant_rank(run.get(qid, {}), rels)
            row[f"rank_{name}"] = rank if rank is not None else 999
            row[f"ndcg10_{name}"] = round(
                per_query_metrics[name][qid].get("nDCG@10", 0.0), 4
            )
            row[f"recall10_{name}"] = round(
                per_query_metrics[name][qid].get("Recall@10", 0.0), 4
            )
        rows.append(row)
    return pd.DataFrame(rows)


def generate_error_analysis_report(
    diag_df: pd.DataFrame,
    corpus: Dict[str, Dict[str, str]],
    runs: Dict[str, Dict[str, Dict[str, float]]],
    stage_names: Dict[str, str],
    output_md: str | Path,
    top_examples: int = 6,
) -> str:
    """Generate a structured Markdown error analysis report."""
    bm25_k = stage_names["bm25"]
    dense_k = stage_names["dense"]
    hybrid_k = stage_names["hybrid"]
    rerank_k = stage_names["rerank"]

    total = len(diag_df)
    missed_100 = diag_df[diag_df[f"rank_{rerank_k}"] > 100]
    missed_10_found_100 = diag_df[
        (diag_df[f"rank_{rerank_k}"] > 10) & (diag_df[f"rank_{rerank_k}"] <= 100)
    ]
    top1_hits = diag_df[diag_df[f"rank_{rerank_k}"] == 1]
    top10_hits = diag_df[diag_df[f"rank_{rerank_k}"] <= 10]

    dense_beats_bm25 = diag_df.assign(
        diff=diag_df[f"ndcg10_{dense_k}"] - diag_df[f"ndcg10_{bm25_k}"]
    ).sort_values("diff", ascending=False)
    bm25_beats_dense = diag_df.assign(
        diff=diag_df[f"ndcg10_{bm25_k}"] - diag_df[f"ndcg10_{dense_k}"]
    ).sort_values("diff", ascending=False)
    rerank_helps = diag_df.assign(
        diff=diag_df[f"ndcg10_{rerank_k}"] - diag_df[f"ndcg10_{hybrid_k}"]
    ).sort_values("diff", ascending=False)
    rerank_hurts = diag_df.assign(
        diff=diag_df[f"ndcg10_{rerank_k}"] - diag_df[f"ndcg10_{hybrid_k}"]
    ).sort_values("diff", ascending=True)

    lines: List[str] = []
    lines.append("# Báo cáo Phân tích Lỗi (Error Analysis) — SciFact IR\n")
    lines.append(f"- **Tổng số truy vấn đánh giá (`test`):** {total}")
    lines.append(
        f"- **Hệ thống đầy đủ (`{rerank_k}`):** "
        f"Hit@1 = {len(top1_hits)}/{total} ({len(top1_hits)/total:.1%}), "
        f"Hit@10 = {len(top10_hits)}/{total} ({len(top10_hits)/total:.1%}), "
        f"Tìm thấy ở Top 11–100 = {len(missed_10_found_100)}/{total} ({len(missed_10_found_100)/total:.1%}), "
        f"Bỏ sót hoàn toàn (>100) = {len(missed_100)}/{total} ({len(missed_100)/total:.1%})\n"
    )

    # Compare lexical overlap of hits vs misses
    hit_overlap = top10_hits["lexical_overlap"].mean() if len(top10_hits) else 0.0
    miss_overlap = missed_100["lexical_overlap"].mean() if len(missed_100) else 0.0
    lines.append("## 1. Thống kê Tổng quan Theo Nhóm Kết quả\n")
    lines.append(
        f"- Tỷ lệ trùng lặp từ khóa trung bình (Query–Gold Abstract): "
        f"**Hit@10 = {hit_overlap:.3f}** vs **Missed (>100) = {miss_overlap:.3f}**."
    )
    lines.append(
        f"- Số truy vấn Dense vượt BM25 (nDCG@10): **{(dense_beats_bm25['diff'] > 1e-6).sum()}** | "
        f"BM25 vượt Dense: **{(bm25_beats_dense['diff'] > 1e-6).sum()}**."
    )
    lines.append(
        f"- Số truy vấn Cross-Encoder cải thiện so với Hybrid: **{(rerank_helps['diff'] > 1e-6).sum()}** | "
        f"Bị suy giảm (Regression): **{(rerank_hurts['diff'] < -1e-6).sum()}**.\n"
    )

    def _format_case(row: pd.Series, include_top1_pred: bool = True) -> List[str]:
        qid = row["qid"]
        out = [
            f"### Query `{qid}`: \"{row['query']}\"",
            f"- **Gold Doc:** `{row['rel_doc_ids']}` — *{row['rel_title_sample']}* (Lexical overlap: `{row['lexical_overlap']:.2f}`)",
            f"- **First-Relevant Rank:** BM25=`{row[f'rank_{bm25_k}']}` | Dense=`{row[f'rank_{dense_k}']}` | Hybrid=`{row[f'rank_{hybrid_k}']}` | Rerank=`{row[f'rank_{rerank_k}']}`",
            f"- **nDCG@10:** BM25=`{row[f'ndcg10_{bm25_k}']:.3f}` | Dense=`{row[f'ndcg10_{dense_k}']:.3f}` | Hybrid=`{row[f'ndcg10_{hybrid_k}']:.3f}` | Rerank=`{row[f'ndcg10_{rerank_k}']:.3f}`",
        ]
        if include_top1_pred:
            top_pred = sorted(
                runs[rerank_k].get(qid, {}).items(), key=lambda x: x[1], reverse=True
            )
            if top_pred:
                pred_id, pred_score = top_pred[0]
                pred_title = corpus.get(pred_id, {}).get("title", "")
                out.append(
                    f"- **Top-1 dự đoán (`{rerank_k}`):** `{pred_id}` (score={pred_score:.4f}) — *{pred_title}*"
                )
        out.append("")
        return out

    lines.append("## 2. Trường hợp Bỏ sót Hoàn toàn (Không nằm trong Top-100)\n")
    for _, row in missed_100.head(top_examples).iterrows():
        lines.extend(_format_case(row))

    lines.append("## 3. Trường hợp Tìm thấy ở Stage 1 nhưng Xếp hạng thấp (Rank 11–100)\n")
    for _, row in missed_10_found_100.sort_values(f"rank_{rerank_k}").head(top_examples).iterrows():
        lines.extend(_format_case(row))

    lines.append("## 4. Dense Vượt trội so với BM25 (Đóng góp của Ngữ nghĩa / Paraphrase)\n")
    for _, row in dense_beats_bm25[dense_beats_bm25["diff"] > 0.1].head(top_examples).iterrows():
        lines.extend(_format_case(row, include_top1_pred=False))

    lines.append("## 5. BM25 Vượt trội so với Dense (Đóng góp của Khớp Từ khóa / Thực thể Y sinh)\n")
    for _, row in bm25_beats_dense[bm25_beats_dense["diff"] > 0.1].head(top_examples).iterrows():
        lines.extend(_format_case(row, include_top1_pred=False))

    lines.append("## 6. Cross-Encoder Cải thiện Mạnh so với Hybrid\n")
    for _, row in rerank_helps[rerank_helps["diff"] > 0.05].head(top_examples).iterrows():
        lines.extend(_format_case(row))

    lines.append("## 7. Cross-Encoder Gây Suy giảm (Reranker Regressions)\n")
    for _, row in rerank_hurts[rerank_hurts["diff"] < -0.05].head(top_examples).iterrows():
        lines.extend(_format_case(row))

    report = "\n".join(lines)
    out_path = Path(output_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    return report
