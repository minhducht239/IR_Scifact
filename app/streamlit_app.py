"""Streamlit Web Application: SciFact Scientific Document Retrieval & Simple Q&A (EN & VI)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import SciFactSearchPipeline
from src.qa.answerer import (
    build_extractive_answer,
    extract_evidence_sentences,
    generate_llm_answer,
    highlight_keywords,
)


st.set_page_config(
    page_title="SciFact IR & Scientific Q&A",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource
def load_pipeline() -> SciFactSearchPipeline:
    return SciFactSearchPipeline()


SAMPLE_QUERIES_EN = [
    "0-dimensional biomaterials show inductive properties.",
    "40mg/day dosage of folic acid and 2mg/day dosage of vitamin B12 does not affect chronic kidney disease (CKD) progression.",
    "A breast cancer patient's capacity to metabolize tamoxifen influences treatment outcome.",
    "Vitamin D supplementation reduces the risk of acute respiratory tract infection.",
    "Deletion of the gene coding for T-cell receptor beta chain prevents autoimmune diabetes.",
]

SAMPLE_QUERIES_VI = [
    "Vật liệu sinh học 0 chiều thể hiện đặc tính cảm ứng.",
    "Khả năng chuyển hóa tamoxifen của bệnh nhân ung thư vú ảnh hưởng đến kết quả điều trị.",
    "Bổ sung vitamin D giúp giảm nguy cơ nhiễm trùng đường hô hấp cấp tính.",
    "Hút thuốc lá làm tăng nguy cơ mắc bệnh tim mạch và ung thư phổi.",
    "Béo phì và viêm mãn tính có liên quan đến tình trạng kháng insulin ở bệnh nhân tiểu đường type 2.",
]


def main() -> None:
    st.title("🔬 SciFact Scientific Document Retrieval & Q&A")
    st.caption(
        "Hệ thống truy xuất tài liệu khoa học đa giai đoạn (BM25 + Dense Embedding + Hybrid Fusion + Cross-Encoder Reranking) "
        "— Hỗ trợ truy vấn Tiếng Anh (EN→EN) và Tiếng Việt (VI→EN) trên 5,183 abstracts của SciFact."
    )

    pipeline = load_pipeline()

    # ---------------- Sidebar Controls ----------------
    with st.sidebar:
        st.header("⚙️ Cấu hình Hệ thống")
        lang = st.radio(
            "Ngôn ngữ truy vấn",
            options=["en", "vi"],
            format_func=lambda x: "🇬🇧 Tiếng Anh (EN → EN)" if x == "en" else "🇻🇳 Tiếng Việt (VI → EN)",
            horizontal=True,
        )

        mode = st.selectbox(
            "Chiến lược truy xuất",
            options=["hybrid_rerank", "hybrid", "dense_rerank", "dense", "bm25"],
            index=0 if lang == "en" else 2,
            format_func=lambda m: {
                "bm25": "1. BM25 (Từ khóa thuần)",
                "dense": "2. Dense Embedding (Ngữ nghĩa thuần)",
                "hybrid": "3. Hybrid Search (BM25 + Dense)",
                "dense_rerank": "4. Dense + Cross-Encoder (Khuyên dùng cho VI→EN)",
                "hybrid_rerank": "5. Hybrid + Cross-Encoder (Đầy đủ — Tốt nhất EN→EN)",
            }[m],
        )

        dense_key = st.selectbox(
            "Mô hình Embedding (Dense)",
            options=["qwen3_emb", "me5_base"],
            format_func=lambda k: {
                "qwen3_emb": "Qwen/Qwen3-Embedding-0.6B (EN & Đa ngôn ngữ)",
                "me5_base": "intfloat/multilingual-e5-base (Đa ngôn ngữ)",
            }[k],
            disabled=(mode == "bm25"),
        )

        reranker_key = st.selectbox(
            "Mô hình Cross-Encoder (Reranker)",
            options=["qwen3_reranker", "bge_base"],
            format_func=lambda k: {
                "qwen3_reranker": "Qwen/Qwen3-Reranker-0.6B (Chính xác cao, Đa ngôn ngữ)",
                "bge_base": "BAAI/bge-reranker-base (Nhanh, XLM-R Đa ngôn ngữ)",
            }[k],
            disabled=("rerank" not in mode),
        )

        fusion_method = st.radio(
            "Phương pháp gộp Hybrid",
            options=["rrf", "linear"],
            format_func=lambda x: "RRF (Reciprocal Rank Fusion)" if x == "rrf" else "Score Normalization (Min-Max)",
            disabled=("hybrid" not in mode),
        )

        rrf_k = st.slider("RRF k", 10, 100, 60, 10, disabled=(fusion_method != "rrf" or "hybrid" not in mode))
        alpha = st.slider("Trọng số Dense (α)", 0.1, 0.9, 0.6, 0.1, disabled=(fusion_method != "linear" or "hybrid" not in mode))
        rerank_top_n = st.slider("Số ứng viên đưa vào Reranker (Top-N)", 10, 100, 30, 10, disabled=("rerank" not in mode))
        top_k = st.slider("Số tài liệu hiển thị (Top-K)", 3, 15, 5, 1)

        st.divider()
        st.subheader("💬 Chế độ Hỏi đáp (Q&A)")
        qa_mode = st.radio(
            "Phương pháp tạo câu trả lời",
            options=["extractive", "llm"],
            format_func=lambda x: "Offline Extractive (Trích xuất câu bằng chứng)" if x == "extractive" else "Generative RAG (Tùy chọn API Key)",
        )
        llm_provider = "gemini"
        api_key = ""
        llm_model = "gemini-2.0-flash"
        if qa_mode == "llm":
            llm_provider = st.selectbox("Nhà cung cấp API", ["gemini", "openai"])
            llm_model = st.text_input(
                "Tên model",
                value="gemini-2.0-flash" if llm_provider == "gemini" else "gpt-4o-mini",
            )
            api_key = st.text_input("API Key", type="password")

    # ---------------- Main Tabs ----------------
    tab_search, tab_bench = st.tabs(["🔎 Tìm kiếm & Hỏi đáp", "📊 Kết quả Thực nghiệm & Biểu đồ"])

    with tab_search:
        samples = SAMPLE_QUERIES_EN if lang == "en" else SAMPLE_QUERIES_VI
        selected_sample = st.selectbox("Chọn nhanh câu truy vấn mẫu:", ["-- Tự nhập --"] + samples)

        default_q = "" if selected_sample == "-- Tự nhập --" else selected_sample
        query = st.text_area(
            "Nhập phát biểu khoa học / câu hỏi cần kiểm chứng:",
            value=default_q,
            height=80,
            placeholder="Ví dụ: Vitamin D supplementation reduces the risk of acute respiratory tract infection.",
        )

        col_btn1, col_btn2 = st.columns([1, 4])
        run_clicked = col_btn1.button("🚀 Tìm kiếm & Trả lời", type="primary", use_container_width=True)

        if run_clicked and query.strip():
            with st.spinner("Đang truy xuất tài liệu và xếp hạng..."):
                res = pipeline.search(
                    query=query.strip(),
                    mode=mode,
                    dense_key=dense_key,
                    reranker_key=reranker_key,
                    fusion_method=fusion_method,
                    rrf_k=rrf_k,
                    alpha=alpha,
                    candidate_pool=100,
                    rerank_top_n=rerank_top_n,
                    top_k=top_k,
                )

            # Latency & summary bar
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Chế độ", mode.upper())
            c2.metric("Stage 1 (ms)", f"{res['latency_stage1_ms']:.1f}")
            c3.metric("Rerank (ms)", f"{res['latency_rerank_ms']:.1f}")
            c4.metric("Tổng thời gian (ms)", f"{res['latency_total_ms']:.1f}")

            hits = res["hits"]
            if not hits:
                st.warning("Không tìm thấy tài liệu phù hợp.")
            else:
                # Q&A Box
                st.subheader("💡 Câu trả lời & Bằng chứng Khoa học")
                dense_for_ev = pipeline.get_dense(dense_key) if mode != "bm25" else None
                ev_sents = extract_evidence_sentences(
                    query.strip(), hits, dense_retriever=dense_for_ev, top_k_sentences=3
                )
                if qa_mode == "llm" and api_key.strip():
                    try:
                        with st.spinner("Đang tổng hợp câu trả lời từ LLM..."):
                            llm_ans = generate_llm_answer(
                                query.strip(),
                                hits,
                                api_key=api_key.strip(),
                                provider=llm_provider,
                                model_name=llm_model.strip(),
                                language=lang,
                            )
                        st.info(llm_ans)
                    except Exception as e:
                        st.error(f"Lỗi gọi API LLM ({e}). Hiển thị chế độ trích xuất offline:")
                        st.info(build_extractive_answer(query.strip(), ev_sents, language=lang))
                else:
                    st.info(build_extractive_answer(query.strip(), ev_sents, language=lang))

                # Ranked Abstracts
                st.subheader(f"📄 Top-{len(hits)} Scientific Abstracts")
                for h in hits:
                    delta = h["rank_delta"]
                    delta_badge = ""
                    if "rerank" in mode and h["stage1_rank"] is not None:
                        if delta > 0:
                            delta_badge = f" 🟢 ↑+{delta} (từ #{h['stage1_rank']})"
                        elif delta < 0:
                            delta_badge = f" 🔴 ↓{delta} (từ #{h['stage1_rank']})"
                        else:
                            delta_badge = f" ⚪ = (#{h['stage1_rank']})"

                    header = f"#{h['rank']} | Doc `{h['doc_id']}` — {h['title']}{delta_badge}"
                    with st.expander(header, expanded=(h["rank"] <= 2)):
                        sc_cols = st.columns(4)
                        sc_cols[0].markdown(f"**Final Score:** `{h['final_score']:.4f}`")
                        sc_cols[1].markdown(
                            f"**BM25:** `{h['bm25_score']:.2f}` (#{h['bm25_rank']})"
                            if h["bm25_score"] is not None
                            else "**BM25:** —"
                        )
                        sc_cols[2].markdown(
                            f"**Dense:** `{h['dense_score']:.4f}` (#{h['dense_rank']})"
                            if h["dense_score"] is not None
                            else "**Dense:** —"
                        )
                        sc_cols[3].markdown(
                            f"**Stage-1 Rank:** `#{h['stage1_rank']}`"
                            if h["stage1_rank"] is not None
                            else "**Stage-1 Rank:** —"
                        )
                        st.markdown(highlight_keywords(h["text"], query.strip()))

    with tab_bench:
        results_dir = PROJECT_ROOT / "results"
        figures_dir = results_dir / "figures"

        main_csv = results_dir / "metrics_summary.csv"
        vi_csv = results_dir / "vietnamese_metrics.csv"

        if main_csv.exists():
            st.subheader("Bảng Kết quả Thực nghiệm Chính (EN → EN, SciFact Test — 300 claims)")
            df_main = pd.read_csv(main_csv)
            st.dataframe(df_main.drop(columns=["save_key"], errors="ignore"), use_container_width=True)
        else:
            st.info("Chưa có kết quả thực nghiệm. Chạy `python scripts/03_run_experiments.py` để tạo bảng kết quả.")

        if vi_csv.exists():
            st.subheader("Bảng Kết quả Truy vấn Chéo Ngôn ngữ (VI → EN)")
            df_vi = pd.read_csv(vi_csv)
            st.dataframe(df_vi.drop(columns=["save_key"], errors="ignore"), use_container_width=True)

        if figures_dir.exists():
            figs = sorted(figures_dir.glob("*.png"))
            if figs:
                st.subheader("Biểu đồ Phân tích & Ablation")
                for i in range(0, len(figs), 2):
                    cols = st.columns(2)
                    for col, fig_path in zip(cols, figs[i : i + 2]):
                        col.image(str(fig_path), caption=fig_path.stem, use_container_width=True)


if __name__ == "__main__":
    main()
