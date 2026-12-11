# Scientific Document Retrieval on `allenai/scifact` (IT5411)

Hệ thống truy vấn tài liệu khoa học trên bộ dữ liệu chính chủ **[allenai/scifact](https://huggingface.co/datasets/allenai/scifact)** (`5,183` abstracts tách câu chuẩn, `809` train / `300` labeled dev claims kèm `cited_doc_ids`, `evidence`, nhãn `SUPPORT / CONTRADICT / NEI` và `evidence_sentences`) — kết hợp **BM25 (`FastBM25` + RM3 PRF)**, **Dense Text Embedding (`Qwen3-Embedding-0.6B`, `multilingual-e5-base` Zero-Shot & In-Domain Fine-Tuned)**, **Hybrid Search (RRF & Linear Score Fusion)** và **Cross-Encoder Reranking (`Qwen3-Reranker-0.6B`, `BAAI/bge-reranker-v2-m3`, `BAAI/bge-reranker-base`)**.

Hệ thống được đánh giá toàn diện theo 6 trục: **Abstract Retrieval (EN→EN)**, **Sentence-Level Evidence Retrieval (2 tầng)**, **Corpus Scaling (`5.2K → 100K`) + FAISS ANN (`Flat / IVF-Flat / HNSW / IVF-PQ`)**, **Tổng quát hóa Đa-Dataset BEIR (`NFCorpus` nhãn 0/1/2, `SCIDOCS`, `SciFact-Full 1,109`, `5-Fold CV`)**, **Cross-lingual Tiếng Việt → Tiếng Anh (Direct vs Translate-Test vs Curated VI)**, và **Tối ưu Lõi IR + In-Domain Fine-Tuning**.

Hỗ trợ chạy đầy đủ cả **Local (Windows/Linux GPU)** lẫn **Google Colab (T4/L4/A100 GPU)**.

## Cấu trúc Dự án

```text
d:\IR_Scifact\
├── configs/config.yaml                # Cấu hình nguồn allenai/scifact, mô hình và siêu tham số
├── data/
│   ├── raw/allenai_scifact/           # Dữ liệu gốc allenai/scifact (corpus, claims_train/dev/test, 5-fold CV)
│   ├── processed/
│   │   ├── queries_vi.jsonl           # 300 dev claims dịch tiếng Việt (NLLB-200)
│   │   ├── queries_vi_curated.jsonl   # 60 dev claims tiếng Việt đã hiệu đính thuật ngữ y sinh
│   │   └── queries_vi_back_en.jsonl   # 300 claims dịch ngược VI -> EN cho Translate-Test
│   └── indexes/                       # Cache BM25, FAISS indexes & Fine-Tuned model (gitignored)
├── src/
│   ├── data/                          # loader.py (allenai/scifact), beir_loader.py, distractors.py, translate_vi.py
│   ├── retrieval/                     # bm25.py, prf.py (RM3), dense.py, hybrid.py, ann_index.py, sentence_retriever.py
│   ├── reranking/                     # cross_encoder.py (BGE, bge-v2-m3 & Qwen3-Reranker)
│   ├── evaluation/                    # metrics.py (nDCG@k, P@k, R@k, MRR, MAP, Significance), error_analysis.py
│   ├── qa/                            # answerer.py (trích xuất câu bằng chứng)
│   └── pipeline.py                    # Pipeline thống nhất (Stage 1 + 2 + 3)
├── scripts/
│   ├── 01_download_data.py            # Tải allenai/scifact gốc & EDA đầy đủ
│   ├── 02_build_indexes.py            # Xây dựng & cache BM25 + FAISS indexes
│   ├── 03_run_experiments.py          # Thực nghiệm chính EN->EN, ablation & significance test
│   ├── 04_error_analysis.py           # Phân tích lỗi tự động & vẽ fig1–fig5
│   ├── 05_eval_vietnamese.py          # Truy vấn chéo ngôn ngữ Tiếng Việt -> Tiếng Anh (fig6)
│   ├── 06_corpus_scaling.py           # Mở rộng corpus 5.2K -> 100K & FAISS Exact vs ANN (fig7–fig8)
│   ├── 07_eval_allenai_breakdown.py   # Phân rã All 300 vs Evidence 188 vs SUPPORT/CONTRADICT/NEI (fig9)
│   ├── 08_sentence_retrieval.py       # Truy xuất mức câu bằng chứng 2 tầng (fig10)
│   ├── 09_eval_multidataset.py        # Đa-Dataset BEIR (NFCorpus, SCIDOCS, SciFact-Full, 5-Fold CV) (fig11)
│   ├── 10_translate_test_vi.py        # Translate-Test VI, Curated VI & Error Taxonomy (fig12)
│   ├── 11_optimization_ablations.py   # BM25+PRF, bge-v2-m3, Score Blending & In-Domain Fine-Tuning (fig13)
│   └── query_cli.py                   # CLI truy vấn tương tác EN/VI trực tiếp trong terminal
├── notebooks/
│   └── SciFact_IR_Colab_Demo.ipynb    # Notebook chạy trọn gói trên Google Colab & Local
├── PLAN_TEAM.md                       # Tổng kết toàn bộ kết quả & phân công 4 thành viên Nhóm 13
└── results/                           # Bảng kết quả (.csv), run files (.json), 13 biểu đồ (.png), error_taxonomy.md
```

---

## Chạy Truy vấn Thực tế Nhanh (CLI)

```powershell
# Chế độ hỏi đáp tương tác EN/VI (load model 1 lần lên GPU):
.\.venv\Scripts\python.exe scripts/query_cli.py

# So sánh trực tiếp BM25 vs Hybrid + Qwen3-Reranker trên 1 câu bất kỳ:
.\.venv\Scripts\python.exe scripts/query_cli.py -q "Khả năng chuyển hóa tamoxifen của bệnh nhân ung thư vú ảnh hưởng đến kết quả điều trị." --compare --top-k 3
```

---

## Chạy trên Google Colab (GPU T4 / L4 / A100)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/minhducht239/IR_Scifact/blob/main/notebooks/SciFact_IR_Colab_Demo.ipynb)

1. Nhấn **Open In Colab** ở trên và chọn **Runtime → Change runtime type → T4 GPU**.
2. Chạy lần lượt các cell để clone repo, cài `requirements.txt` (giữ nguyên PyTorch CUDA của Colab), xem toàn bộ bảng số liệu + 13 biểu đồ, hoặc chạy lại từng script thực nghiệm (`01`–`11`) và minh họa truy vấn trực tiếp EN/VI.

*(Phụ lục tùy chọn: repo vẫn giữ sẵn `app/streamlit_app.py` và `run_demo.ps1` nếu cần minh họa giao diện sau khi hoàn thiện hệ thống truy vấn lõi.)*
