# Scientific Document Retrieval on `allenai/scifact` (IT5411)

Hệ thống truy vấn tài liệu khoa học trên bộ dữ liệu chính chủ **[allenai/scifact](https://huggingface.co/datasets/allenai/scifact)** (`5,183` abstracts tách câu chuẩn, `809` train / `300` labeled dev claims kèm `cited_doc_ids`, `evidence`, nhãn `SUPPORT / CONTRADICT / NEI` và `evidence_sentences`) — kết hợp **BM25 (Sparse)**, **Dense Text Embedding (`Qwen3-Embedding-0.6B`, `multilingual-e5-base`)**, **Hybrid Search (RRF & Score Fusion)** và **Cross-Encoder Reranking (`Qwen3-Reranker-0.6B`, `BAAI/bge-reranker-base`)**, kèm đánh giá chuẩn IR 2 tầng (**Abstract Retrieval → Sentence-level Evidence Retrieval**), mở rộng quy mô corpus (**5.2K → 100K**) + **FAISS ANN**, phân tích lỗi và truy vấn chéo ngôn ngữ **Tiếng Việt → Tiếng Anh**.

Hỗ trợ chạy đầy đủ cả **Local (Windows/Linux GPU)** lẫn **Google Colab (T4/L4/A100 GPU)**.

## Cấu trúc Dự án

```text
d:\IR_Scifact\
├── configs/config.yaml                # Cấu hình nguồn allenai/scifact, mô hình và siêu tham số
├── data/
│   ├── raw/allenai_scifact/           # Bộ dữ liệu gốc allenai/scifact (corpus, claims_train/dev/test, 5-fold CV)
│   ├── processed/queries_vi.jsonl     # Tập 300 dev claims dịch tiếng Việt (NLLB-200)
│   └── indexes/                       # Cache BM25 + FAISS indexes
├── src/
│   ├── data/                          # loader.py (allenai/scifact), distractors.py, translate_vi.py
│   ├── retrieval/                     # bm25.py (BM25 + FastBM25), dense.py, hybrid.py, ann_index.py, sentence_retriever.py
│   ├── reranking/                     # cross_encoder.py (BGE & Qwen3-Reranker)
│   ├── evaluation/                    # metrics.py (nDCG@k, P@k, R@k, MRR, MAP, Significance), error_analysis.py
│   ├── qa/                            # answerer.py (trích xuất câu bằng chứng)
│   └── pipeline.py                    # Pipeline thống nhất
├── scripts/
│   ├── 01_download_data.py            # Tải allenai/scifact gốc & EDA đầy đủ
│   ├── 02_build_indexes.py            # Xây dựng & cache BM25 + FAISS indexes
│   ├── 03_run_experiments.py          # Chạy thực nghiệm chính EN->EN, ablation & significance test
│   ├── 04_error_analysis.py           # Phân tích lỗi tự động & vẽ fig1–fig5
│   ├── 05_eval_vietnamese.py          # Đánh giá truy vấn Tiếng Việt -> Tiếng Anh (fig6)
│   ├── 06_corpus_scaling.py           # Mở rộng corpus 5.2K -> 100K & FAISS Exact vs ANN (fig7–fig8)
│   ├── 07_eval_allenai_breakdown.py   # Phân rã All 300 vs Evidence 188 vs SUPPORT/CONTRADICT/NEI (fig9)
│   └── 08_sentence_retrieval.py       # Truy xuất mức câu bằng chứng 2 tầng (fig10)
├── notebooks/
│   └── SciFact_IR_Colab_Demo.ipynb    # Notebook chạy thực nghiệm trọn gói trên Google Colab & Local
├── PLAN_TEAM.md                       # Kế hoạch mở rộng & phân công 4 thành viên Nhóm 13
└── results/                           # Bảng kết quả (.csv), run files (.json), 10 biểu đồ (.png), báo cáo lỗi (.md)
```

---

## Cách 1: Chạy trên Máy Local (Windows + GPU NVIDIA)

### 1. Kích hoạt môi trường ảo
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Chạy toàn bộ pipeline thực nghiệm
```powershell
python scripts/01_download_data.py
python scripts/02_build_indexes.py
python scripts/03_run_experiments.py
python scripts/04_error_analysis.py
python scripts/05_eval_vietnamese.py
python scripts/06_corpus_scaling.py
python scripts/07_eval_allenai_breakdown.py
python scripts/08_sentence_retrieval.py
```

---

## Cách 2: Chạy trên Google Colab (GPU T4 / L4 / A100)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/minhducht239/IR_Scifact/blob/main/notebooks/SciFact_IR_Colab_Demo.ipynb)

1. Nhấn nút **Open In Colab** ở trên (hoặc mở `https://colab.research.google.com/github/minhducht239/IR_Scifact/blob/main/notebooks/SciFact_IR_Colab_Demo.ipynb`).
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Chạy lần lượt các cell để clone repo, cài `requirements.txt` (giữ nguyên PyTorch CUDA có sẵn của Colab), chạy thực nghiệm và hiển thị toàn bộ bảng số liệu + 10 biểu đồ phân tích.

*(Phụ lục tùy chọn: repo vẫn giữ sẵn `app/streamlit_app.py` và `run_demo.ps1` nếu cần minh họa giao diện sau khi hoàn thiện hệ thống truy vấn lõi.)*
