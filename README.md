# Scientific Document Retrieval on `allenai/scifact` (IT5411)

Hệ thống truy vấn tài liệu khoa học sử dụng **1 pipeline thống nhất 3 tầng** (`Okapi BM25` + `Qwen/Qwen3-Embedding-0.6B` → `Hybrid Fusion` → `Qwen/Qwen3-Reranker-0.6B` cho tầng Abstract và tầng Câu bằng chứng) trên **3 bộ dữ liệu khoa học chuẩn nguyên bản**: **[allenai/scifact](https://huggingface.co/datasets/allenai/scifact)** (`5,183` abstracts, `809` train / `300` dev / `1,109` full + `5-Fold CV`, nhãn `SUPPORT / CONTRADICT / NEI`, `evidence_sentences`), **BEIR `NFCorpus`** (`3,633` docs / `323` queries, nhãn đa mức `0/1/2`) và **BEIR `SCIDOCS`** (`25,657` docs / `1,000` queries).

Hệ thống được đánh giá toàn diện theo 5 trục: **Abstract Retrieval (EN→EN)**, **Phân rã `SUPPORT / CONTRADICT / NEI` & Error Taxonomy**, **Sentence-Level Evidence Retrieval (2 tầng)**, **Tổng quát hóa Đa-Dataset BEIR (`SciFact-Full`, `5-Fold CV`, `NFCorpus`, `SCIDOCS`)**, và **Cross-lingual Tiếng Việt → Tiếng Anh (Direct vs Curated VI)**.

Hỗ trợ chạy demo trực tiếp trên **Google Colab (T4 GPU)** và **Kaggle Notebook (T4/P100 GPU)**.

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
│   ├── data/                          # loader.py (allenai/scifact), beir_loader.py (NFCorpus, SCIDOCS), translate_vi.py
│   ├── retrieval/                     # bm25.py, dense.py, hybrid.py, sentence_retriever.py
│   ├── reranking/                     # cross_encoder.py (Qwen3-Reranker & BGE baseline)
│   ├── evaluation/                    # metrics.py (nDCG@k, P@k, R@k, MRR, MAP, Significance), error_analysis.py
│   ├── qa/                            # answerer.py (trích xuất câu bằng chứng)
│   └── pipeline.py                    # Pipeline thống nhất 3 tầng (Stage 1 + 2 + 3)
├── scripts/
│   ├── 01_download_data.py            # Tải allenai/scifact gốc & EDA đầy đủ
│   ├── 02_build_indexes.py            # Xây dựng & cache BM25 + FAISS indexes
│   ├── 03_run_experiments.py          # Thực nghiệm chính EN->EN, ablation & significance test
│   ├── 04_error_analysis.py           # Phân tích lỗi tự động & vẽ fig1–fig5
│   ├── 05_eval_vietnamese.py          # Truy vấn chéo ngôn ngữ Tiếng Việt -> Tiếng Anh (fig6)
│   ├── 07_eval_allenai_breakdown.py   # Phân rã All 300 vs Evidence 188 vs SUPPORT/CONTRADICT/NEI (fig9)
│   ├── 08_sentence_retrieval.py       # Truy xuất mức câu bằng chứng 2 tầng (fig10)
│   ├── 09_eval_multidataset.py        # Đa-Dataset BEIR (NFCorpus, SCIDOCS, SciFact-Full, 5-Fold CV) (fig11)
│   ├── 10_translate_test_vi.py        # Đối chứng VI, Curated VI & Error Taxonomy (fig12)
│   └── query_cli.py                   # Truy vấn trực tiếp EN/VI (dùng được trong cell Colab/Kaggle)
├── docs/
│   └── BAO_CAO_IT5411_SCIFACT.md      # Báo cáo học thuật IT5411 hoàn chỉnh
├── notebooks/
│   └── SciFact_IR_Colab_Demo.ipynb    # Notebook demo trọn gói trên Google Colab & Kaggle
├── PLAN_TEAM.md                       # Tổng kết kết quả & phân công 4 thành viên Nhóm 13
└── results/                           # Bảng kết quả (.csv), run files (.json), biểu đồ (.png), error_taxonomy.md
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

## Chạy Demo trên Google Colab / Kaggle (GPU T4 / P100)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/minhducht239/IR_Scifact/blob/main/notebooks/SciFact_IR_Colab_Demo.ipynb)

1. **Google Colab:** Nhấn **Open In Colab** ở trên và chọn **Runtime → Change runtime type → T4 GPU**.
2. **Kaggle Notebook:** Tạo notebook mới với **Accelerator: GPU T4 x2** (hoặc **P100**), bật **Internet: On** và nhập file `notebooks/SciFact_IR_Colab_Demo.ipynb`.
3. Chạy lần lượt các cell để tự động clone repo, cài `requirements.txt`, tải `allenai/scifact`, dựng chỉ mục BM25 + FAISS và chạy trực tiếp demo truy vấn EN / VI kèm trích xuất câu bằng chứng Stage 3.
