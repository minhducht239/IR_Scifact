# Kế hoạch Mở rộng & Tổng kết Nhóm 13 — `allenai/scifact` IR (IT5411)

- **Học phần:** IT5411 — Hệ thống Truy xuất Thông tin (Information Retrieval)
- **GVHD:** PGS. TS. Lê Thanh Hương
- **Đề tài:** Scientific Document Retrieval on SciFact ([allenai/scifact](https://huggingface.co/datasets/allenai/scifact))
- **Repository:** https://github.com/minhducht239/IR_Scifact
- **Colab 1-click:** https://colab.research.google.com/github/minhducht239/IR_Scifact/blob/main/notebooks/SciFact_IR_Colab_Demo.ipynb

> **Trạng thái:** Đã hoàn tất **100% toàn bộ 4 trụ cột kỹ thuật IR lõi** (`scripts/01`–`11` + `query_cli.py`), đầy đủ bảng số liệu CSV, phân tích lỗi định lượng và **13 biểu đồ (`fig1`–`fig13`)** sẵn sàng cho báo cáo cuối kỳ & thuyết trình.

---

## 1. Bảng Tổng hợp Kết quả Nổi bật (toàn bộ dự án)

### 1.1. Abstract Retrieval trên `allenai/scifact` (`dev` — 300 claims)
| Chế độ | Cấu hình | All 300 (`cited`) nDCG@10 | Evidence 188 nDCG@10 | SUPPORT (124) | CONTRADICT (64) | NEI (112) | Recall@10 (All 300) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN → EN** | BM25 (default) | 0.6708 | 0.8146 | 0.8570 | 0.7324 | 0.4348 | 0.7928 |
| **EN → EN** | BM25 (+Greek Norm) | 0.6722 | 0.8152 | 0.8574 | 0.7335 | 0.4376 | 0.7928 |
| **EN → EN** | Dense (`multilingual-e5-base`, Zero-Shot) | 0.6939 | 0.8360 | 0.8408 | 0.8266 | 0.4566 | 0.8072 |
| **EN → EN** | Dense (`Qwen3-Embedding-0.6B`) | 0.7079 | 0.8638 | 0.8780 | 0.8361 | 0.4423 | 0.8410 |
| **EN → EN** | Hybrid RRF (`BM25 + Qwen3-Emb`, k=60) | 0.7124 | 0.8538 | 0.8801 | 0.8030 | 0.4740 | 0.8394 |
| **EN → EN** | Hybrid Linear Z-Score (tuned BM25, α=0.6) | 0.7481 | 0.8946 | 0.9026 | 0.8791 | 0.4971 | 0.8802 |
| **EN → EN** | Hybrid + `bge-reranker-base` (N=50) | 0.7179 | 0.8568 | 0.8820 | 0.8081 | 0.4930 | 0.8438 |
| **EN → EN** | Hybrid + `bge-reranker-v2-m3` (N=50) | 0.7393 | — | — | — | — | 0.8529 |
| **EN → EN** | **Dense `mE5-base` Fine-Tuned (809 `train`, 1.2ms/q!)** | **0.7729** | — | — | — | — | 0.8691 (R@50=0.9590) |
| **EN → EN** | Hybrid RRF + `Qwen3-Reranker-0.6B` (N=50) | 0.7735 | **0.9057** | **0.9198** | **0.8785** | **0.5564** | 0.8812 |
| **EN → EN** | **Hybrid Linear + `Qwen3-Reranker-0.6B` (N=50)** | **0.7753** | — | — | — | — | **0.8952** |
| **VI → EN** | VI → BM25 (Direct Lexical) | 0.1146 | — | — | — | — | 0.1567 |
| **VI → EN** | VI → Dense `mE5-base` (Zero-Shot → **Fine-Tuned EN**) | 0.5988 → **0.6810** | — | — | — | — | 0.7310 → **0.8110** |
| **VI → EN** | VI → Hybrid + `bge-reranker-v2-m3` (N=50) | 0.7027 | — | — | — | — | 0.8336 |
| **VI → EN** | VI → Direct `Hybrid + Qwen3-Reranker` (N=50) | 0.7258 | 0.8728 | 0.8997 | 0.8206 | 0.4832 | 0.8496 |
| **VI → EN** | **Translate-Test (`VI→EN→EN`) `Hybrid + Qwen3-rr`** | **0.7303** | — | — | — | — | 0.8438 |

---

## 2. Hoàn thành Công việc Theo 4 Thành viên

### Thành viên 1 — Hoàng Trần Minh Đức *(Nền `allenai/scifact`, Corpus Scaling 100K & ANN, Sentence Retrieval)*
- [x] Mở rộng corpus **5.2K → 25K → 50K → 100K** abstracts y sinh (TREC-COVID distractors) + `FastBM25Retriever` (`0.12 ms/q`, nhanh 110x): `Hybrid + Qwen3-Reranker` chỉ giảm `-8.5%` (`0.7612 → 0.6967`), trong khi BM25 giảm `-15.9%` (`0.6708 → 0.5639`).
- [x] So sánh **FAISS Exact (`Flat`) vs ANN (`IVF-Flat`, `HNSW`, `IVF-PQ`)** tại 100K vectors (`src/retrieval/ann_index.py`, `scripts/06_corpus_scaling.py`, `fig7`, `fig8`): **HNSW (`efSearch=256`)** nhanh gấp **17.6x** (`2.03 ms/q` vs `35.71 ms/q`) với `nDCG@10 = 0.6102` (gần như bằng exact `0.6110`); **IVF-PQ** nén RAM **34.9x** (`307.2 → 8.8 MB`).
- [x] Chuẩn hóa loader chính thức sang **`allenai/scifact`** (`src/data/loader.py`), làm sạch nhẹ an toàn (`html.unescape` + chuẩn hóa khoảng trắng), phân rã `SUPPORT / CONTRADICT / NEI` (`scripts/07_eval_allenai_breakdown.py`, `fig9`).
- [x] Xây dựng & đánh giá **Truy xuất Mức Câu Bằng chứng 2 tầng** (`src/retrieval/sentence_retriever.py`, `scripts/08_sentence_retrieval.py`, `fig10`): Oracle `Qwen3-Reranker = 0.7854`, End-to-End Top-10 `= 0.6794` (`Recall@5 = 0.7483`, `MRR@10 = 0.7285`).

### Thành viên 2 — Phạm Đức Mạnh *(Tổng quát hóa Đa-Dataset BEIR & SciFact-Full / 5-Fold CV)*
- [x] Đánh giá Zero-Shot đa bộ dữ liệu (`src/data/beir_loader.py`, `scripts/09_eval_multidataset.py`, `results/multidataset_summary.csv`, `fig11`):
  - **`SciFact-Full` (1,109 claims):** `BM25 = 0.6630` → **`Hybrid + Qwen3-Reranker = 0.7735`** ($p = 5.15\times 10^{-36}$).
  - **`NFCorpus` (3,633 docs, 323 queries, nhãn đa mức `0/1/2`):** `BM25 = 0.3053` → **`Hybrid + Qwen3-Reranker = 0.3867`** (`+0.0814`, $p = 1.34\times 10^{-15}$).
  - **`SCIDOCS` (25,657 docs, 1,000 queries):** `BM25 = 0.1505` → **`Hybrid + Qwen3-Reranker = 0.2046`** (`+0.0541`, $p = 4.38\times 10^{-32}$).
- [x] Chạy **5-Fold Cross-Validation** chính chủ của `allenai/scifact` (`results/scifact_5fold_cv.csv`): $\alpha^* = 0.6$ ổn định trên 5/5 folds, `Hybrid Linear = 0.7547 ± 0.0118` (`Recall@50 = 0.9471 ± 0.0062`).

### Thành viên 3 — Phạm Đặng Mai Hương *(Cross-lingual VI→EN Chuyên sâu & Phân tích Lỗi Định lượng)*
- [x] Hiệu đính thủ công **60 claims y sinh tiếng Việt** (`data/processed/queries_vi_curated.jsonl`) sửa các lỗi dịch thuật ngữ của NLLB (`macrophage`, `fibrosis`, `CABG`, `autologous`, `endothelial`): giúp `Hybrid + Qwen3-Reranker` tăng **`+3.12` điểm** (`0.7605 → 0.7917`, `Recall@10: 0.8467 → 0.8883`) và `mE5-base` tăng **`+3.95` điểm** (`0.6387 → 0.6782`) (`results/vi_curated_vs_raw.csv`).
- [x] Thực nghiệm **Translate-Test (`VI → EN → EN`)** (`scripts/10_translate_test_vi.py`, `results/translate_test_vi_metrics.csv`): cải thiện mạnh Stage 1 (`BM25: 0.1146 → 0.5917`), nhưng ở pipeline đầy đủ thì **Direct VI→EN (`0.7258`) gần bằng Translate-Test (`0.7303`)** mà tiết kiệm `-48.6 ms/q` và không cần thêm model dịch.
- [x] Lập **Phân loại Lỗi Định lượng** (`results/error_taxonomy.md`, `fig12`): **29/33 (87.9%)** lỗi ngoài Top-10 thuộc nhóm **`NEI`** (không có bằng chứng trong abstract); trên 188 verifiable claims, hệ thống đạt **Hit@10 = 184/188 (97.9%)**.

### Thành viên 4 — Nguyễn Đức Quang *(Tối ưu Lõi Truy xuất, `bge-reranker-v2-m3`, Score Blending & Fine-Tuning)*
- [x] Tối ưu Stage 1 (`src/retrieval/prf.py`, `scripts/11_optimization_ablations.py`, `results/optimization_metrics.csv`): tinh chỉnh BM25 (`k1=0.9, b=0.4, title_boost=2, greek=True`), đánh giá **BM25 + RM3 PRF** (tăng `Recall@10` lên `0.8040` nhưng giảm top precision `0.6553` do topic drift trên claim ngắn), **Weighted RRF (`0.7371`)** và **Hybrid Linear Z-Score (`0.7481`)**.
- [x] Tối ưu Stage 2:
  - **`Hybrid Linear + Qwen3-Reranker (N=50)` đạt kỷ lục mới `nDCG@10 = 0.7753`, `Recall@10 = 0.8952`**.
  - **`BAAI/bge-reranker-v2-m3`** đạt `0.7393` (EN→EN) và `0.7027` (VI→EN, vượt `bge-reranker-base` `+12.0` điểm).
  - Đánh giá **Score Blending (`0.7697`)** và **Ensemble Reranker (`0.7702`)**.
- [x] **In-Domain Fine-Tuning (Zero Data Leakage)** `multilingual-e5-base` chỉ trên **809 `train` claims** với BM25 hard negatives (`results/finetune_comparison.csv`, `fig13`):
  - **SciFact Dev (EN→EN):** `0.6938 → 0.7729` (**`+7.91` điểm**, `Recall@50 = 0.9590`, chỉ tốn `1.2 ms/q`!).
  - **SciFact Dev (VI→EN — cross-lingual transfer):** `0.5988 → 0.6810` (**`+8.22` điểm** dù chỉ train tiếng Anh!).
  - **NFCorpus (Out-of-Domain):** `0.3264 → 0.2740` (`-5.24` điểm — chứng minh rõ hiện tượng chuyên biệt hóa miền / catastrophic forgetting).
- [x] Xây dựng CLI truy vấn thực tế (`scripts/query_cli.py`) hỗ trợ chế độ tương tác EN/VI và `--compare`.

---

## 3. Danh sách Biểu đồ Sẵn sàng cho Báo cáo & Slide (`results/figures/`)

1. `fig1_main_comparison.png` — So sánh tổng thể BM25 / Dense / Hybrid / Cross-Encoder (EN→EN)
2. `fig2_recall_curve.png` — Đường cong `Recall@k` (`k = 5..100`)
3. `fig3_fusion_ablation.png` — Ablation trọng số Linear Fusion $\alpha$ (Train/Dev) vs RRF
4. `fig4_rerank_topn_tradeoff.png` — Đánh đổi `nDCG@10` – Độ trễ theo `Top-N` rerank (`10/20/50`)
5. `fig5_error_breakdown.png` — Phân bố thứ hạng tài liệu liên quan đầu tiên qua các tầng
6. `fig6_crosslingual_vi_en.png` — So sánh EN→EN vs Direct VI→EN
7. `fig7_corpus_scaling.png` — Suy giảm hiệu năng khi mở rộng corpus `5.2K → 100K`
8. `fig8_ann_tradeoff.png` — So sánh FAISS Exact (`Flat`) vs ANN (`IVF-Flat`, `HNSW`, `IVF-PQ`) tại 100K
9. `fig9_label_breakdown.png` — Phân rã theo nhãn `allenai/scifact` (`SUPPORT / CONTRADICT / NEI` & `Evidence 188`)
10. `fig10_sentence_retrieval.png` — Truy xuất mức câu bằng chứng 2 tầng (Oracle vs End-to-End)
11. `fig11_multidataset.png` — Tổng quát hóa Zero-Shot đa bộ dữ liệu (`SciFact`, `NFCorpus 0/1/2`, `SCIDOCS`)
12. `fig12_translate_test_and_errors.png` — Direct VI vs Translate-Test, Curated VI vs NLLB, và Error Taxonomy
13. `fig13_optimization_finetune.png` — Tối ưu Stage 1/2 (`bge-v2-m3`, `Hybrid Linear + Qwen3-rr`) & In-Domain Fine-Tuning
