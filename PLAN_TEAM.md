# Kế hoạch Mở rộng & Phân công Nhóm 13 — SciFact IR (IT5411)

- **Học phần:** IT5411 — Hệ thống Truy xuất Thông tin (Information Retrieval)
- **GVHD:** PGS. TS. Lê Thanh Hương
- **Đề tài:** Scientific Document Retrieval on SciFact
- **Repository:** https://github.com/minhducht239/IR_Scifact
- **Colab 1-click:** https://colab.research.google.com/github/minhducht239/IR_Scifact/blob/main/notebooks/SciFact_IR_Colab_Demo.ipynb

> **Định hướng ưu tiên:** Tập trung **100% nguồn lực vào hệ thống truy vấn cốt lõi** (chất lượng truy xuất, tối ưu mô hình, mở rộng dữ liệu, chỉ mục vector, đa ngôn ngữ và đánh giá/phân tích lỗi chuyên sâu). **Không cần dựng hay nâng cấp giao diện web demo cụ thể** — việc minh họa truy vấn thực hiện trực tiếp qua CLI hoặc cell trong Notebook/Colab.

---

## 1. Tóm tắt Trạng thái Repo Hiện tại

### 1.1. Thành phần đã hoàn thiện
- **Dữ liệu & Dịch truy vấn:** `src/data/loader.py` (tải chuẩn BEIR SciFact: `5,183` abstracts, `809` train / `300` test claims, `339` test qrels), `src/data/translate_vi.py` (dịch cục bộ 300 test claims EN→VI bằng `facebook/nllb-200-distilled-600M` → `data/processed/queries_vi.jsonl`).
- **Stage 1 (Retrieval):**
  - Sparse: `src/retrieval/bm25.py` (BM25Okapi với tokenizer thân thiện thuật ngữ y sinh).
  - Dense: `src/retrieval/dense.py` (`Qwen/Qwen3-Embedding-0.6B`, `intfloat/multilingual-e5-base` + FAISS `IndexFlatIP`).
  - Hybrid: `src/retrieval/hybrid.py` (**RRF** & **Linear Score Fusion** Min-Max / Z-Score, tinh chỉnh $\alpha$ trên tập `train`).
- **Stage 2 (Reranking):** `src/reranking/cross_encoder.py` (`BAAI/bge-reranker-base` & `Qwen/Qwen3-Reranker-0.6B` tối ưu `logits_to_keep=1` + dynamic length-sorted batching).
- **Đánh giá & Phân tích lỗi:** `src/evaluation/metrics.py` (`nDCG@k`, `P@k`, `Recall@k`, `MRR`, `MAP`, `paired t-test`, `Wilcoxon`), `src/evaluation/error_analysis.py` → `results/error_analysis.md` + 6 biểu đồ (`results/figures/fig1`–`fig6`).
- **Tái lập thực nghiệm:** Bộ script `scripts/01_download_data.py` → `05_eval_vietnamese.py` và notebook `notebooks/SciFact_IR_Colab_Demo.ipynb` chạy được cả Local và Google Colab.

### 1.2. Bảng Kết quả Baseline hiện có (`SciFact Test` — 300 claims)

| Chế độ | Cấu hình | nDCG@10 | P@1 | Recall@10 | Recall@50 | MRR@10 | MAP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN → EN** | BM25 (title + abstract) | 0.6708 | 0.5467 | 0.7928 | 0.8726 | 0.6390 | 0.6312 |
| **EN → EN** | Dense (`multilingual-e5-base`) | 0.6939 | 0.5833 | 0.8072 | 0.9020 | 0.6656 | 0.6588 |
| **EN → EN** | Dense (`Qwen3-Embedding-0.6B`) | 0.7079 | 0.5700 | 0.8410 | 0.9133 | 0.6698 | 0.6649 |
| **EN → EN** | Hybrid RRF (`BM25 + Qwen3-Emb`, k=60) | 0.7124 | 0.5867 | 0.8394 | 0.9327 | 0.6771 | 0.6723 |
| **EN → EN** | Hybrid Linear Z-Score (α=0.6) | 0.7458 | 0.6300 | 0.8669 | 0.9367 | 0.7120 | 0.7077 |
| **EN → EN** | Hybrid RRF + `bge-reranker-base` (N=50) | 0.7179 | 0.6033 | 0.8438 | 0.9327 | 0.6853 | 0.6781 |
| **EN → EN** | **Hybrid RRF + `Qwen3-Reranker-0.6B` (N=50)** | **0.7735** | **0.6800** | **0.8812** | **0.9327** | **0.7448** | **0.7393** |
| **VI → EN** | VI → BM25 (Direct Lexical) | 0.1146 | 0.0800 | 0.1567 | 0.2744 | 0.1024 | 0.1076 |
| **VI → EN** | VI → Dense (`multilingual-e5-base`) | 0.5988 | 0.4800 | 0.7310 | 0.8289 | 0.5657 | 0.5582 |
| **VI → EN** | VI → Dense (`Qwen3-Embedding-0.6B`) | 0.6403 | 0.4800 | 0.8082 | 0.9050 | 0.5902 | 0.5890 |
| **VI → EN** | **VI → Hybrid + `Qwen3-Reranker-0.6B` (N=50)** | **0.7258** | **0.6100** | **0.8496** | **0.8793** | **0.6964** | **0.6839** |

---

## 2. Phân công Công việc Mở rộng (4 Thành viên — 100% Tập trung Hệ thống Truy vấn)

> Mỗi thành viên phụ trách **1 trụ cột kỹ thuật IR độc lập** trên 1 nhánh Git riêng để tránh xung đột mã nguồn. Vai trò có thể hoán đổi linh hoạt nếu nhóm cần điều chỉnh.

### Thành viên 1 — Hoàng Trần Minh Đức *(Corpus Scaling & Chỉ mục Vector ANN)*
- **Nhánh Git:** `feat/corpus-scaling-ann`
- **Mục tiêu:** Kiểm chứng độ bền và khả năng mở rộng của hệ thống truy vấn khi kho tài liệu tăng 5x–20x.
- **Checklist công việc:**
  - [x] Tạo tập corpus mở rộng theo các mốc **5K → 25K → 50K → 100K abstracts** (giữ nguyên 300 test claims + `qrels` của SciFact, trộn thêm 94,817 distractors y sinh từ **TREC-COVID** qua `src/data/distractors.py`).
  - [x] Cài đặt module chỉ mục vector xấp xỉ (`src/retrieval/ann_index.py`) so sánh **FAISS Exact (`IndexFlatIP`)** với **ANN (`IVF-Flat`, `HNSW`, `IVF-PQ`)** theo các chỉ số: `nDCG@10`, `Recall@k`, độ trễ (`ms/q`), dung lượng RAM.
  - [x] Viết `scripts/06_corpus_scaling.py` (kèm `FastBM25Retriever` nhanh gấp 110x) chạy benchmark và xuất bảng `results/scaling_metrics.csv`, `results/ann_tradeoff.csv`.
  - [x] Vẽ biểu đồ đường cong suy giảm chất lượng (`results/figures/fig7_corpus_scaling.png`) và biểu đồ đánh đổi Recall–Latency–RAM của ANN (`results/figures/fig8_ann_tradeoff.png`).
  - [ ] Review & merge PR của các thành viên, kiểm thử tái lập toàn bộ script trên Local và Colab.

---

### Thành viên 2 — Phạm Đức Mạnh *(Tổng quát hóa Đa-Dataset BEIR & SciFact-Full)*
- **Nhánh Git:** `feat/multi-dataset-beir`
- **Mục tiêu:** Chứng minh khả năng tổng quát hóa Zero-Shot của pipeline trên nhiều bộ dữ liệu khoa học (gồm cả nhãn đa mức 0/1/2) và cỡ mẫu truy vấn lớn hơn.
- **Checklist công việc:**
  - [ ] Tổng quát hóa loader & viết `scripts/07_eval_multidataset.py` đánh giá Zero-Shot cùng pipeline trên thêm tối thiểu 2 bộ chuẩn BEIR:
    - [ ] **`SCIDOCS`** (`25,657` docs, `1,000` queries — tăng 5x corpus, 3.3x số query).
    - [ ] **`NFCorpus`** (`3,633` docs, `323` queries — **nhãn đa mức 0/1/2**, kiểm chứng rõ hơn bản chất `nDCG@10`).
    - [ ] *(Tùy chọn trên Colab GPU)* **`TREC-COVID`** (`171,332` docs, 50 queries, ~66K qrels đa mức 0/1/2).
  - [ ] Đánh giá thêm trên **`SciFact-Full` (`train + test = 1,109` claims, 1,258 qrels)** song song với `SciFact-Test (300 claims)` để tăng độ tin cậy kiểm định thống kê.
  - [ ] Xuất `results/multidataset_summary.csv`, kiểm định thống kê từng bộ và vẽ biểu đồ so sánh đa-dataset.

---

### Thành viên 3 — Phạm Đặng Mai Hương *(Cross-lingual VI→EN Chuyên sâu & Phân tích Lỗi)*
- **Nhánh Git:** `feat/crosslingual-error-analysis`
- **Mục tiêu:** Nâng chiều sâu nghiên cứu cho phần truy vấn tiếng Việt và chuẩn hóa phân tích lỗi định lượng + định tính.
- **Checklist công việc:**
  - [ ] Kiểm tra & hiệu đính thủ công mẫu **50–100 claims tiếng Việt** từ `data/processed/queries_vi.jsonl` (đặc biệt thuật ngữ y sinh, tên gene/protein, câu phủ định) → lưu `data/processed/queries_vi_curated.jsonl` để so sánh *dịch máy (NLLB)* vs *tiếng Việt chuẩn chuyên ngành*.
  - [ ] Cài đặt thực nghiệm **Translate-Test** (`scripts/08_translate_test_vi.py`): dịch ngược truy vấn VI → EN rồi chạy pipeline EN `Hybrid + Reranker`, đối chiếu trực tiếp với **Direct Cross-lingual (VI → EN)** về `nDCG@10`, `Recall@10` và độ trễ.
  - [ ] Phân tích định lượng toàn bộ lỗi từ `results/error_analysis.md` và `results/query_diagnostics.csv`: lập bảng phân loại nguyên nhân lỗi theo tỷ lệ % (lệch từ vựng chuyên ngành, câu phủ định/refute, nhiễu đồng chủ đề, cắt độ dài abstract) → xuất `results/error_taxonomy.md`.
  - [ ] Tuyển chọn 4–6 case study tiêu biểu nhất (Dense thắng BM25, BM25 thắng Dense, Hybrid cứu recall, Reranker hồi quy) cho báo cáo và slide.

---

### Thành viên 4 — Nguyễn Đức Quang *(Tối ưu Lõi Truy xuất: Fusion, Query Expansion & Reranking)*
- **Nhánh Git:** `feat/retrieval-optimization`
- **Mục tiêu:** Cải tiến thuật toán ở cả Stage 1 và Stage 2 nhằm đẩy hiệu năng truy vấn vượt mốc baseline `nDCG@10 = 0.7735` trên SciFact.
- **Checklist công việc:**
  - [ ] **Tối ưu Stage 1 (Sparse & Hybrid):**
    - [ ] Tinh chỉnh tham số BM25 (`k1`, `b`, `title_boost`) trên tập `train`, thử nghiệm thêm **Pseudo-Relevance Feedback (PRF / RM3)** hoặc Query Expansion nhẹ cho BM25.
    - [ ] Thử nghiệm **Weighted RRF** và nối trực tiếp **`Hybrid Linear (Z-Score / Min-Max)`** vào Stage 2 Cross-Encoder (so sánh với `Hybrid RRF k=60 + Reranker`).
  - [ ] **Tối ưu Stage 2 (Reranking & Score Blending):**
    - [ ] So sánh thêm 1 mô hình Cross-Encoder đa ngôn ngữ mạnh hơn (ví dụ `BAAI/bge-reranker-v2-m3`) với `bge-reranker-base` và `Qwen3-Reranker-0.6B`.
    - [ ] Thử nghiệm **Score Blending** kết hợp điểm Stage 1 (Hybrid) + điểm Stage 2 (Cross-Encoder) để giảm các ca *Reranker Regressions*.
  - [ ] Viết `scripts/09_optimization_ablations.py` xuất `results/optimization_metrics.csv` + script CLI gọn (`scripts/query_cli.py`) để chạy thử nhanh truy vấn EN/VI trên terminal/Colab (không cần web UI), đồng thời tổng hợp bảng số liệu & biểu đồ cuối kỳ từ cả 4 thành viên.

---

## 3. Lộ trình Thực hiện Đề xuất (3 Tuần)

| Tuần | Mục tiêu chính | Deliverable chốt cuối tuần |
| :--- | :--- | :--- |
| **Tuần 1** | Triển khai độc lập 4 nhánh IR lõi (`scaling`, `multi-dataset`, `cross-lingual + error`, `retrieval-optimization`). | Script chạy xong trên máy cá nhân / Colab, xuất file CSV kết quả vào `results/`. |
| **Tuần 2** | Mở Pull Request, review & merge vào `main`; chạy kiểm thử chéo & kiểm định thống kê toàn hệ thống. | Repo `main` tích hợp đủ 4 phần, tái lập được toàn bộ bảng số liệu và biểu đồ. |
| **Tuần 3** | Tổng hợp số liệu, đồng bộ biểu đồ, hoàn thiện báo cáo cuối kỳ & slide thuyết trình. | Báo cáo hoàn chỉnh + Slide + minh họa truy vấn nhanh qua CLI/Colab Notebook. |

---

## 4. Quy ước Git cho Cả Nhóm

```bash
# 1. Clone repo và tạo nhánh riêng theo phân công
git clone https://github.com/minhducht239/IR_Scifact.git
cd IR_Scifact
git checkout -b feat/<ten-nhanh-cua-ban>

# 2. Sau khi code & chạy thực nghiệm xong (không commit .venv/, data/raw/, data/indexes/)
git status
git add <cac-file-da-sua>
git commit -m "feat: mo ta ngan gon thay doi"
git push -u origin feat/<ten-nhanh-cua-ban>

# 3. Tạo Pull Request vào nhánh main trên GitHub để Lead review & merge
```

**Lưu ý khi commit:**
- Không đẩy các file nặng (>50 MB) như `.venv/`, `data/raw/`, `data/indexes/` (đã được chặn trong `.gitignore`).
- Đặt tên file kết quả riêng theo từng thí nghiệm (`scaling_metrics.csv`, `multidataset_summary.csv`, `optimization_metrics.csv`, `error_taxonomy.md`, ...) để tránh ghi đè kết quả baseline gốc.
