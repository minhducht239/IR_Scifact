# Kế hoạch Mở rộng & Phân công Nhóm 13 — `allenai/scifact` IR (IT5411)

- **Học phần:** IT5411 — Hệ thống Truy xuất Thông tin (Information Retrieval)
- **GVHD:** PGS. TS. Lê Thanh Hương
- **Đề tài:** Scientific Document Retrieval on SciFact ([allenai/scifact](https://huggingface.co/datasets/allenai/scifact))
- **Repository:** https://github.com/minhducht239/IR_Scifact
- **Colab 1-click:** https://colab.research.google.com/github/minhducht239/IR_Scifact/blob/main/notebooks/SciFact_IR_Colab_Demo.ipynb

> **Định hướng ưu tiên:** Tập trung **100% nguồn lực vào hệ thống truy vấn cốt lõi** trên dữ liệu gốc **`allenai/scifact`** (chất lượng truy xuất Abstract & Sentence Evidence, tối ưu mô hình, mở rộng dữ liệu, chỉ mục vector ANN, đa ngôn ngữ và phân tích lỗi chuyên sâu). Không đầu tư thời gian dựng/nâng cấp giao diện web demo.

---

## 1. Tóm tắt Trạng thái Nền `main` Hiện tại

### 1.1. Thành phần đã hoàn thiện trên `main`
- **Dữ liệu gốc `allenai/scifact`:** `src/data/loader.py` tải trực tiếp từ nguồn chính chủ `allenai/scifact` (`5,183` abstracts tách câu chuẩn, `809` train / `300` labeled dev claims, `cited_doc_ids`, `evidence`, nhãn `SUPPORT / CONTRADICT / NEI`, `evidence_sentences`, 5-fold CV) kèm tiền xử lý nhẹ an toàn (`html.unescape` + chuẩn hóa khoảng trắng giữ nguyên chỉ số câu).
- **Stage 1 (Retrieval):**
  - Sparse: `src/retrieval/bm25.py` (`BM25Retriever` + `FastBM25Retriever` nhanh gấp 110x, hỗ trợ chuẩn hóa ký tự Hy Lạp `α/β/γ`).
  - Dense: `src/retrieval/dense.py` (`Qwen/Qwen3-Embedding-0.6B`, `intfloat/multilingual-e5-base` với length-sorted batching).
  - Hybrid: `src/retrieval/hybrid.py` (**RRF** & **Linear Score Fusion** Min-Max / Z-Score).
  - Vector ANN: `src/retrieval/ann_index.py` (**FAISS Flat vs IVF-Flat vs HNSW vs IVF-PQ**).
- **Stage 2 (Reranking):** `src/reranking/cross_encoder.py` (`BAAI/bge-reranker-base` & `Qwen/Qwen3-Reranker-0.6B` tối ưu `logits_to_keep=1`).
- **Stage 3 (Sentence-Level Evidence Retrieval):** `src/retrieval/sentence_retriever.py` + `scripts/08_sentence_retrieval.py` (truy xuất câu bằng chứng trên `evidence_sentences` chuẩn của `allenai/scifact`).
- **Đánh giá & Phân tích:** `scripts/01`–`08`, `results/error_analysis.md`, và **10 biểu đồ (`fig1`–`fig10`)** trong `results/figures/`.

### 1.2. Kết quả Tổng hợp đã đạt được trên `allenai/scifact` (`dev` split — 300 claims)

#### A. Abstract Retrieval (EN → EN & VI → EN)
| Chế độ | Cấu hình | All 300 (`cited`) nDCG@10 | Evidence 188 nDCG@10 | SUPPORT (124) | CONTRADICT (64) | NEI (112) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **EN → EN** | BM25 (title + abstract) | 0.6708 | 0.8146 | 0.8570 | 0.7324 | 0.4348 |
| **EN → EN** | BM25 (+Greek Norm) | 0.6722 | 0.8152 | 0.8574 | 0.7335 | 0.4376 |
| **EN → EN** | Dense (`multilingual-e5-base`) | 0.6939 | 0.8360 | 0.8408 | 0.8266 | 0.4566 |
| **EN → EN** | Dense (`Qwen3-Embedding-0.6B`) | 0.7079 | 0.8638 | 0.8780 | 0.8361 | 0.4423 |
| **EN → EN** | Hybrid RRF (`BM25 + Qwen3-Emb`, k=60) | 0.7124 | 0.8538 | 0.8801 | 0.8030 | 0.4740 |
| **EN → EN** | Hybrid Linear Z-Score (α=0.6) | 0.7458 | 0.8946 | 0.9026 | 0.8791 | 0.4971 |
| **EN → EN** | Hybrid RRF + `bge-reranker-base` (N=50) | 0.7179 | 0.8568 | 0.8820 | 0.8081 | 0.4930 |
| **EN → EN** | **Hybrid RRF + `Qwen3-Reranker-0.6B` (N=50)** | **0.7735** | **0.9057** | **0.9198** | **0.8785** | **0.5564** |
| **VI → EN** | VI → Dense (`Qwen3-Embedding-0.6B`) | 0.6403 | 0.7865 | 0.8128 | 0.7356 | 0.3885 |
| **VI → EN** | **VI → Hybrid + `Qwen3-Reranker-0.6B` (N=50)** | **0.7258** | **0.8728** | **0.8997** | **0.8206** | **0.4832** |

#### B. Corpus Scaling (`5.2K → 100K`) & FAISS ANN (100K Vectors)
- `Hybrid + Qwen3-Reranker` chỉ giảm `-8.5%` (`0.7612 → 0.6967`) khi corpus tăng gần 20x, trong khi `BM25` giảm `-15.9%` (`0.6708 → 0.5639`).
- Tại `100K` vectors: **FAISS HNSW (`efSearch=256`)** nhanh gấp **17.6x** `IndexFlatIP` (`2.03 ms/q` vs `35.71 ms/q`) với `nDCG@10 = 0.6102` (gần như bằng exact `0.6110`); **IVF-PQ** nén RAM **34.9x** (`307.2 MB → 8.8 MB`).

#### C. Sentence-Level Evidence Retrieval (188 verifiable claims, 366 gold sentences)
- **Oracle Gold Abstract:** `BM25 = 0.6406` → `mE5 = 0.7159` → `bge-reranker = 0.7494` → `Qwen3-Emb = 0.7765` → **`Qwen3-Reranker = 0.7854`** (`Recall@5 = 0.8743`, `MRR@10 = 0.8153`).
- **End-to-End 2-Stage (Top-10 Abstracts → Sentence Ranking):** **`Qwen3-Reranker = 0.6794`** (`P@1 = 0.6170`, `Recall@5 = 0.7483`, `MRR@10 = 0.7285`).

---

## 2. Phân công Công việc Mở rộng (4 Thành viên — 100% Tập trung Hệ thống Truy vấn)

> Mỗi thành viên làm việc trên **1 nhánh Git độc lập** từ `main` đã chuẩn hóa `allenai/scifact`.

### Thành viên 1 — Hoàng Trần Minh Đức *(Lead · Nền `allenai/scifact`, Corpus Scaling & ANN, Sentence Retrieval)*
- **Trạng thái:** **Đã hoàn thành & merge vào `main`**
- **Checklist công việc:**
  - [x] Mở rộng corpus **5.2K → 25K → 50K → 100K abstracts** (trộn 94,817 distractors y sinh từ TREC-COVID) + `FastBM25Retriever` (`0.12 ms/q`, nhanh 110x).
  - [x] So sánh chỉ mục **FAISS Exact (`Flat`) vs ANN (`IVF-Flat`, `HNSW`, `IVF-PQ`)** tại 100K vectors (`src/retrieval/ann_index.py`, `scripts/06_corpus_scaling.py`, `fig7`, `fig8`).
  - [x] Chuẩn hóa loader chính thức sang **`allenai/scifact`** (`src/data/loader.py`), làm sạch nhẹ (`html.unescape` + chuẩn hóa khoảng trắng), thêm chuẩn hóa ký tự Hy Lạp cho BM25.
  - [x] Đánh giá phân rã **`All 300` vs `Evidence 188` vs `SUPPORT / CONTRADICT / NEI`** (`scripts/07_eval_allenai_breakdown.py`, `fig9`).
  - [x] Xây dựng & đánh giá **Truy xuất Mức Câu Bằng chứng 2 tầng (`Sentence-level Evidence Retrieval`)** (`src/retrieval/sentence_retriever.py`, `scripts/08_sentence_retrieval.py`, `fig10`).
  - [ ] Review & merge PR của 3 thành viên còn lại, kiểm thử tái lập toàn bộ repo.

---

### Thành viên 2 — Phạm Đức Mạnh *(Tổng quát hóa Đa-Dataset BEIR & SciFact-Full / 5-Fold CV)*
- **Nhánh Git:** `feat/multi-dataset-beir`
- **Mục tiêu:** Chứng minh khả năng tổng quát hóa Zero-Shot của pipeline trên nhiều bộ dữ liệu khoa học (gồm nhãn đa mức 0/1/2) và cỡ mẫu truy vấn lớn hơn.
- **Checklist công việc:**
  - [ ] Viết `scripts/09_eval_multidataset.py` đánh giá Zero-Shot cùng pipeline trên thêm tối thiểu 2 bộ khoa học chuẩn BEIR:
    - [ ] **`SCIDOCS`** (`25,657` docs, `1,000` queries — tăng 5x corpus, 3.3x số query).
    - [ ] **`NFCorpus`** (`3,633` docs, `323` queries — **nhãn đa mức 0/1/2**, kiểm chứng rõ hơn bản chất `nDCG@10`).
    - [ ] *(Tùy chọn trên Colab GPU)* **`TREC-COVID`** (`171,332` docs, 50 queries, ~66K qrels đa mức 0/1/2).
  - [ ] Đánh giá thêm trên **`SciFact-Full` (`train + dev = 1,109` claims)** và thử **5-Fold Cross-Validation** có sẵn trong `data/raw/allenai_scifact/cross_validation/` để tinh chỉnh siêu tham số chắc chắn hơn.
  - [ ] Xuất `results/multidataset_summary.csv`, kiểm định thống kê từng bộ và vẽ biểu đồ so sánh đa-dataset (`fig11_multidataset.png`).

---

### Thành viên 3 — Phạm Đặng Mai Hương *(Cross-lingual VI→EN Chuyên sâu & Phân tích Lỗi)*
- **Nhánh Git:** `feat/crosslingual-error-analysis`
- **Mục tiêu:** Nâng chiều sâu nghiên cứu cho phần truy vấn tiếng Việt và phân tích lỗi định lượng kết hợp nhãn `SUPPORT / CONTRADICT / NEI`.
- **Checklist công việc:**
  - [ ] Kiểm tra & hiệu đính thủ công mẫu **50–100 claims tiếng Việt** từ `data/processed/queries_vi.jsonl` (đặc biệt thuật ngữ y sinh, tên gene/protein, câu phủ định) → lưu `data/processed/queries_vi_curated.jsonl` để so sánh *dịch máy (NLLB)* vs *tiếng Việt chuẩn chuyên ngành*.
  - [ ] Cài đặt thực nghiệm **Translate-Test** (`scripts/10_translate_test_vi.py`): dịch ngược truy vấn VI → EN rồi chạy pipeline EN `Hybrid + Reranker`, đối chiếu trực tiếp với **Direct Cross-lingual (VI → EN)** về `nDCG@10`, `Recall@10` và độ trễ.
  - [ ] Phân tích định lượng toàn bộ lỗi từ `results/error_analysis.md`, `results/query_diagnostics.csv` và `results/allenai_label_breakdown.csv`: lập bảng phân loại nguyên nhân lỗi theo tỷ lệ % (nhóm `NEI` không có bằng chứng, lệch từ vựng chuyên ngành, câu phủ định `CONTRADICT`, nhiễu đồng chủ đề, cắt độ dài abstract > 512 tokens) → xuất `results/error_taxonomy.md`.
  - [ ] Tuyển chọn 4–6 case study tiêu biểu nhất (Dense thắng BM25, BM25 thắng Dense, Hybrid cứu recall, Reranker hồi quy) cho báo cáo và slide.

---

### Thành viên 4 — Nguyễn Đức Quang *(Tối ưu Lõi Truy xuất: Fusion, Query Expansion, Reranking & Fine-Tuning)*
- **Nhánh Git:** `feat/retrieval-optimization`
- **Mục tiêu:** Cải tiến thuật toán ở cả Stage 1 và Stage 2 nhằm đẩy hiệu năng truy vấn vượt mốc baseline `nDCG@10 = 0.7735` (`All 300`) / `0.9057` (`Evidence 188`).
- **Checklist công việc:**
  - [ ] **Tối ưu Stage 1 (Sparse & Hybrid):**
    - [ ] Tinh chỉnh tham số BM25 (`k1`, `b`, `title_boost`, `normalize_greek=True`) trên tập `train` (809 claims), thử nghiệm thêm **Pseudo-Relevance Feedback (PRF / RM3)** cho BM25.
    - [ ] Thử nghiệm **Weighted RRF** và nối trực tiếp **`Hybrid Linear (Z-Score / Min-Max)`** vào Stage 2 Cross-Encoder (so sánh với `Hybrid RRF k=60 + Reranker`).
  - [ ] **Tối ưu Stage 2 (Reranking, Score Blending & In-Domain Fine-Tuning):**
    - [ ] So sánh thêm 1 Cross-Encoder đa ngôn ngữ mạnh (`BAAI/bge-reranker-v2-m3`) với `bge-reranker-base` và `Qwen3-Reranker-0.6B`.
    - [ ] Thử nghiệm **Score Blending** kết hợp điểm Stage 1 (Hybrid) + điểm Stage 2 (Cross-Encoder) để giảm các ca *Reranker Regressions*.
    - [ ] *(Khuyên làm — giá trị học thuật cao)* Tự **In-Domain Fine-Tune** 1 mô hình nhẹ (`multilingual-e5-base` hoặc `bge-reranker-base`) chỉ trên đúng `809` claims `train` (tuyệt đối không đụng 300 claims `dev` để tránh data leakage) rồi so sánh *Zero-Shot vs Fine-Tuned*.
  - [ ] Viết `scripts/11_optimization_ablations.py` + script CLI gọn (`scripts/query_cli.py`) để minh họa truy vấn EN/VI nhanh trên terminal/Colab, đồng thời tổng hợp bảng số liệu & biểu đồ cuối kỳ từ cả 4 thành viên.

---

## 3. Lộ trình Thực hiện Đề xuất (3 Tuần)

| Tuần | Mục tiêu chính | Deliverable chốt cuối tuần |
| :--- | :--- | :--- |
| **Tuần 1** | 3 thành viên còn lại pull `main` mới nhất (chuẩn `allenai/scifact`) và triển khai độc lập trên 3 nhánh `feat/*`. | Script chạy xong trên máy cá nhân / Colab, xuất file CSV kết quả vào `results/`. |
| **Tuần 2** | Mở Pull Request, review & merge vào `main`; chạy kiểm thử chéo & kiểm định thống kê toàn hệ thống. | Repo `main` tích hợp đủ 4 phần, tái lập được toàn bộ bảng số liệu và biểu đồ. |
| **Tuần 3** | Tổng hợp số liệu, đồng bộ biểu đồ, hoàn thiện báo cáo cuối kỳ & slide thuyết trình. | Báo cáo hoàn chỉnh + Slide + minh họa truy vấn nhanh qua CLI/Colab Notebook. |

---

## 4. Quy ước Git cho Cả Nhóm

```bash
# 1. Pull main mới nhất và tạo nhánh riêng theo phân công
git clone https://github.com/minhducht239/IR_Scifact.git
cd IR_Scifact
git checkout main && git pull origin main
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
- Đặt tên file kết quả riêng theo từng thí nghiệm (`multidataset_summary.csv`, `optimization_metrics.csv`, `error_taxonomy.md`, ...) để tránh ghi đè kết quả baseline gốc.
