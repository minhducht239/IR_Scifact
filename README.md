# Scientific Document Retrieval on SciFact (IT5411)

Hệ thống truy vấn tài liệu khoa học trên bộ dữ liệu **SciFact (BEIR)** — kết hợp **BM25 (Sparse)**, **Dense Text Embedding (`Qwen3-Embedding-0.6B`, `multilingual-e5-base`)**, **Hybrid Search (RRF & Score Fusion)** và **Cross-Encoder Reranking (`Qwen3-Reranker-0.6B`, `BAAI/bge-reranker-base`)**, kèm đánh giá chuẩn IR, phân tích lỗi, thực nghiệm truy vấn chéo ngôn ngữ **Tiếng Việt → Tiếng Anh** và ứng dụng **Streamlit Q&A**.

Hỗ trợ chạy đầy đủ cả **Local (Windows/Linux GPU)** lẫn **Google Colab (T4/L4/A100 GPU)**.

## Cấu trúc Dự án

```text
d:\IR_Scifact\
├── configs/config.yaml                # Cấu hình mô hình và siêu tham số
├── data/
│   ├── raw/scifact/                   # Bộ dữ liệu gốc BEIR SciFact
│   ├── processed/queries_vi.jsonl     # Tập 300 test claims dịch tiếng Việt
│   └── indexes/                       # Cache BM25 + FAISS indexes
├── src/
│   ├── data/                          # Tải dữ liệu & dịch truy vấn VI
│   ├── retrieval/                     # BM25, Dense (FAISS), Hybrid (RRF & Linear)
│   ├── reranking/                     # Cross-Encoder (BGE & Qwen3-Reranker)
│   ├── evaluation/                    # nDCG@k, P@k, R@k, MRR, MAP, Significance, Error Analysis
│   ├── qa/                            # Trích xuất câu bằng chứng & RAG Q&A
│   └── pipeline.py                    # Pipeline thống nhất cho thực nghiệm & Web App
├── scripts/
│   ├── 01_download_data.py            # Tải dữ liệu & EDA
│   ├── 02_build_indexes.py            # Xây dựng & cache BM25 + FAISS indexes
│   ├── 03_run_experiments.py          # Chạy thực nghiệm chính, ablation & significance test
│   ├── 04_error_analysis.py           # Phân tích lỗi tự động & vẽ biểu đồ
│   └── 05_eval_vietnamese.py          # Đánh giá truy vấn Tiếng Việt -> Corpus Tiếng Anh
├── notebooks/
│   └── SciFact_IR_Colab_Demo.ipynb    # Notebook chạy trọn gói trên Google Colab & Local
├── app/streamlit_app.py               # Ứng dụng Web Hỏi đáp & Trực quan hóa
├── run_demo.ps1                       # Script mở nhanh Web Demo trên Windows Local
├── PLAN_TEAM.md                       # Kế hoạch mở rộng & phân công 4 thành viên Nhóm 13
└── results/                           # Bảng kết quả (.csv), run files (.json), biểu đồ (.png), báo cáo lỗi (.md)
```

---

## Cách 1: Chạy trên Máy Local (Windows + GPU NVIDIA)

### 1. Kích hoạt môi trường ảo
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Chạy toàn bộ pipeline thực nghiệm (nếu cần chạy lại từ đầu)
```powershell
python scripts/01_download_data.py
python scripts/02_build_indexes.py
python scripts/03_run_experiments.py
python scripts/04_error_analysis.py
python scripts/05_eval_vietnamese.py
```

### 3. Khởi chạy ứng dụng Demo Web (Streamlit)
```powershell
.\run_demo.ps1
# hoặc:
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```
Mở trình duyệt tại `http://localhost:8501`.

---

## Cách 2: Chạy trên Google Colab (GPU T4 / L4 / A100)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/minhducht239/IR_Scifact/blob/main/notebooks/SciFact_IR_Colab_Demo.ipynb)

1. Nhấn nút **Open In Colab** ở trên (hoặc mở `https://colab.research.google.com/github/minhducht239/IR_Scifact/blob/main/notebooks/SciFact_IR_Colab_Demo.ipynb`).
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Chạy lần lượt các cell:
   - Tự động `git clone https://github.com/minhducht239/IR_Scifact.git` (hoặc bật `USE_GOOGLE_DRIVE = True` nếu muốn lưu cache index trên Drive).
   - Cài thư viện (`pip install -r requirements.txt` — giữ nguyên PyTorch CUDA có sẵn của Colab).
   - Tải dữ liệu + dựng index (hoặc xem ngay kết quả & biểu đồ đã có sẵn trong `results/`).
   - Chạy **Demo Hỏi đáp** ngay trong cell Notebook **hoặc** chạy cell **Cloudflare Quick Tunnel** để nhận link public `https://*.trycloudflare.com` mở toàn bộ giao diện Web Streamlit khi thuyết trình.
