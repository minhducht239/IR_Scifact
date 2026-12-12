<div align="center">

**ĐẠI HỌC BÁCH KHOA HÀ NỘI**  
**TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG**

---

### BÁO CÁO BÀI TẬP LỚN HỌC PHẦN
### HỆ THỐNG TRUY XUẤT THÔNG TIN (IT5411)

# XÂY DỰNG VÀ ĐÁNH GIÁ HỆ THỐNG TRUY VẤN TÀI LIỆU KHOA HỌC ĐA GIAI ĐOẠN TRÊN BỘ DỮ LIỆU `allenai/scifact`

**Giảng viên hướng dẫn:** PGS. TS. Lê Thanh Hương  
**Nhóm thực hiện:** Nhóm 13

| STT | Họ và tên | Vai trò chính |
| :---: | :--- | :--- |
| 1 | **Hoàng Trần Minh Đức** | Nhóm trưởng — Phương pháp truy xuất đa giai đoạn trên `allenai/scifact`, Corpus Scaling & FAISS ANN, Truy xuất mức câu |
| 2 | **Phạm Đức Mạnh** | Đánh giá tổng quát hóa Đa-Dataset BEIR (`NFCorpus`, `SCIDOCS`), `SciFact-Full` & 5-Fold Cross-Validation |
| 3 | **Phạm Đặng Mai Hương** | Truy vấn chéo ngôn ngữ Tiếng Việt → Tiếng Anh (`Translate-Test`, hiệu đính y sinh) & Phân loại lỗi định lượng |
| 4 | **Nguyễn Đức Quang** | Tối ưu truy xuất (BM25 + RM3 PRF, `bge-reranker-v2-m3`, Score Blending, In-Domain Fine-Tuning) & Notebook Demo |

**Mã nguồn dự án:** https://github.com/minhducht239/IR_Scifact  
**Hà Nội, năm 2026**

</div>

---

## TÓM TẮT (ABSTRACT)

Trong bối cảnh khối lượng công bố khoa học y sinh tăng trưởng theo cấp số nhân, việc tìm kiếm chính xác các bài báo và câu bằng chứng liên quan cho một phát biểu khoa học (*scientific claim*) đặt ra nhiều thách thức về lệch từ vựng chuyên ngành (*lexical mismatch*), thuật ngữ đồng nghĩa, biểu thức phủ định và khả năng mở rộng khi kho tài liệu lớn lên. Báo cáo này trình bày quá trình thiết kế, triển khai và đánh giá toàn diện một **hệ thống truy vấn thông tin khoa học đa giai đoạn** trên bộ dữ liệu chính chủ **`allenai/scifact`** (`5,183` abstracts khoa học, `809` train / `300` labeled dev claims kèm nhãn `SUPPORT`, `CONTRADICT`, `NEI` và chỉ số câu bằng chứng `evidence_sentences`).

Hệ thống kết hợp **Truy xuất thưa (BM25)** và **Truy xuất dày bằng text embedding (`Qwen/Qwen3-Embedding-0.6B`, `intfloat/multilingual-e5-base`)** thông qua **Hybrid Search** (Reciprocal Rank Fusion và Score Normalization + Linear Combination), sau đó xếp hạng lại tinh bằng **Cross-Encoder (`Qwen/Qwen3-Reranker-0.6B`, `BAAI/bge-reranker-v2-m3`, `BAAI/bge-reranker-base`)**, và mở rộng xuống tầng **Truy xuất Mức Câu Bằng chứng (Sentence-Level Evidence Retrieval)**. Các cấu hình được đánh giá chặt chẽ bằng bộ độ đo chuẩn IR (`nDCG@10`, `Precision@k`, `Recall@k`, `MRR`, `MAP`), kiểm định ý nghĩa thống kê (`Paired t-test`, `Wilcoxon Signed-Rank Test`) và nghiên cứu ablation. Toàn bộ thực nghiệm và demo truy vấn trực tiếp (Tiếng Anh & Tiếng Việt) được đóng gói sẵn để chạy trên **Google Colab / Kaggle**.

Kết quả thực nghiệm trên `allenai/scifact` (`dev`, 300 claims) cho thấy:
1. Pipeline đầy đủ **`Hybrid Linear (tuned BM25 + Qwen3-Emb) + Qwen3-Reranker-0.6B`** đạt **`nDCG@10 = 0.7753`**, **`Recall@10 = 0.8952`** — cải thiện **`+0.1045` điểm `nDCG@10`** so với BM25 cơ sở (`0.6708`, $p < 10^{-7}$). Trên riêng 188 claims có bằng chứng thực sự (`evidence`), `Hybrid + Qwen3-Reranker` đạt **`nDCG@10 = 0.9057`** (`SUPPORT = 0.9198`, `CONTRADICT = 0.8785`) với **Hit@10 = 97.9% (184/188)**.
2. **Phân tích lỗi định lượng** phát hiện **29/33 (87.9%)** lỗi ngoài Top-10 và **15/16 (93.8%)** trường hợp bỏ sót ngoài Top-100 thuộc nhóm **`NEI`** (không chứa bằng chứng thật trong abstract trích dẫn).
3. Ở **Truy xuất Mức Câu Bằng chứng 2 tầng**, `Qwen3-Reranker-0.6B` đạt `Sentence nDCG@5 = 0.7854` (Oracle) và `0.6794` (End-to-End Top-10 abstracts, `Recall@5 = 0.7483`, `MRR@10 = 0.7285`).
4. Khi **mở rộng kho tài liệu gần 20 lần (`5.2K → 100K` abstracts y sinh)**, BM25 suy giảm mạnh nhất (`-15.9%`) trong khi `Hybrid + Qwen3-Reranker` chỉ giảm `-8.5%`; đồng thời chỉ mục **FAISS HNSW (`efSearch=256`)** tăng tốc truy vấn vector **17.6 lần** (`2.03 ms/q` so với `35.71 ms/q` của `IndexFlatIP`) với tổn thất `nDCG@10` chỉ `-0.0008`.
5. Hệ thống tổng quát hóa tốt Zero-Shot trên `SciFact-Full` (`1,109` claims, `0.7735`), `NFCorpus` nhãn đa mức `0/1/2` (`0.3867`, $+8.14$ điểm vs BM25) và `SCIDOCS` (`25.6K` docs, `1,000` queries, `0.2046`, $+36.0\%$ vs BM25).
6. Với **truy vấn Tiếng Việt → Corpus Tiếng Anh**, `Direct Hybrid + Qwen3-Reranker` đạt **`nDCG@10 = 0.7258`** (giữ **93.8%** hiệu năng tiếng Anh, gần ngang **Translate-Test `0.7303`** mà không cần tầng dịch máy), và việc hiệu đính thuật ngữ y sinh tiếng Việt giúp tăng thêm **`+3.12` điểm** (`0.7605 → 0.7917`).
7. **In-Domain Fine-Tuning** `multilingual-e5-base` không rò rỉ dữ liệu (chỉ trên 809 `train` claims) nâng điểm EN→EN từ `0.6938 → 0.7729` (`+7.91`, chỉ tốn `1.2 ms/q`), chuyển giao mạnh sang VI→EN (`0.5988 → 0.6810`, `+8.22`), nhưng làm rõ đánh đổi *catastrophic forgetting* trên bộ ngoài miền `NFCorpus` (`0.3264 → 0.2740`).

---

## MỤC LỤC

- **Chương 1. Mô tả Đề tài**
- **Chương 2. Sơ lược Cách tiếp cận và Cơ sở Lý thuyết Truy xuất Thông tin**
- **Chương 3. Các Mô hình Lựa chọn**
- **Chương 4. Bộ Dữ liệu Thử nghiệm và Tiền xử lý**
- **Chương 5. Kết quả Thực nghiệm và Nghiên cứu Ablation**
- **Chương 6. Phân tích Lỗi và Minh họa Kết quả Truy vấn**
- **Chương 7. Kết luận và Hướng Phát triển**
- **Tài liệu Tham khảo**
- **Phụ lục: Hướng dẫn Chạy Demo và Tái lập Thực nghiệm trên Google Colab / Kaggle**

---

# CHƯƠNG 1. MÔ TẢ ĐỀ TÀI

## 1.1. Đặt vấn đề và Bối cảnh Nghiên cứu

Khối lượng ấn phẩm khoa học, đặc biệt trong lĩnh vực y sinh học (PubMed, S2ORC, CORD-19), hiện đạt hàng chục triệu bài báo và tiếp tục tăng hàng triệu bài mỗi năm. Khi các nhà nghiên cứu, bác sĩ lâm sàng hoặc hệ thống kiểm chứng thông tin (*scientific fact-checking*) cần đối chiếu một phát biểu khoa học cụ thể — chẳng hạn *"Bổ sung axit folic liều cao và vitamin B12 không ảnh hưởng đến tiến triển bệnh thận mạn"* — họ phải nhanh chóng xác định chính xác một vài bản tóm tắt (*abstract*) và câu bằng chứng (*evidence sentences*) liên quan nhất trong hàng nghìn đến hàng trăm nghìn tài liệu.

Các hệ thống tìm kiếm truyền thống dựa hoàn toàn vào khớp từ khóa như **BM25** tuy rất nhanh và chính xác khi truy vấn chứa tên gene, mã protein hay hợp chất hóa học đặc thù (ví dụ `CYP2D6`, `PGAM1`, `CD4+`), nhưng lại gặp hai hạn chế cốt lõi trong văn bản khoa học:
1. **Khoảng cách từ vựng (*Lexical Mismatch*):** Phát biểu khoa học thường diễn đạt lại (*paraphrase*) hoặc dùng thuật ngữ đồng nghĩa so với abstract gốc. Thống kê thực nghiệm trên tập đánh giá `allenai/scifact` cho thấy tỷ lệ trùng lặp từ khóa trung bình giữa claim và abstract trích dẫn chỉ đạt **48.83%** (hơn một nửa từ khóa truy vấn không xuất hiện trực tiếp trong tài liệu đích).
2. **Thiếu hiểu biết ngữ nghĩa và quan hệ phủ định:** Các câu mâu thuẫn (*CONTRADICT*) thường đảo nghĩa hoặc thay đổi cấu trúc diễn đạt, khiến mô hình thuần từ khóa bỏ sót hoặc xếp hạng thấp tài liệu chứa bằng chứng phản bác.

Ngược lại, các mô hình **Dense Retrieval (Bi-Encoder)** nắm bắt tốt ngữ nghĩa tương đồng và hỗ trợ truy vấn đa ngôn ngữ (ví dụ câu hỏi tiếng Việt trên kho tài liệu tiếng Anh), nhưng biểu diễn toàn bộ abstract vào một vector cố định duy nhất dẫn đến mất mát chi tiết khi gặp tên thực thể hiếm hoặc từ viết tắt y sinh. Do đó, xu hướng chủ đạo trong truy xuất thông tin hiện đại là **kiến trúc đa giai đoạn (Multi-Stage Retrieval)**: kết hợp tìm kiếm lai (**Hybrid Search**: Sparse + Dense) ở giai đoạn thu hẹp ứng viên để tối ưu **Recall**, sau đó dùng **Cross-Encoder Reranker** tương tác sâu theo từng cặp `(truy vấn, tài liệu)` ở giai đoạn tinh chỉnh để tối ưu chất lượng xếp hạng đầu danh sách (**nDCG@10**, **P@1**, **MRR**).

## 1.2. Phát biểu Bài toán

Cho một tập tài liệu khoa học (corpus) gồm $N$ bài báo $\mathcal{D} = \{d_1, d_2, \dots, d_N\}$, trong đó mỗi tài liệu $d_i = (t_i, S_i)$ gồm tiêu đề $t_i$ và danh sách câu tóm tắt $S_i = [s_{i,0}, s_{i,1}, \dots, s_{i,m_i-1}]$. Cho một phát biểu khoa học đầu vào (query/claim) $q$ (có thể viết bằng tiếng Anh hoặc tiếng Việt). Hệ thống cần giải quyết hai bài toán truy xuất liên hoàn:

1. **Bài toán 1 — Truy xuất Tài liệu (Abstract Retrieval):** Xây dựng hàm chấm điểm $f_{\text{doc}}(q, d) \in \mathbb{R}$ nhằm sinh ra danh sách xếp hạng Top-$K$ tài liệu $[d_{\pi(1)}, \dots, d_{\pi(K)}]$ sao cho các tài liệu chứa bằng chứng liên quan nằm ở các vị trí cao nhất.
2. **Bài toán 2 — Truy xuất Mức Câu Bằng chứng (Sentence-Level Evidence Retrieval):** Từ tập Top-$K_{\text{abs}}$ tài liệu ứng viên thu được ở Bài toán 1, xây dựng hàm chấm điểm mức câu $f_{\text{sent}}(q, s_{i,j}; t_i) \in \mathbb{R}$ để xếp hạng và trích xuất đúng các câu bằng chứng cốt lõi (`evidence_sentences`) hỗ trợ hoặc phản bác phát biểu $q$.

## 1.3. Mục tiêu và Phạm vi Thực hiện

Bám sát định hướng học phần **IT5411**, đề tài tập trung 100% vào **chất lượng, tính khoa học và khả năng mở rộng của hệ thống truy vấn cốt lõi**, gồm 6 mục tiêu cụ thể:
1. Xây dựng hoàn chỉnh pipeline truy xuất đa giai đoạn trên nguồn dữ liệu chính chủ **`allenai/scifact`**: `BM25` → `Dense Retrieval` → `Hybrid Search (RRF & Linear Fusion)` → `Cross-Encoder Reranking` → `Sentence-Level Evidence Retrieval`.
2. Định lượng đóng góp của từng thành phần thông qua ma trận **Ablation Study** công bằng (cùng tập truy vấn, cùng ground truth, tuyệt đối không rò rỉ dữ liệu) kết hợp **kiểm định ý nghĩa thống kê** (`Paired t-test`, `Wilcoxon`).
3. Khai thác cấu trúc đặc thù của `allenai/scifact` để phân rã hiệu năng theo nhóm nhãn (`SUPPORT` vs `CONTRADICT` vs `NEI`) và xây dựng **bảng phân loại lỗi định lượng (Error Taxonomy)** kèm các case study cụ thể.
4. Kiểm chứng khả năng **mở rộng quy mô kho tài liệu** (`5.2K → 25K → 50K → 100K` abstracts y sinh) và đánh đổi hiệu năng của các chỉ mục **FAISS ANN** (`IndexFlatIP`, `IVF-Flat`, `HNSW`, `IVF-PQ`).
5. Đánh giá khả năng **tổng quát hóa Zero-Shot** sang các bộ dữ liệu khoa học đa dạng hơn (`SciFact-Full 1,109 claims`, `5-Fold CV`, `NFCorpus` nhãn đa mức `0/1/2`, `SCIDOCS` 25.6K docs / 1,000 queries) và kiểm chứng **In-Domain Fine-Tuning** không rò rỉ dữ liệu.
6. Nghiên cứu **truy vấn chéo ngôn ngữ Tiếng Việt → Corpus Tiếng Anh** (so sánh `Direct Cross-lingual`, `Translate-Test`, và ảnh hưởng của chất lượng dịch thuật ngữ y sinh) cùng **notebook demo tương tác chạy trực tiếp trên Google Colab / Kaggle**.

## 1.4. Phạm vi Nghiên cứu và Tổng quan Kết quả Đạt được

Đề tài tập trung hoàn toàn vào phương pháp luận, mô hình và đánh giá thực nghiệm trong lĩnh vực **Truy xuất Thông tin (Information Retrieval)** — không đi sâu vào thiết kế giao diện web hay vận hành hạ tầng phần mềm. Toàn bộ quy trình thực nghiệm (từ truy xuất tài liệu, truy xuất câu bằng chứng, mở rộng kho 100K tài liệu, đánh giá đa-dataset BEIR, truy vấn tiếng Việt đến in-domain fine-tuning), bộ dữ liệu kết quả và 13 biểu đồ phân tích (`fig1`–`fig13`) đều có thể tái lập và chạy demo trực tiếp trên môi trường GPU đám mây miễn phí (**Google Colab T4** hoặc **Kaggle T4/P100**).

---

# CHƯƠNG 2. SƠ LƯỢC CÁCH TIẾP CẬN VÀ CƠ SỞ LÝ THUYẾT TRUY XUẤT THÔNG TIN

## 2.1. Sơ lược Cách tiếp cận Đa giai đoạn (Multi-Stage Retrieval)

Việc chạy trực tiếp một mô hình Cross-Encoder trên toàn bộ kho tài liệu có độ phức tạp $\mathcal{O}(|\mathcal{D}|)$ lượt suy luận Transformer cho mỗi truy vấn — bất khả thi khi $|\mathcal{D}|$ đạt hàng nghìn đến hàng trăm nghìn văn bản. Vì vậy, đề tài áp dụng cách tiếp cận hình phễu **3 tầng (Multi-Stage Funnel)**:

```mermaid
flowchart LR
    Q["Claim / Query\n(EN hoặc VI)"] --> S1A["Stage 1a: Sparse Retrieval\nBM25 (Chỉ mục đảo)"]
    Q --> S1B["Stage 1b: Dense Retrieval\nBi-Encoder + FAISS (Flat / HNSW / IVF)"]
    S1A -->|"Top-100 Sparse"| F["Stage 1c: Hybrid Fusion\nRRF / Linear (Min-Max, Z-Score)"]
    S1B -->|"Top-100 Dense"| F
    F -->|"Top-N (N=20..50)"| S2["Stage 2: Cross-Encoder Reranker\nQwen3-Reranker-0.6B / bge-v2-m3 / bge-base"]
    S2 -->|"Top-K Abstracts"| S3["Stage 3: Sentence Evidence Retrieval\nTitle + Pre-split Sentences Ranking"]
    S2 --> Eval1["Đánh giá Abstract IR\n(nDCG@10, P@k, R@k, MRR, MAP)"]
    S3 --> Eval2["Đánh giá Sentence IR\n(Sent nDCG@5, R@3/5, MRR)"]
```

- **Tầng 1 (Candidate Generation — < 20 ms/truy vấn):** Kết hợp BM25 và Dense Retrieval để thu hẹp từ $5,183$ (hoặc $100,000$) abstracts xuống $N \in \{20, 50\}$ ứng viên giàu tiềm năng nhất, ưu tiên tối đa hóa **Recall@50**.
- **Tầng 2 (Fine-grained Reranking — 0.1–2.0 s/truy vấn):** Cross-Encoder đọc đồng thời toàn bộ cặp `(claim, title + abstract)` với cơ chế *full cross-attention* giữa mọi token truy vấn và tài liệu để sắp xếp chính xác nhất lên Top-10.
- **Tầng 3 (Sentence-Level Evidence Extraction):** Tách các abstract Top-$K$ ($K \in \{1, 3, 5, 10\}$) thành từng câu chuẩn từ `allenai/scifact`, ghép ngữ cảnh tiêu đề (`"{title}: {sentence}"`) và chấm điểm lại để trích xuất chính xác các câu bằng chứng cốt lõi.

## 2.2. Truy xuất Thưa (Sparse Retrieval): BM25, Chỉ mục Đảo và RM3 PRF

### 2.2.1. Mô hình xác suất Okapi BM25
BM25 (Robertson & Zaragoza, 2009) chấm điểm mức độ liên quan giữa truy vấn $q$ và tài liệu $d$ dựa trên tần suất từ $f(t, d)$, độ dài tài liệu $|d|$ so với độ dài trung bình $\text{avgdl}$, và trọng số nghịch đảo tần suất tài liệu $\text{IDF}(t)$:

$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

$$\text{IDF}(t) = \ln\left(\frac{N - n(t) + 0.5}{n(t) + 0.5}\right)$$

trong đó $k_1$ điều chỉnh độ bão hòa tần suất từ (mặc định $k_1 = 1.5$), $b \in [0, 1]$ điều chỉnh mức phạt độ dài tài liệu (mặc định $b = 0.75$), và các từ có $\text{IDF}(t) < 0$ được gán sàn $\epsilon \cdot \overline{\text{IDF}}$ ($\epsilon = 0.25$).

### 2.2.2. Biểu diễn Chỉ mục Đảo (Inverted Index) cho Quy mô Lớn
Khi mở rộng kho tài liệu lên $100,000$ bản tóm tắt, việc quét tuyến tính toàn bộ tài liệu cho mỗi truy vấn trở nên kém hiệu quả. Thay vào đó, trọng số BM25 của mỗi cặp `(tài liệu, thuật ngữ)` được tiền tính và lưu dưới dạng **chỉ mục đảo ma trận thưa** $W \in \mathbb{R}^{N \times |V|}$ (truy cập trực tiếp theo danh sách đăng tải *posting list* của từng từ khóa $t \in q$). Nhờ chỉ cộng đúng các tài liệu chứa từ khóa truy vấn, độ phức tạp truy vấn giảm từ $\mathcal{O}(N \cdot |q|)$ xuống $\mathcal{O}(\sum_{t \in q} n(t))$, cho kết quả xếp hạng tương đương tuyệt đối 100% (`nDCG@10 = 0.6708`) với độ trễ chỉ `0.12 ms/truy vấn` (5K docs) và `0.78 ms/truy vấn` (100K docs).

### 2.2.3. Mở rộng Truy vấn bằng Phản hồi Liên quan Giả (RM3 PRF)
Để kiểm chứng khả năng giảm lệch từ vựng ở tầng từ khóa, nhóm cài đặt biến thể **RM3 Pseudo-Relevance Feedback**: từ Top-$k_d$ tài liệu đứng đầu của lượt tìm BM25 ban đầu, ước lượng phân phối ngôn ngữ phản hồi $P(w \mid F)$ có trọng số theo điểm BM25 chuẩn hóa, giữ lại Top-$k_t$ từ khóa nổi bật nhất và nội suy với phân phối truy vấn gốc $P(w \mid Q)$:

$$P_{\text{RM3}}(w \mid Q, F) = \lambda \cdot P(w \mid Q) + (1 - \lambda) \cdot P(w \mid F)$$

## 2.3. Truy xuất Dày (Dense Retrieval) và Chỉ mục Vector FAISS

### 2.3.1. Kiến trúc Bi-Encoder và Chiến lược Pooling
Mô hình Bi-Encoder ánh xạ độc lập truy vấn $q$ và tài liệu $d$ sang không gian vector chuẩn hóa đơn vị $\mathbb{R}^m$ thông qua hai lượt forward riêng biệt: $\mathbf{v}_q = \frac{E_Q(q)}{\|E_Q(q)\|_2}$ và $\mathbf{v}_d = \frac{E_D(d)}{\|E_D(d)\|_2}$. Độ tương đồng ngữ nghĩa được tính bằng tích vô hướng (tương đương độ tương đồng Cosine):

$$s_{\text{dense}}(q, d) = \mathbf{v}_q^\top \mathbf{v}_d \in [-1, 1]$$

Hai cơ chế trích xuất vector (*pooling*) được cài đặt đúng theo đặc tả từng họ mô hình:
- **Mean Pooling** (dùng cho `intfloat/multilingual-e5-base`): lấy trung bình các vector ẩn lớp cuối trên toàn bộ token không phải padding.
- **Last-Token Pooling với Left-Padding** (dùng cho `Qwen/Qwen3-Embedding-0.6B`, kiến trúc decoder-only nhân quả): lấy vector ẩn tại token cuối cùng vì đây là vị trí duy nhất đã tích hợp ngữ cảnh toàn chuỗi thông qua causal self-attention.

### 2.3.2. Chỉ mục Tìm kiếm Vector Chính xác và Xấp xỉ (FAISS Exact vs ANN)
Toàn bộ vector tài liệu được lập chỉ mục bằng thư viện **FAISS** với 4 cấu trúc nhằm đánh giá đánh đổi *Chất lượng – Độ trễ – Bộ nhớ RAM* ở quy mô $100,000$ tài liệu:
1. **`IndexFlatIP` (Exact Search):** Quét vét cạn toàn bộ $N$ vector, đảm bảo `ANN Recall = 1.0`, độ phức tạp $\mathcal{O}(N \cdot m)$.
2. **`IndexIVFFlat` (Inverted File Index):** Phân cụm không gian vector thành $n_{\text{list}}$ cụm bằng K-Means (ví dụ $n_{\text{list}} = 256$). Khi truy vấn chỉ tìm trong $n_{\text{probe}}$ cụm gần nhất, giảm tính toán xấp xỉ $n_{\text{list}} / n_{\text{probe}}$ lần.
3. **`IndexHNSWFlat` (Hierarchical Navigable Small World):** Xây dựng đồ thị đa tầng thế giới nhỏ ($M = 32$, `efConstruction = 100`), duyệt tham lam từ tầng thô xuống tầng tinh theo tham số `efSearch` với độ phức tạp truy vấn tiệm cận $\mathcal{O}(\log N)$.
4. **`IndexIVFPQ` (Inverted File + Product Quantization):** Chia vector $m$ chiều thành $m_{\text{sub}} = 64$ vector con và lượng tử hóa mỗi đoạn thành mã $8$-bit ($256$ tâm cụm), nén bộ nhớ RAM khoảng $35$–$48$ lần so với lưu float32 nguyên gốc.

## 2.4. Tìm kiếm Lai (Hybrid Search Fusion)

Kết hợp danh sách ứng viên Top-$M$ ($M = 100$) từ BM25 và Dense bằng 2 họ phương pháp:

1. **Reciprocal Rank Fusion (RRF & Weighted RRF)** (Cormack et al., 2009): Chỉ sử dụng thứ hạng $\text{rank}(d)$, hoàn toàn bất biến với thang đo điểm số khác nhau giữa BM25 ($[0, +\infty)$) và Cosine ($[-1, 1]$):
   $$s_{\text{RRF}}(q, d) = \frac{w_{\text{bm25}}}{k + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{dense}}}{k + \text{rank}_{\text{dense}}(d)}$$
   trong đó $k$ là hằng số làm mượt (mặc định $k = 60$, được khảo sát ablation với $k \in \{10, 30, 60, 100\}$ và biến thể trọng số $w_{\text{bm25}}, w_{\text{dense}}$).

2. **Chuẩn hóa Điểm và Tổ hợp Tuyến tính (Score Normalization + Linear Fusion):** Giữ lại thông tin khoảng cách điểm số (điều mà RRF bỏ qua) bằng cách chuẩn hóa điểm của từng nguồn theo **Min-Max** ($\tilde{s}_i = \frac{s_i - s_{\min}}{s_{\max} - s_{\min}}$) hoặc **Z-Score** ($\tilde{s}_i = \frac{s_i - \mu}{\sigma}$), sau đó gộp tuyến tính:
   $$s_{\text{linear}}(q, d) = \alpha \cdot \tilde{s}_{\text{dense}}(q, d) + (1 - \alpha) \cdot \tilde{s}_{\text{bm25}}(q, d)$$
   Trọng số $\alpha \in [0.1, 0.9]$ được tinh chỉnh hoàn toàn trên tập `train` (hoặc 5-fold CV) trước khi đánh giá trên `dev`.

## 2.5. Xếp hạng lại Tinh bằng Cross-Encoder (Stage 2)

Khác với Bi-Encoder mã hóa độc lập, **Cross-Encoder** nối trực tiếp truy vấn và tài liệu thành một chuỗi duy nhất $[q; d]$ để mọi token truy vấn thực hiện *self-attention* trực tiếp lên mọi token của abstract. Hệ thống hỗ trợ thống nhất 2 cơ chế chấm điểm Cross-Encoder:

1. **Sequence Classification Cross-Encoder** (`BAAI/bge-reranker-base`, `BAAI/bge-reranker-v2-m3`): Đưa cặp `(q, d)` qua encoder XLM-RoBERTa và lấy logit đầu ra tại lớp phân loại tuyến tính gắn trên token `[CLS]`.
2. **Causal LM Yes/No Pointwise Reranker** (`Qwen/Qwen3-Reranker-0.6B`): Định dạng cặp `(Instruct, Query, Document)` theo khung hội thoại chính thức của Qwen3 và tính xác suất chuẩn hóa giữa hai token mục tiêu `"yes"` và `"no"` tại vị trí sinh tiếp theo:
   $$s_{\text{Qwen3-rr}}(q, d) = \frac{\exp(z_{\text{yes}})}{\exp(z_{\text{yes}}) + \exp(z_{\text{no}})} \in (0, 1)$$

Ngoài ra, nhóm khảo sát thêm cơ chế **Score Blending** kết hợp điểm Stage 1 và Stage 2 ($s_{\text{blend}} = \beta \tilde{s}_{\text{rerank}} + (1 - \beta) \tilde{s}_{\text{hybrid}}$) và **Ensemble Reranker** kết hợp 2 Cross-Encoder khác kiến trúc (`Qwen3-Reranker` + `bge-reranker-v2-m3`).

## 2.6. Chiến lược Truy vấn Chéo Ngôn ngữ (VI → EN)

Để truy vấn kho tài liệu khoa học tiếng Anh bằng câu hỏi tiếng Việt, báo cáo so sánh đối chứng hai kiến trúc kinh điển:
- **Direct Cross-Lingual Retrieval (VI → EN trực tiếp):** Dùng mô hình embedding và reranker đa ngôn ngữ (`multilingual-e5-base`, `Qwen3-Embedding-0.6B`, `bge-reranker-v2-m3`, `Qwen3-Reranker-0.6B`) ánh xạ thẳng truy vấn tiếng Việt vào cùng không gian biểu diễn với abstract tiếng Anh. Ưu điểm: kiến trúc gọn, không cộng thêm độ trễ hay lỗi dịch máy.
- **Translate-Test (VI → EN → EN Pipeline):** Dịch ngược truy vấn tiếng Việt sang tiếng Anh bằng mô hình dịch máy cục bộ (`facebook/nllb-200-distilled-600M`), sau đó chạy toàn bộ pipeline tiếng Anh (BM25 + Dense + Hybrid + Reranker). Ưu điểm: tận dụng lại sức mạnh khớp từ khóa BM25 trên tiếng Anh.

## 2.7. Các Độ đo Đánh giá IR và Kiểm định Thống kê

Toàn bộ các thực nghiệm sử dụng chuẩn tính toán TREC/BEIR:

- **$\text{nDCG}@k$** (độ đo chính, hỗ trợ cả nhãn nhị phân $r_i \in \{0, 1\}$ trên SciFact/SCIDOCS và nhãn đa mức $r_i \in \{0, 1, 2\}$ trên NFCorpus):
  $$\text{DCG}@k = \sum_{i=1}^{k} \frac{2^{r_i} - 1}{\log_2(i + 1)}, \qquad \text{nDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$$
- **$\text{Precision}@k$** và **$\text{Recall}@k$**:
  $$P@k = \frac{|\text{Rel}(q) \cap \text{Top}_k(q)|}{k}, \qquad R@k = \frac{|\text{Rel}(q) \cap \text{Top}_k(q)|}{|\text{Rel}(q)|}$$
- **$\text{MRR}@k$** (Mean Reciprocal Rank) và **$\text{MAP}$** (Mean Average Precision):
  $$\text{MRR}@k = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_1(q)}, \qquad \text{AP}(q) = \frac{1}{|\text{Rel}(q)|} \sum_{i=1}^{K} P@i \cdot \mathbb{I}[d_i \in \text{Rel}(q)]$$
- **Kiểm định ý nghĩa thống kê:** So sánh từng cặp hệ thống trên phân bố `nDCG@10` theo từng truy vấn bằng **Paired two-sided t-test** và **Wilcoxon Signed-Rank Test** (phi tham số, không giả định phân phối chuẩn), kèm thống kê số lượng truy vấn *Thắng / Thua / Hòa (W/L/T)*.

---

# CHƯƠNG 3. CÁC MÔ HÌNH LỰA CHỌN

## 3.1. Tổng quan và Tiêu chí Lựa chọn Mô hình

Việc lựa chọn mô hình trong đề tài bám sát 4 tiêu chí trọng tâm của bài toán truy xuất thông tin khoa học hiện đại:
1. **Năng lực tổng quát hóa Zero-Shot trên miền y sinh:** Biểu diễn tốt thuật ngữ chuyên ngành, diễn đạt khoa học (*paraphrase*) và cấu trúc phủ định mà không phụ thuộc dữ liệu gán nhãn riêng của từng bộ thử nghiệm.
2. **Hỗ trợ đa ngôn ngữ (Tiếng Anh & Tiếng Việt):** Cho phép truy vấn trực tiếp bằng tiếng Việt trên kho tài liệu tiếng Anh (*Direct Cross-Lingual IR*) và đối chứng với phương pháp dịch truy vấn (*Translate-Test*).
3. **Tính đa dạng kiến trúc để so sánh đối chứng:** Bao quát đủ 4 nhóm mô hình đại diện trong IR — mô hình xác suất từ khóa (**BM25**), Bi-Encoder nền Encoder (**XLM-RoBERTa**), Bi-Encoder nền Decoder có chỉ dẫn (**Qwen3**), và Cross-Encoder (cả dạng phân loại chuỗi `SeqCls` lẫn dạng suy luận xác suất `Yes/No` trên Causal LM).
4. **Tính gọn nhẹ và tái lập trên GPU đám mây phổ thông:** Toàn bộ mô hình có quy mô dưới `0.6B` tham số, chạy mượt mà trên GPU **T4 / P100** miễn phí của **Google Colab** và **Kaggle**.

Bảng 3.1 tổng hợp danh mục 7 mô hình và thuật toán được lựa chọn cho các thực nghiệm đối chứng:

| Vai trò trong Pipeline IR | Tên mô hình / Thuật toán | Họ kiến trúc & Quy mô | Chiều vector / Ngữ cảnh | Lý do lựa chọn |
| :--- | :--- | :--- | :---: | :--- |
| **Sparse (Stage 1a)** | `Okapi BM25` *(+ RM3 PRF)* | Xác suất TF-IDF, chỉ mục đảo | Từ vựng mở | Baseline kinh điển của IR; cực mạnh trong khớp chính xác tên gene, protein, hoạt chất hóa học |
| **Dense Chính (Stage 1b)** | `Qwen/Qwen3-Embedding-0.6B` | Qwen3 Decoder-only (~0.6B) | 1,024 / 512 tok | Bi-encoder thế hệ mới dẫn đầu MTEB/BEIR, hỗ trợ *instruction-aware retrieval* và 100+ ngôn ngữ |
| **Dense Đối chứng (Stage 1b)** | `intfloat/multilingual-e5-base` | XLM-RoBERTa-base (278M) | 768 / 512 tok | Chuẩn mực nhẹ cho truy xuất đa ngôn ngữ, phù hợp cho mở rộng 100K tài liệu và thử nghiệm *In-Domain Fine-Tuning* |
| **Reranker 1 (Stage 2)** | `BAAI/bge-reranker-base` | XLM-RoBERTa-base (278M) | SeqCls / 512 tok | Cross-encoder nhẹ, tốc độ cao, làm mốc so sánh nền cho tầng xếp hạng lại |
| **Reranker 2 (Stage 2)** | `BAAI/bge-reranker-v2-m3` | XLM-RoBERTa-large (568M) | SeqCls / 512 tok | Cross-encoder đa ngôn ngữ mạnh thuộc họ BGE-M3, cầu nối giữa `bge-base` và `Qwen3-Reranker` |
| **Reranker Chính (Stage 2 & 3)** | `Qwen/Qwen3-Reranker-0.6B` | Qwen3 Causal LM (~0.6B) | Yes/No / 640 tok | Suy luận ngữ nghĩa sâu cho cặp *(claim, abstract)* và *(claim, sentence)* ở cả EN và VI |
| **Dịch truy vấn (Baseline VI)** | `facebook/nllb-200-distilled-600M` | Seq2Seq Transformer (600M) | 256 tok | Phục vụ thí nghiệm đối chứng *Translate-Test (VI → EN → EN)* hoàn toàn tái lập |

## 3.2. Phân tích Các Mô hình Truy xuất Giai đoạn 1 (Sparse & Dense Bi-Encoder)

### 3.2.1. Okapi BM25 và Khả năng Bổ trợ Thực thể Y sinh
Trong văn bản khoa học, các thực thể hiếm như mã gene (`PPM1D`, `p53`), tên thuốc (`ivermectin`, `albendazole`) hoặc bệnh lý đặc thù (`onchocerciasis`) mang giá trị $\text{IDF}$ rất cao. Mô hình BM25 giúp nhận diện chính xác tuyệt đối các tài liệu chứa đúng thực thể ngay cả khi ngữ cảnh tổng thể của tiêu đề trừu tượng hơn truy vấn. Để phù hợp hơn với văn bản y sinh, đề tài khảo sát thêm các biến thể tinh chỉnh tham số $(k_1, b)$, tăng trọng số tiêu đề (*title boost*), chuẩn hóa ký tự Hy Lạp (`α/β/γ`) và mở rộng truy vấn **RM3 Pseudo-Relevance Feedback**.

### 3.2.2. Hai Đại diện Bi-Encoder: `multilingual-e5-base` vs `Qwen3-Embedding-0.6B`
Hai mô hình Bi-Encoder được chọn đại diện cho hai thế hệ kiến trúc biểu diễn văn bản khác nhau rõ rệt:
- **`intfloat/multilingual-e5-base` (Encoder-only, đối xứng đa ngôn ngữ):** Dựa trên XLM-RoBERTa-base (278M tham số, vector 768 chiều), huấn luyện bằng *weakly-supervised contrastive learning* trên hàng tỷ cặp văn bản đa ngôn ngữ. Mô hình sử dụng tiền tố bất đối xứng bắt buộc **`"query: "`** cho truy vấn và **`"passage: "`** cho tài liệu, kết hợp **Mean Pooling** để tổng hợp biểu diễn toàn chuỗi. Với kích thước nhỏ gọn, `mE5-base` đặc biệt phù hợp làm nền cho hai bài toán thực nghiệm chuyên sâu: mở rộng kho tài liệu lên **100,000 abstracts** (và đánh giá chỉ mục FAISS ANN) và kiểm chứng **In-Domain Fine-Tuning** với hàm mất mát tương phản *MultipleNegativesRankingLoss* trên bộ ba *(query, positive, BM25 hard negative)*.
- **`Qwen/Qwen3-Embedding-0.6B` (Decoder-only, có chỉ dẫn tác vụ):** Khác với họ BERT/RoBERTa hai chiều, `Qwen3-Embedding` khai thác nền tảng mô hình ngôn ngữ lớn (0.6B tham số, vector 1,024 chiều) với cơ chế **Last-Token Pooling** (trích xuất trạng thái ẩn của token cuối cùng sau khi đã gom toàn bộ ngữ cảnh nhân quả). Điểm mạnh nổi bật là khả năng định hướng không gian biểu diễn theo đúng tác vụ kiểm chứng khoa học thông qua chỉ dẫn truy vấn (*Task Instruction*):
  > `Instruct: Given a scientific claim, retrieve relevant scientific paper abstracts that support or refute the claim`  
  > `Query: {claim}`  
  (trong khi tài liệu được mã hóa trực tiếp không kèm chỉ dẫn). Cơ chế này giúp phân tách tốt hơn giữa các bài báo cùng chủ đề rộng và bài báo thực sự chứa bằng chứng ủng hộ hoặc bác bỏ phát biểu.

## 3.3. Phân tích Các Mô hình Xếp hạng lại (Cross-Encoder — Stage 2 & Stage 3)

Do Bi-Encoder nén toàn bộ một abstract ~200 từ vào duy nhất một vector cố định, thông tin tương tác chi tiết giữa từng cụm từ (chẳng hạn mối quan hệ nhân quả *"A ức chế B"* so với *"A kích thích B"*, hay ngữ cảnh phủ định *"không ảnh hưởng"*) dễ bị suy hao. Tầng **Cross-Encoder** khắc phục triệt để giới hạn này bằng cách cho phép mọi token của truy vấn chú ý chéo trực tiếp (*full token-level cross-attention*) lên mọi token của tài liệu:

1. **Nhóm Cross-Encoder Phân loại Chuỗi (`bge-reranker-base` & `bge-reranker-v2-m3`):** Tiếp nối đầu vào `[CLS] q [SEP] d [SEP]` qua XLM-RoBERTa và chiếu biểu diễn `[CLS]` qua một lớp tuyến tính để thu điểm liên quan $s(q, d) \in \mathbb{R}$. Trong đó `bge-reranker-base` (278M) ưu tiên tốc độ, còn `bge-reranker-v2-m3` (568M) được huấn luyện đa ngôn ngữ quy mô lớn giúp xử lý vượt trội các cặp truy vấn Tiếng Việt – tài liệu Tiếng Anh.
2. **Cross-Encoder Suy luận theo Chỉ dẫn (`Qwen/Qwen3-Reranker-0.6B`):** Định dạng bài toán xếp hạng như một tác vụ đánh giá nhị phân có chỉ dẫn (*Instruction-Following Pointwise Reranking*): mô hình nhận bộ ba `(Instruct, Query, Document)` và ước lượng xác suất liên quan chuẩn hóa trên đúng hai token `"yes"` và `"no"`:
   $$s_{\text{Qwen3-rr}}(q, d) = \frac{\exp(z_{\text{yes}})}{\exp(z_{\text{yes}}) + \exp(z_{\text{no}})} \in (0, 1)$$
   Ưu điểm cốt lõi của cách tiếp cận này là tận dụng trực tiếp tri thức y sinh tiền huấn luyện của mô hình nền tảng Qwen3 để nhận diện cả bằng chứng đồng thuận (`SUPPORT`) lẫn bằng chứng phản bác (`CONTRADICT`), đồng thời hoạt động liền mạch ở **Tầng 3 (Truy xuất Mức Câu)** khi thay tài liệu bằng cặp `"{title}: {sentence}"`.

---

# CHƯƠNG 4. BỘ DỮ LIỆU THỬ NGHIỆM VÀ TIỀN XỬ LÝ

## 4.1. Bộ Dữ liệu Chính thức `allenai/scifact` và Đối chiếu với BEIR

Dự án sử dụng trực tiếp bộ dữ liệu chính chủ **[allenai/scifact](https://huggingface.co/datasets/allenai/scifact)** (Wadden et al., EMNLP 2020), tải từ gói phát hành chính thức `data.tar.gz` mà script `scifact.py` trên Hugging Face tham chiếu.

Nhóm đã thực hiện đối chiếu tự động từng ký tự giữa `allenai/scifact` gốc và bản đóng gói `BEIR/scifact` (Thakur et al., NeurIPS 2021):
- **Corpus (`5,183` abstracts):** Khớp chính xác **5,183 / 5,183** trên cả trường `title` và chuỗi ghép `abstract` (`100.0%`).
- **Tập đánh giá (`300` claims):** Tập `claims_test.jsonl` (300 claims) của `allenai/scifact` bị ẩn nhãn trên leaderboard gốc; do đó toàn bộ cộng đồng IR và BEIR sử dụng tập **`claims_dev.jsonl` (300 claims có nhãn đầy đủ)** làm tập đánh giá chính thức, với `qrels` khớp **100%** trường `cited_doc_ids`.

Tuy nhiên, việc đọc trực tiếp từ `allenai/scifact` gốc mang lại **4 siêu dữ liệu cực kỳ giá trị** mà bản BEIR đã loại bỏ:
1. **Phân tách `cited_doc_ids` (300 claims) vs `evidence` (188 verifiable claims):** Cho phép phân biệt các phát biểu thực sự có bằng chứng trong abstract với 112 phát biểu **NEI (*Not Enough Info*, `evidence = {}`)**.
2. **Nhãn lập trường `SUPPORT` (124) vs `CONTRADICT` (64) vs `NEI` (112):** Cho phép đo sự khác biệt hiệu năng của BM25/Dense/Cross-Encoder trên câu đồng thuận và câu phủ định/mâu thuẫn.
3. **Danh sách câu tách chuẩn `abstract: List[str]` và `evidence_sentences`:** Mở ra bài toán **Truy xuất Mức Câu Bằng chứng 2 tầng** hoàn toàn chuẩn xác.
4. **Bộ 5-Fold Cross-Validation chính chủ** (`cross_validation/fold_1..5`) phục vụ đánh giá độ ổn định siêu tham số.

## 4.2. Khám phá Dữ liệu (EDA) và Kiểm tra Chất lượng Dữ liệu

Bảng 4.1 tổng hợp các đặc trưng thống kê thực tế đo được từ bộ dữ liệu `allenai/scifact`:

| Chỉ tiêu thống kê | Giá trị thực tế | Ý nghĩa đối với thiết kế hệ thống IR |
| :--- | :---: | :--- |
| Số tài liệu (corpus abstracts) | **5,183** | Độ phủ y sinh đa dạng; 0 title rỗng, 0 abstract rỗng |
| Số abstract có cấu trúc (`structured=True`) | **977 (18.9%)** | Có nhãn mục `BACKGROUND`, `METHODS`, `RESULTS`, `CONCLUSIONS` |
| Độ dài trung bình tiêu đề / abstract | **12.82** / **201.81 từ** | Trung vị 192 từ; tối đa 1,541 từ |
| Abstract dài > 350 từ / > 500 từ | **284 (5.5%)** / **37 (0.7%)** | Nguy cơ cắt cụt ở giới hạn `512` tokens của BERT/mE5 |
| Số câu trung bình mỗi abstract | **8.87 câu** | Phù hợp cho Stage-3 Sentence Retrieval |
| Tập `train` (809 claims) | `SUPPORT: 332`, `CONTRADICT: 173`, `NEI: 304` | Dùng riêng để tune siêu tham số & In-Domain Fine-Tuning |
| Tập `dev` (300 claims) | `SUPPORT: 124`, `CONTRADICT: 64`, `NEI: 112` | 339 `cited` qrels; 188 verifiable claims (209 `evidence` docs, 366 câu bằng chứng) |
| Độ dài trung bình claim (`dev`) | **12.51 từ** | Truy vấn ngắn, cô đọng thuật ngữ chuyên ngành |
| Độ trùng từ khóa trung bình (All 300) | **48.83%** | >51% từ khóa truy vấn không khớp trực tiếp → cần Dense/Hybrid |
| Độ trùng từ khóa: Verifiable (188) vs NEI (112) | **56.82%** vs **32.85%** | Nhóm `NEI` có độ trùng từ khóa thấp gần gấp đôi |
| Lỗi định dạng phát hiện trong dữ liệu thô | 964 docs có `\n` giữa câu; 9 docs có HTML entity (`&egr;`) | Cần làm sạch nhẹ trước khi lập chỉ mục |
| Thuật ngữ đặc thù y sinh | **93.6%** có dấu gạch nối (`IL-6`, `T-cell`); **11.8%** có ký tự Hy Lạp (`α, β, γ`) | Đòi hỏi tokenizer BM25 chuyên biệt cho văn bản y sinh |

## 4.3. Chiến lược Tiền xử lý Phân hóa (Sparse vs Neural)

Một nguyên tắc thiết kế quan trọng của hệ thống là **không áp dụng chung một bộ tiền xử lý thô bạo cho cả BM25 và Transformer**:

1. **Làm sạch nhẹ chung khi nạp `allenai/scifact`:**
   - Áp dụng giải mã thực thể HTML (ví dụ `C/EBP&egr;` → `C/EBPε`).
   - Chuẩn hóa khoảng trắng và ký tự xuống dòng thừa (`\s+ → " "`) **bên trong từng câu**, tuyệt đối **không** tách lại câu bằng biểu thức chính quy để bảo toàn 100% chỉ số `evidence_sentences`.
2. **Tiền xử lý riêng cho Sparse Retrieval (BM25):**
   - Chuyển chữ thường, loại bỏ stopwords chức năng nhưng **giữ lại các từ phủ định** (`no`, `not`, `without`) và **không dùng stemming mạnh** (tránh làm biến dạng tên gene, protein, hóa chất).
   - **Tách token thân thiện y sinh:** Giữ nguyên token có gạch nối đồng thời sinh thêm token thành phần (`il-6` → `il-6`, `il`, `6`; `t-cell` → `t-cell`, `t`, `cell`) để khớp cả hai cách viết.
   - **Chuẩn hóa ký tự Hy Lạp (`normalize_greek=True`):** Chuyển `α→alpha`, `β→beta`, `γ→gamma`, `μ→mu`, ... giúp khắc phục lỗi lệch ký hiệu như `IFN-γ` (claim) so với `IFN-gamma` (abstract).
3. **Tiền xử lý cho Dense Embedding và Cross-Encoder (Neural):**
   - **Giữ nguyên văn bản tự nhiên** (bảo toàn chữ hoa/thường, dấu câu, ký tự Hy Lạp, nhãn `RESULTS/CONCLUSIONS`) để Transformer nhận diện chính xác thực thể như `CD4+`, `p53`, `HIV-1` và cấu trúc phủ định.
   - Ghép `title + "\n" + text` ở tầng Abstract và `"{title}: {sentence}"` ở tầng Sentence để giữ ngữ cảnh thực thể cho các câu dùng đại từ chỉ định.

## 4.4. Các Bộ Dữ liệu Mở rộng Phục vụ Đánh giá Toàn diện

Nhằm khắc phục hạn chế về quy mô của SciFact đơn lẻ (`5,183` docs, `300` claims), nhóm mở rộng thử nghiệm trên 3 nhóm dữ liệu bổ sung:

| Bộ dữ liệu mở rộng | Quy mô | Đặc trưng & Mục đích kiểm chứng |
| :--- | :---: | :--- |
| **SciFact + TREC-COVID Distractors** | **5.2K → 25K → 50K → 100K** abstracts (trộn 94,817 abstract y sinh lọc $\ge 30$ từ, loại trùng tiêu đề) | Kiểm chứng độ bền khi kho tài liệu y sinh tăng gần 20 lần và đo đánh đổi **FAISS Exact vs ANN** tại 100K vectors |
| **BEIR `NFCorpus`** | 3,633 docs / 323 test queries | Truy vấn y học dinh dưỡng với **nhãn liên quan đa mức `0/1/2`**, kiểm chứng tổng quát hóa Zero-Shot và *forgetting* sau fine-tune |
| **BEIR `SCIDOCS`** | 25,657 docs / 1,000 test queries | Truy xuất bài báo khoa học theo trích dẫn — quy mô corpus 5x và số query 3.3x SciFact |
| **SciFact-VI (`queries_vi*.jsonl`)** | 300 claims dịch NLLB-200 + **60 claims hiệu đính thủ công** + 300 claims dịch ngược EN | Đánh giá **Direct Cross-lingual (VI→EN)**, **Translate-Test (VI→EN→EN)** và tác động của chất lượng dịch thuật ngữ y sinh |


---

# CHƯƠNG 5. KẾT QUẢ THỰC NGHIỆM VÀ NGHIÊN CỨU ABLATION

Tất cả thực nghiệm dưới đây được thực hiện theo giao thức đánh giá nghiêm ngặt, bảo đảm tuyệt đối **không rò rỉ dữ liệu (*zero data leakage*)**: mọi siêu tham số ($\alpha$ của Linear Fusion, $k_1/b$ của BM25, tham số RM3 và trọng số mô hình fine-tune) đều được tinh chỉnh **hoàn toàn trên tập `train` (809 claims)** hoặc qua **5-Fold Cross-Validation** trước khi đánh giá cố định trên tập **`allenai/scifact` `dev` (300 claims)**. Độ trễ truy vấn trong các bảng được đo trực tiếp trên GPU đơn (tương đương môi trường GPU T4/RTX trên Google Colab / Kaggle).

## 5.1. Đánh giá Tổng thể Pipeline Truy xuất trên `allenai/scifact` (EN → EN)

Bảng 5.1 tổng hợp kết quả so sánh toàn diện các cấu hình từ baseline từ khóa đơn lẻ đến pipeline đa giai đoạn hoàn chỉnh trên `allenai/scifact` `dev` (300 claims, ground truth `cited_doc_ids`, chuẩn BEIR).

| Cấu hình hệ thống | nDCG@10 | P@1 | Recall@10 | Recall@50 | MRR@10 | MAP | Độ trễ (ms/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25 (abstract only)` | 0.6491 | 0.5200 | 0.7762 | 0.8619 | 0.6164 | 0.6075 | 11.4 |
| `BM25 (title + abstract)` | 0.6708 | 0.5467 | 0.7928 | 0.8726 | 0.6390 | 0.6312 | 0.12 |
| `BM25 (+ Greek Normalization)` | 0.6722 | 0.5467 | 0.7928 | 0.8726 | 0.6409 | 0.6327 | **0.12** |
| `Dense (multilingual-e5-base)` | 0.6939 | 0.5833 | 0.8072 | 0.9020 | 0.6656 | 0.6588 | 1.2 |
| `Dense (Qwen3-Embedding-0.6B)` | 0.7079 | 0.5700 | 0.8410 | 0.9133 | 0.6698 | 0.6649 | 4.0 |
| `Hybrid RRF (k=60)` *(BM25 + Qwen3)* | 0.7124 | 0.5867 | 0.8394 | 0.9327 | 0.6771 | 0.6723 | 17.6 |
| `Hybrid RRF (k=10)` *(ablation)* | 0.7306 | 0.6067 | 0.8586 | 0.9327 | 0.6948 | 0.6901 | 17.6 |
| `Hybrid Linear Min-Max (α=0.6)` | 0.7424 | 0.6233 | 0.8686 | 0.9333 | 0.7063 | 0.7022 | 17.6 |
| `Hybrid Linear Z-Score (α=0.6)` | 0.7458 | 0.6267 | 0.8736 | 0.9333 | 0.7094 | 0.7052 | 17.6 |
| `Hybrid RRF + bge-reranker-base (N=20)` | 0.7246 | 0.6067 | 0.8444 | 0.9327 | 0.6915 | 0.6860 | 111 |
| `Hybrid RRF + bge-reranker-v2-m3 (N=50)` | 0.7393 | 0.6300 | 0.8492 | 0.9327 | 0.7088 | 0.7035 | 485 |
| `BM25 + Qwen3-Reranker-0.6B (N=50)` | 0.7510 | 0.6500 | 0.8569 | 0.8726 | 0.7219 | 0.7166 | 2,085 |
| `Dense (Qwen3) + Qwen3-Reranker (N=50)` | 0.7670 | 0.6733 | 0.8712 | 0.9133 | 0.7385 | 0.7330 | 2,088 |
| `Hybrid RRF + Qwen3-Reranker (N=20)` | 0.7690 | 0.6733 | 0.8762 | 0.9327 | 0.7405 | 0.7351 | 847 |
| `Hybrid RRF + Qwen3-Reranker (N=50)` | 0.7735 | **0.6800** | 0.8812 | 0.9327 | **0.7448** | **0.7393** | 2,091 |
| **`Hybrid Linear (tuned) + Qwen3-rr (N=50)`** | **0.7753** | 0.6767 | **0.8952** | **0.9367** | 0.7426 | 0.7381 | 2,091 |

![So sánh hiệu năng tổng thể các cấu hình truy xuất trên allenai/scifact](../results/figures/fig1_main_comparison.png)

![Đường cong Recall@k từ k=1 đến k=100 của các cấu hình Stage 1 và Stage 2](../results/figures/fig2_recall_curve.png)

### Phân tích các phát hiện cốt lõi từ Bảng 5.1:

1. **Tác động của tiêu đề (`Title`):** Bổ sung tiêu đề bài báo giúp BM25 tăng ngay **`+0.0217` `nDCG@10`** (`0.6491 → 0.6708`), chứng minh tiêu đề khoa học cô đọng mật độ thuật ngữ lõi rất cao.
2. **Giá trị bổ trợ hai chiều của Hybrid Search:** Mặc dù `Dense (Qwen3)` (`0.7079`) vượt `BM25` (`0.6708`), nhưng `Recall@50` của cả hai nguồn đơn lẻ chỉ lần lượt đạt `87.26%` và `91.33%`. Khi kết hợp Hybrid, **`Recall@50` nhảy vọt lên `93.27%`–`93.67%`**, tạo trần phủ ứng viên cao hơn hẳn cho tầng Reranker phía sau. Nhờ vậy, `Hybrid + Qwen3-Reranker` (`0.7735`–`0.7753`) vượt trội rõ rệt so với cả `BM25 + Qwen3-Reranker` (`0.7510`, $+2.25$ điểm) lẫn `Dense + Qwen3-Reranker` (`0.7670`, $+0.65$ điểm).
3. **Sức mạnh của Cross-Encoder thế hệ mới:** So với `Hybrid RRF` (`0.7124`), `bge-reranker-base` chỉ tăng nhẹ (`0.7246` tại $N=20$, thậm chí giảm nhẹ khi $N=50$ xuống `0.7179` do nhiễu ứng viên xa), `bge-reranker-v2-m3` tăng rõ hơn (`0.7393`), trong khi **`Qwen3-Reranker-0.6B`** tạo bước nhảy vọt lên **`0.7735`–`0.7753`**, đẩy `P@1` từ `54.67%` (BM25) lên **`68.00%`** (+13.33 điểm phần trăm).

### Kiểm định Ý nghĩa Thống kê (Paired t-test & Wilcoxon Signed-Rank Test)

Bảng 5.2 trình bày kết quả kiểm định ý nghĩa thống kê trên phân bố `nDCG@10` của 300 truy vấn:

| Cặp so sánh (B vs A) | $\Delta$ nDCG@10 | t-stat | p-value (t-test) | p-value (Wilcoxon) | Thắng / Thua / Hòa | Kết luận ($\alpha = 0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dense (Qwen3)` vs `BM25` | +0.0371 | 1.830 | 0.0683 | 0.0687 | 82 / 57 / 161 | Sát ngưỡng ý nghĩa (cả 2 bổ trợ nhau) |
| `Hybrid RRF` vs `BM25` | +0.0416 | 3.668 | **0.00029** | **0.000085** | 64 / 19 / 217 | **Rất có ý nghĩa thống kê ($p < 10^{-3}$)** |
| `Hybrid RRF` vs `Dense (Qwen3)` | +0.0045 | 0.293 | 0.7695 | 0.4666 | 63 / 54 / 183 | Tương đương ở Top-10, Hybrid thắng mạnh ở Recall@50 |
| `Hybrid + bge-base` vs `Hybrid` | +0.0055 | 0.375 | 0.7083 | 0.9353 | 50 / 54 / 196 | Không có ý nghĩa thống kê |
| `Hybrid + Qwen3-rr` vs `Hybrid` | **+0.0611** | 4.208 | **$3.41 \times 10^{-5}$** | **$2.90 \times 10^{-5}$** | 71 / 32 / 197 | **Cực kỳ có ý nghĩa thống kê ($p < 10^{-4}$)** |
| `Qwen3-rr` vs `bge-base` | **+0.0556** | 4.261 | **$2.73 \times 10^{-5}$** | **$1.27 \times 10^{-5}$** | 71 / 31 / 198 | **Cực kỳ có ý nghĩa thống kê ($p < 10^{-4}$)** |

Đáng chú ý: `Dense (Qwen3)` đơn lẻ tuy cao hơn `BM25` `+3.71` điểm nhưng chưa đạt $p < 0.05$ (`p = 0.0683`) do phương sai lớn (BM25 vẫn thắng Dense trên 57 truy vấn giàu thực thể y sinh hiếm). Ngay khi kết hợp hai nguồn thành **`Hybrid`**, số ca thua giảm mạnh từ 57 xuống chỉ còn 19 (`64 thắng / 19 thua`), lập tức đạt ý nghĩa thống kê rất cao ($p = 0.00029$).

## 5.2. Nghiên cứu Ablation: Phương pháp Fusion và Top-N Reranking

### 5.2.1. Ablation Chiến lược Gộp Điểm (RRF vs Linear Normalization)

Khảo sát trên tập `train` (809 claims) và kiểm định độc lập trên `dev` (300 claims) cho thấy:
- **Hằng số $k$ của RRF:** Khi giảm $k$ từ `100 → 60 → 30 → 10`, `nDCG@10` trên `dev` tăng đơn điệu từ `0.7102 → 0.7124 → 0.7178 → 0.7306` (`+0.0204`), vì trên tập corpus ~5K tài liệu có mật độ 1–2 tài liệu đúng/truy vấn, hằng số $k$ nhỏ tôn trọng mạnh hơn các ứng viên đứng Top-1 đến Top-5 của mỗi bộ tìm kiếm.
- **Trọng số $\alpha$ của Linear Fusion:** Quét $\alpha \in [0.1, 0.9]$ trên `train` chọn ra giá trị tối ưu $\alpha^* = 0.6$ (`train nDCG@10 = 0.7598`, đồng nhất tuyệt đối trên cả 5/5 fold của 5-Fold CV). Khi áp sang `dev`, **Linear Min-Max (`0.7424`)** và **Linear Z-Score (`0.7458`)** vượt `RRF k=60` tới **`+0.0300` đến `+0.0334` điểm** vì giữ lại độ chênh lệch biên độ điểm thực tế giữa tài liệu Top-1 và các tài liệu nhiễu phía dưới.

![Ablation chiến lược gộp điểm RRF (k) và Linear Fusion (α)](../results/figures/fig3_fusion_ablation.png)

### 5.2.2. Ablation Độ sâu Top-$N$ của Cross-Encoder (Chất lượng vs Độ trễ)

![Đánh đổi Chất lượng (nDCG@10) và Độ trễ (ms/truy vấn) theo Top-N Reranking](../results/figures/fig4_rerank_topn_tradeoff.png)

- Với **`Qwen3-Reranker-0.6B`**: `N=10` đạt `0.7467` (`432 ms/q`), `N=20` nhảy vọt lên **`0.7690`** (`847 ms/q`, tăng `+0.0223`), và `N=50` đạt **`0.7735`** (`2,091 ms/q`, tăng thêm chỉ `+0.0045` nhưng tốn gấp `2.5x` thời gian). Như vậy, **`N=20`** là điểm cân bằng (*sweet spot*) lý tưởng cho triển khai trực tuyến, còn **`N=50`** phù hợp cho kịch bản yêu cầu độ chính xác tối đa.
- Ngược lại, **`bge-reranker-base`** đạt đỉnh tại `N=20` (`0.7246`, `111 ms/q`) và bắt đầu giảm nhẹ ở `N=50` (`0.7179`, `252 ms/q`), phản ánh sức phân biệt hạn chế hơn khi danh sách ứng viên mở rộng chứa nhiều *hard negatives*.

## 5.3. Phân rã Hiệu năng Theo Nhãn `allenai/scifact` (`SUPPORT` vs `CONTRADICT` vs `NEI`)

Khai thác trực tiếp cấu trúc nhãn gốc của `allenai/scifact` cho thấy sự khác biệt rất sâu sắc giữa 3 nhóm truy vấn (Bảng 5.3):

| Cấu hình hệ thống | All Dev (300) | Verifiable `evidence` (188) | `SUPPORT` (124) | `CONTRADICT` (64) | `NEI` (112) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BM25 (title+abstract)` | 0.6708 | 0.8146 | 0.8570 | **0.7324** | 0.4348 |
| `Dense (Qwen3-Embedding)` | 0.7079 | 0.8638 | 0.8780 | **0.8361** | 0.4423 |
| `Hybrid Linear Z-Score` | 0.7458 | 0.8946 | 0.9026 | **0.8791** | 0.4971 |
| `Hybrid + Qwen3-Reranker (EN)` | **0.7735** | **0.9057** | **0.9198** | 0.8785 | **0.5564** |
| `VI → Hybrid + Qwen3-Reranker` | 0.7258 | 0.8728 | 0.8997 | 0.8206 | 0.4832 |

![Phân rã nDCG@10 theo nhóm nhãn SUPPORT, CONTRADICT và NEI trên allenai/scifact](../results/figures/fig9_label_breakdown.png)

Hai nhận xét khoa học nổi bật rút ra từ Bảng 5.3:
1. **Lợi thế áp đảo của truy xuất ngữ nghĩa trên nhóm `CONTRADICT`:** BM25 tụt dốc mạnh từ `0.8570` (`SUPPORT`) xuống chỉ còn **`0.7324` (`CONTRADICT`, giảm `-0.1246`)**, bởi các phát biểu phản bác thường thay đổi cấu trúc phủ định hoặc diễn đạt ngược lại so với văn bản gốc. Trong khi đó, `Dense (Qwen3)` tăng vọt nhóm `CONTRADICT` lên **`0.8361` (+10.37 điểm)** và `Hybrid Linear` / `Hybrid + Qwen3-Reranker` đạt **`0.8791` / `0.8785` (+14.6 điểm so với BM25)**.
2. **Hiệu năng thực chất trên nhóm có bằng chứng (`Verifiable = 188 claims`):** Điểm `nDCG@10` đạt tới **`0.9057`** (tỷ lệ lọt Top-10 đạt **184/188 = 97.9%**). Trái lại, nhóm **`NEI` (112 claims)** — nơi bản thân abstract trích dẫn không chứa bằng chứng xác nhận hay bác bỏ — kéo điểm trung bình toàn cục giảm sâu xuống `0.7735` và chiếm tới **15/16 (93.8%)** số trường hợp bị bỏ sót ngoài Top-100.

## 5.4. Truy xuất Mức Câu Bằng chứng (Sentence-Level Evidence Retrieval)

Trên 188 claims có nhãn câu bằng chứng thật (`366` câu đích trong `allenai/scifact`), nhóm đánh giá cả hai thiết lập **Oracle Gold Abstract** (biết trước bài báo đúng) và **End-to-End 2 tầng** (lấy Top-$K$ bài báo từ `Hybrid + Qwen3-Reranker` rồi xếp hạng toàn bộ ứng viên câu).

| Chế độ đánh giá | Bộ xếp hạng mức câu | Sent nDCG@5 | Sent P@1 | Sent R@3 | Sent R@5 | Sent MRR@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Oracle Gold Abstract** | `BM25` | 0.6406 | 0.5160 | 0.6754 | 0.7609 | 0.6811 |
| *(trung bình 8.9 câu/claim)* | `Dense (multilingual-e5-base)` | 0.7159 | 0.6064 | 0.7524 | 0.8170 | 0.7470 |
| | `Cross-Encoder (bge-reranker-base)` | 0.7494 | 0.6277 | 0.7824 | 0.8560 | 0.7599 |
| | `Dense (Qwen3-Embedding)` | 0.7765 | 0.6596 | 0.8068 | 0.8738 | 0.7922 |
| | **`Cross-Encoder (Qwen3-Reranker)`** | **0.7854** | **0.6968** | **0.8165** | **0.8743** | **0.8153** |
| **E2E Top-5 Abstracts** | `BM25` | 0.4530 | 0.3777 | 0.4545 | 0.5430 | 0.4932 |
| *(~45 câu ứng viên/claim)* | `Dense Qwen3 (KHÔNG ghép Title)` | 0.6352 | 0.5479 | 0.6377 | 0.7089 | 0.6819 |
| | `Dense Qwen3 (+ Title Prefix)` | 0.6542 | 0.5691 | 0.6621 | 0.7285 | 0.7003 |
| | `Cross-Encoder (bge-reranker-base)` | 0.6184 | 0.5319 | 0.6285 | 0.6844 | 0.6673 |
| | `Cross-Encoder (Qwen3-Reranker)` | 0.6757 | 0.6117 | 0.6873 | 0.7388 | 0.7229 |
| **E2E Depth Sweep (`Qwen3-rr`)** | `Top-1 Abstract` (~9 câu) | 0.6651 | 0.6064 | 0.6796 | 0.7219 | 0.7154 |
| | `Top-3 Abstracts` (~27 câu) | 0.6736 | 0.6117 | 0.6847 | 0.7351 | 0.7227 |
| | **`Top-10 Abstracts` (~90 câu)** | **0.6794** | **0.6170** | **0.6901** | **0.7483** | **0.7285** |

![Kết quả Truy xuất Mức Câu Bằng chứng: Oracle vs End-to-End và độ sâu Top-K](../results/figures/fig10_sentence_retrieval.png)

Hai khám phá quan trọng ở tầng câu:
1. **Hiệu quả của ngữ cảnh tiêu đề (`"{title}: {sentence}"`):** Ghép tiêu đề vào trước mỗi câu đơn lẻ giúp `Dense Qwen3` tăng **`+0.0190` `Sent nDCG@5`** (`0.6352 → 0.6542`), khắc phục hiện tượng nhiều câu trong abstract dùng đại từ như *"This treatment..."*, *"These cells..."* không lặp lại tên bệnh hay thuốc.
2. **Độ bền trước nhiễu khi tăng $K$:** Khi mở rộng nguồn câu từ `Top-1 → Top-10` abstracts (~9 → ~90 câu ứng viên), `BM25` tụt mạnh (`0.5573 → 0.4289`) và `bge-base` giảm (`0.6382 → 0.6102`) vì bị câu nhiễu ở các bài báo Top 2–10 đánh lừa. Ngược lại, **`Qwen3-Reranker` cải thiện đơn điệu (`0.6651 → 0.6736 → 0.6757 → 0.6794`)**, chứng tỏ khả năng tận dụng Recall tăng thêm mà không bị nhiễu.

## 5.5. Tối ưu hóa Lõi Truy xuất và Thực nghiệm In-Domain Fine-Tuning

### 5.5.1. Ablation Các Kỹ thuật Tối ưu Lõi (Track 4)

Nhằm kiểm chứng liệu có thể cải thiện sâu hơn pipeline truy xuất mà không cần tăng chi phí quá mức, nhóm khảo sát có hệ thống 6 cải tiến IR:

| Kỹ thuật tối ưu khảo sát | nDCG@10 | Recall@10 | Recall@50 | MRR@10 | Nhận xét kỹ thuật |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `BM25 Default (k1=1.5, b=0.75)` | 0.6708 | 0.7928 | 0.8726 | 0.6390 | Baseline chuẩn |
| `BM25 + Greek Normalization` | 0.6722 | 0.7928 | 0.8726 | 0.6409 | Cải thiện nhẹ, miễn phí chi phí tính toán |
| `BM25 Tuned (k1=0.9, b=0.4, title_boost=2)` | 0.6711 | 0.7950 | 0.8770 | 0.6402 | Tăng Recall@10 và Recall@50, tốt hơn cho Stage 1 |
| `BM25 + RM3 PRF (fb_docs=3, fb_terms=8, λ=0.85)` | 0.6553 | **0.8040** | 0.8748 | 0.6194 | Tăng Recall@10 (+1.12%) nhưng gây *query drift* ở Top-1 |
| `Weighted RRF (k=10, w=0.8/1.2)` | 0.7371 | 0.8652 | 0.9333 | 0.7005 | Vượt RRF mặc định +2.47 điểm |
| `Hybrid Linear Z-Score (tuned BM25)` | 0.7481 | 0.8802 | 0.9367 | 0.7118 | Cấu hình Stage 1 (không rerank) tốt nhất |
| `Hybrid + bge-reranker-v2-m3 (N=50)` | 0.7393 | 0.8492 | 0.9327 | 0.7088 | Vượt `bge-base` (+2.14 EN, **+12.0 VI**) |
| `Score Blend (0.8 Qwen3-rr + 0.2 Hybrid)` | 0.7697 | 0.8835 | 0.9367 | 0.7372 | Giảm ca regression nhẹ nhưng làm mượt đỉnh Qwen3 |
| `Ensemble (0.65 Qwen3-rr + 0.35 bge-v2-m3)` | 0.7702 | 0.8820 | 0.9367 | 0.7389 | Ổn định, thấp hơn Qwen3 đơn lẻ 0.51 điểm |
| **`Hybrid Linear (tuned) + Qwen3-rr (N=50)`** | **0.7753** | **0.8952** | **0.9367** | **0.7426** | **Kỷ lục chung cuộc của hệ thống (+10.45 vs BM25)** |

Kết quả RM3 PRF rất giàu ý nghĩa học thuật: trên truy vấn khoa học ngắn chứa thuật ngữ hẹp, việc tự động mở rộng thêm từ khóa từ Top-3 tài liệu giúp kéo thêm tài liệu đúng vào Top-10 (`Recall@10: 0.7928 → 0.8040`), nhưng lại pha loãng trọng số tên gene/thuốc gốc gây *query drift* làm giảm `MRR@10` (`0.6390 → 0.6194`). Do đó trong cấu hình tối ưu cuối cùng, phương pháp sử dụng BM25 tinh chỉnh có chuẩn hóa ký tự Hy Lạp kết hợp `Hybrid Linear Z-Score` để cấp ứng viên cho `Qwen3-Reranker-0.6B`.

### 5.5.2. In-Domain Fine-Tuning `multilingual-e5-base` & Đánh đổi *Catastrophic Forgetting*

Để kiểm chứng bài toán chuyên biệt hóa theo miền khoa học, nhóm huấn luyện tinh chỉnh (*fine-tune*) Bi-Encoder **`intfloat/multilingual-e5-base`** chỉ trên **809 claims của tập `train`** (sử dụng `MultipleNegativesRankingLoss` với 1 positive + 1 BM25 hard negative trên mỗi claim, 3 epochs, `lr = 2e-5`, hoàn toàn không chạm vào tập `dev`, `NFCorpus` hay tiếng Việt). Bảng 5.4 ghi nhận kết quả ấn tượng kèm một phát hiện đánh đổi kinh điển:

| Bộ đánh giá | `mE5-base` Zero-Shot | `mE5-base` Fine-Tuned (809 EN train) | Chênh lệch ($\Delta$) | Độ trễ (ms/q) |
| :--- | :---: | :---: | :---: | :---: |
| **`SciFact Dev` (EN → EN)** | 0.6938 *(R@50=0.9020)* | **0.7729** *(P@1=0.6867, R@50=**0.9590**)* | **+0.0791 (+11.4%)** | **1.2 ms** |
| **`SciFact Dev` (VI → EN)** | 0.5988 *(R@50=0.8180)* | **0.6810** *(R@50=**0.9197**)* | **+0.0822 (+13.7%)** | **1.2 ms** |
| **`NFCorpus` (Out-of-Domain)** | **0.3264** | 0.2740 | **-0.0524 (-16.1%)** | 1.2 ms |

![Tổng hợp tối ưu hóa Stage 1/Stage 2 và tác động của In-Domain Fine-Tuning](../results/figures/fig13_optimization_finetune.png)

Ba phát hiện cực kỳ giá trị từ thực nghiệm này:
1. **Bứt phá hiệu năng tốc độ thực:** Chỉ riêng Bi-Encoder nhẹ `mE5-base` sau 2.5 phút fine-tune trên 809 claims đã đạt **`nDCG@10 = 0.7729`** và **`Recall@50 = 0.9590`** — tiệm cận sát sao `Hybrid + Qwen3-Reranker` (`0.7753`) nhưng **nhanh hơn 1,700 lần (`1.2 ms/q` so với `2,091 ms/q`)**!
2. **Chuyển giao chéo ngôn ngữ tự phát (Zero-Shot Cross-Lingual Transfer):** Dù chỉ huấn luyện 100% trên dữ liệu tiếng Anh, hiệu năng truy vấn **Tiếng Việt → Tiếng Anh** tự động nhảy vọt **`+0.0822` (`0.5988 → 0.6810`)**, chứng minh cấu trúc căn chỉnh đa ngôn ngữ của XLM-RoBERTa được bảo toàn tốt trong quá trình tối ưu tương phản.
3. **Đánh đổi *Catastrophic Forgetting* ngoài miền:** Trên bộ dữ liệu ngoài miền `NFCorpus`, mô hình fine-tune giảm **`-0.0524`** (`0.3264 → 0.2740`) do quá khớp vào phong cách claim ngắn 1 câu của SciFact. Kết quả này minh chứng định lượng lý do trong thực tế cần tách bạch giữa **mô hình Zero-Shot đa năng** và **mô hình Fine-Tune chuyên miền**.

## 5.6. Khả năng Mở rộng Kho Tài liệu (`5.2K → 100K`) và Chỉ mục FAISS ANN

### 5.6.1. Độ bền khi Mở rộng Corpus Gần 20 Lần (`5.2K → 100K` abstracts)

Trộn thêm `94,817` abstract y sinh thực từ TREC-COVID (đã lọc chất lượng $\ge 30$ từ và loại trùng tiêu đề) vào 5,183 abstract của SciFact để kiểm tra ở 4 mốc `5.2K`, `25K`, `50K`, `100K` (sử dụng `multilingual-e5-base` cho Dense để đo cùng cấu hình xuyên suốt tới 100K):

| Hệ thống | 5.2K docs | 25K docs | 50K docs | 100K docs | Mức suy giảm (5.2K → 100K) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BM25 (Chỉ mục đảo)` | 0.6708 | 0.6184 | 0.5902 | 0.5639 | **-15.9%** *(tụt mạnh nhất)* |
| `Dense (mE5-base)` | 0.6939 | 0.6540 | 0.6318 | 0.6110 | -11.9% |
| `Hybrid RRF` | 0.7040 | 0.6682 | 0.6485 | 0.6286 *(R@50=0.8706)* | -10.7% |
| **`Hybrid + Qwen3-Reranker (N=20)`** | **0.7612** | **0.7315** | **0.7130** | **0.6967** | **-8.5%** *(bền vững nhất)* |
| *Khoảng cách `Hybrid+Rerank` vs `BM25`* | *+0.0904* | *+0.1131* | *+0.1228* | ***+0.1328*** | **Nới rộng +47%** |

![Độ suy giảm nDCG@10 khi mở rộng kho tài liệu y sinh từ 5.2K đến 100K abstracts](../results/figures/fig7_corpus_scaling.png)

Khi mật độ tài liệu nhiễu cùng lĩnh vực y sinh tăng gấp 20 lần, BM25 bị nhiễu từ khóa nặng nề nhất (`-15.9%`), trong khi kiến trúc đa giai đoạn `Hybrid + Qwen3-Reranker` chỉ giảm `-8.5%`, khiến lợi thế của pipeline hiện đại so với BM25 **nới rộng thêm 47%** (từ `+0.0904` lên `+0.1328`).

### 5.6.2. Đánh đổi Chất lượng – Độ trễ – Bộ nhớ của Các Chỉ mục FAISS ANN tại 100,000 Vectors

Tại quy mô **100,000 vector 768 chiều** (`307.2 MB` raw float32), Bảng 5.5 so sánh 4 họ chỉ mục FAISS:

| Chỉ mục FAISS (100K × 768d) | Build Time (s) | RAM (MB) | Độ trễ (ms/q) | Tăng tốc | ANN Recall@10 | SciFact nDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IndexFlatIP` (Exact)** | 0.2 | 307.2 | 35.71 | 1.0x | 1.0000 | 0.6110 |
| `IndexIVFFlat (nlist=256, nprobe=32)` | **1.5** | 308.8 | 2.45 | 14.6x | 0.9540 | 0.6033 |
| `IndexHNSWFlat (M=32, efSearch=64)` | 48.2 | 334.4 | **0.56** | **64.3x** | 0.9310 | 0.5993 |
| **`IndexHNSWFlat (M=32, efSearch=256)`** | 48.2 | 334.4 | **2.03** | **17.6x** | **0.9760** | **0.6102 (-0.0008)** |
| `IndexIVFPQ (m=64, nprobe=64)` | 24.6 | **8.8** *(nén 34.9x)* | 1.03 | 34.8x | 0.5820 | 0.4487 |

![Đánh đổi Độ trễ – Chất lượng – Bộ nhớ RAM của các chỉ mục FAISS ANN tại 100K docs](../results/figures/fig8_ann_tradeoff.png)

- **`IndexHNSWFlat (efSearch=256)`** là lựa chọn tối ưu cho triển khai sản xuất: tăng tốc **17.6 lần** (`2.03 ms/q`) với hao hụt `nDCG@10` gần như bằng không (`-0.0008`), chỉ tốn thêm `+8.9%` RAM cho liên kết đồ thị.
- **`IndexIVFFlat (nprobe=32)`** phù hợp khi cần xây dựng lại chỉ mục thường xuyên (build chỉ `1.5s` so với `48.2s` của HNSW).
- **`IndexIVFPQ`** nén RAM ấn tượng **34.9 lần** (`307.2 MB → 8.8 MB`), nhưng sai số lượng tử hóa làm giảm mạnh `nDCG@10` xuống `0.4487`, chỉ thích hợp khi bộ nhớ cực kỳ eo hẹp và có tầng Rerank bù lại.

## 5.7. Tổng quát hóa Đa-Dataset BEIR và Kiểm chứng 5-Fold Cross-Validation

Để khẳng định phương pháp truy xuất không bị quá khớp riêng cho `allenai/scifact` `dev` (300 claims), nhóm mở rộng đánh giá Zero-Shot trên 3 tập chuẩn lớn hơn:

| Bộ dữ liệu | Quy mô (Docs / Queries) | BM25 | Dense (mE5) | Dense (Qwen3) | Hybrid Linear | Hybrid + bge-base | **Hybrid + Qwen3-rr** | $\Delta$ vs BM25 ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SciFact-Full`** | 5,183 / **1,109** | 0.6630 | 0.7061 | 0.7303 | 0.7547 | 0.7340 | **0.7735** | **+0.1105** ($p = 5.15 \times 10^{-36}$) |
| **`NFCorpus`** *(nhãn 0/1/2)* | 3,633 / **323** | 0.3053 | 0.3264 | 0.3725 | 0.3753 | 0.3325 | **0.3867** | **+0.0814** ($p = 1.34 \times 10^{-15}$) |
| **`SCIDOCS`** *(citation IR)* | **25,657** / **1,000** | 0.1505 | 0.1717 | 0.1794 | 0.1863 | 0.1561 | **0.2046** | **+0.0541 (+36%)** ($p = 4.38 \times 10^{-32}$) |

![Tổng quát hóa Zero-Shot trên SciFact-Full, NFCorpus, SCIDOCS và 5-Fold Cross-Validation](../results/figures/fig11_multidataset.png)

- **Độ ổn định trên 5-Fold Cross-Validation (`allenai/scifact` 1,109 claims):** Tham số tối ưu **$\alpha^* = 0.6$** lặp lại nhất quán trên **5/5 folds**. Độ lệch chuẩn giữa các fold rất thấp: `BM25 = 0.6630 ± 0.0250`, `Dense Qwen3 = 0.7303 ± 0.0195`, `Hybrid RRF = 0.7218 ± 0.0238`, và **`Hybrid Linear = 0.7547 ± 0.0118`** (`Recall@50 = 0.9471 ± 0.0062`).
- **Tính nhất quán đa miền:** Ở cả 3 bộ dữ liệu từ kiểm chứng khoa học (`SciFact-Full`), y học dinh dưỡng nhãn đa mức (`NFCorpus`) đến tìm kiếm bài báo theo trích dẫn (`SCIDOCS`), trật tự hiệu năng **`BM25 < Dense < Hybrid Linear < Hybrid + Qwen3-Reranker`** đều được bảo toàn tuyệt đối với mức ý nghĩa thống kê cực cao ($p < 10^{-14}$). Đáng chú ý trên `NFCorpus` và `SCIDOCS`, `bge-reranker-base` thậm chí kém hơn `Hybrid Linear`, khẳng định tầm quan trọng của việc chọn Cross-Encoder đủ mạnh.

## 5.8. Thực nghiệm Truy vấn Chéo Ngôn ngữ Tiếng Việt → Corpus Tiếng Anh

Bảng 5.6 tổng hợp toàn diện kết quả đối chứng giữa **Direct Cross-Lingual (VI → EN)** và **Translate-Test (VI → dịch ngược EN bằng NLLB-200 `+48.6 ms/q` → EN Pipeline)** trên 300 claims:

| Hệ thống truy xuất | EN → EN (Chuẩn tham chiếu) | Direct VI → EN (Không dịch) | Translate-Test VI → EN → EN (+48.6 ms) | Tỷ lệ giữ hiệu năng (Direct / EN) |
| :--- | :---: | :---: | :---: | :---: |
| `BM25` | 0.6708 | 0.1146 | **0.5917** *(+0.4771)* | 17.1% |
| `Dense (multilingual-e5-base)` | 0.6939 | 0.5988 | 0.6641 *(+0.0653)* | 86.3% |
| `Dense (Qwen3-Embedding-0.6B)` | 0.7079 | 0.6403 | 0.6837 *(+0.0434)* | 90.5% |
| `Hybrid RRF` | 0.7124 | 0.6403* | 0.6756 | 89.9% |
| `Hybrid Linear` | 0.7458 | — | 0.7040 | — |
| `Hybrid + bge-reranker-base` | 0.7179 | 0.5827 | — | 81.2% |
| `Hybrid + bge-reranker-v2-m3` | 0.7393 | **0.7027** | — | 95.0% |
| **`Hybrid + Qwen3-Reranker-0.6B`** | **0.7735** | **0.7258** | **0.7303** *(+0.0045)* | **93.8%** |

*\*Ở chế độ Direct VI→EN, BM25 thuần tiếng Việt chỉ khớp được các từ viết tắt/tên gene quốc tế như `IFN-γ`, `BRCA1`, `CD4+` (`0.1146`), nên ứng viên Stage 1 chủ yếu đến từ Dense đa ngôn ngữ.*

![So sánh hiệu năng truy vấn chéo ngôn ngữ Tiếng Việt sang Corpus Tiếng Anh](../results/figures/fig6_crosslingual_vi_en.png)

### Ảnh hưởng của Chất lượng Dịch Thuật ngữ Y sinh (60 Claims Hiệu đính Thủ công vs Dịch Máy Thô)

Nhóm thực hiện hiệu đính thủ công **60 claims y sinh tiếng Việt** để sửa các lỗi dịch máy thường gặp của NLLB-200 (ví dụ dịch sai danh pháp protein, nhầm nghĩa cơ chế ức chế/hoạt hóa, dịch cứng cụm từ lâm sàng). So sánh đối chứng trên đúng 60 claims đó:

| Hệ thống (Direct VI → EN, 60 claims) | NLLB Raw VI (nDCG@10) | Curated Biomedical VI (nDCG@10) | Cải thiện ($\Delta$) | Recall@10 (Raw → Curated) |
| :--- | :---: | :---: | :---: | :---: |
| `Dense (multilingual-e5-base)` | 0.6387 | **0.6782** | **+0.0395** | 0.7667 → 0.8083 |
| `Dense (Qwen3-Embedding-0.6B)` | 0.7002 | **0.7263** | **+0.0261** | 0.8217 → 0.8467 |
| **`Hybrid + Qwen3-Reranker-0.6B`** | 0.7605 | **0.7917** | **+0.0312** | 0.8467 → **0.8883** |

Kết luận thực tiễn quan trọng cho bài toán Cross-Lingual IR:
1. Ở tầng **Bi-Encoder**, `Translate-Test` mang lại lợi ích rõ rệt (`+0.0434` đến `+0.0653`) vì mở khóa lại được BM25 tiếng Anh (`0.1146 → 0.5917`).
2. Tuy nhiên khi đã có **`Qwen3-Reranker-0.6B`**, **Direct VI → EN (`0.7258`) chỉ kém Translate-Test (`0.7303`) đúng `0.0045` điểm** trong khi loại bỏ hoàn toàn mô hình dịch máy 600M tham số khỏi hệ thống vận hành.
3. Phần lớn khoảng cách `~4.8` điểm giữa `Direct VI→EN` (`0.7258`) và `EN→EN` (`0.7735`) thực chất bắt nguồn từ **nhiễu dịch máy NLLB-200** (`+3.12` điểm được khôi phục ngay khi thuật ngữ y sinh tiếng Việt được viết tự nhiên và chuẩn xác như chuyên gia thực thụ).

---

# CHƯƠNG 6. PHÂN TÍCH LỖI VÀ MINH HỌA KẾT QUẢ TRUY VẤN

## 6.1. Bảng Phân loại Lỗi Định lượng (Quantitative Error Taxonomy)

Trên toàn bộ 300 truy vấn tập `dev`, cấu hình `Hybrid RRF + Qwen3-Reranker (N=50)` đạt **Hit@1 = 204/300 (68.0%)** và **Hit@10 = 267/300 (89.0%)**. Trong **33 truy vấn ngoài Top-10** (gồm 17 ca ở Rank 11–100 và 16 ca ngoài Top-100), phân tích định lượng kết hợp siêu dữ liệu `allenai/scifact` chỉ ra phân bố nguyên nhân lỗi như Bảng 6.1:

| Nhóm nguyên nhân lỗi | Số lượng | Tỷ lệ trên tổng 33 lỗi | Tỷ lệ trên 300 claims | Bản chất kỹ thuật |
| :--- | :---: | :---: | :---: | :--- |
| **1. `NEI` (Không có bằng chứng thật trong abstract)** | **29** | **87.9%** | 9.7% | Abstract trích dẫn chỉ nhắc chung lĩnh vực, không chứng minh hay phủ nhận claim (độ trùng từ khóa trung bình chỉ `13.7%` ở nhóm missed) |
| **2. Khoảng cách từ vựng y sinh nặng (Overlap < 25%)** | **2** | **6.1%** | 0.7% | Claim viết rất trừu tượng so với thuật ngữ đo lường cụ thể trong abstract đích |
| **3. Hồi quy Cross-Encoder (*Reranker Regression*)** | **1** | **3.0%** | 0.3% | Tài liệu đúng đã nằm trong Top-10 ở Stage 1 (`Hybrid`) nhưng bị Cross-Encoder đẩy xuống Rank 11–20 bởi bài báo cùng chủ đề hấp dẫn hơn |
| **4. Cắt cụt Abstract quá dài (> 350 từ)** | **1** | **3.0%** | 0.3% | Bằng chứng nằm ở phần cuối bài báo dài (ví dụ 638 từ), vượt giới hạn 512 tokens |
| **Tổng cộng ngoài Top-10** | **33** | **100.0%** | **11.0%** | **Trên 188 verifiable claims: chỉ lỗi 4 ca → Hit@10 = 97.9%!** |

![Phân bố lỗi theo độ trùng lặp từ khóa và so sánh Thắng/Thua giữa các tầng](../results/figures/fig5_error_breakdown.png)

![Tổng hợp Translate-Test VI→EN, Hiệu đính y sinh và Phân loại Lỗi Định lượng](../results/figures/fig12_translate_test_and_errors.png)

## 6.2. Phân tích Các Case Study Tiêu biểu

Để làm rõ cơ chế hoạt động và giới hạn của từng thành phần, Bảng 6.2 tổng hợp 6 trường hợp điển hình trích xuất trực tiếp từ tập `allenai/scifact` `dev`:

| Query ID & Nhãn | Nội dung Claim & Tài liệu Đích (Gold Abstract) | Rank: BM25 / Dense / Hybrid / Rerank | Phân tích cơ chế & Bài học rút ra |
| :--- | :--- | :---: | :--- |
| **`Q1`** *(NEI)* | *"0-dimensional biomaterials show inductive properties."* → Gold `31715818`: *New opportunities: the use of nanotechnologies to manipulate and track stem cells* (overlap `0.00`) | `999 / 999 / 999 / 999` | **Lỗi đặc trưng nhóm NEI:** Abstract không hề chứa thuật ngữ *"0-dimensional"* hay *"inductive"* và không có câu bằng chứng. Hệ thống trả về `4346436` (*Nonlinear Elasticity in Biological Gels*) với điểm tin cậy rất thấp (`0.0575`). |
| **`Q1200`** *(SUPPORT)* | *"The binding orientation of the ML-SA1 activator at hTRPML2 is different from... hTRPML1."* → Gold `3441524`: *Human TRPML1 channel structures in open and closed conformations* (overlap `0.22`) | `999 / 1 / 14 / 1` | **Dense + Reranker cứu hoàn toàn BM25:** BM25 bỏ sót hoàn toàn vì lệch ký hiệu `hTRPML1` vs `Human TRPML1`. Dense đưa thẳng lên **#1**, Hybrid RRF bị kéo xuống #14 do BM25 mất dấu, nhưng **Qwen3-Reranker phục hồi ngay về #1** (`score=0.8706`). |
| **`Q660`** *(SUPPORT)* | *"Ivermectin is used to treat onchocerciasis."* → Gold `1215116`: *"Rapid-Impact Interventions": Integrated Control for Africa's Neglected Tropical Diseases* (overlap `0.25`) | `1 / 36 / 1 / 1` | **BM25 cứu Dense nhờ thực thể hiếm:** Tiêu đề tài liệu đích mang tính khái quát chính sách y tế nên Dense chỉ xếp #36, nhưng **BM25** bắt chính xác 2 thực thể hiếm `ivermectin` + `onchocerciasis` trong nội dung abstract đưa lên **#1**, giúp Hybrid và Reranker giữ vững **#1**. |
| **`Q239`** *(SUPPORT)* | *"Cellular aging closely links to an older appearance."* → Gold `14079881`: *Perceived age as clinically useful biomarker of ageing: cohort study* (overlap `0.17`) | `999 / 7 / 50 / 13` | **Khoảng cách từ vựng nặng:** *"older appearance"* trong claim được viết là *"perceived age"* trong abstract đích. Reranker ưu tiên bài `19343151` (*p16INK4A... biomarker of cellular aging in human skin*) vì khớp sát hơn với cụm *"cellular aging"*. |
| **`Q475`** *(SUPPORT)* | *"Glycolysis is one of the primary glycometabolic pathways in cells."* → Gold `18678095`: *Vesicular Glycolysis Provides On-Board Energy for Fast Axonal Transport* (overlap `0.17`) | `10 / 27 / 10 / 16` | **Hồi quy Cross-Encoder:** Hybrid đã giữ tài liệu ở #10, nhưng Cross-Encoder đẩy bài `8724666` (*Cell-State-Specific Metabolic Dependency...*) lên #1 và đẩy bài đích xuống #16 do tiêu đề bài đích thiên về vận chuyển sợi trục thần kinh (*axonal transport*). |
| **`Q1110`** *(CONTRADICT)* | *"Suboptimal nutrition is not predictive of chronic disease"* → Gold `13770184`: *Global Burden of Disease Study 2015* (`638` từ, overlap `0.17`) | `999 / 999 / 999 / 999` | **Giới hạn độ dài (Truncation):** Abstract dài `638` từ (~850 tokens) bị cắt bỏ phần kết quả phía sau khi đưa vào giới hạn `512`–`640` tokens, cần chiến lược chia đoạn (*sliding-window passage chunking*) trong phiên bản kế tiếp. |

## 6.3. Minh họa Kết quả Truy vấn Thực tế (Demo trên Google Colab / Kaggle)

Thông qua notebook demo tương tác chạy trên **Google Colab / Kaggle**, người dùng có thể nhập trực tiếp bất kỳ phát biểu khoa học nào bằng **Tiếng Anh** hoặc **Tiếng Việt** để đối chiếu xếp hạng giữa các tầng (`BM25` vs `Dense` vs `Hybrid` vs `Hybrid + Qwen3-Reranker`) và trích xuất tự động **Top câu bằng chứng** (Stage 3).

### Ví dụ 1 — Truy vấn Tiếng Anh thực tế
- **Truy vấn:** *"High-dose folic acid and vitamin B12 supplementation does not affect progression of chronic kidney disease."*
- **Kết quả Top-1 (`Hybrid + Qwen3-Reranker`):** `Doc 33409100` — *Effect of B-vitamin therapy on progression of diabetic nephropathy: a randomized controlled trial.* (`Rerank Score = 0.9994`)
- **Câu bằng chứng trích xuất tự động (Stage 3):**
  1. `[0.998]` *"OBJECTIVE: To determine whether B-vitamin therapy can slow progression of diabetic nephropathy and prevent vascular complications."*
  2. `[0.995]` *"CONCLUSION: Among patients with diabetic nephropathy, high doses of B vitamins compared with placebo resulted in a greater decrease in GFR and an increase in vascular events."* → Trực tiếp cung cấp bằng chứng lâm sàng phản bác phát biểu.

### Ví dụ 2 — Truy vấn Tiếng Việt trực tiếp trên Corpus Tiếng Anh
- **Truy vấn Tiếng Việt:** *"Điều trị bằng tamoxifen trong 10 năm giúp giảm tỷ lệ tái phát ung thư vú hiệu quả hơn so với chỉ dùng trong 5 năm."*
- **So sánh xếp hạng tài liệu đích `Doc 24341590` (*Long-term effects of continuing adjuvant tamoxifen to 10 years versus stopping at 5 years...*, thử nghiệm ATLAS đăng trên *The Lancet*):**
  - `BM25`: **Rank #21** (chỉ bắt được đúng từ khóa duy nhất `tamoxifen`, bị đánh bại bởi 20 bài báo khác nhắc nhiều lần từ `tamoxifen`).
  - `Dense (Qwen3-Embedding)`: **Rank #1** (`cosine = 0.742`).
  - `Hybrid + Qwen3-Reranker`: **Rank #1** (`score = 0.9997`), thời gian phản hồi thực tế ~`0.9s`.
- **Câu bằng chứng trích xuất tự động (Stage 3):**
  1. `[0.999]` *"Allocation to continue tamoxifen to 10 years reduced the risk of breast cancer recurrence (617 recurrences in 3428 women allocated to continue vs 711 in 3418 controls, p=0.002)..."*
  2. `[0.996]` *"INTERPRETATION: For women with ER-positive disease, continuing tamoxifen to 10 years rather than stopping at 5 years produces a further reduction in recurrence and mortality, particularly after year 10."*

Hai ví dụ trên minh chứng trực quan cách pipeline 3 tầng hoàn thành trọn vẹn chu trình truy xuất từ câu hỏi tự nhiên (kể cả bằng tiếng Việt) tới đúng bài báo gốc và đúng câu kết quả lâm sàng nằm sâu trong abstract tiếng Anh.

---

# CHƯƠNG 7. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 7.1. Tổng kết Các Đóng góp Chính

Báo cáo đã trình bày trọn vẹn phương pháp tiếp cận, lựa chọn mô hình, thí nghiệm ablation và phân tích lỗi cho bài toán **truy xuất thông tin khoa học đa giai đoạn** trên bộ dữ liệu chính chủ **`allenai/scifact`**. Các kết quả chính đạt được bao gồm:

1. **Xây dựng và đánh giá toàn diện pipeline truy xuất 3 tầng chuẩn mực:** Kết hợp `BM25` (chuẩn hóa ký tự Hy Lạp), Bi-Encoder (`Qwen3-Embedding-0.6B`, `multilingual-e5-base`), Hybrid Search (`RRF` / `Linear Z-Score`), Cross-Encoder (`Qwen3-Reranker-0.6B`, `bge-reranker-v2-m3`) và tầng trích xuất câu bằng chứng (`Sentence-Level Retrieval`). Cấu hình tốt nhất đạt **`nDCG@10 = 0.7753`**, **`Recall@10 = 0.8952`** trên `allenai/scifact` `dev` (**+0.1045 điểm** so với BM25 cơ sở, $p < 10^{-7}$), và đạt **`nDCG@10 = 0.9057`** (`Hit@10 = 97.9%`) trên 188 claims có bằng chứng thật.
2. **Khai thác trọn vẹn cấu trúc dữ liệu `allenai/scifact`:** Làm rõ định lượng khoảng cách hiệu năng giữa `SUPPORT` (`0.9198`), `CONTRADICT` (`0.8785` — nơi truy xuất ngữ nghĩa vượt BM25 gần `+15` điểm) và `NEI` (`0.5564` — chiếm `87.9%` lỗi ngoài Top-10 và `93.8%` ca bỏ sót ngoài Top-100); đồng thời đạt **`Sentence nDCG@5 = 0.6794`** (E2E Top-10) và **`0.7854`** (Oracle) ở bài toán truy xuất mức câu.
3. **Kiểm chứng độ bền mở rộng, tổng quát hóa đa miền và In-Domain Fine-Tuning:**
   - Mở rộng lên **100,000 abstracts y sinh** cho thấy `Hybrid + Reranker` giảm ít nhất (`-8.5%` vs `-15.9%` của BM25) và chỉ mục **FAISS HNSW (`efSearch=256`)** tăng tốc truy vấn vector **17.6 lần** (`2.03 ms/q`) với tổn thất `nDCG@10` chỉ `-0.0008`.
   - Khẳng định tính tổng quát Zero-Shot trên `SciFact-Full` (`1,109` claims, `0.7735`), `5-Fold CV`, `NFCorpus` (`0.3867`) và `SCIDOCS` (`0.2046`, $+36\%$ vs BM25).
   - Chứng minh **In-Domain Fine-Tuning** giúp Bi-Encoder nhẹ `mE5-base` tăng từ `0.6938 → 0.7729` ở tốc độ `1.2 ms/q` (+8.22 chuyển giao chéo ngôn ngữ VI→EN) đồng thời định lượng rõ hiện tượng *catastrophic forgetting* trên bộ ngoài miền `NFCorpus` (`0.3264 → 0.2740`).
4. **Hoàn thiện nghiên cứu Truy vấn Chéo Ngôn ngữ VI → EN:** Chứng minh `Direct Hybrid + Qwen3-Reranker` đạt **`0.7258`** (giữ **93.8%** hiệu năng tiếng Anh, gần ngang `Translate-Test 0.7303` mà không cần tầng dịch máy) và định lượng tác động của chuẩn hóa thuật ngữ y sinh tiếng Việt (`+3.12` điểm trên 60 claims hiệu đính).

## 7.2. Hạn chế Hiện tại

1. **Đánh đổi độ trễ ở tầng Cross-Encoder khi `N = 50`:** `Qwen3-Reranker-0.6B` cần `~0.85s` tại `N=20` và `~2.09s` tại `N=50` mỗi truy vấn — lớn hơn nhiều so với tầng Bi-Encoder (`1–4 ms/q`).
2. **Xử lý tài liệu quá dài (> 512 tokens):** Khoảng `0.7%–5.5%` abstract dài trên 350–500 từ (như trường hợp `Q1110` dài 638 từ) vẫn có nguy cơ bị cắt mất phần kết luận cuối văn bản.
3. **Chưa tích hợp tầng Phân loại Lập trường (Stance Verification):** Pipeline hiện dừng ở bước truy xuất đúng tài liệu và đúng câu bằng chứng, chưa dự đoán nhãn phán quyết cuối cùng (`SUPPORT` / `CONTRADICT` / `NEI`).

## 7.3. Hướng Phát triển Tương lai

1. **Chưng cất Tri thức (Cross-Encoder → Bi-Encoder Distillation) & Tối ưu Suy luận:** Dùng điểm mềm từ `Qwen3-Reranker-0.6B` chưng cất sang Bi-Encoder kết hợp điều chuẩn chống quên (*regularized fine-tuning* / LoRA trộn dữ liệu đa miền) nhằm vừa đạt tốc độ `~1–2 ms/q`, vừa duy trì độ chính xác `~0.77+` mà không bị giảm hiệu năng trên miền ngoài như `NFCorpus`.
2. **Chia đoạn Trượt (*Passage Chunking*) và Truy xuất Phân cấp cho Văn bản Toàn văn (*Full-Text Papers*):** Áp dụng cửa sổ trượt theo đoạn/câu có chồng lấn kết hợp tổng hợp điểm `MaxP` để loại bỏ hoàn toàn lỗi cắt cụt ở các bài báo dài.
3. **Mở rộng sang Chuỗi Kiểm chứng Khoa học Hoàn chỉnh (*End-to-End Scientific Fact-Checking*):** Nối đầu ra câu bằng chứng của Tầng 3 vào một mô hình NLI / LLM kiểm chứng (`SUPPORT / CONTRADICT / NEI`) có trích dẫn nguồn minh bạch, phục vụ trực tiếp bài toán RAG khoa học độ tin cậy cao.

---

# TÀI LIỆU THAM KHẢO

1. Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., & Hajishirzi, H. (2020). *Fact or Fiction: Verifying Scientific Claims*. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP 2020), pp. 7534–7550. Dataset: https://huggingface.co/datasets/allenai/scifact.
2. Wadden, D., Lo, K., Kuehl, B., Cohan, A., Beltagy, I., Wang, L. L., & Hajishirzi, H. (2022). *SciFact-Open: Towards Open-Domain Scientific Claim Verification*. Findings of EMNLP 2022.
3. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.
4. Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. Proceedings of the 32nd International ACM SIGIR Conference, pp. 758–759.
5. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*. Advances in Neural Information Processing Systems (NeurIPS 2021 Datasets and Benchmarks Track).
6. Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). *Multilingual E5 Text Embeddings: A Technical Report*. arXiv preprint arXiv:2402.05672.
7. Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*. arXiv preprint arXiv:2402.03216.
8. Zhang, Y., Li, M., Long, D., Zhang, X., Lin, H., Yang, B., et al. (2025). *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models*. arXiv preprint arXiv:2506.05176.
9. Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-Scale Similarity Search with GPUs (FAISS)*. IEEE Transactions on Big Data, 7(3), 535–547.
10. Malkov, Y. A., & Yashunin, D. A. (2018). *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (HNSW)*. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 42(4), 824–836.
11. Lavrenko, V., & Croft, W. B. (2001). *Relevance-Based Language Models (RM3)*. Proceedings of the 24th Annual International ACM SIGIR Conference, pp. 120–127.
12. NLLB Team, Costa-jussà, M. R., Cross, J., Çelebi, O., et al. (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation*. arXiv preprint arXiv:2207.04672.

---

# PHỤ LỤC: HƯỚNG DẪN CHẠY DEMO VÀ TÁI LẬP THỰC NGHIỆM TRÊN GOOGLE COLAB / KAGGLE

Toàn bộ mã nguồn thực nghiệm và notebook demo được công khai tại: **https://github.com/minhducht239/IR_Scifact**

## A.1. Chạy Demo Trực tiếp trên Google Colab hoặc Kaggle Notebook

1. **Trên Google Colab:**
   - Truy cập trực tiếp notebook [`notebooks/SciFact_IR_Colab_Demo.ipynb`](../notebooks/SciFact_IR_Colab_Demo.ipynb) từ kho GitHub (hoặc tải file `.ipynb` lên Colab).
   - Chọn **Runtime → Change runtime type → T4 GPU** (15 GB VRAM miễn phí).
   - Chạy lần lượt các cell để tự động clone kho mã nguồn, tải bộ dữ liệu chính chủ `allenai/scifact`, lập chỉ mục BM25 + FAISS và thử nghiệm truy vấn trực tiếp bằng **Tiếng Anh** hoặc **Tiếng Việt** kèm trích xuất câu bằng chứng Stage 3.
2. **Trên Kaggle Notebook:**
   - Tạo notebook mới trên Kaggle, chọn **Accelerator: GPU T4 x2** (hoặc **GPU P100**), bật **Internet: On** và nhập file `notebooks/SciFact_IR_Colab_Demo.ipynb` (hoặc chạy trực tiếp khối lệnh khởi tạo dưới đây trong cell đầu tiên):

```bash
!git clone https://github.com/minhducht239/IR_Scifact.git
%cd IR_Scifact
!pip install -q -r requirements.txt
```

## A.2. Chạy Tái lập Các Thực nghiệm IR trên Colab / Kaggle

Trong notebook Colab/Kaggle (sau khi `%cd IR_Scifact`), có thể chạy lại từng thí nghiệm tương ứng với Chương 4–6 bằng các lệnh chuẩn hóa:

| Thí nghiệm IR | Lệnh chạy trong Cell Colab / Kaggle | Kết quả & Biểu đồ tương ứng |
| :--- | :--- | :--- |
| Tải `allenai/scifact` & EDA | `!python scripts/01_download_data.py` | Bảng 4.1 (`eda_summary.json`) |
| Lập chỉ mục BM25 + FAISS | `!python scripts/02_build_indexes.py` | Chỉ mục `Qwen3-Emb` & `mE5-base` |
| Benchmark chính & Ablation | `!python scripts/03_run_experiments.py` | Mục 5.1–5.2 (Bảng 5.1–5.2) |
| Phân tích lỗi & Biểu đồ 1–5 | `!python scripts/04_error_analysis.py` | `fig1`–`fig5`, Mục 6.2 |
| Truy vấn Tiếng Việt → Tiếng Anh | `!python scripts/05_eval_vietnamese.py` | Mục 5.8 (`fig6`) |
| Mở rộng 5.2K→100K & FAISS ANN | `!python scripts/06_corpus_scaling.py` | Mục 5.6 (`fig7`–`fig8`) |
| Phân rã `SUPPORT / CONTRADICT / NEI` | `!python scripts/07_eval_allenai_breakdown.py` | Mục 5.3 (`fig9`) |
| Truy xuất mức câu 2 tầng | `!python scripts/08_sentence_retrieval.py` | Mục 5.4 (`fig10`) |
| Đa-Dataset BEIR & 5-Fold CV | `!python scripts/09_eval_multidataset.py` | Mục 5.7 (`fig11`) |
| Translate-Test VI & Error Taxonomy | `!python scripts/10_translate_test_vi.py` | Mục 5.8 & 6.1 (`fig12`) |
| Tối ưu lõi & Fine-Tuning `mE5-base` | `!python scripts/11_optimization_ablations.py` | Mục 5.5 (`fig13`) |

## A.3. Chạy Demo So sánh Truy vấn EN / VI trong Cell Notebook

```bash
# Demo so sánh 4 tầng (BM25 / Dense / Hybrid / Hybrid+Rerank) + câu bằng chứng (Tiếng Anh)
!python scripts/query_cli.py --compare -q "High-dose folic acid and vitamin B12 supplementation does not affect progression of chronic kidney disease."

# Demo truy vấn trực tiếp bằng Tiếng Việt trên kho tài liệu Tiếng Anh
!python scripts/query_cli.py --lang vi --compare -q "Điều trị bằng tamoxifen trong 10 năm giúp giảm tỷ lệ tái phát ung thư vú hiệu quả hơn so với chỉ dùng trong 5 năm."
```
