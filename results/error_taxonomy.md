# Phân loại Lỗi Định lượng (Quantitative Error Taxonomy) — `allenai/scifact`

- **Tổng số truy vấn đánh giá (`dev`):** 300
- **Thành công (Hit@10 của `Hybrid + Qwen3-Reranker`):** 267 / 300 (89.0%)
- **Lỗi ngoài Top-10:** **33 / 300 (11.0%)** (gồm 17 trường hợp Rank 11–100 và 16 trường hợp ngoài Top-100).

## 1. Bảng Phân loại Nguyên nhân Lỗi (trên 33 truy vấn ngoài Top-10)

| Nhóm nguyên nhân lỗi | Số lượng | Tỷ lệ trên tổng lỗi (%) | Tỷ lệ trên 300 claims (%) |
| :--- | :---: | :---: | :---: |
| 1. NEI (No Evidence in Cited Abstract) | 29 | 87.9% | 9.7% |
| 2. Cross-Encoder Regression (Demoted from Top-10) | 1 | 3.0% | 0.3% |
| 4. Long Abstract Truncation Risk (>350 words) | 1 | 3.0% | 0.3% |
| 5. Severe Biomedical Lexical Gap (Overlap < 0.25) | 2 | 6.1% | 0.7% |

## 2. Nhận xét Chính rút ra từ Phân loại Lỗi
1. **Nhóm `NEI` (không chứa bằng chứng thật) chiếm tỷ trọng lớn nhất trong các lỗi ngoài Top-10** (và chiếm **15/16 = 93.8%** các ca bỏ sót ngoài Top-100). Điều này khẳng định hệ thống không phải "yếu về truy xuất", mà các câu `NEI` bản chất chỉ liên kết lỏng lẻo với `cited_doc_ids`.
2. **Lỗi Hồi quy của Cross-Encoder (Reranker Regression):** Một số ít truy vấn đã nằm trong Top-10 ở Stage 1 (`Hybrid`) nhưng bị Cross-Encoder đẩy xuống Rank 11–20 do các abstract nhiễu có từ vựng gần hơn hoặc bàn cùng cơ chế sinh học. Đây là động lực trực tiếp cho kỹ thuật **Score Blending (Stage 1 + Stage 2)** ở Track 4.
3. **Khác biệt `SUPPORT` vs `CONTRADICT`:** BM25 suy giảm mạnh trên nhóm `CONTRADICT` (`0.7324` vs `0.8570`), trong khi Dense + Cross-Encoder cải thiện vượt trội nhóm này (`0.8785`).

## 3. Các Case Study Tiêu biểu cho Báo cáo & Slide

### [1. NEI (No Evidence in Cited Abstract)] Query `1` (NEI)
- **Claim:** *"0-dimensional biomaterials show inductive properties."*
- **Gold Abstract:** *New opportunities: the use of nanotechnologies to manipulate and track stem cells.* (overlap=`0.00`, words=`79`)
- **Rank:** BM25=`999` | Dense=`999` | Hybrid=`999` | Rerank=`999`
- **Top-1 dự đoán:** `4346436 — Nonlinear Elasticity in Biological Gels`

### [5. Severe Biomedical Lexical Gap (Overlap < 0.25)] Query `239` (SUPPORT)
- **Claim:** *"Cellular aging closely links to an older appearance."*
- **Gold Abstract:** *Perceived age as clinically useful biomarker of ageing: cohort study.* (overlap=`0.17`, words=`235`)
- **Rank:** BM25=`999` | Dense=`7` | Hybrid=`50` | Rerank=`13`
- **Top-1 dự đoán:** `19343151 — p16INK4A is a robust in vivo biomarker of cellular aging in human skin.`

### [2. Cross-Encoder Regression (Demoted from Top-10)] Query `475` (SUPPORT)
- **Claim:** *"Glycolysis is one of the primary glycometabolic pathways in cells."*
- **Gold Abstract:** *Vesicular Glycolysis Provides On-Board Energy for Fast Axonal Transport* (overlap=`0.17`, words=`145`)
- **Rank:** BM25=`10` | Dense=`27` | Hybrid=`10` | Rerank=`16`
- **Top-1 dự đoán:** `8724666 — Cell-State-Specific Metabolic Dependency in Hematopoiesis and Leukemogenesis`

### [4. Long Abstract Truncation Risk (>350 words)] Query `1110` (CONTRADICT)
- **Claim:** *"Suboptimal nutrition is not predictive of chronic disease"*
- **Gold Abstract:** *Global, regional, and national comparative risk assessment of 79 behavioural, environmental and occupational, and metabolic risks or clusters of risks, 1990–2015: a systematic analysis for the Global Burden of Disease Study 2015* (overlap=`0.17`, words=`638`)
- **Rank:** BM25=`999` | Dense=`999` | Hybrid=`999` | Rerank=`999`
- **Top-1 dự đoán:** `8529693 — Maternal and child undernutrition: consequences for adult health and human capital`
