# Báo cáo Phân tích Lỗi (Error Analysis) — SciFact IR

- **Tổng số truy vấn đánh giá (`test`):** 300
- **Hệ thống đầy đủ (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** Hit@1 = 204/300 (68.0%), Hit@10 = 267/300 (89.0%), Tìm thấy ở Top 11–100 = 17/300 (5.7%), Bỏ sót hoàn toàn (>100) = 16/300 (5.3%)

## 1. Thống kê Tổng quan Theo Nhóm Kết quả

- Tỷ lệ trùng lặp từ khóa trung bình (Query–Gold Abstract): **Hit@10 = 0.544** vs **Missed (>100) = 0.137**.
- Số truy vấn Dense vượt BM25 (nDCG@10): **82** | BM25 vượt Dense: **57**.
- Số truy vấn Cross-Encoder cải thiện so với Hybrid: **71** | Bị suy giảm (Regression): **32**.

## 2. Trường hợp Bỏ sót Hoàn toàn (Không nằm trong Top-100)

### Query `1`: "0-dimensional biomaterials show inductive properties."
- **Gold Doc:** `31715818` — *New opportunities: the use of nanotechnologies to manipulate and track stem cells.* (Lexical overlap: `0.00`)
- **First-Relevant Rank:** BM25=`999` | Dense=`999` | Hybrid=`999` | Rerank=`999`
- **nDCG@10:** BM25=`0.000` | Dense=`0.000` | Hybrid=`0.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `4346436` (score=0.0575) — *Nonlinear Elasticity in Biological Gels*

### Query `132`: "Aspirin inhibits the production of PGE2."
- **Gold Doc:** `7975937` — *Cyclooxygenase-Dependent Tumor Growth through Evasion of Immunity* (Lexical overlap: `0.25`)
- **First-Relevant Rank:** BM25=`999` | Dense=`999` | Hybrid=`999` | Rerank=`999`
- **nDCG@10:** BM25=`0.000` | Dense=`0.000` | Hybrid=`0.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `3866315` (score=0.8741) — *Novel Functional Sets of Lipid-Derived Mediators with Antiinflammatory Actions Generated from Omega-3 Fatty Acids via Cyclooxygenase 2–Nonsteroidal Antiinflammatory Drugs and Transcellular Processing*

### Query `421`: "Flexible molecules experience greater steric hindrance in the tumor microenviroment than rigid molecules."
- **Gold Doc:** `11172205` — *Quantum dots spectrally distinguish multiple species within the tumor milieu in vivo* (Lexical overlap: `0.11`)
- **First-Relevant Rank:** BM25=`999` | Dense=`94` | Hybrid=`999` | Rerank=`999`
- **nDCG@10:** BM25=`0.000` | Dense=`0.000` | Hybrid=`0.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `25435456` (score=0.6706) — *Microenvironmental regulation of biomacromolecular therapies*

### Query `437`: "Functional consequences of genomic alterations due to Myelodysplastic syndrome (MDS) are poorly understood due to the lack of an animal model."
- **Gold Doc:** `18399038` — *Establishment of human iPSC-based models for the study and targeting of glioma initiating cells* (Lexical overlap: `0.08`)
- **First-Relevant Rank:** BM25=`999` | Dense=`999` | Hybrid=`999` | Rerank=`999`
- **nDCG@10:** BM25=`0.000` | Dense=`0.000` | Hybrid=`0.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `5765455` (score=0.9627) — *Reactive oxygen species, DNA damage, and error-prone repair: a model for genomic instability with progression in myeloid leukemia?*

### Query `502`: "Healthcare delivery efficiency in crowded delivery centers is impaired by improving structural, logistical, and interpersonal elements."
- **Gold Doc:** `13071728` — *The HIV Treatment Gap: Estimates of the Financial Resources Needed versus Available for Scale-Up of Antiretroviral Therapy in 97 Countries from 2015 to 2020* (Lexical overlap: `0.18`)
- **First-Relevant Rank:** BM25=`999` | Dense=`999` | Hybrid=`999` | Rerank=`999`
- **nDCG@10:** BM25=`0.000` | Dense=`0.000` | Hybrid=`0.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `21323587` (score=0.0368) — *The impact of organisational change on outcome in an intensive care unit in the United Kingdom*

### Query `560`: "Immune responses result in the development of inflammatory Th17 cells and anti-inflammatory iTregs."
- **Gold Doc:** `40096222` — *Compromised intestinal epithelial barrier induces adaptive immune compensation that protects from colitis.* (Lexical overlap: `0.20`)
- **First-Relevant Rank:** BM25=`999` | Dense=`999` | Hybrid=`999` | Rerank=`999`
- **nDCG@10:** BM25=`0.000` | Dense=`0.000` | Hybrid=`0.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `13798951` (score=0.9833) — *Differentiation of effector CD4 T cell populations (*).*

## 3. Trường hợp Tìm thấy ở Stage 1 nhưng Xếp hạng thấp (Rank 11–100)

### Query `554`: "Immune complex triggered cell death leads to extracellular release of neutrophil protein HMGB1."
- **Gold Doc:** `1049501` — *Neutrophil extracellular traps enriched in oxidized mitochondrial DNA are interferogenic and contribute to lupus-like disease* (Lexical overlap: `0.45`)
- **First-Relevant Rank:** BM25=`7` | Dense=`18` | Hybrid=`8` | Rerank=`11`
- **nDCG@10:** BM25=`0.333` | Dense=`0.000` | Hybrid=`0.316` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `28015516` (score=0.9635) — *Netting neutrophils are major inducers of type I IFN production in pediatric systemic lupus erythematosus.*

### Query `1316`: "Transferred UCB T cells acquire a memory-like phenotype in recipients."
- **Gold Doc:** `27910499` — *Quantitative assessment of T-cell repertoire recovery after hematopoietic stem cell transplantation* (Lexical overlap: `0.20`)
- **First-Relevant Rank:** BM25=`20` | Dense=`15` | Hybrid=`15` | Rerank=`12`
- **nDCG@10:** BM25=`0.000` | Dense=`0.000` | Hybrid=`0.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `27243019` (score=0.8568) — *Immune reconstitution after cord blood transplantation: peculiarities, clinical implications and management strategies.*

### Query `691`: "Leukemia associated Rho guanine nucleotide-exchange factor represses RhoA in response to SRC activation."
- **Gold Doc:** `10991183` — *The Rho GEFs LARG and GEF-H1 regulate the mechanical response to force on integrins* (Lexical overlap: `0.69`)
- **First-Relevant Rank:** BM25=`1` | Dense=`2` | Hybrid=`1` | Rerank=`13`
- **nDCG@10:** BM25=`1.000` | Dense=`0.631` | Hybrid=`1.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `11887584` (score=0.9442) — *c-Src and cooperating partners in human cancer.*

### Query `239`: "Cellular aging closely links to an older appearance."
- **Gold Doc:** `14079881` — *Perceived age as clinically useful biomarker of ageing: cohort study.* (Lexical overlap: `0.17`)
- **First-Relevant Rank:** BM25=`999` | Dense=`7` | Hybrid=`50` | Rerank=`13`
- **nDCG@10:** BM25=`0.000` | Dense=`0.333` | Hybrid=`0.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `19343151` (score=0.7186) — *p16INK4A is a robust in vivo biomarker of cellular aging in human skin.*

### Query `783`: "Mice without IFN-γ or its receptor are resistant to EAM induced with α-MyHC/CFA."
- **Gold Doc:** `40632104` — *Dual role of the IL-12/IFN-gamma axis in the development of autoimmune myocarditis: induction by IL-12 and protection by IFN-gamma.* (Lexical overlap: `0.22`)
- **First-Relevant Rank:** BM25=`18` | Dense=`9` | Hybrid=`7` | Rerank=`13`
- **nDCG@10:** BM25=`0.000` | Dense=`0.301` | Hybrid=`0.333` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `8246922` (score=0.9989) — *the Development of Autoimmune Myocarditis in Mice by an*

### Query `820`: "N-terminal cleavage increases success identifying transcription start sites."
- **Gold Doc:** `8646760` — *Identification and Functional Characterization of N-Terminally Acetylated Proteins in Drosophila melanogaster* (Lexical overlap: `0.30`)
- **First-Relevant Rank:** BM25=`1` | Dense=`72` | Hybrid=`6` | Rerank=`14`
- **nDCG@10:** BM25=`1.000` | Dense=`0.000` | Hybrid=`0.356` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `950306` (score=0.6151) — *Molecular Basis for Target RNA Recognition and Cleavage by Human RISC*

## 4. Dense Vượt trội so với BM25 (Đóng góp của Ngữ nghĩa / Paraphrase)

### Query `1395`: "p16INK4A accumulation is  linked to an abnormal wound response caused by the microinvasive step of advanced Oral Potentially Malignant Lesions (OPMLs)."
- **Gold Doc:** `17717391` — *Monitoring Tumorigenesis and Senescence In Vivo with a p16INK4a-Luciferase Model* (Lexical overlap: `0.13`)
- **First-Relevant Rank:** BM25=`26` | Dense=`1` | Hybrid=`3` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.500` | Rerank=`1.000`

### Query `1200`: "The binding orientation of the ML-SA1 activator at hTRPML2 is different from the binding orientation of the ML-SA1 activator at hTRPML1."
- **Gold Doc:** `3441524` — *Human TRPML1 channel structures in open and closed conformations* (Lexical overlap: `0.22`)
- **First-Relevant Rank:** BM25=`999` | Dense=`1` | Hybrid=`14` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.000` | Rerank=`1.000`

### Query `514`: "High dietary calcium intakes are unnecessary for prevention of secondary hyperparathyroidism in subjects with 25(OH)D levels above 75 nmol/liter."
- **Gold Doc:** `16256507` — *Relationship between serum parathyroid hormone levels, vitamin D sufficiency, and calcium intake.* (Lexical overlap: `0.35`)
- **First-Relevant Rank:** BM25=`12` | Dense=`1` | Hybrid=`6` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.356` | Rerank=`1.000`

### Query `1221`: "The genomic aberrations found in matasteses are very similar to those found in the primary tumor."
- **Gold Doc:** `19736671` — *Evolution of metastasis revealed by mutational landscapes of chemically induced skin cancers* (Lexical overlap: `0.25`)
- **First-Relevant Rank:** BM25=`999` | Dense=`1` | Hybrid=`20` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.000` | Rerank=`1.000`

### Query `1241`: "The myocardial lineage develops from cardiac progenitors of mesodermal origin."
- **Gold Doc:** `4427392` — *Human cardiovascular progenitor cells develop from a KDR+ embryonic-stem-cell-derived population* (Lexical overlap: `0.14`)
- **First-Relevant Rank:** BM25=`999` | Dense=`1` | Hybrid=`42` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.000` | Rerank=`1.000`

### Query `1382`: "aPKCz causes tumour enhancement by affecting glutamine metabolism."
- **Gold Doc:** `17755060` — *Control of Nutrient Stress-Induced Metabolic Reprogramming by PKCζ in Tumorigenesis* (Lexical overlap: `0.29`)
- **First-Relevant Rank:** BM25=`11` | Dense=`1` | Hybrid=`5` | Rerank=`2`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.387` | Rerank=`0.631`

## 5. BM25 Vượt trội so với Dense (Đóng góp của Khớp Từ khóa / Thực thể Y sinh)

### Query `294`: "Crossover hot spots are not found within gene promoters in Saccharomyces cerevisiae."
- **Gold Doc:** `10874408` — *Mapping Meiotic Single-Strand DNA Reveals a New Landscape of DNA Double-Strand Breaks in Saccharomyces cerevisiae* (Lexical overlap: `0.50`)
- **First-Relevant Rank:** BM25=`1` | Dense=`21` | Hybrid=`3` | Rerank=`6`
- **nDCG@10:** BM25=`1.000` | Dense=`0.000` | Hybrid=`0.500` | Rerank=`0.356`

### Query `660`: "Ivermectin is used to treat onchocerciasis."
- **Gold Doc:** `1215116` — *“Rapid-Impact Interventions”: How a Policy of Integrated Control for Africa's Neglected Tropical Diseases Could Benefit the Poor* (Lexical overlap: `0.25`)
- **First-Relevant Rank:** BM25=`1` | Dense=`36` | Hybrid=`1` | Rerank=`1`
- **nDCG@10:** BM25=`1.000` | Dense=`0.000` | Hybrid=`1.000` | Rerank=`1.000`

### Query `94`: "Albendazole is used to treat lymphatic filariasis."
- **Gold Doc:** `1215116` — *“Rapid-Impact Interventions”: How a Policy of Integrated Control for Africa's Neglected Tropical Diseases Could Benefit the Poor* (Lexical overlap: `0.40`)
- **First-Relevant Rank:** BM25=`1` | Dense=`26` | Hybrid=`1` | Rerank=`1`
- **nDCG@10:** BM25=`1.000` | Dense=`0.000` | Hybrid=`1.000` | Rerank=`1.000`

### Query `821`: "N-terminal cleavage reduces success identifying transcription start sites."
- **Gold Doc:** `8646760` — *Identification and Functional Characterization of N-Terminally Acetylated Proteins in Drosophila melanogaster* (Lexical overlap: `0.30`)
- **First-Relevant Rank:** BM25=`1` | Dense=`85` | Hybrid=`6` | Rerank=`16`
- **nDCG@10:** BM25=`1.000` | Dense=`0.000` | Hybrid=`0.356` | Rerank=`0.000`

### Query `70`: "Activation of PPM1D suppresses p53 function."
- **Gold Doc:** `5956380,4414547` — *Exome sequencing identifies somatic gain-of-function PPM1D mutations in brainstem gliomas* (Lexical overlap: `0.80`)
- **First-Relevant Rank:** BM25=`1` | Dense=`13` | Hybrid=`3` | Rerank=`1`
- **nDCG@10:** BM25=`1.000` | Dense=`0.000` | Hybrid=`0.544` | Rerank=`1.000`

### Query `1363`: "Venules have a thinner or absent smooth layer compared to arterioles."
- **Gold Doc:** `8290953` — *Scaffold-based three-dimensional human fibroblast culture provides a structural matrix that supports angiogenesis in infarcted heart tissue.* (Lexical overlap: `0.43`)
- **First-Relevant Rank:** BM25=`1` | Dense=`999` | Hybrid=`23` | Rerank=`6`
- **nDCG@10:** BM25=`1.000` | Dense=`0.000` | Hybrid=`0.000` | Rerank=`0.356`

## 6. Cross-Encoder Cải thiện Mạnh so với Hybrid

### Query `1191`: "The amount of publicly available DNA data doubles every 10 years."
- **Gold Doc:** `30655442` — *The EMBL nucleotide sequence database.* (Lexical overlap: `0.22`)
- **First-Relevant Rank:** BM25=`999` | Dense=`7` | Hybrid=`22` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`0.333` | Hybrid=`0.000` | Rerank=`1.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `30655442` (score=0.1944) — *The EMBL nucleotide sequence database.*

### Query `238`: "Cells undergoing methionine restriction may activate miRNAs."
- **Gold Doc:** `2251426` — *microRNAs: A Safeguard against Turmoil?* (Lexical overlap: `0.17`)
- **First-Relevant Rank:** BM25=`39` | Dense=`16` | Hybrid=`15` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`0.000` | Hybrid=`0.000` | Rerank=`1.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `2251426` (score=0.8766) — *microRNAs: A Safeguard against Turmoil?*

### Query `1088`: "Silencing of Bcl2 is important for the maintenance and progression of tumors."
- **Gold Doc:** `37549932` — *Antiapoptotic BCL-2 is required for maintenance of a model leukemia.* (Lexical overlap: `0.17`)
- **First-Relevant Rank:** BM25=`999` | Dense=`1` | Hybrid=`18` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.000` | Rerank=`1.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `37549932` (score=0.9951) — *Antiapoptotic BCL-2 is required for maintenance of a model leukemia.*

### Query `1200`: "The binding orientation of the ML-SA1 activator at hTRPML2 is different from the binding orientation of the ML-SA1 activator at hTRPML1."
- **Gold Doc:** `3441524` — *Human TRPML1 channel structures in open and closed conformations* (Lexical overlap: `0.22`)
- **First-Relevant Rank:** BM25=`999` | Dense=`1` | Hybrid=`14` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.000` | Rerank=`1.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `3441524` (score=0.8706) — *Human TRPML1 channel structures in open and closed conformations*

### Query `1241`: "The myocardial lineage develops from cardiac progenitors of mesodermal origin."
- **Gold Doc:** `4427392` — *Human cardiovascular progenitor cells develop from a KDR+ embryonic-stem-cell-derived population* (Lexical overlap: `0.14`)
- **First-Relevant Rank:** BM25=`999` | Dense=`1` | Hybrid=`42` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.000` | Rerank=`1.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `4427392` (score=0.9934) — *Human cardiovascular progenitor cells develop from a KDR+ embryonic-stem-cell-derived population*

### Query `1221`: "The genomic aberrations found in matasteses are very similar to those found in the primary tumor."
- **Gold Doc:** `19736671` — *Evolution of metastasis revealed by mutational landscapes of chemically induced skin cancers* (Lexical overlap: `0.25`)
- **First-Relevant Rank:** BM25=`999` | Dense=`1` | Hybrid=`20` | Rerank=`1`
- **nDCG@10:** BM25=`0.000` | Dense=`1.000` | Hybrid=`0.000` | Rerank=`1.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `19736671` (score=0.9831) — *Evolution of metastasis revealed by mutational landscapes of chemically induced skin cancers*

## 7. Cross-Encoder Gây Suy giảm (Reranker Regressions)

### Query `691`: "Leukemia associated Rho guanine nucleotide-exchange factor represses RhoA in response to SRC activation."
- **Gold Doc:** `10991183` — *The Rho GEFs LARG and GEF-H1 regulate the mechanical response to force on integrins* (Lexical overlap: `0.69`)
- **First-Relevant Rank:** BM25=`1` | Dense=`2` | Hybrid=`1` | Rerank=`13`
- **nDCG@10:** BM25=`1.000` | Dense=`0.631` | Hybrid=`1.000` | Rerank=`0.000`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `11887584` (score=0.9442) — *c-Src and cooperating partners in human cancer.*

### Query `852`: "Non-invasive ventilation use should be decreased if there is inadequate response to conventional treatment."
- **Gold Doc:** `13843341` — *Cost effectiveness of ward based non-invasive ventilation for acute exacerbations of chronic obstructive pulmonary disease: economic analysis of randomised controlled trial.* (Lexical overlap: `0.55`)
- **First-Relevant Rank:** BM25=`1` | Dense=`2` | Hybrid=`1` | Rerank=`6`
- **nDCG@10:** BM25=`1.000` | Dense=`0.631` | Hybrid=`1.000` | Rerank=`0.356`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `8190282` (score=0.9726) — *Noninvasive ventilation for treatment of acute respiratory failure in patients undergoing solid organ transplantation: a randomized trial.*

### Query `185`: "Breast cancer development is determined exclusively by genetic factors."
- **Gold Doc:** `18340282` — *Gene–environment interactions in 7610 women with breast cancer: prospective evidence from the Million Women Study* (Lexical overlap: `0.57`)
- **First-Relevant Rank:** BM25=`5` | Dense=`1` | Hybrid=`1` | Rerank=`4`
- **nDCG@10:** BM25=`0.387` | Dense=`1.000` | Hybrid=`1.000` | Rerank=`0.431`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `17088791` (score=0.8549) — *Common BRCA1 variants and susceptibility to breast and ovarian cancer in the general population.*

### Query `1320`: "Transplanted human glial progenitor cells are incapable of forming a neural network with host animals' neurons."
- **Gold Doc:** `16284655` — *Forebrain engraftment by human glial progenitor cells enhances synaptic plasticity and learning in adult mice.* (Lexical overlap: `0.50`)
- **First-Relevant Rank:** BM25=`1` | Dense=`2` | Hybrid=`1` | Rerank=`4`
- **nDCG@10:** BM25=`1.000` | Dense=`0.631` | Hybrid=`1.000` | Rerank=`0.431`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `36637129` (score=0.9698) — *Optogenetics reveal delayed afferent synaptogenesis on grafted human-induced pluripotent stem cell-derived neural progenitors.*

### Query `628`: "Infection of human T-cell lymphotropic virus type 1 is most frequent in individuals of African origin."
- **Gold Doc:** `24512064` — *HTLV-I/II associated disease in England and Wales, 1993-7: retrospective review of serology requests.* (Lexical overlap: `0.57`)
- **First-Relevant Rank:** BM25=`5` | Dense=`3` | Hybrid=`1` | Rerank=`3`
- **nDCG@10:** BM25=`0.387` | Dense=`0.500` | Hybrid=`1.000` | Rerank=`0.500`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `29134911` (score=0.4149) — *Isolation and partial characterization of an unusual human immunodeficiency retrovirus from two persons of west-central African origin.*

### Query `3`: "1,000 genomes project enables mapping of genetic sequence variation consisting of rare variants with larger penetrance effects than common variants."
- **Gold Doc:** `14717500` — *Rare Variants Create Synthetic Genome-Wide Associations* (Lexical overlap: `0.31`)
- **First-Relevant Rank:** BM25=`1` | Dense=`3` | Hybrid=`1` | Rerank=`3`
- **nDCG@10:** BM25=`1.000` | Dense=`0.500` | Hybrid=`1.000` | Rerank=`0.500`
- **Top-1 dự đoán (`hybrid_rrf_qwen3_rerank_qwen3_reranker_n50`):** `2739854` (score=0.9977) — *Rare and common variants: twenty arguments*
