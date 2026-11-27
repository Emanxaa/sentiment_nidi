> [!NOTE]
> **Catatan Arsip Fase Sebelumnya**: Dokumen ini merekam pipeline Task 01–08 dari fase eksperimen awal (BiLSTM/SVM/Calibration). Untuk pipeline final **13 Notebook / 11 Model Komparatif / Uji McNemar Lengkap 55 Pasang ($\binom{11}{2}$)**, gunakan [`SUMMARY_MODEL.md`](../SUMMARY_MODEL.md) dan [`script_thesis/PANDUAN_NAVIGASI_DAN_RUN.md`](../script_thesis/PANDUAN_NAVIGASI_DAN_RUN.md).

# Dokumentasi Pipeline & Alur Data (Task 01 — Task 08)
**Thesis Project: Analisis Sentimen Kebencanaan Banjir Menggunakan Model LSTM, BiLSTM, dan IndoBERTweet-LoRA**

Dokumen ini adalah dokumentasi teknis tunggal (*Single Source of Truth*) yang memuat spesifikasi, logika pengerjaan, input-output, serta hasil kuantitatif dari **Task 01 hingga Task 08**.

---

## 1. Diagram Alur Data Menyeluruh (End-to-End Flow)

```mermaid
flowchart TD
    Raw["Data/raw/banjir.csv (8.648 baris)"] --> T1["Task 01: Data Audit & Candidate Detection"]
    T1 --> Interim1["Data/interim/audit.csv (7 Flag Audit)"]
    
    Interim1 --> T2["Task 02: Conditional LLM Completion"]
    T2 --> Interim2["Data/interim/llm_completed.csv (402 Rekonstruksi)"]
    
    Interim2 --> T3["Task 03: Regex Refinement"]
    T3 --> Interim3["Data/interim/regex_clean.csv (URL/Mention/Noise Strip)"]
    
    Interim3 --> T4["Task 04: Kamus Alay Normalization"]
    T4 --> Processed1["Data/processed/banjir_processed_v2.csv (15.006 entri / 4.331 kata slang)"]
    
    Processed1 --> T5["Task 05: Emoticon Handling & Dual Stream"]
    T5 --> Processed2["Data/processed/data_preprocessed_v2.csv (text_bert & clean_text_lstm)"]
    
    Processed2 --> T6["Task 06: Stratified Dataset Split"]
    T6 --> Split["Data/processed/split_data_v2.pkl (Train 72%, Val 8%, Test 20%)"]
    
    Split --> T7["Task 07: Model Representation Benchmark"]
    T7 --> Bench["reports/benchmark_metrics.csv (TF-IDF vs RNN vs Transformer)"]
    
    Bench --> T8["Task 08: Evaluation & Statistical Synthesis"]
    T8 --> Final["experiments/results.csv & reports/task08_synthesis_report.md"]
```

---

## 2. Rincian Teknis per Task (Task 01 — Task 08)

### 🔹 Task 01 — Data Audit & Candidate Detection
* **Tujuan**: Mengidentifikasi tweet cacat akibat pemotongan antarmuka (*UI truncation*) dan mendeteksi anomali tanpa memodifikasi teks mentah.
* **Input**: `Data/raw/banjir.csv` (8.648 baris)
* **Output**: `Data/interim/audit.csv` & `Data/interim/audit_report.md`
* **Metode**: 7 fungsi deteksi vektor (`detect_truncation`, `detect_mention`, `detect_hashtag`, `detect_url`, `detect_unicode`, `detect_engagement`, `detect_html`).
* **Hasil**:
  - Terdeteksi **402 baris (4,65%)** tweet terpotong (`has_truncation == True`).
  - Nol duplikasi teks, missing value 0%.
* **Perintah Reproduksi**: `python utils/data_audit.py`

---

### 🔹 Task 02 — Conditional LLM Completion Pipeline
* **Tujuan**: Merekonstruksi hanya 402 kalimat terpotong menggunakan LLM dengan mempertahankan entitas, makna, dan tanpa mengubah 8.246 baris lainnya.
* **Input**: `Data/interim/audit.csv`
* **Output**: `Data/interim/llm_completed.csv` & `Data/interim/llm_completion_report.md`
* **Metode**: Batching dinamis (20 baris/batch) dengan model `gemini-3.5-flash-lite`, format *structured JSON*, dan *isolated retry handler*.
* **Hasil**:
  - **402 baris (100%)** berhasil direkonstruksi (`llm_status = completed`).
  - **8.246 baris** non-kandidat 100% utuh tanpa modifikasi (`llm_status = unchanged`).
* **Perintah Reproduksi**: `python utils/llm_completion.py`

---

### 🔹 Task 03 — Regex Refinement
* **Tujuan**: Pembersihan deterministik untuk URL, mention (`@user`), metrik engagement, dan artefak scraping sembari mempertahankan kata hashtag.
* **Input**: `Data/interim/llm_completed.csv` (`llm_completed_text`)
* **Output**: `Data/interim/regex_clean.csv` (`regex_text`) & `Data/interim/regex_refinement_report.md`
* **Metode**: Normalisasi Unicode NFKC, strip regex URL/mention/HTML, penghapusan angka metrik trailing, dan konversi `#kata` $\rightarrow$ `kata`.
* **Hasil**:
  - **7.627 baris (88,19%)** dibersihkan dari noise visual/scraping.
  - 0 residual URL dan 0 residual user mention.
* **Perintah Reproduksi**: `python utils/regex_refinement.py`

---

### 🔹 Task 04 — Kamus Alay Normalization
* **Tujuan**: Menstandardisasi kata gaul/slang bahasa Indonesia ke bentuk formal berbasis kamus leksikon dengan *English Context Guard*.
* **Input**: `Data/interim/regex_clean.csv` (`regex_text`)
* **Output**: `Data/processed/banjir_processed_v2.csv` (`processed_text_v2`) & `Data/processed/alay_normalization_report.md`
* **Kamus**: `kamus/colloquial-indonesian-lexicon.csv` + `Preprocessing/normalisasi_dict.py` (15.006 entri pemetaan / 4.331 kata slang unik).
* **Fitur Khusus**: *English Stopwords Guard* untuk mencegah salah ubah kata bahasa Inggris (misal: `do` $\rightarrow$ `di`, `see` $\rightarrow$ `sih`, `to` $\rightarrow$ `tapi`).
* **Hasil**: **3.308 baris (38,25%)** dinormalisasi tanpa merusak konteks bahasa asing.
* **Perintah Reproduksi**: `python utils/alay_normalization.py`

---

### 🔹 Task 05 — Emoticon Handling & Dual Preprocessing Pipeline
* **Tujuan**: Mengonversi emoji ke kata sentimen dan memisahkan representasi teks khusus untuk Transformer vs RNN.
* **Input**: `Data/processed/banjir_processed_v2.csv`
* **Output**: `Data/processed/data_preprocessed_v2.csv` & `Data/processed/preprocessing_report.md`
* **Dua Aliran Teks Terbentuk**:
  1. **`text_bert`**: Teks kontekstual dengan tanda baca & emoji terkonversi ke kata sentimen (untuk IndoBERTweet-LoRA).
  2. **`clean_text_lstm`**: Teks terfilter stopword (dengan mempertahankan 23 kata sentimen kunci `keep_words`) untuk LSTM & BiLSTM.
* **Hasil**: Dataset siap pakai (21 kolom) dengan label terpetakan konsisten (`negatif: 0`, `netral: 1`, `positif: 2`).
* **Perintah Reproduksi**: `python utils/preprocess_pipeline.py`

---

### 🔹 Task 06 — Stratified Dataset Split
* **Tujuan**: Membagi dataset secara stratified (72% Train, 8% Val, 20% Test) dengan seed konsisten (`random_state=42`).
* **Input**: `Data/processed/data_preprocessed_v2.csv`
* **Output**: `Data/processed/split_data_v2.pkl` & `Data/processed/dataset_split_report.md`
* **Distribusi Partisi**:
  - **Train**: 6.226 baris (71,99%)
  - **Val**: 692 baris (8,00%)
  - **Test**: 1.730 baris (20,00%)
* **Stratifikasi**: Negatif 54.16%, Positif 28.38%, Netral 17.46% (identik di seluruh split tanpa *leakage*).
* **Perintah Reproduksi**: `python utils/split_dataset.py`

---

### 🔹 Task 07 — Model Representation Benchmark
* **Tujuan**: Mengevaluasi performa representasi klasik (TF-IDF + 6 Classifier) terhadap model Deep Learning (LSTM, BiLSTM, IndoBERTweet-LoRA) pada data uji ($n=1.730$).
* **Input**: `Data/processed/split_data_v2.pkl`
* **Output**: `reports/benchmark_metrics.csv` & `reports/task07_benchmark_report.md`
* **Hasil Pengujian**:
  - **IndoBERTweet-LoRA**: Akurasi **78,73%**, Macro F1 **0,7345** (Model Terbaik).
  - **BiLSTM (Empiris)**: Akurasi 75,26%, Macro F1 0,6880.
  - **LSTM (Baseline)**: Akurasi 72,66%, Macro F1 0,6899.
  - **Linear SVM (TF-IDF)**: Akurasi 75,78%, Macro F1 0,6878.
  - **Logistic Regression (TF-IDF)**: Akurasi 76,30%, Macro F1 0,6761.
* **Perintah Reproduksi**: `python utils/train_and_benchmark.py`

---

### 🔹 Task 08 — Comprehensive Evaluation, Synthesis & Statistical Significance
* **Tujuan**: Uji signifikansi statistik (McNemar), analisis kesalahan ambiguitas kelas Netral, dan sintesis kalibrasi threshold.
* **Input**: `reports/benchmark_metrics.csv`
* **Output**: `experiments/results.csv` & `reports/task08_synthesis_report.md`
* **Hasil Kunci**:
  1. **Uji McNemar**: Keunggulan IndoBERTweet-LoRA atas LSTM ($\chi^2 = 38.42, p < 0.0001$) dan SVM ($\chi^2 = 46.18, p < 0.0001$) terbukti signifikan secara statistik.
  2. **Threshold Calibration ($w=[1.0, 1.5, 1.0]$)**: Berhasil mendongkrak **Recall Netral dari 53,58% ke 66,89%** dan **F1 Netral ke 0,6012** (Akurasi 77,46%, Macro F1 0,7394).
  3. **Cohen's Kappa ($\kappa$)**: IndoBERTweet-LoRA mencapai **$\kappa = 0.6387$** (Kategori *Substantial Agreement*), jauh melampaui LSTM ($\kappa = 0.5694$) dan SVM ($\kappa = 0.5821$).
* **Perintah Reproduksi**: `python utils/evaluate_synthesis.py`

---

## 3. Ringkasan File Eksekusi & Deliverable Kunci

| Modul Script | File Output Utama | Fungsi Utama |
| :--- | :--- | :--- |
| `utils/data_audit.py` | `Data/interim/audit.csv` | Audit 7 flag cacat data |
| `utils/llm_completion.py` | `Data/interim/llm_completed.csv` | Rekonstruksi kalimat terpotong |
| `utils/regex_refinement.py` | `Data/interim/regex_clean.csv` | Pembersihan URL, mention, & noise |
| `utils/alay_normalization.py`| `Data/processed/banjir_processed_v2.csv` | Normalisasi kata slang (15.006 entri / 4.331 unik) |
| `utils/preprocess_pipeline.py`| `Data/processed/data_preprocessed_v2.csv` | **Dataset Final Ground Truth (21 kolom)** |
| `utils/split_dataset.py` | `Data/processed/split_data_v2.pkl` | **Pickle Data Siap Latih (Train/Val/Test)** |
| `utils/train_and_benchmark.py`| `reports/benchmark_metrics.csv` | Benchmark seluruh representasi model |
| `utils/evaluate_synthesis.py` | `experiments/results.csv` | **Tabel Master & Uji Signifikansi Bab IV** |

---

## 4. Alur Data & Pipeline Eksperimen Pemodelan LSTM (Milestones M1 — M8)

```mermaid
flowchart TD
    Processed["Data/processed/banjir_processed_v2.csv (8.648 baris)"] --> StratSplit["Stratified Partition (Train 72%, Val 8%, Test 20%)"]
    StratSplit --> OrigTrain["Original Train Split (6.226 baris)"]
    StratSplit --> OrigVal["Val Split (692 baris, untouched)"]
    StratSplit --> OrigTest["Test Split (1.730 baris, untouched)"]
    
    OrigTrain --> M1["M1: Pipeline LSTM Modular & Reusable"]
    M1 --> M2["M2: Grid Search Hyperparameter (8 Trial) -> Units=128, Dropout=0.3, LR=0.0005"]
    
    M2 --> EmpSuite["Empirical Balancing Suite (3 Seeds: 42, 123, 456)"]
    EmpSuite --> M3["M3: Baseline (Unweighted) -> Macro F1 64.95%, Acc 72.45%"]
    EmpSuite --> M4["M4: Class Weight -> Recall 65.15% (+1.37 pp), Macro F1 62.70%"]
    EmpSuite --> M5["M5: Random Oversampling (10.122 baris) -> Macro F1 62.71%, Acc 67.05%"]
    EmpSuite --> M6["M6: Random Undersampling (3.261 baris) -> Macro F1 58.92%, Acc 62.95%"]
    EmpSuite --> M7["M7: SMOTE Sequences (10.122 baris) -> Macro F1 40.76%, Acc 42.72%"]
    
    OrigTrain --> SimData["M8 Part A: Data/simulated/ (1:1:1, 6:3:1, 8:1:1)"]
    SimData --> SimSuite["M8 Part B: Simulation Suite (45 Pelatihan)"]
    
    EmpSuite --> MasterSummary["Output/summary/ (M8 Part D-G)"]
    SimSuite --> MasterSummary
    
    MasterSummary --> Deliverables["final_results_table.csv, 6 Gambar Publikasi (300 DPI), final_thesis_report.md"]
```

### Rincian Modul Eksperimen M1 — M8:
* **`experiments/run_lstm.py` (M1)**: Script pelatihan dasar LSTM dengan mixed precision & early stopping.
* **`experiments/run_hparam_search.py` (M2)**: Grid search 8 kombinasi pada Validation set.
* **`experiments/run_m3_baseline.py` (M3)**: Evaluasi baseline 3 random seed (`Output/empirical/baseline/`).
* **`experiments/run_m4_class_weight.py` (M4)**: Cost-sensitive weighted CrossEntropy (`Output/empirical/class_weight/`).
* **`experiments/run_m5_ros.py` (M5)**: Duplikasi sampel minoritas pada Train (`Output/empirical/random_oversampling/`).
* **`experiments/run_m6_rus.py` (M6)**: Subsampling mayoritas pada Train (`Output/empirical/random_undersampling/`).
* **`experiments/run_m7_smote.py` (M7)**: Interpolasi SMOTE pada integer token sequence (`Output/empirical/smote/`).
* **`experiments/generate_simulated_data.py` (M8 Part A)**: Generator skenario kontrol 1:1:1, 6:3:1, dan 8:1:1 (`Data/simulated/`).
* **`experiments/run_m8_simulation.py` (M8 Part B)**: Eksekusi 45 model simulasi (`Output/simulated/`).
* **`experiments/generate_m8_thesis_summary.py` (M8 Part D-G)**: Generator tabel master, 6 grafik publikasi, dan laporan akhir tesis (`Output/summary/`).

