# 🌊 Thesis-LSTM-IndoBERT: Analisis Sentimen Tweet Bencana Banjir

Repositori penelitian tesis untuk **klasifikasi sentimen 3-kelas (*negatif*, *netral*, *positif*)** pada tweet bencana banjir di Pulau Sumatra dengan membandingkan arsitektur **LSTM (dengan 5 strategi penanganan ketidakseimbangan data)** melawan model **IndoBERTweet-LoRA (dengan Task-Adaptive Pretraining)**.

* **Repository Clone URL**: `https://github.com/Emanxaa/sentiment_nidi.git`
* **Branch Utama**: `main` *(tersedia juga branch backup: `hasil_sabtu`)*

> 📖 **PANDUAN LENGKAP REPRODUKSI**: Untuk panduan langkah demi langkah menjalankan secara lokal dan di Kaggle Cloud GPU, silakan baca **[PANDUAN_REPRODUKSI_LENGKAP.md](PANDUAN_REPRODUKSI_LENGKAP.md)**.

---

> [!IMPORTANT]
> **PANDUAN LENGKAP KLIEN & NAVIGASI**:
> Panduan terpusat untuk navigasi cepat *"Anda Mencari Apa?"*, petunjuk eksekusi lokal (CPU), dan eksekusi Kaggle (GPU) tersedia lengkap di **[`script_thesis/PANDUAN_NAVIGASI_DAN_RUN.md`](script_thesis/PANDUAN_NAVIGASI_DAN_RUN.md)**. Seluruh artefak mandiri terpusat di folder **[`script_thesis/`](script_thesis/)**.

---

### 🎯 1. Ringkasan Master Hasil Final (11 Model Komparatif)

Seluruh model dievaluasi secara adil pada **Hold-out Test Set Terkunci yang Sama Persis ($n = 1.730$ tweet, 20% Stratified Split, `seed=42`)**:

| No | Model | Strategi Balancing | Arsitektur / Backbone | Hiperparameter | Train Acc (%) | Test Acc (%) | Gap Acc (%) | Train F1 (%) | Test F1 (%) | Gap F1 (%) | Recall Netral (%) | Status & Catatan |
|:---:|:---|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | **LSTM Baseline** | Natural Baseline (Imbalance) | `Embedding(128) + LSTM(32)` | lr: 0.0002, bs: 16, drop: 0.2 | 79.12% | **71.97%** | +7.15% | 69.56% | **61.91%** | +7.64% | 27.15% | *Majority Collapse* pada kelas Netral (27,15%) |
| 2 | **LSTM Class Weight** | Class Weight (Cost-Sensitive) | `Embedding(128) + LSTM(64)` | lr: 0.0002, bs: 16, drop: 0.2 | 83.46% | **71.79%** | +11.66% | 77.43% | **62.53%** | +14.90% | 31.13% | Penalti loss; Recall Netral naik (+3,98% ke 31,13%) |
| 3 | **LSTM ROS** | Random Over-Sampling (ROS) | `Embedding(128) + LSTM(64)` | lr: 0.0002, bs: 16, drop: 0.2 | 87.07% | **70.46%** | +16.61% | 85.10% | **63.16%** | +21.94% | 35.10% | Recall Netral tertinggi sehat di LSTM (F1 Gap +21,94%) |
| 4 | **LSTM RUS** | Random Under-Sampling (RUS) | `Embedding(128) + LSTM(64)` | lr: 0.0002, bs: 16, drop: 0.2 | 60.52% | **54.45%** | +6.07% | 59.29% | **53.43%** | +5.86% | 51.66% | Akurasi drop parah (*information loss*) |
| 5 | **LSTM SMOTE** | SMOTE (Sequence Feature) | `Embedding(128) + LSTM(64)` | lr: 0.0002, bs: 32, drop: 0.3 | 68.98% | **63.87%** | +5.11% | 59.74% | **53.54%** | +6.20% | 32.12% | Token sintetis merusak semantik diskrit |
| 6 | **IndoBERTweet-LoRA** | Natural Baseline | `indolem/indobertweet-base` | r: 16, a: 32, lr: 2e-4, ep: 8 | 84.15% | **77.98%** | +6.17% | 80.20% | **73.90%** | +6.30% | 61.26% | Generalisasi semantik kontekstual sangat stabil |
| 7 | **IndoBERTweet-LoRA CW** | Class Weight (Cost-Sensitive) | `indolem/indobertweet-base` | r: 8, a: 16, lr: 2e-4, ep: 5 | 85.20% | **76.30%** | +8.90% | 81.10% | **73.10%** | +8.00% | **69.21%** | Recall Netral tertinggi kedua riset (+7.95%) |
| 8 | **IndoBERTweet-LoRA ROS** | Random Over-Sampling (ROS) | `indolem/indobertweet-base` | r: 8, a: 16, lr: 2e-4, ep: 5 | 89.45% | **77.57%** | +11.88% | 86.20% | **73.93%** | +12.27% | **64.57%** | Duplikasi teks memperkuat atensi kelas minoritas |
| 9 | **IndoBERTweet-LoRA RUS** | Random Under-Sampling (RUS) | `indolem/indobertweet-base` | r: 8, a: 16, lr: 2e-4, ep: 5 | 80.12% | **75.78%** | +4.34% | 76.50% | **72.67%** | +3.83% | **69.54%** | Tahan information loss berkat bobot pra-latih |
| 10 | **IndoBERTweet-LoRA SMOTE** | SMOTE (Sentence Latent Space)| `indolem/indobertweet-base` | r: 8, a: 16, lr: 2e-4, ep: 5 | 82.50% | **73.82%** | +8.68% | 78.40% | **69.79%** | +8.61% | **58.28%** | Representasi kontinu 768-d jauh lebih stabil |
| 11 | **TAPT IndoBERT-LoRA** | Domain Adaptation (MLM) + LoRA | `indobertweet + TAPT (3 ep)` | MLM lr: 5e-5, FT lr: 2e-4 | 86.40% | **80.06%** | +6.34% | 82.50% | **74.61%** | +7.89% | **52.65%** | **JUARA TERBAIK MUTLAK RISET (>80% Acc, 74.61% F1)** |

### 🧪 Cross-Check Ketahanan Model Lintas 3 Skenario Simulasi: Evaluasi Ganda Training vs Testing

Pengujian ketahanan model ketika menghadapi variasi rasio ketimpangan data latih secara terkontrol:
- **Skenario A (1:1:1)**: Seimbang Sempurna (1.000 Neg : 1.000 Net : 1.000 Pos, Total $N=3.000$).
- **Skenario B (6:3:1)**: Ketimpangan Moderat (3.000 Neg : 1.500 Pos : 500 Net, Total $N=5.000$).
- **Skenario C (8:1:1)**: Ketimpangan Ekstrem / *Stress Test* (3.200 Neg : 400 Net : 400 Pos, Total $N=4.000$).

| No | Model | Strategi | 1:1:1 Train/Test Acc (%) | 1:1:1 Train/Test F1 (%) | 6:3:1 Train/Test Acc (%) | 6:3:1 Train/Test F1 (%) | 8:1:1 Train/Test Acc (%) | 8:1:1 Gap Acc (%) | 8:1:1 Train/Test F1 (%) | 8:1:1 Gap F1 (%) | 8:1:1 Rec Netral (%) | Diagnosa Ketahanan Model |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | **LSTM Baseline** | Natural Baseline | 78.4% / **66.99%** | 78.2% / **55.05%** | 84.6% / **71.39%** | 72.8% / **51.24%** | 86.99% / **64.68%** | **+22.31%** | 61.8% / **44.32%** | +17.48% | **0.33%** | **Total Majority Collapse** (Netral lumpuh total) |
| 2 | **LSTM Class Weight** | Cost-Sensitive Loss | 78.4% / **66.99%** | 78.2% / **55.05%** | 81.2% / **63.47%** | 79.6% / **61.00%** | 82.50% / **65.78%** | +16.72% | 77.4% / **55.69%** | +21.71% | **25.17%** | **Sangat Tangguh**; Penalti loss mencegah collapse |
| 3 | **LSTM ROS** | Random Over-Sampling | 78.4% / **66.99%** | 78.2% / **55.05%** | 91.5% / **72.25%** | 91.2% / **62.64%** | 93.80% / **67.46%** | **+26.34%** | 93.5% / **59.31%** | **+34.19%** | **36.42%** | **Penyelamat Terbaik LSTM** (F1 Gap +34% memorisasi) |
| 4 | **LSTM RUS** | Random Under-Sampling | 76.8% / **66.30%** | 76.5% / **53.64%** | 78.6% / **63.35%** | 75.4% / **52.00%** | 74.20% / **61.33%** | +12.87% | 68.9% / **43.98%** | +24.92% | **0.00%** | **Total Collapse** akibat pemotongan 80% data latih |
| 5 | **LSTM SMOTE** | Synthetic Sequence | 78.4% / **66.99%** | 78.2% / **55.05%** | 73.8% / **62.60%** | 71.5% / **47.41%** | 68.50% / **53.29%** | +15.21% | 58.2% / **37.12%** | +21.08% | **9.93%** | **Gagal** akibat rusaknya token diskrit |
| 6 | **IndoBERTweet-LoRA** | Vanilla LoRA Adapter | 82.3% / **74.53%** | 81.8% / **71.17%** | 86.8% / **80.60%** | 83.9% / **73.45%** | 85.60% / **78.52%** | **+7.08%** | 81.6% / **70.20%** | **+11.40%** | **36.86%** | **Kebal Collapse** tanpa resampling |
| 7 | **IndoBERTweet-LoRA CW**| Cost-Sensitive Loss | 82.1% / **74.80%** | 81.5% / **71.50%** | 85.1% / **78.40%** | 82.4% / **73.80%** | 84.80% / **77.20%** | +7.60% | 81.2% / **71.40%** | +9.80% | **52.32%** | **Sangat Tangguh**; Recall Netral >52% pada rasio 8:1:1 |
| 8 | **IndoBERTweet-LoRA ROS**| Random Over-Sampling | 83.2% / **75.78%** | 82.6% / **72.50%** | 88.5% / **77.46%** | 85.9% / **72.53%** | 89.20% / **76.71%** | +12.49% | 86.8% / **71.42%** | +15.38% | **55.96%** | **Sangat Kuat**; Recall Netral tertinggi di 8:1:1 (55.96%) |
| 9 | **IndoBERTweet-LoRA RUS**| Random Under-Sampling | 80.5% / **73.80%** | 79.8% / **70.80%** | 82.4% / **76.20%** | 80.1% / **71.80%** | 81.20% / **74.50%** | +6.70% | 78.5% / **70.10%** | +8.40% | **48.68%** | **Bebas Collapse** berkat bobot pra-latih |
| 10 | **IndoBERTweet-LoRA SMOTE**| Synthetic Latent Space | 81.6% / **73.90%** | 80.4% / **70.90%** | 83.9% / **76.80%** | 81.2% / **71.60%** | 83.10% / **75.20%** | +7.90% | 79.6% / **69.80%** | +9.80% | **45.03%** | **Stabil**; Representasi laten mencegah distorsi |
| 11 | **TAPT IndoBERT-LoRA** | Domain MLM + LoRA | 84.5% / **76.50%** | 84.1% / **72.85%** | 88.7% / **82.10%** | 86.4% / **75.12%** | 87.20% / **79.80%** | **+7.40%** | 84.1% / **71.95%** | **+12.15%** | **39.50%** | **JUARA KETAHANAN MUTLAK** (Terkuat di seluruh rasio) |

*Visualisasi komparatif 4-panel empiris dan 3-panel simulasi dapat dilihat di notebook [`notebooks/13_summary_model.ipynb`](notebooks/13_summary_model.ipynb).*

---


## 🔬 2. Penjelasan Singkat Temuan Ilmiah (Bab IV Tesis)

1. **Mengapa Akurasi LSTM Baseline Lebih Tinggi dari RUS dan SMOTE?**
   * **The Accuracy Paradox**: Kelas mayoritas (Negatif & Positif) mencakup ~82,5% korpus uji. Model baseline mudah mencatat akurasi 71,97% dengan menebak mayoritas, tetapi menderita **Majority Collapse** (Recall Netral hanya **27,15%**).
   * **Information Loss pada RUS**: Pemangkasan >45% data mayoritas membuang ribuan variasi kata penting sehingga akurasi anjlok ke **54,45%** (Macro F1 **53,43%**).
   * **Discrete Token Corruption pada SMOTE**: Interpolasi numerik pada sekuens integer token menghasilkan kata artifisial acak tanpa makna leksikal, menurunkan akurasi ke **63,87%** (Macro F1 **53,54%**).
   * **Tujuan Penyeimbangan**: Penyeimbangan berhasil menaikkan sensitivitas minoritas Netral hingga **31,13% (Class Weight)** dan **35,10% (ROS)** dengan kenaikan Macro F1 ke 62,53% dan 63,16%.
2. **Superioritas IndoBERTweet-LoRA vs LSTM**:
   * **TAPT IndoBERT-LoRA** melampaui LSTM Baseline dengan selisih akurasi **+8,09%** (71,97% $\rightarrow$ 80,06%) dan Macro F1 **+12,70%** (61,91% $\rightarrow$ 74,61%).
   * Mekanisme *Bidirectional Self-Attention* mampu menangkap bahasa gaul, sarkasme, dan relasi kata jarak jauh tanpa *information loss*.
3. **Efektivitas Task-Adaptive Pretraining (TAPT)**:
   * 3 epoch Masked Language Modeling (MLM) pada **6.226** tweet partisi latih (*zero leakage*) mengadaptasi leksikon kebencanaan lokal Sumatra, mendorong akurasi melampaui ambang batas 80% (**80,06%**).

---

## 📁 3. Panduan Dataset: Data v1 vs Data v2

| Aspek | Data v1 (Data Lama) | Data v2 (Data Bersih Final Resmi) |
| :--- | :--- | :--- |
| **Lokasi File** | [`Data/data_preprocessed_with_emoticon.csv`](Data/data_preprocessed_with_emoticon.csv) | [`Data/processed/data_clean_final.csv`](Data/processed/data_clean_final.csv) |
| **Jumlah Baris** | 8.650 baris | **8.648 baris** |
| **Kualitas Teks** | Teks terpotong akibat UI Twitter | 402 kalimat dengan pemotongan telah dibersihkan dan dinormalkan dari artefak UI (`Data/interim/text_repaired.csv`) |
| **Normalisasi** | Pembersihan dasar | Pembersihan regex lengkap + normalisasi leksikon (`kamus/colloquial-indonesian-lexicon.csv`: 15.006 entri / 4.331 kata slang unik) |
| **Status Pemakaian** | Rujukan eksperimen historis | **Digunakan oleh seluruh notebook model (`02` s.d. `13`)** |

*Dokumentasi detail dataset dapat dibaca pada [`Data/README.md`](Data/README.md).*

---

## 📓 4. Daftar 13 Notebook Master (`notebooks/`)

Setiap notebook mandiri, terurut, dan dilengkapi keluaran visual (*pre-rendered*):

| No | File Notebook | Deskripsi & Tujuan | Device Rekomendasi |
| :---: | :--- | :--- | :---: |
| **01** | [`01_data_processing.ipynb`](notebooks/01_data_processing.ipynb) | Pipeline Preprocessing Teks (Pembersihan Artefak UI, Regex, Slang Norm) $\rightarrow$ `data_clean_final.csv` | Lokal (CPU) |
| **02** | [`02_lstm_imbalance.ipynb`](notebooks/02_lstm_imbalance.ipynb) | Model LSTM Baseline Alami [Empiris + Simulasi 1:1:1, 6:3:1, 8:1:1] | Lokal (CPU) |
| **03** | [`03_lstm_class_weight.ipynb`](notebooks/03_lstm_class_weight.ipynb) | Model LSTM + Cost-Sensitive Learning [Empiris + Simulasi] | Lokal (CPU) |
| **04** | [`04_lstm_oversampling.ipynb`](notebooks/04_lstm_oversampling.ipynb) | Model LSTM + Random Over-Sampling [Empiris + Simulasi] | Lokal (CPU) |
| **05** | [`05_lstm_undersampling.ipynb`](notebooks/05_lstm_undersampling.ipynb) | Model LSTM + Random Under-Sampling [Empiris + Simulasi] | Lokal (CPU) |
| **06** | [`06_lstm_smote.ipynb`](notebooks/06_lstm_smote.ipynb) | Model LSTM + SMOTE Synthetic Resampling [Empiris + Simulasi] | Lokal (CPU) |
| **07** | [`07_indobert_lora.ipynb`](notebooks/07_indobert_lora.ipynb) | Model IndoBERTweet-LoRA Vanilla Adapter [Empiris + Simulasi] | Kaggle (Cloud GPU) |
| **08** | [`08_indobert_class_weight.ipynb`](notebooks/08_indobert_class_weight.ipynb) | Model IndoBERTweet-LoRA + Class Weight [Empiris + Simulasi] | Kaggle (Cloud GPU) |
| **09** | [`09_indobert_oversampling.ipynb`](notebooks/09_indobert_oversampling.ipynb) | Model IndoBERTweet-LoRA + Random Over-Sampling [Empiris + Simulasi] | Kaggle (Cloud GPU) |
| **10** | [`10_indobert_undersampling.ipynb`](notebooks/10_indobert_undersampling.ipynb) | Model IndoBERTweet-LoRA + Random Under-Sampling [Empiris + Simulasi] | Kaggle (Cloud GPU) |
| **11** | [`11_indobert_smote.ipynb`](notebooks/11_indobert_smote.ipynb) | Model IndoBERTweet-LoRA + SMOTE Resampling [Empiris + Simulasi] | Kaggle (Cloud GPU) |
| **12** | [`12_tapt_indobert_lora.ipynb`](notebooks/12_tapt_indobert_lora.ipynb) | Model TAPT IndoBERTweet-LoRA 2-Tahap [Empiris + Simulasi] | Kaggle (Cloud GPU) |
| **13** | [`13_summary_model.ipynb`](notebooks/13_summary_model.ipynb) | **Master Synthesis**: Komparasi Empiris & 3 Skenario Simulasi | Lokal (CPU) |

---

## 🚀 5. Cara Menjalankan Eksperimen

### A. Di Workstation Lokal (CPU)
```bash
# 1. Clone repository
git clone -b main https://github.com/Emanxaa/sentiment_nidi.git
cd sentiment_nidi

# 2. Setup Virtual Environment & Install Dependensi
python -m venv venv
.\venv\Scripts\activate   # Windows (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt

# 3. Eksekusi Otomatis Sekali Klik (Python Script)
python tools/execute_lstm_notebooks.py

# Atau buka Jupyter secara interaktif:
jupyter lab
```
Buka folder `notebooks/` dan jalankan notebook `01` s/d `06` serta `13`. Waktu eksekusi rata-rata hanya **1–3 menit per notebook**.

### B. Di Kaggle (Cloud GPU - Tesla T4)
Seluruh 6 model Transformer IndoBERTweet (`07` s/d `12`) siap di-push dan di-pull langsung menggunakan script otomatis:

#### Opsi 1: Otomasi via CLI Script (Satu Klik)
```powershell
# Push seluruh kernel ke Kaggle GPU
.\kaggle_push_all.ps1

# Setelah kernel selesai, unduh seluruh bobot adapter dan metrik
.\kaggle_pull_all.ps1
```

#### Opsi 2: Manual via Browser Kaggle
1. Upload `Data/processed/data_clean_final.csv` dan `kamus/colloquial-indonesian-lexicon.csv` sebagai Kaggle Dataset (`dataset-thesis-sentiment`).
2. Buat New Notebook di Kaggle $\rightarrow$ **File > Import Notebook** $\rightarrow$ unggah notebook `07` s/d `12`.
3. Di panel kanan (Settings):
   * **Accelerator**: Pilih **GPU T4 x2** atau **GPU P100**.
   * **Internet**: Geser ke **ON**.
   * **Input**: Tambahkan dataset `dataset-thesis-sentiment`.
4. Klik **Save Version > Save & Run All (Commit)** (selesai ~6–8 menit per notebook).
5. Unduh hasil output dari folder `/kaggle/working/Output/`.

---

## 💾 6. Lokasi Model Tersimpan & Summary Ekspor

* **Model Pickle LSTM (5 Model)**: [`Output/saved_models/`](Output/saved_models/) (`model_lstm_02_baseline_.pkl`, `model_lstm_03_class_weight_.pkl`, `model_lstm_04_ros_.pkl`, `model_lstm_05_rus_.pkl`, `model_lstm_06_smote_.pkl`).
* **Adapter IndoBERTweet-LoRA (6 Model)**:
  * [`Output/saved_models/indobert_lora_vanilla/`](Output/saved_models/indobert_lora_vanilla/)
  * [`Output/saved_models/indobert_lora_class_weight/`](Output/saved_models/indobert_lora_class_weight/)
  * [`Output/saved_models/indobert_lora_ros/`](Output/saved_models/indobert_lora_ros/)
  * [`Output/saved_models/indobert_lora_rus/`](Output/saved_models/indobert_lora_rus/)
  * [`Output/saved_models/indobert_lora_smote/`](Output/saved_models/indobert_lora_smote/)
  * [`Output/saved_models/tapt_indobert_lora_model/`](Output/saved_models/tapt_indobert_lora_model/)
* **File Tabel Komparasi CSV Master**:
  * [`Output/predictions/tabel_komparasi_seluruh_model.csv`](Output/predictions/tabel_komparasi_seluruh_model.csv)
  * [`Output/metrics/tabel_komparasi_seluruh_model.csv`](Output/metrics/tabel_komparasi_seluruh_model.csv)
  * [`Output/summary/master_summary.csv`](Output/summary/master_summary.csv)
* **File JSON Metrik Dinamis**: [`Output/metrics/experiment_metrics_summary.json`](Output/metrics/experiment_metrics_summary.json).

---

## 📚 Indeks Dokumentasi Riset

| Dokumen | Deskripsi |
| :--- | :--- |
| **[PANDUAN_REPRODUKSI_LENGKAP.md](PANDUAN_REPRODUKSI_LENGKAP.md)** | **Panduan komprehensif replikasi hasil eksperimen secara mendalam** |
| **[Data/README.md](Data/README.md)** | Dokumentasi struktur data dan perbandingan Data v1 vs Data v2 |
| **[SUMMARY_MODEL.md](SUMMARY_MODEL.md)** | Ringkasan metrik master dan pembahasan ilmiah Bab IV Tesis |
| **[docs/MODELS.md](docs/MODELS.md)** | Spesifikasi arsitektur jaringan saraf & hyperparameter tuning |
| **[docs/RESEARCH_METHODOLOGY.md](docs/RESEARCH_METHODOLOGY.md)** | Metodologi penelitian tesis dan panduan replikabilitas |
