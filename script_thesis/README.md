# 🎓 Pusat Kerja Mandiri Tesis: Folder `script_thesis/`

Selamat datang di direktori **`script_thesis/`**. Folder ini dirancang sebagai **satu wadah terpusat (*all-in-one standalone hub*)** yang menampung seluruh artefak riset tesis:
1. **13 Notebook Master** (`01` s.d. `13`) dengan keluaran visual (*pre-rendered outputs*).
2. **Dataset Lengkap** (Data v1, Data v2 bersih final, kamus leksikon slang, data simulasi).
3. **Model Tersimpan** (Pickle Keras model & tokenizer, serta adapter LoRA).
4. **Metrik & Ringkasan Master** (JSON & CSV tabel perbandingan 11 model).
5. **Draf Naskah Tesis** (Bab III Metodologi & Bab IV Hasil dan Pembahasan).

---

> [!IMPORTANT]
> **PANDUAN LENGKAP NAVIGASI & EKSEKUSI**:
> Jika Anda atau klien baru pertama kali membuka folder ini, silakan langsung membaca **[`PANDUAN_NAVIGASI_DAN_RUN.md`](PANDUAN_NAVIGASI_DAN_RUN.md)** untuk panduan cepat *"Anda Mencari Apa?"*, petunjuk instalasi lokal (CPU), petunjuk run di Kaggle (GPU), dan pemetaan seluruh file secara lengkap.

---

## 🎯 1. Ringkasan Master Hasil Final (11 Model Komparatif, $n=1.730$)

Seluruh model dievaluasi secara adil pada **Hold-out Test Set yang Terkunci Sama Persis (20% Stratified Split, `seed=42`)**:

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

*Visualisasi komparatif 4-panel empiris dan 3-panel simulasi dapat dilihat di notebook [`13_summary_model.ipynb`](13_summary_model.ipynb).*

---

## 🔬 2. Penjelasan Ilmiah Singkat (Bahan Pertanyaan Ujian / Naskah Bab IV)

1. **Mengapa Akurasi LSTM Baseline Lebih Tinggi dari RUS dan SMOTE?**
   * **The Accuracy Paradox**: Kelas mayoritas (Negatif & Positif) mendominasi ~82,5% data uji. Model baseline mencatat akurasi 71,97% dengan menebak mayoritas, tetapi menderita *Majority Collapse* (Recall Netral hanya **27,15%**).
   * **Information Loss pada RUS**: Pembuangan >45% data mayoritas melenyapkan wawasan kosakata bencana, membuat akurasi anjlok drastis ke **54,45%** (Macro F1 **53,43%**).
   * **Discrete Token Corruption pada SMOTE**: Interpolasi numerik pada sekuens integer token menghasilkan representasi non-semantik (kata buatan tak bermakna), menurunkan akurasi ke **63,87%** (Macro F1 **53,54%**).
   * **Penyelamatan Minoritas Netral**: Teknik balancing mendongkrak sensitivitas minoritas: Recall Netral naik ke **31,13% (Class Weight)** dan **35,10% (ROS)** dengan kenaikan Macro F1 ke 62,53% dan 63,16%.
2. **Superioritas IndoBERTweet-LoRA vs LSTM**:
   * **TAPT IndoBERT-LoRA** melampaui LSTM Baseline dengan selisih akurasi **+8,09%** (71,97% $\rightarrow$ 80,06%) dan Macro F1 **+12,70%** (61,91% $\rightarrow$ 74,61%) berkat mekanisme *Bidirectional Self-Attention*.
3. **Efektivitas Task-Adaptive Pretraining (TAPT)**:
   * Domain adaptation 3 epoch MLM pada **6.226** tweet partisi latih (*zero leakage*) mengadaptasi leksikon kebencanaan lokal Sumatra, mendorong akurasi melampaui ambang batas 80% (**80,06%**).

---

## 📂 3. Struktur Direktori `script_thesis/`

```text
script_thesis/
├── README.md                    # >>> Panduan utama navigasi folder script_thesis <<<
├── SUMMARY_MODEL.md             # Dokumen ringkasan master metrik & analisis Bab IV
├── PANDUAN_REPRODUKSI_LENGKAP.md# Panduan teknis reproduksi end-to-end
├── PANDUAN_NAVIGASI_DAN_RUN.md  # Panduan navigasi cepat dan instruksi eksekusi
├── PANDUAN_ZOOM_REVIEW.md       # Panduan persiapan presentasi & review
├── PANDUAN_EKSEKUSI_RAW_DAN_DEPLOY_KAGGLE.md # SOP eksekusi live & push/pull Kaggle
│
├── 01_data_processing.ipynb     # Preprocessing Teks (Pembersihan UI, Regex, Slang) -> Data v2
├── 02_lstm_imbalance.ipynb      # LSTM Natural Baseline [Empiris + Simulasi 1:1:1, 6:3:1, 8:1:1]
├── 03_lstm_class_weight.ipynb   # LSTM + Cost-Sensitive Class Weight [Empiris + Simulasi]
├── 04_lstm_oversampling.ipynb   # LSTM + Random Over-Sampling (ROS) [Empiris + Simulasi]
├── 05_lstm_undersampling.ipynb  # LSTM + Random Under-Sampling (RUS) [Empiris + Simulasi]
├── 06_lstm_smote.ipynb          # LSTM + SMOTE Synthetic Resampling [Empiris + Simulasi]
├── 07_indobert_lora.ipynb       # IndoBERTweet-LoRA Vanilla Adapter [Empiris + Simulasi]
├── 08_indobert_class_weight.ipynb # IndoBERTweet-LoRA + Class Weight [Empiris + Simulasi]
├── 09_indobert_oversampling.ipynb # IndoBERTweet-LoRA + Random Over-Sampling [Empiris + Simulasi]
├── 10_indobert_undersampling.ipynb# IndoBERTweet-LoRA + Random Under-Sampling [Empiris + Simulasi]
├── 11_indobert_smote.ipynb      # IndoBERTweet-LoRA + SMOTE Resampling [Empiris + Simulasi]
├── 12_tapt_indobert_lora.ipynb  # TAPT IndoBERTweet-LoRA (MLM 3 Epoch) [Empiris + Simulasi]
├── 13_summary_model.ipynb       # Master Synthesis: Komparasi Empiris & 3 Skenario Simulasi
│
├── data/                        # REPOSITORI DATA
│   ├── README.md                # Panduan perbedaan Data v1 vs Data v2
│   ├── data_clean_final.csv     # >>> DATA V2: DATASET BERSIH FINAL RESMI (8.648 baris) <<<
│   ├── data_preprocessed_with_emoticon.csv # [DATA V1] Dataset lama rujukan historis
│   ├── colloquial-indonesian-lexicon.csv   # Kamus slang (15.006 entri / 4.331 kata unik)
│   ├── train.csv, validation.csv, test.csv # Partisi data siap pakai
│   └── scenario_111.csv, scenario_631.csv, scenario_811.csv # Skenario simulasi
│
├── outputs/                     # HASIL EKSEKUSI & ARTEFAK
│   ├── metrics/                 # File JSON & CSV ringkasan komparasi master
│   │   ├── experiment_metrics_summary.json
│   │   ├── tabel_komparasi_seluruh_model.csv
│   │   ├── tabel_crosscheck_simulasi.csv
│   │   └── master_summary.csv
│   ├── saved_models/            # File bobot model tersimpan (.pkl & LoRA adapter)
│   ├── predictions/             # Prediksi CSV baris-demi-baris test set
│   └── figures/                 # Gambar visualisasi WordCloud & Confusion Matrix
│
└── draft_thesis/                # DRAF BAB NASKAH TESIS
    ├── BAB_3_METODOLOGI_PENELITIAN.md
    └── BAB_4_HASIL_DAN_PEMBAHASAN.md
```

---

## 🚀 4. Panduan Menjalankan Notebook

### A. Eksekusi Lokal (CPU Laptop)
Untuk notebook **01** s.d. **06** dan **13**:
```bash
# Dari root repositori
pip install -r requirements.txt
python tools/execute_lstm_notebooks.py

# Atau via Jupyter:
jupyter lab
```
Buka folder `script_thesis/` di Jupyter dan jalankan notebook pilihan Anda. Waktu training per notebook LSTM hanya **1–3 menit**.

### B. Eksekusi Kaggle Cloud GPU (Tesla T4)
Untuk seluruh notebook Transformer IndoBERTweet (**07** s.d. **12**):
1. Buka Kaggle $\rightarrow$ **New Dataset** $\rightarrow$ upload `script_thesis/data/data_clean_final.csv` dan `script_thesis/data/colloquial-indonesian-lexicon.csv` sebagai dataset bernama `dataset-thesis-sentiment`.
2. Buka Kaggle $\rightarrow$ **New Notebook** $\rightarrow$ **File > Import Notebook** $\rightarrow$ pilih salah satu notebook dari `07` s/d `12`.
3. Di panel kanan Kaggle:
   * **Accelerator**: Pilih **GPU T4 x2** atau **GPU P100**.
   * **Internet**: Geser ke **ON**.
   * **Input**: Tambahkan dataset `dataset-thesis-sentiment`.
4. Klik **Run All** atau **Save Version (Commit)** (selesai dalam ~6–8 menit).
5. Unduh output dari tab **Output** Kaggle.
*(Atau gunakan perintah otomatis `kaggle_push_all.ps1` dan `kaggle_pull_all.ps1` dari terminal!)*

---

## 💾 5. Cara Mengakses Model Tersimpan di Python

```python
import pickle
import pandas as pd

# 1. Memuat Model LSTM
with open("script_thesis/outputs/saved_models/model_lstm_02_baseline_.pkl", "rb") as f:
    model_lstm = pickle.load(f)
with open("script_thesis/outputs/saved_models/tokenizer_lstm_02_baseline_.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# 2. Memuat Tabel Komparasi CSV
df_summary = pd.read_csv("script_thesis/outputs/metrics/tabel_komparasi_seluruh_model.csv")
print(df_summary[["Model", "Train Accuracy (%)", "Test Accuracy (%)", "Macro F1 (%)", "Recall Netral (%)"]])
```
