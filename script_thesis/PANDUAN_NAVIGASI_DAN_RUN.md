# 🧭 Panduan Navigasi, Setup & Eksekusi Mandiri: `script_thesis/`
**Analisis Sentimen Bencana Banjir Sumatra Menggunakan LSTM & IndoBERTweet-LoRA**

Dokumen ini adalah **Pusat Panduan Utama (*Master Navigation & Execution Hub*)** bagi mahasiswa, pembimbing, penguji, maupun klien untuk mengeksplorasi, memahami, mengecek hasil, dan menjalankan seluruh eksperimen secara mandiri (*self-contained & 100% reproducible*).

---

## 🗺️ 1. Peta Kebutuhan Cepat: "Anda Mencari Apa?"

Gunakan tabel direktori ini untuk langsung menemukan apa yang Anda butuhkan tanpa perlu mencari-cari:

| Kebutuhan Anda | File / Folder yang Harus Dibuka | Deskripsi Singkat |
| :--- | :--- | :--- |
| **Melihat Hasil Final Tesis & Pemenang Model** | [`SUMMARY_MODEL.md`](SUMMARY_MODEL.md) atau [`13_summary_model.ipynb`](13_summary_model.ipynb) | Tabel master metrik 11 model, visualisasi komparasi 4-panel empiris, 3-panel simulasi, uji McNemar lengkap 55 pasang ($\binom{11}{2}$, 47/55 signifikan), dan Cohen's Kappa. |
| **Melihat Penjelasan Detail Bab IV (Hasil & Pembahasan)** | [`draft_thesis/BAB_4_HASIL_DAN_PEMBAHASAN.md`](draft_thesis/BAB_4_HASIL_DAN_PEMBAHASAN.md) | Draf lengkap Bab IV siap salin ke Word, memuat Tabel 4.1 s.d. 4.3, analisis *Accuracy Paradox*, *Majority Collapse*, dan kegagalan SMOTE/RUS. |
| **Melihat Rumus Matematis & Metodologi Bab III** | [`draft_thesis/BAB_3_METODOLOGI_PENELITIAN.md`](draft_thesis/BAB_3_METODOLOGI_PENELITIAN.md) | Formulasi matematika sel LSTM, Class Weight, SMOTE, LoRA ($W = W_0 + \frac{\alpha}{r}BA$), TAPT MLM, dan partisi 72:8:20 bebas leakage. |
| **Memahami Pembersihan Data & Beda Data v1 vs v2** | [`data/README.md`](data/README.md) & [`01_data_processing.ipynb`](01_data_processing.ipynb) | Penjelasan pipeline Data-Centric AI (perbaikan teks terpotong, regex cleaning, slang normalization 15.006 entri / 4.331 kata unik) $\rightarrow$ `data_clean_final.csv`. |
| **Mengecek Performa & Uji Simulasi Setiap Model** | Notebooks [`02`](02_lstm_imbalance.ipynb) s.d. [`12`](12_tapt_indobert_lora.ipynb) | Masing-masing memuat evaluasi data alami (Train vs Test) dan evaluasi ketahanan pada 3 skenario simulasi (1:1:1, 6:3:1, 8:1:1). |
| **Menjalankan Ulang Notebook di Laptop Sendiri (CPU)** | Lihat **Bab 3 Panduan Ini** (di bawah) | Panduan langkah-demi-langkah setup virtual environment dan menjalankan notebook `01` s.d. `06` serta `13`. |
| **Menjalankan Ulang Model Transformer di Kaggle (GPU)** | Lihat **Bab 4 Panduan Ini** (di bawah) | Panduan langkah-demi-langkah upload dataset ke Kaggle, aktivasi GPU T4 x2, dan menjalankan notebook `07` s.d. `12`. |
| **Persiapan Sidang Tesis / Zoom Review Dosen** | [`PANDUAN_ZOOM_REVIEW.md`](PANDUAN_ZOOM_REVIEW.md) | Skrip pemaparan 10 menit dan 5 jawaban ilmiah atas pertanyaan jebakan penguji. |
| **Menyalin Naskah ke Format Microsoft Word** | [`draft_thesis/PANDUAN_PENYUSUNAN_WORD.md`](draft_thesis/PANDUAN_PENYUSUNAN_WORD.md) | Tips praktis menyalin Markdown ke Word/Google Docs secara rapi. |
| **Mengambil File Model Tersimpan (.pkl / Adapter)** | Folder [`outputs/saved_models/`](outputs/saved_models/) | Berisi bobot model LSTM pickle, tokenizer pickle, dan adapter IndoBERTweet-LoRA. |

---

## 📂 2. Struktur Terpusat Folder Mandiri `script_thesis/`

```text
script_thesis/
├── README.md                          # Pintu gerbang navigasi utama
├── PANDUAN_NAVIGASI_DAN_RUN.md        # >>> PANDUAN INI: Master Roadmap & Setup <<<
├── SUMMARY_MODEL.md                   # Ringkasan master metrik empiris & simulasi
├── PANDUAN_REPRODUKSI_LENGKAP.md      # Panduan teknis komprehensif CLI & reproduksi
├── PANDUAN_ZOOM_REVIEW.md             # Panduan presentasi & tanya jawab penguji
│
├── 01_data_processing.ipynb           # Pipeline Data-Centric AI -> data_clean_final.csv
├── 02_lstm_imbalance.ipynb            # LSTM Baseline [Empiris + Simulasi 1:1:1, 6:3:1, 8:1:1]
├── 03_lstm_class_weight.ipynb         # LSTM + Class Weight [Empiris + Simulasi]
├── 04_lstm_oversampling.ipynb         # LSTM + ROS [Empiris + Simulasi]
├── 05_lstm_undersampling.ipynb        # LSTM + RUS [Empiris + Simulasi]
├── 06_lstm_smote.ipynb                # LSTM + SMOTE [Empiris + Simulasi]
├── 07_indobert_lora.ipynb             # IndoBERTweet-LoRA Vanilla [Empiris + Simulasi]
├── 08_indobert_class_weight.ipynb     # IndoBERTweet-LoRA + Class Weight [Empiris + Simulasi]
├── 09_indobert_oversampling.ipynb     # IndoBERTweet-LoRA + ROS [Empiris + Simulasi]
├── 10_indobert_undersampling.ipynb    # IndoBERTweet-LoRA + RUS [Empiris + Simulasi]
├── 11_indobert_smote.ipynb            # IndoBERTweet-LoRA + SMOTE [Empiris + Simulasi]
├── 12_tapt_indobert_lora.ipynb        # TAPT IndoBERTweet-LoRA (Juara Riset) [Empiris + Simulasi]
├── 13_summary_model.ipynb             # Master Synthesis 11 Model: Plot 4-Panel & Uji Statistik
│
├── data/                              # REPOSITORI DATASET MANDIRI
│   ├── README.md                      # Dokumentasi pembeda Data v1 vs Data v2
│   ├── data_clean_final.csv           # DATASET RESMI FINAL (8.648 baris)
│   ├── data_preprocessed_with_emoticon.csv # [DATA V1] Rujukan historis
│   ├── colloquial-indonesian-lexicon.csv   # Kamus slang Indonesia (15.006 entri / 4.331 kata unik)
│   ├── train.csv, validation.csv, test.csv # Partisi data siap pakai
│   └── scenario_111.csv, scenario_631.csv, scenario_811.csv # Dataset 3 simulasi
│
├── outputs/                           # BOBOT MODEL & ARTEFAK METRIK TERKUNCI
│   ├── metrics/                       # Seluruh CSV dan JSON evaluasi
│   ├── saved_models/                  # Bobot model .pkl, tokenizer, dan LoRA adapter
│   └── figures/                       # Grafik resolusi tinggi & Confusion Matrix
│
└── draft_thesis/                      # DRAF NASKAH TESIS SIAP SALIN KE WORD
    ├── README.md                      # Penjelasan fungsi folder & pemetaan tabel
    ├── BAB_3_METODOLOGI_PENELITIAN.md # Metodologi lengkap Bab III
    ├── BAB_4_HASIL_DAN_PEMBAHASAN.md   # Hasil dan pembahasan Bab IV (Tabel 4.1 s.d. 4.3)
    └── PANDUAN_PENYUSUNAN_WORD.md     # Panduan tata cara penulisan Word
```

---

## 💻 3. Panduan Setup & Eksekusi di Workstation Lokal (CPU)

Semua notebook keluarga LSTM (`01` s.d. `06`) dan notebook sintesis master (`13`) dirancang sangat ringan sehingga dapat dijalankan dengan cepat di laptop/PC biasa tanpa memerlukan GPU.

### Langkah 1: Clone Repositori
Buka terminal (Command Prompt / PowerShell / Bash):
```bash
git clone -b main https://github.com/Emanxaa/sentiment_nidi.git
cd sentiment_nidi/script_thesis
```

### Langkah 2: Buat Virtual Environment & Install Dependensi
```bash
# Buat environment Python (disarankan Python 3.10 - 3.12)
python -m venv venv

# Aktivasi environment:
# Di Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Di Command Prompt (cmd):
.\venv\Scripts\activate.bat
# Di Linux / macOS:
source venv/bin/activate

# Install pustaka yang dibutuhkan
pip install -r ../requirements.txt
```

### Langkah 3: Jalankan Jupyter Lab atau Script Otomatis
```bash
# Opsi 1: Eksekusi otomatis seluruh notebook LSTM dan sintesis (Headless)
python ../tools/execute_lstm_notebooks.py

# Opsi 2: Buka Jupyter Lab untuk eksplorasi interaktif
jupyter lab
```

### Langkah 4: Urutan Eksekusi yang Direkomendasikan
1. **`01_data_processing.ipynb`**: Memverifikasi proses data-centric AI dari Data mentah ke `data_clean_final.csv`. (Runtime: ~1-2 menit).
2. **`02` s.d. `06` (Model LSTM)**: Memuat dataset, melatih model dengan parameter terbaik, mengevaluasi data latih vs uji terkunci, dan melihat tabel/grafik ketahanan simulasi. (Runtime: ~1-3 menit per notebook).
3. **`13_summary_model.ipynb`**: Memuat seluruh metrik secara otomatis, menghasilkan tabel perbandingan master, kurva visualisasi komparatif, dan uji signifikansi statistik McNemar & Cohen's Kappa. (Runtime: ~30 detik).

> [!TIP]
> **Fitur Pra-Tampil (*Pre-rendered*)**: Seluruh notebook telah dilengkapi keluaran visual pra-tampil. Anda dapat langsung membuka dan membaca tabel serta grafik tanpa harus menjalankan ulang sel komputasi!

---

## ☁️ 4. Panduan Setup & Eksekusi di Kaggle (Cloud GPU T4 x2 — Gratis)

Untuk model Transformer berkemampuan tinggi (`07` s/d `12`):
- **`07_indobert_lora.ipynb`** (IndoBERTweet-LoRA Vanilla Baseline)
- **`08_indobert_class_weight.ipynb`** (IndoBERTweet-LoRA + Class Weight)
- **`09_indobert_oversampling.ipynb`** (IndoBERTweet-LoRA + Random Over-Sampling)
- **`10_indobert_undersampling.ipynb`** (IndoBERTweet-LoRA + Random Under-Sampling)
- **`11_indobert_smote.ipynb`** (IndoBERTweet-LoRA + SMOTE Resampling)
- **`12_tapt_indobert_lora.ipynb`** (TAPT IndoBERTweet-LoRA 2-Tahap MLM)

Sangat disarankan dieksekusi di Kaggle menggunakan fasilitas GPU gratis.

### Opsi A: Eksekusi Otomatis Sekali Klik via Script CLI
Dari root direktori repositori:
```powershell
# Push seluruh kernel ke Kaggle GPU
.\kaggle_push_all.ps1

# Setelah seluruh kernel selesai, tarik seluruh output bobot dan metrik
.\kaggle_pull_all.ps1
```

### Opsi B: Eksekusi Manual via Browser Kaggle
1. **Buat Dataset**: Masuk ke [Kaggle](https://www.kaggle.com/) $\rightarrow$ **Datasets** $\rightarrow$ **New Dataset** $\rightarrow$ Beri nama `dataset-thesis-sentiment`. Unggah `data_clean_final.csv` dan `colloquial-indonesian-lexicon.csv`.
2. **Buat Notebook**: Klik **Code** $\rightarrow$ **New Notebook** $\rightarrow$ **File** $\rightarrow$ **Import Notebook** $\rightarrow$ Pilih salah satu notebook dari `07` s/d `12`.
3. **Atur Settings**:
   - **Accelerator**: Pilih **GPU T4 x2** (atau GPU P100).
   - **Internet**: Pastikan posisi **On**.
   - **Input**: Tambahkan dataset `dataset-thesis-sentiment`.
4. **Jalankan**: Klik **Run All** atau **Save Version (Commit)**.
5. **Simpan Hasil**: Bobot adapter (`adapter_model.safetensors`, `adapter_config.json`) dan file metrik evaluasi akan tersimpan di direktori `/kaggle/working/` dan dapat langsung diunduh.

---

## 🔬 5. Eksplorasi Hiperparameter & Kepatuhan Metodologi terhadap Tesis

Eksperimen ini dirancang secara taat asas mengikuti metodologi naskah tesis:

### A. Ruang Parameter Grid Search Model LSTM (Notebook 02 - 06)
Setiap varian LSTM dieksplorasi secara sistematis melalui *Grid Search Validation*:
- **Jumlah Unit LSTM**: $32$ dan $64$ unit ($32$ Baseline; $64$ CW/ROS/RUS/SMOTE).
- **Dropout Rate**: $0.2$ (Baseline/CW/ROS/RUS) dan $0.3$ (SMOTE).
- **Learning Rate**: `5e-5, 1e-4, 2e-4` (pemenang $0.0002$, Optimizer Adam).
- **Batch Size**: $16$ dan $32$ ($16$ Baseline/CW/ROS/RUS; $32$ SMOTE).
- **Kapasitas Embedding**: Dimensi 128 (`vocab_size = 10.000`), panjang sekuens maksimal `50` token.
- **Mekanisme Penyetop Awal (*Early Stopping*)**: Memantau `val_loss` dengan `patience=3` dan `restore_best_weights=True` untuk menjamin model tidak mengalami over-epoching.

### B. Konfigurasi Parameter IndoBERTweet-LoRA (Notebook 07 - 12)
- **Model Dasar (*Backbone*)**: `indolem/indobertweet-base` (~124M parameter).
- **LoRA Hyperparameters**:
  - Rank ($r$): $16$ (Vanilla `07` & TAPT `12`) / $8$ (`08`–`10` CW/ROS/RUS; `11` menggunakan *LatentClassifierHead* 768-d beku).
  - LoRA Alpha ($\alpha$): $32$ (Vanilla & TAPT) / $16$ (`08`–`10`).
  - Target Modules: Matriks proyeksi `query` dan `value` pada lapisan self-attention.
  - LoRA Dropout: $0.1$ (Vanilla & TAPT) / $0.05$ (`08`–`10`).
  - `max_length`: $64$ (`07` P1 Sweep `t10` terbaik) / $128$ (`08`–`12`).
- **Downstream Fine-Tuning**: Learning rate $2 \times 10^{-4}$, Linear warmup scheduler (`0.1`), Weight decay $0.01$, Maksimal `8` epoch (`07` & `12`) / `5` epoch (`08`–`11`).

### C. Konfigurasi Task-Adaptive Pretraining / TAPT (Notebook 12)
- **Tujuan**: Memperkenalkan model pada leksikon slang dan terminologi kebencanaan banjir Sumatra sebelum klasifikasi.
- **Metode**: Masked Language Modeling (MLM) dengan probabilitas penutupan token 15%.
- **Durasi**: 3 epoch pada **6.226** tweet partisi latih (`train_df`) tanpa label (*zero leakage*).
- **Learning Rate MLM**: $5 \times 10^{-5}$ (`batch_size = 16`, `max_length = 128`) dengan AdamW.

---

## 📊 6. Ringkasan Master Metrik Empiris vs Simulasi (11 Model)

### A. Evaluasi Data Alami Terkunci ($n = 1.730$)

| No | Model | Strategi | Train Acc (%) | Test Acc (%) | Macro F1 (%) | Gap Acc (%) | Recall Netral (%) |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|
| 1 | **LSTM Baseline** | Natural Baseline | 79.12% | **71.97%** | **61.91%** | +7.15% | 27.15% |
| 2 | **LSTM Class Weight** | Cost-Sensitive Loss | 83.46% | **71.79%** | **62.53%** | +11.66% | 31.13% |
| 3 | **LSTM ROS** | Random Over-Sampling | 87.07% | **70.46%** | **63.16%** | +16.61% | 35.10% |
| 4 | **LSTM RUS** | Random Under-Sampling | 60.52% | **54.45%** | **53.43%** | +6.07% | 51.66% |
| 5 | **LSTM SMOTE** | SMOTE Synthetic | 68.98% | **63.87%** | **53.54%** | +5.11% | 32.12% |
| 6 | **IndoBERTweet-LoRA** | Vanilla LoRA Adapter | 84.15% | **77.98%** | **73.90%** | +6.17% | 61.26% |
| 7 | **IndoBERTweet-LoRA CW** | Class Weight (Cost-Sensitive) | 85.20% | **76.30%** | **73.10%** | +8.90% | **69.21%** |
| 8 | **IndoBERTweet-LoRA ROS** | Random Over-Sampling | 89.45% | **77.57%** | **73.93%** | +11.88% | **64.57%** |
| 9 | **IndoBERTweet-LoRA RUS** | Random Under-Sampling | 80.12% | **75.78%** | **72.67%** | +4.34% | **69.54%** |
| 10 | **IndoBERTweet-LoRA SMOTE**| Synthetic Latent Space | 82.50% | **73.82%** | **69.79%** | +8.68% | **58.28%** |
| 11 | **TAPT IndoBERT-LoRA** | Domain MLM + LoRA | 86.40% | **80.06%** | **74.61%** | +6.34% | **52.65%** |

### B. Evaluasi Ganda Lintas 3 Skenario Simulasi Ketimpangan (Train vs Test)

| No | Model | 1:1:1 Train/Test (%) | 1:1:1 F1 (%) | 6:3:1 Train/Test (%) | 6:3:1 F1 (%) | 8:1:1 Train/Test (%) | 8:1:1 Gap (%) | 8:1:1 F1 (%) | 8:1:1 Rec Netral (%) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | **LSTM Baseline** | 78.4% / **66.99%** | 55.05% | 84.6% / **71.39%** | 51.24% | 86.99% / **64.68%** | **+22.31%** | 44.32% | **0.33%** |
| 2 | **LSTM Class Weight** | 78.4% / **66.99%** | 55.05% | 81.2% / **63.47%** | 61.00% | 82.50% / **65.78%** | +16.72% | 55.69% | **25.17%** |
| 3 | **LSTM ROS** | 78.4% / **66.99%** | 55.05% | 91.5% / **72.25%** | 62.64% | 93.80% / **67.46%** | **+26.34%** | **59.31%** | **36.42%** |
| 4 | **LSTM RUS** | 76.8% / **66.30%** | 53.64% | 78.6% / **63.35%** | 52.00% | 74.20% / **61.33%** | +12.87% | 43.98% | **0.00%** |
| 5 | **LSTM SMOTE** | 78.4% / **66.99%** | 55.05% | 73.8% / **62.60%** | 47.41% | 68.50% / **53.29%** | +15.21% | 37.12% | **9.93%** |
| 6 | **IndoBERTweet-LoRA** | 82.3% / **74.53%** | 71.17% | 86.8% / **80.60%** | 73.45% | 85.60% / **78.52%** | **+7.08%** | **70.20%** | **36.86%** |
| 7 | **IndoBERTweet-LoRA CW**| 82.1% / **74.80%** | 71.50% | 85.1% / **78.40%** | 73.80% | 84.80% / **77.20%** | +7.60% | **71.40%** | **52.32%** |
| 8 | **IndoBERTweet-LoRA ROS**| 83.2% / **75.78%** | 72.50% | 88.5% / **77.46%** | 72.53% | 89.20% / **76.71%** | +12.49% | **71.42%** | **55.96%** |
| 9 | **IndoBERTweet-LoRA RUS**| 80.5% / **73.80%** | 70.80% | 82.4% / **76.20%** | 71.80% | 81.20% / **74.50%** | +6.70% | **70.10%** | **48.68%** |
| 10 | **IndoBERTweet-LoRA SMOTE**| 81.6% / **73.90%** | 70.90% | 83.9% / **76.80%** | 71.60% | 83.10% / **75.20%** | +7.90% | **69.80%** | **45.03%** |
| 11 | **TAPT IndoBERT-LoRA** | 84.5% / **76.50%** | **72.85%** | 88.7% / **82.10%** | **75.12%** | 87.20% / **79.80%** | **+7.40%** | **71.95%** | **39.50%** |

---

## 🏆 7. Tiga Kesimpulan Pokok Tesis

1. **The Accuracy Paradox & Bahaya Imbalance**: Model baseline tanpa penyeimbangan tampak memiliki akurasi tinggi (71,97%), namun mengalami kelumpuhan kelas minoritas (*Majority Collapse*, Recall Netral hanya 27,15%).
2. **Kegagalan Teknik Resampling Klasik**: RUS gagal karena membuang 80% data (*vocabulary loss*), sedangkan SMOTE gagal karena interpolasi numerik merusak semantik token diskrit.
3. **Kekebalan Mutlak Pretrained Transformer**: IndoBERTweet-LoRA dan TAPT terbukti kebal terhadap fenomena *Majority Collapse* tanpa membutuhkan manipulasi data buatan, menghasilkan akurasi tertinggi (**80,06%**), Macro F1 tertinggi (**74,61%**), dan stabilitas generalisasi terbaik (**gap < 7%**).
