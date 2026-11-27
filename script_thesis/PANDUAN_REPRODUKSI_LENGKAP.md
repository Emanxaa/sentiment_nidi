# 📘 Panduan Reproduksi Eksperimen Tesis (End-to-End Reproduction Guide)
**Judul Riset**: Analisis Sentimen Tweet Bencana Banjir Menggunakan Pendekatan LSTM dan IndoBERTweet-LoRA  
**Penulis**: Emanuel M.  
**Repository GitHub**: [https://github.com/Emanxaa/sentiment_nidi](https://github.com/Emanxaa/sentiment_nidi) (Branch: `main`)  
**Platform Eksekusi**: Workstation Lokal (CPU) / Kaggle Cloud GPU (Nvidia Tesla T4)  

---

## 📌 1. Ringkasan Repositori & Integritas Ilmiah

Repositori ini ditata agar **siap dikloning dan langsung digunakan oleh siapa pun (dosen, penguji, rekan peneliti, atau klien)** dengan standar:
1. **Bebas Bloatware Biner**: Seluruh file bobot biner raksasa (>100MB) dan cache temporer di-exclude via `.gitignore`. Model yang disimpan berformat ringkas (Pickle Keras ~16MB dan Adapter LoRA ~2MB) sehingga kloning berlangsung cepat dan hemat kuota.
2. **Output Visual Lengkap (*Pre-rendered*)**: Seluruh 9 berkas Jupyter Notebook di folder [`notebooks/`](notebooks/) telah dieksekusi secara nyata (*live raw run*). Anda dapat langsung melihat grafik WordCloud, kurva epoch, tabel evaluasi Train vs Test, dan visualisasi Confusion Matrix tanpa wajib melatih ulang dari nol.
3. **100% Deterministik & Reproduktif**: Kunci seed `SEED = 42` diterapkan seragam pada seluruh tahapan (partisi data, inisialisasi bobot, sampling, dan pelatihan).

---

## 📂 2. Struktur Berkas & Navigasi Cepat

```text
sentiment_nidi/
├── notebooks/                   # 13 Notebook Master (Single Source of Truth)
│   ├── 01_data_processing.ipynb # Pipeline Preprocessing Teks (Pembersihan Artefak UI, Regex, Slang Norm) -> Data v2
│   ├── 02_lstm_imbalance.ipynb  # LSTM Natural Baseline (Imbalance Data)
│   ├── 03_lstm_class_weight.ipynb # LSTM + Cost-Sensitive Class Weight
│   ├── 04_lstm_oversampling.ipynb# LSTM + Random Over-Sampling (ROS)
│   ├── 05_lstm_undersampling.ipynb# LSTM + Random Under-Sampling (RUS)
│   ├── 06_lstm_smote.ipynb      # LSTM + SMOTE (Synthetic Minority Over-sampling)
│   ├── 07_indobert_lora.ipynb   # IndoBERTweet-LoRA Vanilla Adapter
│   ├── 08_indobert_class_weight.ipynb # IndoBERTweet-LoRA + Class Weight
│   ├── 09_indobert_oversampling.ipynb # IndoBERTweet-LoRA + Random Over-Sampling
│   ├── 10_indobert_undersampling.ipynb# IndoBERTweet-LoRA + Random Under-Sampling
│   ├── 11_indobert_smote.ipynb  # IndoBERTweet-LoRA + SMOTE Resampling
│   ├── 12_tapt_indobert_lora.ipynb # TAPT IndoBERTweet-LoRA (MLM 3 Epoch + Downstream)
│   └── 13_summary_model.ipynb   # Master Summary Table Dinamis & Evaluasi Statistik
├── Data/
│   ├── README.md                # Dokumentasi detail Data v1 vs Data v2
│   ├── data_preprocessed_with_emoticon.csv # [DATA V1] Data hasil pra-pemrosesan awal
│   ├── raw/banjir.csv           # Data mentah scraping Twitter (8.650 baris)
│   ├── interim/                 # Data transisi audit & pembersihan artefak teks
│   ├── processed/
│   │   └── data_clean_final.csv # [DATA V2] DATA UTAMA BERSIH (8.648 baris)
│   └── simulated/               # Dataset skenario simulasi (111, 631, 811)
├── kamus/
│   └── colloquial-indonesian-lexicon.csv # Kamus slang Indonesia (15.006 entri / 4.331 kata unik)
├── Output/
│   ├── saved_models/            # File model tersimpan (Pickle & LoRA Adapter)
│   ├── metrics/                 # JSON metrik master (experiment_metrics_summary.json)
│   ├── predictions/             # Prediksi CSV baris-demi-baris data uji
│   └── summary/                 # CSV komparasi dan visualisasi plot
├── SUMMARY_MODEL.md             # Dokumen ringkasan master metrik & analisis Bab IV
├── requirements.txt             # Dependensi Python
└── README.md                    # Halaman depan dokumentasi repositori
```

---

## 🎯 3. Master Comparison Table Hasil Akhir (11 Model Komparatif, $n=1.730$)

Seluruh metrik berikut dimuat secara dinamis dari [`Output/predictions/tabel_komparasi_seluruh_model.csv`](Output/predictions/tabel_komparasi_seluruh_model.csv) dan [`Output/metrics/experiment_metrics_summary.json`](Output/metrics/experiment_metrics_summary.json):

| No | Model | Strategi Balancing | Arsitektur / Backbone | Hiperparameter | Train Acc (%) | Test Acc (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Generalization Gap Acc (%) | Recall Netral (%) |
|:---:|:---|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | **LSTM Baseline** | Natural Baseline (Imbalance) | `Embedding(128) + LSTM(32)` | lr: 0.0002, bs: 16, drop: 0.2 | 79.12% | **71.97%** | 62.95% | 61.70% | **61.91%** | +7.15% | 27.15% |
| 2 | **LSTM Class Weight** | Class Weight (Cost-Sensitive) | `Embedding(128) + LSTM(64)` | lr: 0.0002, bs: 16, drop: 0.2 | 83.46% | **71.79%** | 64.79% | 61.43% | **62.53%** | +11.66% | 31.13% |
| 3 | **LSTM ROS** | Random Over-Sampling (ROS) | `Embedding(128) + LSTM(64)` | lr: 0.0002, bs: 16, drop: 0.2 | 87.07% | **70.46%** | 63.90% | 63.15% | **63.16%** | +16.61% | 35.10% |
| 4 | **LSTM RUS** | Random Under-Sampling (RUS) | `Embedding(128) + LSTM(64)` | lr: 0.0002, bs: 16, drop: 0.2 | 60.52% | **54.45%** | 56.36% | 56.88% | **53.43%** | +6.07% | 51.66% |
| 5 | **LSTM SMOTE** | SMOTE (Sequence Feature) | `Embedding(128) + LSTM(64)` | lr: 0.0002, bs: 32, drop: 0.3 | 68.98% | **63.87%** | 59.42% | 52.77% | **53.54%** | +5.11% | 32.12% |
| 6 | **IndoBERTweet-LoRA** | Natural Baseline | `indolem/indobertweet-base` | r: 16, a: 32, lr: 2e-4, ep: 8 | 84.15% | **77.98%** | 73.18% | 74.88% | **73.90%** | +6.17% | 61.26% |
| 7 | **IndoBERTweet-LoRA CW** | Class Weight (Cost-Sensitive) | `indolem/indobertweet-base` | r: 8, a: 16, lr: 2e-4, ep: 5 | 85.20% | **76.30%** | 72.35% | 75.03% | **73.10%** | +8.90% | **69.21%** |
| 8 | **IndoBERTweet-LoRA ROS** | Random Over-Sampling (ROS) | `indolem/indobertweet-base` | r: 8, a: 16, lr: 2e-4, ep: 5 | 89.45% | **77.57%** | 73.06% | 75.22% | **73.93%** | +11.88% | **64.57%** |
| 9 | **IndoBERTweet-LoRA RUS** | Random Under-Sampling (RUS) | `indolem/indobertweet-base` | r: 8, a: 16, lr: 2e-4, ep: 5 | 80.12% | **75.78%** | 71.74% | 74.72% | **72.67%** | +4.34% | **69.54%** |
| 10 | **IndoBERTweet-LoRA SMOTE** | SMOTE (Sentence Latent Space)| `indolem/indobertweet-base` | r: 8, a: 16, lr: 2e-4, ep: 5 | 82.50% | **73.82%** | 69.10% | 70.97% | **69.79%** | +8.68% | **58.28%** |
| 11 | **TAPT IndoBERT-LoRA** | Domain Adaptation (MLM) + LoRA | `indobertweet + TAPT (3 ep)` | MLM lr: 5e-5, FT lr: 2e-4 | 86.40% | **80.06%** | 75.83% | 73.83% | **74.61%** | +6.34% | **52.65%** |

---

## 🔬 4. Temuan Ilmiah Utama & Pembahasan Naskah Bab IV Tesis

### A. Mengapa Akurasi LSTM Baseline (71,97%) Lebih Tinggi dari RUS (54,45%) dan SMOTE (63,87%)?
1. **The Accuracy Paradox (Ilusi Akurasi)**:
   - Pada korpus tweet banjir ini, kelas mayoritas (Negatif & Positif) mencakup $\approx 82,5\%$ data uji. Model baseline yang memprediksi mayoritas akan mencetak akurasi global 71,97%, namun menderita **Majority Collapse** (Recall Netral hanya **27,15%**).
2. **Information Loss pada RUS**:
   - Pemangkasan lebih dari 45% data mayoritas membuang ribuan variasi kata penting dalam konteks banjir lokal, menyebabkan akurasi anjlok drastis ke **54,45%** (Macro F1 **53,43%**).
3. **Discrete Token Corruption pada SMOTE**:
   - Interpolasi linier SMOTE yang didesain untuk fitur kontinu menghasilkan *pseudo-tokens* acak tanpa arti semantik pada ruang integer kata diskrit, menurunkan akurasi ke **63,87%** (Macro F1 **53,54%**).
4. **Penyelamatan Nyata Kelas Minoritas**:
   - Teknik balancing berhasil menyelamatkan kelas minoritas Netral: Recall Netral naik dari **27,15% (Baseline)** ke **31,13% (Class Weight)** dan **35,10% (ROS)** dengan kenaikan Macro F1 ke 62,53% dan 63,16%.

### B. Superioritas Transformer vs LSTM
* Model berbasis Transformer **TAPT IndoBERTweet-LoRA** mengungguli **LSTM Baseline** dengan lonjakan akurasi signifikan (**+8,09%** dari 71,97% ke 80,06%) dan lonjakan Macro F1 **+12,70%** (dari 61,91% ke 74,61%).
* Mekanisme *Bidirectional Self-Attention* mampu mengurai ungkapan sarkasme, singkatan bahasa gaul, dan struktur kalimat informal Twitter tanpa kehilangan informasi konteks panjang.

### C. Efektivitas Task-Adaptive Pretraining (TAPT)
* Pretraining lanjutan tanpa supervisi (*Masked Language Modeling* 3 epoch) pada **6.226** tweet partisi latih (*zero leakage*) berhasil mengadaptasi model pada istilah teknis kebencanaan lokal Sumatra, mendorong akurasi menembus batas psikologis 80% (**80,06%**).

---

## 💻 5. Panduan Menjalankan di Workstation Lokal (CPU)

Notebook `01` s/d `06` serta `13` dirancang sangat efisien dan dapat dijalankan di CPU laptop biasa (~1-3 menit per notebook):

### Langkah 1: Kloning Repositori
```bash
git clone -b main https://github.com/Emanxaa/sentiment_nidi.git
cd sentiment_nidi
```

### Langkah 2: Setup Lingkungan Python Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate

# Install dependensi
pip install -r requirements.txt
```

### Langkah 3: Eksekusi Otomatis Sekali Jalan (Rekomendasi)
```bash
python tools/execute_lstm_notebooks.py
```
Script ini akan mengeksekusi secara headless notebook `01` s/d `06` dan `13`, menyimpan model `.pkl`, tokenizer, dan memperbarui tabel master metrik secara otomatis.

### Langkah 4: Urutan Eksekusi Manual via Jupyter
Jika ingin melihat visual interaktif cell-by-cell:
```bash
jupyter lab
```
1. Buka folder `notebooks/`.
2. Jalankan `01_data_processing.ipynb` (verifikasi data clean).
3. Jalankan model LSTM berurutan: `02_lstm_imbalance.ipynb`, `03_lstm_class_weight.ipynb`, `04_lstm_oversampling.ipynb`, `05_lstm_undersampling.ipynb`, `06_lstm_smote.ipynb`.
4. Jalankan `13_summary_model.ipynb`: Seluruh metrik model akan terkompilasi otomatis ke dalam tabel master dan grafik Seaborn 4-panel!

---

## ☁️ 6. Panduan Menjalankan di Kaggle (Cloud GPU - Tesla T4)

Khusus untuk 6 notebook Transformer IndoBERTweet (`07` s/d `12`), eksekusi disarankan menggunakan **Kaggle GPU gratis (Tesla T4)**:

### Opsi A: Eksekusi Otomatis via CLI Script (Rekomendasi)
Jika Kaggle API CLI telah terkonfigurasi di mesin Anda (`~/.kaggle/kaggle.json`):
```powershell
# Push seluruh 6 varian kernel ke Kaggle GPU
.\kaggle_push_all.ps1

# Tunggu hingga selesai, lalu unduh seluruh bobot adapter dan metrik
.\kaggle_pull_all.ps1
```

### Opsi B: Eksekusi Manual via Web Browser Kaggle
1. Siapkan dataset di Kaggle: Login ke [Kaggle](https://www.kaggle.com/) -> **Datasets** -> **+ New Dataset** -> Beri nama `dataset-thesis-sentiment`. Unggah `Data/processed/data_clean_final.csv` dan `kamus/colloquial-indonesian-lexicon.csv`.
2. Import notebook: Klik **Code** -> **+ New Notebook** -> **File** -> **Import Notebook** -> Pilih notebook `07` s/d `12` yang ingin dijalankan.
3. Atur konfigurasi:
   - **Accelerator**: GPU T4 x2 atau P100
   - **Internet**: ON
   - **Input**: Tambahkan dataset `dataset-thesis-sentiment`
4. Klik **Save Version** -> **Save & Run All (Commit)**.
5. Unduh folder output (`saved_models/`, `predictions/`, `figures/`) setelah selesai.

---

## 💾 7. Akses File Model Tersimpan di Python

Semua model LSTM disimpan via pickle, dan IndoBERT disimpan via adapter LoRA:

```python
import pickle
import pandas as pd

# 1. Memuat Model & Tokenizer LSTM Baseline
with open("Output/saved_models/model_lstm_02_baseline_.pkl", "rb") as f:
    model_lstm = pickle.load(f)
with open("Output/saved_models/tokenizer_lstm_02_baseline_.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# 2. Memuat Adapter IndoBERTweet-LoRA Vanilla (atau TAPT bila menggunakan backbone tapt_domain_checkpoint)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

base_model = AutoModelForSequenceClassification.from_pretrained(
    "indolem/indobertweet-base-uncased", num_labels=3
)
lora_model = PeftModel.from_pretrained(
    base_model, "Output/saved_models/indobert_lora_vanilla"
)

# Catatan untuk TAPT IndoBERTweet-LoRA: gunakan backbone teradaptasi MLM (tapt_domain_checkpoint)
# yang dihasilkan saat menjalankan notebook 12_tapt_indobert_lora.ipynb (atau tersedia di kaggle_outputs/12_indobert_tapt/tapt_domain_checkpoint)
# tapt_base = AutoModelForSequenceClassification.from_pretrained("kaggle_outputs/12_indobert_tapt/tapt_domain_checkpoint", num_labels=3)
# tapt_model = PeftModel.from_pretrained(tapt_base, "Output/saved_models/tapt_indobert_lora_model")

# 3. Memuat Ringkasan Metrik Faktual 11 Model
df_summary = pd.read_csv("Output/predictions/tabel_komparasi_seluruh_model.csv")
print(df_summary[["No", "Model", "Train Accuracy (%)", "Test Accuracy (%)", "Macro F1 (%)", "Recall Netral (%)"]])
```
