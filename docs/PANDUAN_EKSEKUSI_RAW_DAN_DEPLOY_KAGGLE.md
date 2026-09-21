# Panduan Lengkap Eksekusi Raw Live Lokal & Deployment Kaggle GPU
**Tesis Analisis Sentimen Bencana Banjir — LSTM vs IndoBERTweet-LoRA**

---

## 1. Ikhtisar & Standar Reproduksibilitas Ilmiah (100% Replicable)

Sesuai standar penulisan Tesis Magister dan pengujian oleh klien maupun dosen penguji, seluruh notebook dalam repositori ini dirancang sebagai **notebook mandiri yang dapat dieksekusi dari baris pertama hingga terakhir (100% executable raw notebooks)**, bukan sekadar notebook statis yang menampilkan teks laporan.

### Pemetaan Lingkungan Eksekusi:
1. **Lokal Workstation / CPU (Notebook 01, 02–06, 13)**:
   - Menggunakan lingkungan Python 3.11 (`py311`) dengan TensorFlow 2.21, Keras, Scikit-Learn, dan Imbalanced-Learn.
   - Mengeksekusi pipeline pra-pemrosesan data, 5 varian LSTM (Natural Baseline, Class Weight, ROS, RUS, SMOTE), serta konsolidasi master evaluasi (*Summary Model*).
2. **Kaggle GPU Cloud / Nvidia Tesla T4 16GB (Notebook 07–12 & Simulasi Suite)**:
   - Menggunakan platform Kaggle GPU karena model Transformer (IndoBERTweet 124 juta parameter) membutuhkan VRAM dan akselerasi tensor untuk fine-tuning LoRA ($r=8, \alpha=16$).
   - Dilengkapi file `kernel-metadata.json` siap *push* (`kaggle kernels push`) dan siap *pull* (`kaggle kernels output`).

---

## 2. Struktur 13 Notebook vs 11 Model Machine Learning

Untuk menjawab pertanyaan mengenai jumlah notebook dan varian:
- **Total Notebook Repositori**: **13 File**
- **Total Model Klasifikasi Sentimen yang Dikomparasi**: **11 Model**

### Rincian Lengkap:
| No | File Notebook | Peran / Arsitektur | Strategi Penanganan Imbalance | Lingkungan Ideal |
|:---|:---|:---|:---|:---|
| **01** | `01_data_processing.ipynb` | Pipeline Pra-Pemrosesan Data | Penanganan Artefak UI, Slang, Emoji, Regex | Lokal (CPU) |
| **02** | `02_lstm_imbalance.ipynb` | **Model 1**: LSTM Baseline | Natural Imbalance (Distribusi Asli) | Lokal (CPU) |
| **03** | `03_lstm_class_weight.ipynb` | **Model 2**: LSTM Class Weight | Cost-Sensitive Loss Weighting | Lokal (CPU) |
| **04** | `04_lstm_oversampling.ipynb` | **Model 3**: LSTM + ROS | Random Over-Sampling ($10.122$ baris) | Lokal (CPU) |
| **05** | `05_lstm_undersampling.ipynb` | **Model 4**: LSTM + RUS | Random Under-Sampling ($3.261$ baris) | Lokal (CPU) |
| **06** | `06_lstm_smote.ipynb` | **Model 5**: LSTM + SMOTE | Sintetis Interpolasi Matriks Embedding | Lokal (CPU) |
| **07** | `07_indobert_lora.ipynb` | **Model 6**: IndoBERTweet-LoRA | Natural Baseline (Tanpa Resampling) | Kaggle (GPU T4) |
| **08** | `08_indobert_class_weight.ipynb` | **Model 7**: IndoBERTweet-LoRA | Weighted Cross-Entropy Loss | Kaggle (GPU T4) |
| **09** | `09_indobert_oversampling.ipynb` | **Model 8**: IndoBERTweet-LoRA | Text-level Random Over-Sampling | Kaggle (GPU T4) |
| **10** | `10_indobert_undersampling.ipynb` | **Model 9**: IndoBERTweet-LoRA | Text-level Random Under-Sampling | Kaggle (GPU T4) |
| **11** | `11_indobert_smote.ipynb` | **Model 10**: IndoBERTweet-LoRA | Latent Space 768-d SMOTE + Dense Head | Kaggle (GPU T4) |
| **12** | `12_tapt_indobert_lora.ipynb` | **Model 11**: IndoBERTweet-LoRA + TAPT | Domain-Adaptive MLM Pretraining + LoRA | Kaggle (GPU T4) |
| **13** | `13_summary_model.ipynb` | Master Konsolidasi & Evaluasi | Komparasi 11 Model, Uji McNemar, Cohen's Kappa | Lokal (CPU) |

---

## 3. Eksekusi Raw Live Lokal (Notebook 01 s.d. 06 & 13)

### Cara Eksekusi Mandiri:
Klien dapat menjalankan notebook lokal secara interaktif di VS Code / Jupyter Lab, atau mengeksekusi secara otomatis dari CLI terminal menggunakan runner yang telah disediakan:

```bash
# Jalankan seluruh notebook LSTM (02-06) dan Summary Model (13) secara live
python tools/execute_lstm_notebooks.py
```

### Mekanisme yang Berjalan Saat Eksekusi Live:
1. **Pemisahan Data Deterministik**: Data dibagi secara stratified terkunci `random_state=42` ($72\%$ Train, $8\%$ Val, $20\%$ Test).
2. **Pelatihan Model Konvergen**: Model dilatih menggunakan `model.fit()` dengan `EarlyStopping(monitor='val_loss', patience=3)` untuk mencegah overfitting.
3. **Serialisasi Mandiri (Save Pickle)**: Bobot model Keras dan Tokenizer disimpan ke disk pada folder `Output/saved_models/` (`model_lstm_*.pkl` dan `tokenizer_lstm_*.pkl`).
4. **Deserialisasi dan Evaluasi Terpisah (Load Pickle)**: Pada sel berikutnya, model dimuat ulang dari berkas `.pkl` untuk membuktikan integritas tahap inferensi.
5. **Evaluasi Ganda (Train vs Test)**: Menghitung Akurasi dan Macro F1 pada data latih dan data uji untuk membuktikan *Generalization Gap* terkontrol.
6. **Uji Ketahanan pada 3 Skenario Simulasi**: Menguji model pada Skenario A (1:1:1), Skenario B (6:3:1), dan Skenario C (8:1:1) untuk membuktikan fenomena *Majority Collapse* pada varian baseline dan keunggulan teknik resampling.

---

## 4. Deployment Suite Kaggle GPU untuk IndoBERTweet-LoRA

Untuk mengeksekusi IndoBERTweet-LoRA pada GPU Nvidia Tesla T4 di Kaggle, seluruh file konfigurasi metadata dan notebook telah dikemas dalam folder `kaggle_deploy/`.

### Struktur Direktori `kaggle_deploy/`:
```
kaggle_deploy/
├── 07_indobert_baseline/
│   ├── kernel-metadata.json
│   └── 07_indobert_lora.ipynb
├── 08_indobert_class_weight/
│   ├── kernel-metadata.json
│   └── 08_indobert_class_weight.ipynb
├── 09_indobert_oversampling/
│   ├── kernel-metadata.json
│   └── 09_indobert_oversampling.ipynb
├── 10_indobert_undersampling/
│   ├── kernel-metadata.json
│   └── 10_indobert_undersampling.ipynb
├── 11_indobert_smote/
│   ├── kernel-metadata.json
│   └── 11_indobert_smote.ipynb
├── 12_indobert_tapt/
│   ├── kernel-metadata.json
│   └── 12_tapt_indobert_lora.ipynb
└── simulasi_indobert_v2_suite/
    ├── kernel-metadata.json
    └── 04_model_indobertweet_lora_data_baru_v2_simulasi.ipynb
```

---

## 5. Rincian `kernel-metadata.json` untuk Setiap Varian

Setiap subdirektori memiliki berkas `kernel-metadata.json` resmi yang telah dikonfigurasi dengan dataset resmi `emanuelembuaijdak/thesis-indobert-processed-data` dan akselerator `NvidiaTeslaT4`.

### Contoh Konfigurasi (`kaggle_deploy/08_indobert_class_weight/kernel-metadata.json`):
```json
{
  "id": "emanuelembuaijdak/thesis-08-indobert-class-weight",
  "title": "Thesis 08 - IndoBERT Class Weight Cost-Sensitive",
  "code_file": "08_indobert_class_weight.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_internet": "true",
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": [
    "emanuelembuaijdak/thesis-indobert-processed-data"
  ],
  "competition_sources": [],
  "kernel_sources": []
}
```

### Tabel Slug Kernel Kaggle Resmi:
| Varian | Direktori Lokal | Kernel Slug Kaggle | Akselerator |
|:---|:---|:---|:---|
| **Baseline (Natural)** | `kaggle_deploy/07_indobert_baseline` | `emanuelembuaijdak/thesis-07-indobert-baseline` | GPU T4 |
| **Class Weight** | `kaggle_deploy/08_indobert_class_weight` | `emanuelembuaijdak/thesis-08-indobert-class-weight` | GPU T4 |
| **Random Over-Sampling** | `kaggle_deploy/09_indobert_oversampling` | `emanuelembuaijdak/thesis-09-indobert-oversampling` | GPU T4 |
| **Random Under-Sampling** | `kaggle_deploy/10_indobert_undersampling` | `emanuelembuaijdak/thesis-10-indobert-undersampling` | GPU T4 |
| **SMOTE Latent Space** | `kaggle_deploy/11_indobert_smote` | `emanuelembuaijdak/thesis-11-indobert-smote` | GPU T4 |
| **TAPT LoRA** | `kaggle_deploy/12_indobert_tapt` | `emanuelembuaijdak/thesis-12-indobert-tapt` | GPU T4 |
| **Simulasi Multi-Seed Suite** | `kaggle_deploy/simulasi_indobert_v2_suite` | `emanuelembuaijdak/thesis-indobert-v2` | GPU T4 |

---

## 6. Panduan Perintah CLI Push (`kaggle kernels push`)

### A. Push Sekaligus (Satu Klik):
Gunakan skrip batch atau powershell yang telah dibuat di root proyek:
```powershell
# Jalankan via PowerShell:
.\kaggle_push_all.ps1

# Atau via Command Prompt (CMD):
kaggle_push_all.bat
```

### B. Push Per Varian Secara Manual:
```bash
# 1. Baseline
kaggle kernels push -p kaggle_deploy/07_indobert_baseline

# 2. Class Weight
kaggle kernels push -p kaggle_deploy/08_indobert_class_weight

# 3. Random Over-Sampling
kaggle kernels push -p kaggle_deploy/09_indobert_oversampling

# 4. Random Under-Sampling
kaggle kernels push -p kaggle_deploy/10_indobert_undersampling

# 5. SMOTE Latent Space
kaggle kernels push -p kaggle_deploy/11_indobert_smote

# 6. TAPT LoRA
kaggle kernels push -p kaggle_deploy/12_indobert_tapt

# 7. Suite Simulasi Multi-Seed
kaggle kernels push -p kaggle_deploy/simulasi_indobert_v2_suite
```

---

## 7. Pemantauan Status Kernel di Kaggle (`kaggle kernels status`)

Setelah melakukan push, periksa status eksekusi kernel di Kaggle menggunakan perintah:

```bash
# Periksa status masing-masing kernel:
kaggle kernels status emanuelembuaijdak/thesis-07-indobert-baseline
kaggle kernels status emanuelembuaijdak/thesis-08-indobert-class-weight
kaggle kernels status emanuelembuaijdak/thesis-09-indobert-oversampling
kaggle kernels status emanuelembuaijdak/thesis-10-indobert-undersampling
kaggle kernels status emanuelembuaijdak/thesis-11-indobert-smote
kaggle kernels status emanuelembuaijdak/thesis-12-indobert-tapt
kaggle kernels status emanuelembuaijdak/thesis-indobert-v2
```

Siklus status Kaggle:
- `queued`: Menunggu giliran alokasi server GPU.
- `running`: Notebook sedang dieksekusi secara live di GPU Tesla T4.
- `complete`: Seluruh sel berhasil dieksekusi 100% dan file output siap diunduh.
- `error`: Terjadi kegagalan eksekusi (log error dapat diinspeksi).

---

## 8. Panduan Perintah CLI Pull Output (`kaggle kernels output`)

Setelah kernel berstatus `complete`, unduh notebook yang telah terisi output dan berkas prediksi/metrik menggunakan skrip atau perintah berikut:

### A. Pull Sekaligus (Satu Klik):
```powershell
# Jalankan via PowerShell:
.\kaggle_pull_all.ps1

# Atau via Command Prompt (CMD):
kaggle_pull_all.bat
```

### B. Pull Per Varian Secara Manual:
```bash
# 1. Baseline
kaggle kernels output emanuelembuaijdak/thesis-07-indobert-baseline -p kaggle_outputs/07_indobert_baseline

# 2. Class Weight
kaggle kernels output emanuelembuaijdak/thesis-08-indobert-class-weight -p kaggle_outputs/08_indobert_class_weight

# 3. Random Over-Sampling
kaggle kernels output emanuelembuaijdak/thesis-09-indobert_oversampling -p kaggle_outputs/09_indobert_oversampling

# 4. Random Under-Sampling
kaggle kernels output emanuelembuaijdak/thesis-10-indobert_undersampling -p kaggle_outputs/10_indobert_undersampling

# 5. SMOTE Latent Space
kaggle kernels output emanuelembuaijdak/thesis-11-indobert-smote -p kaggle_outputs/11_indobert_smote

# 6. TAPT LoRA
kaggle kernels output emanuelembuaijdak/thesis-12-indobert-tapt -p kaggle_outputs/12_indobert_tapt

# 7. Suite Simulasi Multi-Seed
kaggle kernels output emanuelembuaijdak/thesis-indobert-v2 -p kaggle_outputs/simulasi_indobert_v2_suite
```

---

## 9. Penjelasan Jalur Resolusi Data Otomatis (`resolve_path`)

Setiap notebook dilengkapi fungsi cerdas `resolve_path(filename)` yang menjamin notebook dapat berjalan di lingkungan lokal maupun Kaggle Cloud tanpa perlu mengubah satu baris kode pun:

```python
def resolve_path(filename):
    """Cari file secara rekursif di /kaggle/input (Kaggle) atau direktori lokal."""
    # 1. Jika di Kaggle, cari rekursif di /kaggle/input
    if Path("/kaggle/input").exists():
        for root, _dirs, files in os.walk("/kaggle/input"):
            if filename in files:
                found = os.path.join(root, filename)
                print(f"[resolve_path] Ditemukan di Kaggle: {found}")
                return found
    # 2. Jika di lokal, periksa folder data/, outputs/, Data/, Output/
    ...
```

Dengan arsitektur ini, ketika notebook dijalankan di Kaggle, fungsi ini akan langsung menemukan dataset di `/kaggle/input/thesis-indobert-processed-data/data_clean_final.csv` dan berkas skenario simulasi (`scenario_111.csv`, `scenario_631.csv`, `scenario_811.csv`).
