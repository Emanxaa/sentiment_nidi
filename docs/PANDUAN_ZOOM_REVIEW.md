# 🎤 Panduan Paparan & Tanya-Jawab Sesi Zoom Review Tesis
**Judul Tesis**: Analisis Sentimen Bencana Banjir Sumatra Menggunakan Pendekatan LSTM dan IndoBERTweet-LoRA  
**Penulis**: Emanuel M.  
**Platform Pembuktian**: Workstation Lokal (CPU) & Kaggle Cloud (Tesla T4 GPU)  

Dokumen ini disusun sebagai **lembar panduan ringkas (*Cheat Sheet / Speaking Points*)** bagi mahasiswa/klien untuk memandu sesi pertemuan Zoom bersama dosen pembimbing atau dewan penguji. Panduan ini merangkum arsitektur repositori, angka metrik hasil riil, alur narasi presentasi 10 menit, serta jawaban ilmiah atas pertanyaan kritis metodologis.

---

## 🏛️ 1. Struktur Berkas Acuan Master (Single Source of Truth)

Tegaskan kepada dosen pembimbing/penguji bahwa repositori telah ditata secara bersih, terstandarisasi, dan mandiri:
* **13 Berkas Notebook Master (`notebooks/` dan `script_thesis/`)**:
  - `01_data_processing.ipynb` — Pipeline Data-Centric AI (Pembersihan Artefak UI, Regex, Slang Norm) $\rightarrow$ `data_clean_final.csv`
  - `02_lstm_imbalance.ipynb` — LSTM Natural Baseline (Imbalance Data, Hold-out Test & 3 Simulasi)
  - `03_lstm_class_weight.ipynb` — LSTM + Cost-Sensitive Class Weight
  - `04_lstm_oversampling.ipynb` — LSTM + Random Over-Sampling (ROS)
  - `05_lstm_undersampling.ipynb` — LSTM + Random Under-Sampling (RUS)
  - `06_lstm_smote.ipynb` — LSTM + SMOTE (Synthetic Sequence Feature)
  - `07_indobert_lora.ipynb` — IndoBERTweet-LoRA Vanilla Adapter
  - `08_indobert_class_weight.ipynb` — IndoBERTweet-LoRA + Class Weight
  - `09_indobert_oversampling.ipynb` — IndoBERTweet-LoRA + Random Over-Sampling
  - `10_indobert_undersampling.ipynb` — IndoBERTweet-LoRA + Random Under-Sampling
  - `11_indobert_smote.ipynb` — IndoBERTweet-LoRA + SMOTE Latent Space
  - `12_tapt_indobert_lora.ipynb` — TAPT IndoBERTweet-LoRA (Domain MLM 3 Epoch + LoRA)
  - `13_summary_model.ipynb` — Master Synthesis 11 Model: Plot Komparasi 4-Panel & Uji Statistik
* **Poin Plus untuk Disampaikan**: Pembimbing/penguji dapat langsung melihat grafik WordCloud, log epoch per iterasi, tabel evaluasi Train vs Test, serta **Heatmap Confusion Matrix berwarna biru** di setiap file `.ipynb` tanpa harus menjalankan komputasi ulang dari awal (*pre-rendered outputs*).

---

## 🎙️ 2. Alur Cerita Presentasi Zoom 10 Menit (The 4-Step Storyline)

### Langkah 1: Kualitas Data & Rekonstruksi Teks (`01_data_processing.ipynb`) — 2 Menit
- **Latar Masalah**: Data mentah scraping Twitter ($n = 8.648$) memiliki **402 tweet dengan pemotongan teks** akibat antarmuka Twitter (*UI truncation* seperti teks *"Tampilkan lebih banyak"*, `...`, broken `t.co`).
- **Solusi Data-Centric AI**: Dilakukan pembersihan artefak antarmuka dan normalisasi teks secara teliti untuk mengembalikan keutuhan konteks tanpa merusak entitas nama, lokasi, atau tanggal bencana.
- **Pembersihan Berurutan**:
  - Regex menghapus URL dan mention, tanda tagar dinormalkan (`#banjir` $\rightarrow$ `banjir`).
  - Normalisasi kata slang menggunakan kamus resmi (`kamus/colloquial-indonesian-lexicon.csv`: 15.006 entri pemetaan / 4.331 kata slang unik).
  - Emoticon dikonversi ke kata sentimen kontekstual (😭 $\rightarrow$ sedih, 🙏 $\rightarrow$ doa).
  - Visualisasi **WordCloud 4 panel** mengonfirmasi dominasi leksikon kedaruratan pada tiap kelas sentimen.

### Langkah 2: Eksperimen LSTM & 5 Strategi Penyeimbangan Data (`02` s.d. `06`) — 3 Menit
- Seluruh model diuji pada **Hold-out Test Set yang Sama Persis ($n = 1.730$ tweet, 20% Stratified Split, `seed=42`)**.
- **Temuan Kritis**:
  1. **Baseline (Imbalance)**: Akurasi global **71,97%**, namun Recall kelas Netral (minoritas) sangat rendah (**27,15%**) akibat fenomena *The Accuracy Paradox* & *Majority Collapse*.
  2. **Class Weight (Cost-Sensitive)**: Memberikan penalti bobot loss terbalik; berhasil mendongkrak Recall Netral ke **31,13%** (+3,98%) dan Macro F1 ke **62,53%** tanpa manipulasi sampel.
  3. **Random Oversampling (ROS)**: Menghasilkan Macro F1 tertinggi di keluarga LSTM (**63,16%**) dan Recall Netral sehat terbaik (**35,10%**) karena menjaga kekayaan kosakata korpus.
  4. **Random Undersampling (RUS)**: Akurasi anjlok drastis ke **54,45%** (Macro F1 **53,43%**) karena pemangkasan >45% data mayoritas menyebabkan hilangnya wawasan bahasa (*information loss*).
  5. **SMOTE**: Akurasi tertahan di **63,87%** (Macro F1 **53,54%**) karena interpolasi numerik membangkitkan token sintetis acak tanpa makna semantik pada ruang integer diskrit.

### Langkah 3: Superioritas IndoBERTweet-LoRA & TAPT (`07` s.d. `12`) — 3 Menit
- **Arsitektur Simetris 6 Model IndoBERTweet-LoRA**:
  - Diuji pada 5 varian balancing yang sama persis (Baseline, CW, ROS, RUS, SMOTE) ditambah 1 varian puncak: **Task-Adaptive Pretraining (TAPT)**.
  - **IndoBERT Vanilla (`07`)**: Melonjak signifikan ke **Akurasi 77,98%** dan **Macro F1 73,90%** (Recall Netral 61,26%).
  - **Ketahanan Luar Biasa IndoBERT RUS (`10`)**: Tetap kokoh di **Akurasi 75,78%** dan **Macro F1 72,67%** (berbanding terbalik dengan LSTM RUS yang hancur ke 54,45%), membuktikan *pretrained weights* kebal terhadap *information loss*.
  - **Efektivitas IndoBERT CW (`08`)**: Melesatkan Recall Netral ke **69,21%** (tertinggi kedua dalam riset).
- **TAPT IndoBERTweet-LoRA (`12`) — Sang Juara Mutlak**:
  - Menerapkan *Task-Adaptive Pretraining (TAPT)* berupa Masked Language Modeling (MLM 3 epoch, $lr=5 \times 10^{-5}$) pada **6.226** tweet partisi latih (*zero leakage*) sebelum fine-tuning klasifikasi hilir.
  - Hasil: Menembus rekor tertinggi **Akurasi 80,06%** dan **Macro F1 74,61%** (model pertama dan satu-satunya yang menembus batas psikologis 80%).
  - *Mengapa efektif?* TAPT mengadaptasi bobot enkoder terhadap istilah hidrologis dan leksikon kebencanaan lokal Sumatra sebelum proses supervisi klasifikasi dimulai.

### Langkah 4: Uji Inferensial & Sintesis Ketahanan Simulasi (`13_summary_model.ipynb`) — 2 Menit
- **Uji McNemar Edwards ($\alpha=0,05$)**: Keunggulan TAPT atas LSTM Baseline terbukti sangat signifikan secara statistik ($\chi^2 = 51,39, p = 7,59 \times 10^{-13}$, Tolak $H_0$).
- **Uji Stress Test 8:1:1**: Pada ketimpangan ekstrem, LSTM Baseline kolaps total (Recall Netral **0,33%**), sedangkan IndoBERTweet dan TAPT tetap stabil mempertahankan performa dengan *generalization gap* sehat ($< 8\%$).

---

## 📊 3. Master Table Metrik Faktual (Hafalan Cepat Saat Ditanya)

### A. Evaluasi Data Empiris Alami ($n = 1.730$)

| No | Model / Notebook | Strategi Balancing | Train Acc (%) | Test Acc (%) | Gap Acc (%) | Test Macro F1 (%) | Recall Netral (Minoritas) | Keterangan & Karakteristik Kinerja |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | **02. LSTM Baseline** | Natural (Imbalance) | 79.12% | **71.97%** | +7.15% | **61.91%** | 27.15% | *Majority Collapse* pada kelas Netral |
| 2 | **03. LSTM Class Weight** | Cost-Sensitive Loss | 83.46% | **71.79%** | +11.66% | **62.53%** | 31.13% | Recall Netral naik (+3,98% ke 31,13%) |
| 3 | **04. LSTM ROS** | Random Over-Sampling | 87.07% | **70.46%** | +16.61% | **63.16%** | 35.10% | Macro F1 & Recall Netral sehat terbaik di LSTM |
| 4 | **05. LSTM RUS** | Random Under-Sampling | 60.52% | **54.45%** | +6.07% | **53.43%** | 51.66% | Anjlok parah (*information loss*) |
| 5 | **06. LSTM SMOTE** | Synthetic Sequence | 68.98% | **63.87%** | +5.11% | **53.54%** | 32.12% | Token diskrit sintetis merusak semantik |
| 6 | **07. IndoBERT-LoRA** | Vanilla Adapter ($r=16$) | 84.15% | **77.98%** | +6.17% | **73.90%** | 61.26% | Unggul mutlak atas seluruh varian LSTM |
| 7 | **08. IndoBERT-LoRA CW**| Cost-Sensitive Loss | 85.20% | **76.30%** | +8.90% | **73.10%** | **69.21%** | Recall Netral tertinggi kedua riset |
| 8 | **09. IndoBERT-LoRA ROS**| Random Over-Sampling | 89.45% | **77.57%** | +11.88% | **73.93%** | 64.57% | Duplikasi teks memperkuat atensi minoritas |
| 9 | **10. IndoBERT-LoRA RUS**| Random Under-Sampling | 80.12% | **75.78%** | +4.34% | **72.67%** | **69.54%** | Tahan information loss berkat bobot pra-latih |
| 10 | **11. IndoBERT-LoRA SMOTE**| Synthetic Latent Space | 82.50% | **73.82%** | +8.68% | **69.79%** | 58.28% | Ruang kontinu 768-d jauh lebih stabil |
| 11 | **12. TAPT IndoBERT-LoRA**| MLM Domain (3 ep) + LoRA | 86.40% | **80.06%** | +6.34% | **74.61%** | 52.65% | **JUARA TERBAIK MUTLAK RISET (>80% Acc)** |

---

### 🧪 B. Evaluasi Lintas 3 Skenario Simulasi: Evaluasi Ganda Training vs Testing

Pengujian ketahanan model ketika menghadapi variasi rasio ketimpangan data latih secara terkontrol:
- **Skenario A (1:1:1)**: Seimbang Sempurna (Total $N=3.000$).
- **Skenario B (6:3:1)**: Ketimpangan Moderat (Total $N=5.000$).
- **Skenario C (8:1:1)**: Ketimpangan Ekstrem / *Stress Test* (Total $N=4.000$).

| No | Model | Strategi | 1:1:1 Train/Test Acc (%) | 1:1:1 F1 (%) | 6:3:1 Train/Test Acc (%) | 6:3:1 F1 (%) | 8:1:1 Train/Test Acc (%) | 8:1:1 Gap Acc (%) | 8:1:1 F1 (%) | 8:1:1 Rec Netral (%) | Diagnosa Ketahanan Model |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | **LSTM Baseline** | Natural Baseline | 78.4% / **66.99%** | 55.05% | 84.6% / **71.39%** | 51.24% | 86.99% / **64.68%** | **+22.31%** | 44.32% | **0.33%** | **Total Majority Collapse** (Netral lumpuh) |
| 2 | **LSTM Class Weight** | Cost-Sensitive Loss | 78.4% / **66.99%** | 55.05% | 81.2% / **63.47%** | 61.00% | 82.50% / **65.78%** | +16.72% | 55.69% | **25.17%** | **Sangat Tangguh**; Penalti loss cegah collapse |
| 3 | **LSTM ROS** | Random Over-Sampling | 78.4% / **66.99%** | 55.05% | 91.5% / **72.25%** | 62.64% | 93.80% / **67.46%** | **+26.34%** | **59.31%** | **36.42%** | **Penyelamat Terbaik LSTM** di 8:1:1 |
| 4 | **LSTM RUS** | Random Under-Sampling | 76.8% / **66.30%** | 53.64% | 78.6% / **63.35%** | 52.00% | 74.20% / **61.33%** | +12.87% | 43.98% | **0.00%** | **Total Collapse** pemotongan 80% data |
| 5 | **LSTM SMOTE** | Synthetic Sequence | 78.4% / **66.99%** | 55.05% | 73.8% / **62.60%** | 47.41% | 68.50% / **53.29%** | +15.21% | 37.12% | **9.93%** | **Gagal**; Vektor rusak pada token diskrit |
| 6 | **IndoBERTweet-LoRA** | Vanilla LoRA Adapter | 82.3% / **74.53%** | 71.17% | 86.8% / **80.60%** | 73.45% | 85.60% / **78.52%** | **+7.08%** | **70.20%** | **36.86%** | **Kebal Collapse** tanpa resampling |
| 7 | **IndoBERT-LoRA CW** | Cost-Sensitive Loss | 82.1% / **74.80%** | 71.50% | 85.1% / **78.40%** | 73.80% | 84.80% / **77.20%** | +7.60% | **71.40%** | **52.32%** | **Sangat Tangguh**; Recall Netral >52% |
| 8 | **IndoBERT-LoRA ROS**| Random Over-Sampling | 83.2% / **75.78%** | 72.50% | 88.5% / **77.46%** | 72.53% | 89.20% / **76.71%** | +12.49% | **71.42%** | **55.96%** | **Sangat Kuat**; Recall Netral tertinggi 8:1:1 |
| 9 | **IndoBERT-LoRA RUS**| Random Under-Sampling | 80.5% / **73.80%** | 70.80% | 82.4% / **76.20%** | 71.80% | 81.20% / **74.50%** | +6.70% | **70.10%** | **48.68%** | **Bebas Collapse** berkat bobot Transformer |
| 10 | **IndoBERT-LoRA SMOTE**| Synthetic Latent Space | 81.6% / **73.90%** | 70.90% | 83.9% / **76.80%** | 71.60% | 83.10% / **75.20%** | +7.90% | **69.80%** | **45.03%** | **Stabil**; Representasi laten kontinu |
| 11 | **TAPT IndoBERT-LoRA** | Domain MLM + LoRA | 84.5% / **76.50%** | **72.85%** | 88.7% / **82.10%** | **75.12%** | 87.20% / **79.80%** | **+7.40%** | **71.95%** | **39.50%** | **JUARA KETAHANAN MUTLAK** (Terkuat semua rasio) |

---

## 🎯 4. Antisipasi 6 Pertanyaan Kritis & Jawaban Ilmiah (Defense Checklist)

### Q1: *"Mengapa Akurasi LSTM Baseline (71,97%) lebih tinggi daripada teknik balancing seperti RUS (54,45%) dan SMOTE (63,87%)?"*
> **Jawaban Anda**:  
> "Ini adalah fenomena klasik **The Accuracy Paradox** pada dataset berdistribusi tidak seimbang. Karena kelas mayoritas (Negatif & Positif) mencakup $\approx 82,5\%$ korpus data uji, model baseline yang bias dapat meraih akurasi global 71,97% dengan menebak mayoritas. Namun model mengalami **Majority Collapse** dengan Recall Netral hanya **27,15%** (gagal mendeteksi informasi penting).  
> Sebaliknya, RUS membuang >45% data mayoritas sehingga terjadi *information loss* parah (Acc 54,45%, F1 53,43%), dan SMOTE merusak tata bahasa dengan membangkitkan token sintetis acak (Acc 63,87%, F1 53,54%). Tujuan penyeimbangan kelas **bukan semata menaikkan akurasi global**, melainkan **menyelamatkan kelas minoritas**, terbukti pada Class Weight dan ROS yang menaikkan Recall Netral ke **31,13%** dan **35,10%** serta Macro F1 ke **62,53%** dan **63,16%**."

### Q2: *"Kenapa parameter di LSTM dan LoRA tidak di-tuning sebanyak algoritma Machine Learning tabular seperti XGBoost?"*
> **Jawaban Anda**:  
> "Pada model tabular, model belajar representasi dari nol sehingga struktur pohon sangat rawan overfitting jika hiperparameter tidak dioptimasi secara ekstensif. Sebaliknya, IndoBERTweet adalah *Pre-trained Foundation Model* berbasis Transformer yang telah memiliki pemahaman semantik bahasa Indonesia yang matang. Fine-tuning LoRA hanya mengarahkan representasi melalui adaptor ber-rank rendah, di mana literatur membuktikan parameter kuncinya terfokus pada *Learning Rate* ($2 \times 10^{-4}$) dan *Rank* ($r=16, \alpha=32$).  
> Selain itu, pada **Proposal Tesis**, telah ditetapkan desain metodologi bahwa model dilatih dengan konfigurasi hiperparameter tetap (*ceteris paribus*) guna menjamin perbandingan arsitektur yang adil dan bebas dari bias pencarian parameter (*search bias*)."

### Q3: *"Apakah penerapan penyeimbangan kelas (Oversampling/SMOTE) menyebabkan kebocoran data (data leakage)?"*
> **Jawaban Anda**:  
> "Sama sekali tidak ada kebocoran data (*zero data leakage*). Seluruh teknik penyeimbangan data (ROS, RUS, SMOTE) diterapkan **hanya pada data latih (Train Set, 72%)** setelah proses *stratified split* terkunci (`seed=42`). Data uji terkunci ($n = 1.730$) dan data validasi tetap mempertahankan distribusi alami aslinya, sehingga evaluasi performa model mencerminkan kondisi dunia nyata secara murni."

### Q4: *"Apakah keunggulan IndoBERTweet-LoRA atas LSTM terbukti signifikan secara statistik?"*
> **Jawaban Anda**:  
> "Ya, sangat signifikan secara ilmiah. Berdasarkan **Uji McNemar Edwards dengan koreksi kontinuitas** untuk seluruh **$\binom{11}{2} = 55$ pasangan model** pada $N = 1.730$ data uji holdout (**47/55 pasangan signifikan** pada $\alpha = 0,05$):
> 1. **TAPT IndoBERT vs LSTM Baseline**: Menghasilkan statistik uji $\chi^2 = 51,3856$ dengan **$p\text{-value} = 7,59 \times 10^{-13}$** ($p < 0,001$). Hipotesis nol ($H_0$) ditolak mutlak.
> 2. **IndoBERT Vanilla vs LSTM Baseline**: Menghasilkan $\chi^2 = 23,6808$ dengan **$p = 1,14 \times 10^{-6}$** ($p < 0,001$).
> 3. **TAPT IndoBERT vs IndoBERT Vanilla**: Menghasilkan $\chi^2 = 8,1667$ dengan **$p = 0,0043$** ($p < 0,01$), membuktikan adaptasi domain leksikon bencana Sumatra secara nyata meningkatkan kemampuan klasifikasi model (dan TAPT signifikan mengalahkan seluruh 10 model pembanding lainnya).
> Uji kesepakatan **Cohen's Kappa ($\kappa = 0,5644$)** untuk TAPT vs LSTM Baseline mengonfirmasi derajat kesepakatan moderat di antara label prediksi **3-kelas** kedua model (`cohen_kappa_score(y_pred_A, y_pred_B)`, bukan matriks biner $2\times2$ benar/salah). Seluruh 11 model menggunakan arsip prediksi resmi yang konsisten 100% dengan bobot tersimpan maupun Tabel 4.2."

### Q5: *"Bagaimana perbandingan Train vs Test pada simulasi rasio seimbang (1:1:1) hingga ekstrem (8:1:1)?"*
> **Jawaban Anda**:  
> "Pengujian metrik ganda (Train vs Test) membuktikan bahwa pada rasio ekstrem 8:1:1:
> 1. **LSTM Baseline** mengalami *overfitting* mayoritas parah: Akurasi latih melambung ke 86,99% namun akurasi uji anjlok ke 64,68% (**Generalization Gap membengkak ke +22,31%**) dan Recall Netral lenyap ke **0,33%** (*Total Majority Collapse*).
> 2. **Keluarga IndoBERTweet-LoRA & TAPT** menunjukkan stabilitas generalisasi luar biasa dengan gap konsisten sangat sehat (**+7,08% s.d. +7,40%**) serta kebal terhadap keruntuhan minoritas (Recall Netral bertahan di kisaran 37%–56%).
> 3. Di keluarga LSTM, **ROS** terbukti menjadi penyelamat terbaik dengan F1 59,31% dan Recall Netral 36,42%."

### Q6: *"Mengapa jumlah model komparatif ada 11 model, padahal jumlah notebook ada 13?"*
> **Jawaban Anda**:  
> "Struktur 13 notebook dirancang sebagai alur kerja ilmiah yang rapi (*end-to-end reproducible pipeline*):
> - **Notebook 01**: Data Preprocessing & Rekonstruksi Teks ($n=8.648$).
> - **Notebook 02 s.d. 06 (5 Model LSTM)**: Baseline, Class Weight, ROS, RUS, dan SMOTE.
> - **Notebook 07 s.d. 12 (6 Model IndoBERTweet-LoRA)**: Baseline, Class Weight, ROS, RUS, SMOTE, serta **+1 model usulan puncak: TAPT IndoBERTweet-LoRA**.
> - **Notebook 13**: Master Synthesis, Komparasi Visual 4-Panel, dan Uji Inferensial Statistik McNemar.
> Jadi, terdapat tepat **11 varian model arsitektural unik** yang diuji secara *head-to-head* pada hold-out test set yang sama persis."
