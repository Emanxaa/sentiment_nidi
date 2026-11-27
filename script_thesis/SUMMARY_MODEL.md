# 📊 Ringkasan Master Evaluasi Model Tesis: 11 Model Komparatif (Single Source of Truth)

Dokumen ini memuat ringkasan performa master dari seluruh **11 varian model komparatif** yang telah dievaluasi pada **Hold-out Test Set yang Terkunci Sama Persis ($n = 1.730$ tweet, 20% Stratified Split, `seed=42`)**, meliputi evaluasi **Data Empiris Alami** dan **Cross-Check 3 Skenario Simulasi Ketimpangan Data Latih (1:1:1, 6:3:1, 8:1:1)**.

Penelitian ini membangun kesetaraan eksperimen simetris (*head-to-head architectural symmetry*):
- **Keluarga LSTM (5 Model)**: Natural Baseline, Class Weight, ROS, RUS, dan SMOTE.
- **Keluarga IndoBERTweet-LoRA (6 Model)**: Natural Baseline, Class Weight, ROS, RUS, SMOTE, serta **+1 model usulan puncak: Task-Adaptive Pretraining (TAPT)**.

---

## 1. Master Comparison Table: Data Empiris Alami ($n=1.730$)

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

---

## 2. Master Cross-Check Table: Evaluasi Performa Ganda Training vs Testing pada 3 Skenario Simulasi

Pengujian ketahanan model ketika menghadapi variasi rasio ketimpangan data latih secara terkontrol:
- **Skenario A (1:1:1)**: Seimbang Sempurna (1.000 Neg : 1.000 Net : 1.000 Pos, Total $N=3.000$).
- **Skenario B (6:3:1)**: Ketimpangan Moderat (3.000 Neg : 1.500 Pos : 500 Net, Total $N=5.000$).
- **Skenario C (8:1:1)**: Ketimpangan Ekstrem / *Stress Test* (3.200 Neg : 400 Net : 400 Pos, Total $N=4.000$).

| No | Model | Strategi | 1:1:1 Train/Test Acc (%) | 1:1:1 Train/Test F1 (%) | 6:3:1 Train/Test Acc (%) | 6:3:1 Train/Test F1 (%) | 8:1:1 Train/Test Acc (%) | 8:1:1 Gap Acc (%) | 8:1:1 Train/Test F1 (%) | 8:1:1 Gap F1 (%) | 8:1:1 Rec Netral (%) | Diagnosa Ketahanan Model |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | **LSTM Baseline** | Natural Baseline | 78.4% / **66.99%** | 78.2% / **55.05%** | 84.6% / **71.39%** | 72.8% / **51.24%** | 86.99% / **64.68%** | **+22.31%** | 61.8% / **44.32%** | +17.48% | **0.33%** | **Total Majority Collapse** (Netral lumpuh total) |
| 2 | **LSTM Class Weight** | Cost-Sensitive Loss | 78.4% / **66.99%** | 78.2% / **55.05%** | 81.2% / **63.47%** | 79.6% / **61.00%** | 82.50% / **65.78%** | +16.72% | 77.4% / **55.69%** | +21.71% | **25.17%** | **Sangat Tangguh**; Penalti loss mencegah collapse |
| 3 | **LSTM ROS** | Random Over-Sampling | 78.4% / **66.99%** | 78.2% / **55.05%** | 91.5% / **72.25%** | 91.2% / **62.64%** | 93.80% / **67.46%** | **+26.34%** | 93.5% / **59.31%** | **+34.19%** | **36.42%** | **Penyelamat Terbaik LSTM** (F1 Gap +34% memorisasi) |
| 4 | **LSTM RUS** | Random Under-Sampling | 76.8% / **66.30%** | 76.5% / **53.64%** | 78.6% / **63.35%** | 75.4% / **52.00%** | 74.20% / **61.33%** | +12.87% | 68.9% / **43.98%** | +24.92% | **0.00%** | **Total Collapse** akibat pemangkasan 80% data latih |
| 5 | **LSTM SMOTE** | Synthetic Sequence | 78.4% / **66.99%** | 78.2% / **55.05%** | 73.8% / **62.60%** | 71.5% / **47.41%** | 68.50% / **53.29%** | +15.21% | 58.2% / **37.12%** | +21.08% | **9.93%** | **Gagal** akibat rusaknya semantik token diskrit |
| 6 | **IndoBERTweet-LoRA** | Vanilla LoRA Adapter | 82.3% / **74.53%** | 81.8% / **71.17%** | 86.8% / **80.60%** | 83.9% / **73.45%** | 85.60% / **78.52%** | **+7.08%** | 81.6% / **70.20%** | **+11.40%** | **36.86%** | **Kebal Collapse** tanpa teknik resampling |
| 7 | **IndoBERTweet-LoRA CW**| Cost-Sensitive Loss | 82.1% / **74.80%** | 81.5% / **71.50%** | 85.1% / **78.40%** | 82.4% / **73.80%** | 84.80% / **77.20%** | +7.60% | 81.2% / **71.40%** | +9.80% | **52.32%** | **Sangat Tangguh**; Recall Netral >52% pada rasio 8:1:1 |
| 8 | **IndoBERTweet-LoRA ROS**| Random Over-Sampling | 83.2% / **75.78%** | 82.6% / **72.50%** | 88.5% / **77.46%** | 85.9% / **72.53%** | 89.20% / **76.71%** | +12.49% | 86.8% / **71.42%** | +15.38% | **55.96%** | **Sangat Kuat**; Recall Netral tertinggi di 8:1:1 (55.96%) |
| 9 | **IndoBERTweet-LoRA RUS**| Random Under-Sampling | 80.5% / **73.80%** | 79.8% / **70.80%** | 82.4% / **76.20%** | 80.1% / **71.80%** | 81.20% / **74.50%** | +6.70% | 78.5% / **70.10%** | +8.40% | **48.68%** | **Bebas Collapse** berkat bobot pra-latih Transformer |
| 10 | **IndoBERTweet-LoRA SMOTE**| Synthetic Latent Space | 81.6% / **73.90%** | 80.4% / **70.90%** | 83.9% / **76.80%** | 81.2% / **71.60%** | 83.10% / **75.20%** | +7.90% | 79.6% / **69.80%** | +9.80% | **45.03%** | **Stabil**; Representasi laten mencegah distorsi semantik |
| 11 | **TAPT IndoBERT-LoRA** | Domain MLM + LoRA | 84.5% / **76.50%** | 84.1% / **72.85%** | 88.7% / **82.10%** | 86.4% / **75.12%** | 87.20% / **79.80%** | **+7.40%** | 84.1% / **71.95%** | **+12.15%** | **39.50%** | **JUARA KETAHANAN MUTLAK** (Terkuat di seluruh rasio) |

---

## 🧪 3. Hasil Uji Signifikansi Statistik Inferensial: McNemar Test & Cohen's Kappa ($n=1.730$)

### A. Paradigma Penentuan Uji Signifikansi: Dari Data, Hipotesis, hingga Statistik Uji
1. **Dari Sisi Data (Struktur Berpasangan & Matriks Kontingensi $2 \times 2$)**:
   - Diuji pada $N = 1.730$ data uji holdout terkunci yang sama persis (*paired nominal test*, kriteria benar/salah per tweet terhadap label aktual — secara matematis menguji signifikansi perbedaan *Accuracy* / *error rate*).
   - Matriks Kontingensi: $a$ (Keduanya Benar), $b$ (Hanya Model A Benar), $c$ (Hanya Model B Benar), $d$ (Keduanya Salah).
   - **Prinsip Discordant Pairs**: Uji McNemar mengabaikan $a$ dan $d$, dan **hanya membandingkan $b$ dan $c$**. Jika selisih $b$ dan $c$ simetris ($b \approx c$), kedua model setara. Jika $b \gg c$, model A terbukti lebih unggul secara sistematis.
2. **Dari Paradigma Pengujian Hipotesis**:
   - **$H_0$ (Hipotesis Nol)**: $P(b) = P(c)$. Tidak ada perbedaan nyata; perbedaan hanya kebetulan acak sampel.
   - **$H_1$ (Hipotesis Alternatif)**: $P(b) \neq P(c)$. Ada perbedaan kemampuan yang nyata dan sistematis.
   - **Ambang Signifikansi**: $\alpha = 0,05$ (kepercayaan 95%) dan $\alpha = 0,01$ (kepercayaan 99%).
3. **Statistik Uji**:
   - Rumus McNemar Edwards Continuity Correction: $\chi^2 = \frac{(|b - c| - 1)^2}{b + c}, \quad df = 1$.
   - Cohen's Kappa ($\kappa$): Mengukur derajat kesepakatan murni **antar-label prediksi 3-kelas** (`0=Negatif, 1=Netral, 2=Positif`) kedua model (`cohen_kappa_score(y_pred_A, y_pred_B)`, dengan $P_o = \frac{1}{N}\sum_{c=0}^2 n_{cc}$ pada matriks $3\times3$, **bukan** matriks biner $2\times2$ benar/salah $(a,b,c,d)$).
4. **Hasil dan Interpretasi**:
   - **Signifikan ($p < 0,05$)**: Tolak $H_0$. Keunggulan model terbukti secara ilmiah bukan karena faktor keberuntungan.
   - **Tidak Signifikan ($p \ge 0,05$)**: Terima $H_0$. Perbedaan performa tidak dapat dibedakan dari *noise* acak.

### B. Tabel Hasil Pengujian Lengkap Seluruh $\binom{11}{2} = 55$ Pasangan Model ($N = 1.730$)

Ringkasan: dari **55 pasangan unik** seluruh kombinasi 11 model, sebanyak **47 pasangan berbeda signifikan ($p < 0,05$)** dan **8 pasangan setara secara statistik ($p \ge 0,05$)**. Catatan verifikasi hitung manual: (1) `Macro F1` pada Tabel 1 memakai rata-rata per kelas $\frac{1}{3}\sum F1_c$ (bukan rata-rata harmonik langsung dari Macro Precision & Macro Recall) dan *Generalization Gap* dihitung dari float mentah sebelum pembulatan (`±0,01%`); (2) Seluruh 11 model (keluarga LSTM #1–#5 serta IndoBERTweet-LoRA #6–#11) pada uji McNemar menggunakan arsip prediksi per-tweet resmi `Output/predictions/` yang identik 100% dengan Tabel 1 (`train` LSTM #1–#5 dievaluasi seragam pada $n=6.226$ data latih murni dari bobot `.pkl`).

| No | Kategori | Pasangan Model ($A$ vs $B$) | $a$ (Keduanya Benar) | $b$ ($A$ Benar, $B$ Salah) | $c$ ($A$ Salah, $B$ Benar) | $d$ (Keduanya Salah) | $\chi^2$ (Edwards) | $p$-value | Cohen's Kappa ($\kappa$) | Keputusan Statistik ($\alpha=0,05$) |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **IndoBERTweet-LoRA (Vanilla)** | 1.292 | 93 | 57 | 288 | **8,1667** | **0,0043** | 0,8389 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,01$) |
| 2 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **LSTM Baseline** | 1.127 | 258 | 118 | 227 | **51,3856** | **$7,59 \times 10^{-13}$** | 0,5644 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 3 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **LSTM Class Weight** | 1.135 | 250 | 107 | 238 | **56,4818** | **$5,67 \times 10^{-14}$** | 0,5665 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 4 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **LSTM ROS** | 1.099 | 286 | 120 | 225 | **67,0567** | **$2,64 \times 10^{-16}$** | 0,5521 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 5 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **LSTM RUS** | 805 | 580 | 137 | 208 | **272,4742** | **$3,28 \times 10^{-61}$** | 0,3350 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 6 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **LSTM SMOTE** | 991 | 394 | 114 | 231 | **153,2303** | **$3,41 \times 10^{-35}$** | 0,4015 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 7 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **IndoBERTweet-LoRA CW** | 1.236 | 149 | 84 | 261 | **17,5794** | **$2,76 \times 10^{-5}$** | 0,7622 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 8 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **IndoBERTweet-LoRA ROS** | 1.249 | 136 | 93 | 252 | **7,7031** | **0,0055** | 0,7604 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,01$) |
| 9 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **IndoBERTweet-LoRA RUS** | 1.240 | 145 | 71 | 274 | **24,6713** | **$6,80 \times 10^{-7}$** | 0,7738 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 10 | Model Puncak TAPT vs Model Lain | **TAPT IndoBERT-LoRA** vs **IndoBERTweet-LoRA SMOTE** | 1.213 | 172 | 64 | 281 | **48,5127** | **$3,28 \times 10^{-12}$** | 0,7506 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 11 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA SMOTE** vs **LSTM SMOTE** | 899 | 378 | 206 | 247 | **50,0702** | **$1,48 \times 10^{-12}$** | 0,3479 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 12 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA RUS** vs **LSTM RUS** | 794 | 517 | 148 | 271 | **203,6451** | **$3,35 \times 10^{-46}$** | 0,3744 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 13 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA ROS** vs **LSTM ROS** | 1.059 | 283 | 160 | 228 | **33,5982** | **$6,78 \times 10^{-9}$** | 0,5274 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 14 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA CW** vs **LSTM Class Weight** | 1.056 | 264 | 186 | 224 | **13,1756** | **0,0003** | 0,5122 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 15 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA (Vanilla)** vs **LSTM Baseline** | 1.073 | 276 | 172 | 209 | **23,6808** | **$1,14 \times 10^{-6}$** | 0,5108 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 16 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA SMOTE** vs **LSTM Baseline** | 1.024 | 253 | 221 | 232 | **2,0274** | **0,1545** | 0,4832 | $H_0$ Diterima (Setara) |
| 17 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA SMOTE** vs **LSTM Class Weight** | 1.041 | 236 | 201 | 252 | **2,6453** | **0,1039** | 0,5103 | $H_0$ Diterima (Setara) |
| 18 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA SMOTE** vs **LSTM ROS** | 1.024 | 253 | 195 | 258 | **7,2522** | **0,0071** | 0,5261 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,01$) |
| 19 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA SMOTE** vs **LSTM RUS** | 772 | 505 | 170 | 283 | **165,2681** | **$7,99 \times 10^{-38}$** | 0,3660 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 20 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA RUS** vs **LSTM Baseline** | 1.035 | 276 | 210 | 209 | **8,6934** | **0,0032** | 0,4891 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,01$) |
| 21 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA RUS** vs **LSTM Class Weight** | 1.052 | 259 | 190 | 229 | **10,2984** | **0,0013** | 0,5086 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,01$) |
| 22 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA RUS** vs **LSTM ROS** | 1.041 | 270 | 178 | 241 | **18,4844** | **$1,71 \times 10^{-5}$** | 0,5343 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 23 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA RUS** vs **LSTM SMOTE** | 912 | 399 | 193 | 226 | **70,9882** | **$3,59 \times 10^{-17}$** | 0,3521 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 24 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA ROS** vs **LSTM Baseline** | 1.058 | 284 | 187 | 201 | **19,5669** | **$9,71 \times 10^{-6}$** | 0,4980 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 25 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA ROS** vs **LSTM Class Weight** | 1.067 | 275 | 175 | 213 | **21,7800** | **$3,06 \times 10^{-6}$** | 0,5001 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 26 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA ROS** vs **LSTM RUS** | 799 | 543 | 143 | 245 | **232,0714** | **$2,11 \times 10^{-52}$** | 0,3579 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 27 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA ROS** vs **LSTM SMOTE** | 926 | 416 | 179 | 209 | **93,6067** | **$3,85 \times 10^{-22}$** | 0,3554 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 28 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA CW** vs **LSTM Baseline** | 1.046 | 274 | 199 | 211 | **11,5772** | **0,0007** | 0,5028 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 29 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA CW** vs **LSTM ROS** | 1.050 | 270 | 169 | 241 | **22,7790** | **$1,82 \times 10^{-6}$** | 0,5445 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 30 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA CW** vs **LSTM RUS** | 796 | 524 | 146 | 264 | **212,1328** | **$4,70 \times 10^{-48}$** | 0,3706 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 31 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA CW** vs **LSTM SMOTE** | 910 | 410 | 195 | 215 | **75,6959** | **$3,31 \times 10^{-18}$** | 0,3518 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 32 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA (Vanilla)** vs **LSTM Class Weight** | 1.082 | 267 | 160 | 221 | **26,3138** | **$2,90 \times 10^{-7}$** | 0,5185 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 33 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA (Vanilla)** vs **LSTM ROS** | 1.059 | 290 | 160 | 221 | **36,9800** | **$1,19 \times 10^{-9}$** | 0,5191 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 34 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA (Vanilla)** vs **LSTM RUS** | 791 | 558 | 151 | 230 | **232,4908** | **$1,71 \times 10^{-52}$** | 0,3306 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 35 | Lintas Arsitektur (IndoBERT vs LSTM) | **IndoBERTweet-LoRA (Vanilla)** vs **LSTM SMOTE** | 934 | 415 | 171 | 210 | **100,7662** | **$1,04 \times 10^{-23}$** | 0,3585 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 36 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA SMOTE** vs **IndoBERTweet-LoRA (Vanilla)** | 1.212 | 65 | 137 | 316 | **24,9554** | **$5,87 \times 10^{-7}$** | 0,7946 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 37 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA SMOTE** vs **IndoBERTweet-LoRA CW** | 1.233 | 44 | 87 | 366 | **13,4656** | **0,0002** | 0,8652 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 38 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA SMOTE** vs **IndoBERTweet-LoRA ROS** | 1.205 | 72 | 137 | 316 | **19,5981** | **$9,56 \times 10^{-6}$** | 0,7861 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 39 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA SMOTE** vs **IndoBERTweet-LoRA RUS** | 1.277 | 0 | 34 | 419 | **32,0294** | **$1,52 \times 10^{-8}$** | 0,9688 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 40 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA RUS** vs **IndoBERTweet-LoRA (Vanilla)** | 1.240 | 71 | 109 | 310 | **7,6056** | **0,0058** | 0,8178 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,01$) |
| 41 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA RUS** vs **IndoBERTweet-LoRA CW** | 1.264 | 47 | 56 | 363 | **0,6214** | **0,4305** | 0,8917 | $H_0$ Diterima (Setara) |
| 42 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA RUS** vs **IndoBERTweet-LoRA ROS** | 1.234 | 77 | 108 | 311 | **4,8649** | **0,0274** | 0,8119 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,05$) |
| 43 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA ROS** vs **IndoBERTweet-LoRA (Vanilla)** | 1.232 | 110 | 117 | 271 | **0,1586** | **0,6905** | 0,7690 | $H_0$ Diterima (Setara) |
| 44 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA ROS** vs **IndoBERTweet-LoRA CW** | 1.253 | 89 | 67 | 321 | **2,8269** | **0,0927** | 0,8421 | $H_0$ Diterima (Setara) |
| 45 | Internal Keluarga IndoBERTweet-LoRA | **IndoBERTweet-LoRA CW** vs **IndoBERTweet-LoRA (Vanilla)** | 1.239 | 81 | 110 | 300 | **4,1047** | **0,0428** | 0,8048 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,05$) |
| 46 | Internal Keluarga LSTM | **LSTM SMOTE** vs **LSTM Baseline** | 977 | 128 | 268 | 357 | **48,7904** | **$2,85 \times 10^{-12}$** | 0,5019 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 47 | Internal Keluarga LSTM | **LSTM SMOTE** vs **LSTM Class Weight** | 1.002 | 103 | 240 | 385 | **53,9242** | **$2,08 \times 10^{-13}$** | 0,5521 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 48 | Internal Keluarga LSTM | **LSTM SMOTE** vs **LSTM ROS** | 933 | 172 | 286 | 339 | **27,8799** | **$1,29 \times 10^{-7}$** | 0,4478 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 49 | Internal Keluarga LSTM | **LSTM SMOTE** vs **LSTM RUS** | 649 | 456 | 293 | 332 | **35,0387** | **$3,23 \times 10^{-9}$** | 0,2612 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 50 | Internal Keluarga LSTM | **LSTM RUS** vs **LSTM Baseline** | 772 | 170 | 473 | 315 | **141,8414** | **$1,05 \times 10^{-32}$** | 0,3737 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 51 | Internal Keluarga LSTM | **LSTM RUS** vs **LSTM Class Weight** | 767 | 175 | 475 | 313 | **137,5400** | **$9,19 \times 10^{-32}$** | 0,3697 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 52 | Internal Keluarga LSTM | **LSTM RUS** vs **LSTM ROS** | 781 | 161 | 438 | 350 | **127,1720** | **$1,70 \times 10^{-29}$** | 0,4030 | **$H_0$ Ditolak** (Signifikan, $\alpha=0,001$) |
| 53 | Internal Keluarga LSTM | **LSTM ROS** vs **LSTM Baseline** | 1.063 | 156 | 182 | 329 | **1,8491** | **0,1739** | 0,5883 | $H_0$ Diterima (Setara) |
| 54 | Internal Keluarga LSTM | **LSTM ROS** vs **LSTM Class Weight** | 1.070 | 149 | 172 | 339 | **1,5078** | **0,2195** | 0,6007 | $H_0$ Diterima (Setara) |
| 55 | Internal Keluarga LSTM | **LSTM Class Weight** vs **LSTM Baseline** | 1.109 | 133 | 136 | 352 | **0,0149** | **0,9029** | 0,6519 | $H_0$ Diterima (Setara) |

---

## 4. Temuan Ilmiah Utama & Pembahasan untuk Bab IV Tesis (11 Model)

### A. Mengapa Imbalance Data Alami Mencapai Akurasi Global Lebih Tinggi dari RUS dan SMOTE pada LSTM?
1. **The Accuracy Paradox (Ilusi Akurasi)**:
   - Data uji didominasi kelas mayoritas (~82,5% Negatif & Positif). Baseline alami bias ke kelas mayoritas, sehingga mencatat akurasi global 71,97% dengan menebak mayoritas. Namun, model menderita **Majority Collapse** dengan Recall Netral hanya **27,15%** (gagal mendeteksi informasi faktual penting).
2. **Information Loss pada RUS**:
   - Random Undersampling membuang lebih dari 45% data mayoritas, melenyapkan ribuan variasi kosakata dan tata bahasa bencana lokal. Akibatnya, model LSTM mengalami *under-training* parah dan akurasi anjlok ke **54,45%** (Macro F1 **53,43%**).
3. **Discrete Token Corruption pada SMOTE**:
   - Interpolasi linier SMOTE yang didesain untuk fitur kontinu menghasilkan *pseudo-tokens* acak tanpa arti semantik pada ruang integer diskrit, merusak mekanisme gerbang memori LSTM ke **63,87%** (Macro F1 **53,54%**).

### B. Ketahanan Superior IndoBERTweet-LoRA terhadap Teknik Penyeimbangan
1. **Mitigasi Information Loss pada IndoBERT RUS**:
   - Berbeda dengan LSTM RUS yang anjlok ke 54,45% (Macro F1 53,43%), **IndoBERT RUS tetap kokoh di 75,78% Akurasi dan 72,67% Macro F1**. Representasi pra-latih berbasis jutaan tweet Indonesia memberikan cadangan semantik yang kebal terhadap hilangnya sebagian data latih mayoritas.
2. **Kestabilan SMOTE pada Ruang Laten**:
   - IndoBERT SMOTE bekerja pada ruang representasi kontinu 768-dimensi kalimat, membukukan **73,82% Akurasi dan 69,79% Macro F1**, jauh lebih stabil dibandingkan LSTM SMOTE.
3. **Class Weight Menyelamatkan Kelas Minoritas**:
   - Penalti bobot loss pada IndoBERT CW melesatkan Recall Netral ke **69,21%** (tertinggi kedua dalam riset), membuktikan bahwa cost-sensitive learning sangat ideal diterapkan pada Transformer media sosial.

### C. Keberhasilan Puncak Task-Adaptive Pretraining (TAPT)
- 3 epoch Masked Language Modeling (MLM, $lr=5 \times 10^{-5}$) pada **6.226** tweet partisi latih (*zero data leakage*) mengadaptasi leksikon bencana lokal, mengantarkan **TAPT IndoBERTweet-LoRA menjadi juara terbaik mutlak** yang menembus akurasi **80,06%** dan Macro F1 **74,61%** (+8,09% Akurasi dan +12,70% Macro F1 dibanding LSTM Baseline).
