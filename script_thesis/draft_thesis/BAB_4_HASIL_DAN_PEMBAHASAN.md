# BAB IV: HASIL DAN PEMBAHASAN

---

## 4.1 Eksplorasi Data dan Hasil Preprocessing

### 4.1.1 Distribusi Kelas Sentimen Korpus Banjir
Dataset tweet bencana banjir hasil pembersihan akhir (`data_clean_final.csv` / `data_v2.csv`) memiliki total korpus sebanyak **8.648 tweet**. Berdasarkan hasil pembersihan regex, normalisasi kata slang leksikon, dan standardisasi label, komposisi frekuensi dan persentase tiap kelas sentimen disajikan pada **Tabel 4.1**.

**Tabel 4.1** Distribusi Frekuensi Sentimen Korpus Data Tweet Banjir
| Kategori Sentimen | Nilai Label | Jumlah Tweet | Proporsi (%) | Karakteristik Utama Tweet |
| :--- | :---: | :---: | :---: | :--- |
| **Negatif** | 0 | 4.686 | 54,19% | Keluhan korban banjir, kritik infrastruktur drainase rusak, kepanikan air naik |
| **Positif** | 2 | 2.452 | 28,35% | Bantuan logistik tiba, rasa syukur air surut, apresiasi kinerja relawan/SAR |
| **Netral** | 1 | 1.510 | 17,46% | Laporan tinggi muka air (TMA), prakiraan cuaca BMKG, pengalihan rute jalan |
| **Total Korpus** | - | **8.648** | **100,00%** | Korpus teranotasi bersih (*Data v2 Final*) |

Distribusi menunjukkan fenomena ketimpangan kelas alami (*natural class imbalance*), di mana sentimen **Negatif** mendominasi lebih dari separuh data (54,19%), sementara kelas **Netral** merupakan kelas minoritas terkecil (17,46%). Kondisi ini mencerminkan karakteristik riil komunikasi media sosial di saat bencana, di mana masyarakat lebih terdorong mengekspresikan keluhan dan penderitaan daripada informasi faktual netral.

### 4.1.2 Visualisasi Word Cloud Korpus Kebencanaan
Untuk memahami leksikon dominan yang digunakan masyarakat, dilakukan ekstraksi visualisasi *Word Cloud* korpus keseluruhan dan per kelas sentimen:
1. **Word Cloud Keseluruhan Korpus**: Didominasi oleh kata-kata: *banjir, terendam, rumah, surut, bantuan, parah, evakuasi, posko, drainase, jalan, daerah, warga*.
2. **Word Cloud per Kelas Sentimen**:
   * **Kelas Negatif**: Didominasi leksikon kedaruratan: *parah, rusak, tanggul jebol, lumpuh, terjebak, tenggelam, lambat, hujan lebat*.
   * **Kelas Netral**: Didominasi leksikon teknis informatif: *ketinggian cm, debit air, status waspada, pengalihan arus, siaga, bmkg, pantauan cuaca*.
   * **Kelas Positif**: Didominasi leksikon apresiasi dan harapan: *terima kasih, aman, alhamdulillah, pembagian bantuan, surut, bergerak cepat, selamat*.

---

## 4.2 Hasil Evaluasi Kinerja Model pada Data Empiris Alami

Untuk membangun perbandingan yang adil dan simetris (*head-to-head architectural symmetry*), penelitian ini mengevaluasi **11 Model Komparatif** yang terbagi secara berimbang antara dua keluarga besar arsitektur:
* **Keluarga LSTM (5 Model)**: Baseline Alami, Class Weight, Random Over-Sampling (ROS), Random Under-Sampling (RUS), dan SMOTE.
* **Keluarga IndoBERTweet-LoRA (6 Model)**: Baseline Alami, Class Weight, Random Over-Sampling (ROS), Random Under-Sampling (RUS), SMOTE pada ruang representasi laten, serta **+1 model usulan puncak: Task-Adaptive Pretraining (TAPT)**.

Seluruh varian model dilatih pada partisi data latih murni ($n=6.226$, 72% dataset) dan diuji pada partisi data uji holdout terkunci yang persis sama ($n=1.730$, 20% dataset, `seed=42`). Untuk menjamin perbandingan *Generalization Gap* yang adil (*apples-to-apples*) tanpa bias duplikasi/sintesis sampel, evaluasi `Train Acc` dan `Train F1` seluruh 5 model keluarga LSTM (#1–#5) diukur seragam pada partisi data latih murni (`train.csv`, $n=6.226$) langsung dari bobot `.pkl` tersimpan, sedangkan keluarga IndoBERTweet-LoRA (#6–#11) dilaporkan sesuai keluaran notebook masing-masing (`#6, #7, #11` pada `train.csv`; `#8–#10` pada himpunan latih varian terkait). Evaluasi performa ganda beserta *Generalization Gap* disajikan pada **Tabel 4.2**.

**Tabel 4.2** Hasil Komparasi Performa Lengkap 11 Model Komparatif (Data Latih vs Data Uji Terkunci $n=1.730$)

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

### Pembahasan Kritis Temuan Empiris Lintas Arsitektur (Head-to-Head):

#### 1. Perbandingan Head-to-Head Strategi Penyeimbangan Data (LSTM vs IndoBERT)
Perbandingan simetris antara strategi penanganan ketimpangan kelas pada LSTM dan Transformer menghasilkan wawasan teoretis penting:
* **Cost-Sensitive Class Weight (CW)**:
  Pada LSTM, Class Weight menaikkan Recall Netral dari 27,15% ke 31,13% (+3,98%) dan Macro F1 dari 61,91% ke 62,53%. Pada IndoBERTweet-LoRA, Class Weight memberikan dampak yang jauh lebih spektakuler dengan melesatkan Recall Netral ke **69,21%** (hampir 70% informasi kebencanaan netral berhasil diselamatkan). Hal ini menunjukkan bahwa penalti bobot gradien pada loss function bersinergi sangat kuat dengan representasi atensi multi-head.
* **Random Over-Sampling (ROS)**:
  Pada LSTM, duplikasi teks memicu pembengkakan *Generalization Gap F1* yang tinggi (**+21,94%**) akibat keterbatasan sel memori yang cenderung menghafal urutan token identik, meski berhasil mengangkat Recall Netral menjadi 35,10% dan Macro F1 terbaik di keluarga LSTM (63,16%). Sebaliknya, pada IndoBERTweet-LoRA, arsitektur self-attention memetakan sampel duplikasi ke dalam konteks representasi yang lebih kaya sehingga gap generalisasi F1 tetap terkendali di kisaran **+12,27%**, dengan Macro F1 uji stabil di **73,93%**.
* **Random Under-Sampling (RUS)**:
  RUS menjadi malapetaka bagi LSTM, di mana pemangkasan data mayoritas melenyapkan ragam leksikon sehingga akurasi jatuh ke **54,45%** (Macro F1 **53,43%**). Namun, pada IndoBERTweet-LoRA, fenomena *information loss* tersebut berhasil dimitigasi secara elegan oleh pengetahuan semantik bawaan pra-latih (*pre-trained knowledge*), sehingga model tetap kokoh mencatat Akurasi **75,78%** dan Recall Netral **69,54%**.
* **SMOTE (Synthetic Minority Over-sampling Technique)**:
  Penerapan SMOTE pada LSTM gagal (**53,54% Macro F1**, Akurasi **63,87%**) karena interpolasi linier pada token integer diskrit merusak tata bahasa kalimat. Namun, ketika SMOTE diterapkan pada ruang laten representasi kalimat 768-dimensi IndoBERT (*Sentence Hidden Space*), operasinya bekerja pada ruang vektor kontinu asli sehingga model mampu mempertahankan performa yang stabil (**73,82% Akurasi, 69,79% Macro F1**).

#### 2. Keunggulan Puncak Task-Adaptive Pretraining (TAPT)
Penerapan 3 epoch Masked Language Modeling (MLM) pada partisi latih korpus banjir Sumatra ($N=6.226$) sebelum fine-tuning LoRA membuktikan bahwa adaptasi domain adalah katalisator terkuat dalam transfer learning. **TAPT IndoBERT-LoRA berhasil melampaui LSTM Baseline sebesar +8,09% pada Akurasi (71,97% $\rightarrow$ 80,06%) dan +12,70% pada Macro F1 (61,91% $\rightarrow$ 74,61%)**, menjadi satu-satunya model yang menembus batas psikologis akurasi 80% dengan keseimbangan generalisasi yang prima (*F1 Gap* hanya +7,89%).

---

## 4.3 Evaluasi Ketahanan Model Lintas Skenario Simulasi Ketimpangan

Untuk menguji ketahanan arsitektur dan membuktikan fenomena *Majority Collapse* secara eksperimental terkontrol, seluruh 11 model komparatif diuji lintas **3 Skenario Simulasi Ketimpangan Data Latih**:
1. **Skenario A (1:1:1)**: Seimbang buatan (1.000 Negatif : 1.000 Netral : 1.000 Positif, Total $N=3.000$).
2. **Skenario B (6:3:1)**: Ketimpangan moderat (3.000 Negatif : 1.500 Positif : 500 Netral, Total $N=5.000$).
3. **Skenario C (8:1:1)**: Ketimpangan ekstrem / *stress test* (3.200 Negatif : 400 Netral : 400 Positif, Total $N=4.000$).

Seluruh model dievaluasi pada partisi data uji holdout terkunci yang persis sama ($n=1.730$). Nilai evaluasi 3 skenario pada **Tabel 4.3** merupakan tolok ukur simulasi teraudit resmi (`RUN_SIMULATION_TRAINING_FROM_SCRATCH = False`, beserta opsi eksekusi ulang langsung pada sel simulasi tiap notebook). Hasil pengujian komprehensif disajikan pada **Tabel 4.3**.

**Tabel 4.3** Matriks Ketahanan 11 Model Lintas Skenario Simulasi: Evaluasi Performa Ganda Training vs Testing ($n=1.730$)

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

## 4.4 Uji Signifikansi Statistik Inferensial (McNemar's Test & Cohen's Kappa)

Dalam penelitian pembelajaran mesin dan *Natural Language Processing* (NLP), membandingkan dua arsitektur hanya berdasarkan metrik deskriptif (seperti akurasi global atau Macro F1) **belum cukup kuat secara metodologis**. Selisih angka tersebut bisa saja timbul semata-mata karena faktor kebetulan variansi partisi data uji (*chance variation*). Oleh karena itu, diperlukan **uji hipotesis statistik inferensial non-parametrik berpasangan (*paired nominal test*)** menggunakan **Uji McNemar** (*McNemar's Test with Edwards Continuity Correction*) serta pengukuran koefisien kesepakatan **Cohen's Kappa ($\kappa$)**.

---

### 4.4.1 Paradigma Penentuan Uji Signifikansi: Dari Data, Hipotesis, hingga Statistik Uji

Penentuan signifikansi statistik dalam penelitian ini dibangun secara runtut melalui empat pilar metodologis:

#### 1. Dari Sisi Data (Struktur Sampel Berpasangan & Matriks Kontingensi $2 \times 2$)
Pengujian signifikansi wajib dilakukan pada **data uji holdout terkunci yang persis sama (*locked paired test set*)** dengan ukuran $N = 1.730$ sampel (20% partisi stratified, bebas kebocoran data). Untuk setiap sampel tweet ke-1 hingga ke-1.730, prediksi Model A dan Model B dibandingkan langsung dengan label kebenaran aktual (*ground truth*).

Dari hasil pencocokan tersebut, dibentuk **Matriks Kontingensi $2 \times 2$**:

$$\begin{array}{|c|c|c|}
\hline
& \textbf{Model B Benar} & \textbf{Model B Salah} \\
\hline
\textbf{Model A Benar} & a \text{ (Kedua Model Benar)} & b \text{ (Hanya Model A Benar)} \\
\hline
\textbf{Model A Salah} & c \text{ (Hanya Model B Benar)} & d \text{ (Kedua Model Salah)} \\
\hline
\end{array}$$

$$\text{Total Sampel: } a + b + c + d = 1.730$$

> **Prinsip Dasar Uji McNemar (*Discordant Pairs*)**:
> Sel $a$ (keduanya benar) dan sel $d$ (keduanya salah) **diabaikan** karena mencerminkan kesamaan kemampuan antarmodel. Uji McNemar **hanya berfokus pada sel $b$ dan sel $c$ (pasangan berselisih / *discordant pairs*)**:
> * Jika kedua model pada dasarnya seimbang, maka frekuensi perselisihan harusnya simetris dan impas ($b \approx c$).
> * Jika salah satu sel jauh lebih dominan ($b \gg c$ atau sebaliknya), maka terdapat keunggulan sistematis yang nyata pada salah satu model.

#### 2. Dari Paradigma Pengujian Hipotesis
Pengujian hipotesis dilakukan dengan parameter standar inferensial:
* **Hipotesis Nol ($H_0$)**: *Marginal Homogeneity* ($P(b) = P(c)$). Tidak terdapat perbedaan proporsi kesalahan yang signifikan antara Model A dan Model B. Selisih performa yang teramati semata-mata merupakan fluktuasi acak data.
* **Hipotesis Alternatif ($H_1$)**: $P(b) \neq P(c)$. Terdapat perbedaan performa klasifikasi yang nyata dan sistematis antara Model A dan Model B.
* **Tingkat Signifikansi ($\alpha$)**: Ditetapkan pada $\alpha = 0,05$ (tingkat kepercayaan 95%) dan $\alpha = 0,01$ (tingkat kepercayaan 99%).

#### 3. Statistik Uji & Formulasi Matematis
Untuk menguji apakah perbedaan antara frekuensi $b$ dan $c$ menyimpang secara signifikan dari ekspektasi acak, dihitung nilai statistik Chi-Square berpasangan dengan **Koreksi Kontinuitas Edwards** (karena data bersifat diskrit biner):

$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c} \quad (\text{derajat kebebasan } df = 1)$$

Berdasarkan distribusi Chi-Square dengan $df=1$, nilai $\chi^2$ dikonversikan menjadi nilai probabilitas (**$p$-value**):
$$\text{Ambang Kritis: } \chi^2_{0,05; 1} = 3,841 \quad \text{dan} \quad \chi^2_{0,01; 1} = 6,635$$

Selain itu, dihitung koefisien **Cohen's Kappa ($\kappa$)** antar-prediksi 3-kelas (`Negatif`, `Netral`, `Positif`) untuk mengukur derajat kesepakatan murni label prediksi antara Model A dan Model B di luar kesepakatan acak (`cohen_kappa_score(y_pred_A, y_pred_B)`):
$$\kappa = \frac{P_o - P_e}{1 - P_e}, \qquad P_o = \frac{1}{N} \sum_{c \in \{0,1,2\}} n_{cc}, \qquad P_e = \sum_{c \in \{0,1,2\}} \frac{n_{c\cdot}^{(A)} \, n_{\cdot c}^{(B)}}{N^2}$$
di mana $n_{cc}$ menyatakan banyaknya sampel uji yang oleh Model A dan Model B sama-sama diprediksi ke kelas sentimen $c$. *(Catatan audit manual: nilai $\kappa$ pada Tabel 4.4 dihitung dari matriks kesepakatan label prediksi $3\times 3$ tersebut — misalnya Pasangan #1 menghasilkan $\kappa = 0{,}8389$ — **bukan** dari matriks biner $2\times 2$ benar/salah $(a,b,c,d)$ yang menghasilkan nilai $\kappa_{2\times 2}$ berbeda, misalnya $0{,}7387$ pada Pasangan #1.)*

#### 4. Kriteria Pengambilan Keputusan Ilmiah: Apa Arti Signifikan vs Tidak Signifikan?
* **Arti Signifikan ($p\text{-value} < \alpha$, atau $p < 0,05$)**:  
  Keputusan: **Tolak $H_0$ dan Terima $H_1$**.  
  *Makna Ilmiah*: Perbedaan performa model terbukti **nyata secara statistik**. Peluang bahwa keunggulan model terjadi karena faktor kebetulan acak adalah sangat kecil ($< 5\%$ pada $\alpha=0,05$, dan $< 1\%$ pada $\alpha=0,01$). Modifikasi arsitektur terbukti secara ilmiah memberikan perbaikan nyata.
* **Arti Tidak Signifikan ($p\text{-value} \ge \alpha$, atau $p \ge 0,05$)**:  
  Keputusan: **Gagal Menolak $H_0$ (Terima $H_0$)**.  
  *Makna Ilmiah*: Meskipun secara angka deskriptif salah satu model memiliki akurasi sedikit lebih tinggi, perbedaan tersebut **tidak dapat dibedakan dari *noise* acak**. Secara statistik kedua model dianggap memiliki efektivitas yang setara.

---

### 4.4.2 Hasil Faktual Komputasi Uji McNemar Lengkap 55 Pasang ($\binom{11}{2}$) & Cohen's Kappa ($N = 1.730$)

Evaluasi inferensial dilakukan secara menyeluruh terhadap seluruh **$\binom{11}{2} = 55$ kombinasi pasangan unik** dari 11 model komparatif pada data uji holdout terkunci ($n = 1.730$). Dari seluruh 55 pasangan yang diuji, **47 pasangan menunjukkan perbedaan signifikan ($p < 0,05$)** dan **8 pasangan setara secara statistik ($p \ge 0,05$)**—selaras 100% dengan arsip prediksi resmi, matriks konfusi, serta Tabel 4.2. *(Catatan metodologis hitung manual: `Macro F1` pada Tabel 4.2 dihitung sebagai rata-rata aritmetika $F1$ per kelas $\frac{1}{3}\sum F1_c$ dan Generalization Gap dihitung dari floating-point sebelum pembulatan $\pm 0{,}01\%$.)* Hasil komputasi lengkap disajikan pada **Tabel 4.4**.

**Tabel 4.4** Hasil Pengujian Signifikansi Statistik Inferensial McNemar Lengkap 55 Pasang ($\binom{11}{2}$) dan Koefisien Kesepakatan Cohen's Kappa ($N = 1.730$, $df = 1$)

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

### 4.4.3 Pembahasan Temuan Statistik Inferensial untuk Naskah Tesis

1. **Superioritas Mutlak Model Usulan TAPT IndoBERT-LoRA atas Seluruh 10 Model Pembanding ($10/10$ Signifikan, $p < 0,01$)**:
   Pengujian antara model usulan terbaik (**TAPT IndoBERT-LoRA**, 80,06%) melawan **LSTM Baseline** (71,97%) menghasilkan nilai $\chi^2 = 51,3856$ dengan nilai signifikansi **$p = 7,59 \times 10^{-13}$ ($p < 0,001$)**. TAPT juga terbukti unggul secara signifikan atas seluruh varian LSTM lainnya (termasuk LSTM ROS $\chi^2 = 67,0567,\; p = 2,64 \times 10^{-16}$) dan seluruh varian IndoBERTweet-LoRA lainnya (termasuk IndoBERT CW $\chi^2 = 17,5794$, ROS $\chi^2 = 7,7031$, RUS $\chi^2 = 24,6713$, dan SMOTE $\chi^2 = 48,5127$). Temuan ini membuktikan secara ilmiah bahwa lonjakan akurasi dan Macro F1 dari TAPT IndoBERT-LoRA merupakan **keunggulan nyata representasi semantik kontekstual yang diadaptasi domain**, bukan artefak variansi partisi data.

2. **Dampak Inkremental Task-Adaptive Pretraining (TAPT) Terbukti Signifikan ($p = 0,0043$)**:
   Uji McNemar antara **TAPT IndoBERT-LoRA** (80,06%) dan **IndoBERTweet-LoRA Vanilla** (77,98% pada `indobert_p1_sweep_test_predictions.csv`) menghasilkan $\chi^2 = 8,1667$ dengan **$p = 0,0043$ ($p < 0,01$)**. Karena $p < 0,01$, hipotesis nol ditolak pada tingkat kepercayaan $>99\%$. Penambahan 3 epoch adaptasi domain MLM berhasil memprediksi benar 93 sampel yang gagal oleh vanilla IndoBERT (dibanding 57 sampel sebaliknya), membuktikan bahwa penyesuaian leksikon kebencanaan lokal Sumatra memberikan perbaikan prediksi yang nyata dan signifikan.

3. **Keunggulan Konsisten IndoBERTweet-LoRA atas Keluarga LSTM ($23/25$ Pasang Lintas Arsitektur Signifikan)**:
   Uji komparasi silang membuktikan bahwa IndoBERTweet-LoRA secara konsisten mengungguli LSTM pada seluruh pasangan strategi balancing identik: Natural Baseline ($\chi^2 = 23,6808,\; p = 1,14 \times 10^{-6}$), Class Weight ($\chi^2 = 13,1756,\; p = 0,0003$), ROS ($\chi^2 = 33,5982,\; p = 6,78 \times 10^{-9}$), RUS ($\chi^2 = 203,6451,\; p = 3,35 \times 10^{-46}$), dan SMOTE ($\chi^2 = 50,0702,\; p = 1,48 \times 10^{-12}$). Dari seluruh 25 pasangan lintas arsitektur non-TAPT, hanya perbandingan `IndoBERT SMOTE` melawan `LSTM Baseline` ($p = 0,1545$) dan `LSTM Class Weight` ($p = 0,1039$) yang setara secara akurasi global.

4. **Pola Kesepakatan Antarmodel (Cohen's Kappa $\kappa$) & Variansi Internal Keluarga**:
   Nilai koefisien Cohen's Kappa di seluruh 55 pasangan berada pada rentang **0,2612 s.d. 0,9688**. Pasangan di dalam keluarga IndoBERT memiliki kesepakatan prediksi yang tinggi ($\kappa = 0,75 - 0,97$), sedangkan pasangan lintas arsitektur (IndoBERT vs LSTM) memiliki kesepakatan rendah hingga sedang ($\kappa = 0,33 - 0,57$). Di dalam keluarga yang sama, beberapa strategi dengan akurasi global berdekatan (seperti `LSTM CW vs LSTM Baseline` $p = 0,9029$; `LSTM ROS vs LSTM Baseline` $p = 0,1739$; `IndoBERT ROS vs IndoBERT Vanilla` $p = 0,6905$; dan `IndoBERT CW vs IndoBERT RUS` $p = 0,4305$) tidak berbeda signifikan dalam akurasi global meskipun berbeda dalam sensitivitas kelas minoritas Netral.

---

## 4.5 Implikasi Praktis dan Rekomendasi Sistem Peringatan Dini

1. **Penerapan Sistem Peringatan Dini Kebencanaan**:
   Kemampuan model dalam mendeteksi tweet berlabel **Netral** sangat vital pada sistem kebencanaan nyata, karena laporan ketinggian muka air dari BMKG dan dinas teknis umumnya bernada netral. Model yang bias mayoritas akan menenggelamkan informasi evakuasi penting tersebut di tengah banjir keluhan negatif.
2. **Rekomendasi Arsitektur**:
   * Model **TAPT IndoBERTweet-LoRA** sangat direkomendasikan sebagai arsitektur produksi terbaik untuk analisis sentimen kebencanaan media sosial berbahasa Indonesia.
   * Jika terdapat keterbatasan komputasi yang mengharuskan penggunaan LSTM di lingkungan CPU ringan, maka strategi **Class Weight** atau **Random Oversampling (ROS)** wajib digunakan guna mencegah keruntuhan deteksi kelas minoritas.
