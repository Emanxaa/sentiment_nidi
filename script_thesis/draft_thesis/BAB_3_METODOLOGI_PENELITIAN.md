# BAB III: METODOLOGI PENELITIAN

---

## 3.1 Desain Penelitian dan Alur Kerja Sistem

Penelitian ini menggunakan pendekatan eksperimental kuantitatif berbasis pembelajaran mendalam (*deep learning*) dan pengolahan bahasa alami (*Natural Language Processing* / NLP). Fokus utama penelitian adalah mengevaluasi kinerja dan ketahanan arsitektur *Recurrent Neural Network* (LSTM) dan model berbasis Transformer (*IndoBERTweet*) yang diadaptasi menggunakan *Low-Rank Adaptation* (LoRA) dalam melakukan klasifikasi sentimen 3-kelas (Negatif, Netral, Positif) pada tweet kebencanaan banjir di Indonesia.

Alur komprehensif penelitian terbagi dalam empat tahapan utama:
1. **Pengadaan dan Pembersihan Data (Preprocessing Modular)**: Pembersihan regex komprehensif, normalisasi leksikon kata gaul/slang, dan standardisasi label sentimen.
2. **Partisi Data Bebas Kebocoran (*Zero Data Leakage*)**: Pembagian partisi data train, validation, dan test set dengan kunci acak terkunci `seed=42`.
3. **Pembentukan 3 Skenario Simulasi Ketimpangan Data Latih**: Pembangunan skenario Seimbang (1:1:1), Moderat (6:3:1), dan Ekstrem (8:1:1) dari partisi data latih murni.
4. **Eksperimen Pemodelan, Tuning, Adaptasi Domain, & Uji Signifikansi**: Pelatihan 5 varian LSTM (Baseline/Imbalance, Class Weighting, ROS, RUS, SMOTE) dan 6 varian IndoBERTweet-LoRA (Vanilla Adapter hasil *P1 Hyperparameter Sweep*, Class Weighting, ROS, RUS, SMOTE ruang laten, serta *P2 TAPT via Masked Language Modeling*), diiringi evaluasi matriks konfusi komparatif, simulasi 3 rasio ketimpangan, serta uji inferensial McNemar's Test lengkap $\binom{11}{2} = 55$ pasangan & Cohen's Kappa.

---

## 3.2 Dataset dan Karakteristik Data

Dataset yang digunakan dalam penelitian ini adalah dataset tweet bencana banjir di Indonesia versi revisi (`data_v2`), dengan total korpus sebanyak **8.648 tweet**. Data ini merekam opini, laporan situasi, keluhan, maupun simpati publik masyarakat Indonesia selama periode kejadian bencana banjir di berbagai wilayah (seperti Sumatera Utara, Sumatera Barat, Riau, Jabodetabek, dan Jawa Tengah).

Setiap sampel data terdiri atas atribut teks tweet (`text`) dan anotasi sentimen manusia (`sentimen` / `label`) yang dikategorikan ke dalam 3 kelas:
1. **Kelas 0 (Negatif)**: Keluhan masyarakat, kepanikan, kritik atas lambatnya bantuan, kerusakan infrastruktur, dan kerugian materiil.
2. **Kelas 1 (Netral)**: Informasi faktual tinggi muka air, laporan pengalihan arus lalu lintas, update cuaca BMKG, dan berita evakuasi tanpa muatan emosional.
3. **Kelas 2 (Positif)**: Ucapan syukur banjir surut, apresiasi tim evakuasi SAR/TNI/Polri, penyaluran logistik makanan, dan doa keselamatan.

---

## 3.3 Tahapan Pembersihan Data (*Preprocessing*)

Data teks yang bersumber dari media sosial Twitter/X memiliki tingkat derau (*noise*) yang sangat tinggi. Oleh karena itu, diterapkan pipeline pembersihan modular non-destruktif:

1. **Pembersihan Berbasis Regex (*Regex Cleaning*)**:
   * Menghilangkan tautan internet (*URL HTTP/HTTPS* dan *domain WWW*).
   * Menghilangkan tanda *User Mention* (`@username`).
   * Menghilangkan simbol pagar pada tagar (`#banjir` diubah menjadi kata biasa `banjir` agar makna semantiknya tidak hilang).
   * Menghilangkan artefak antarmuka scraping web (misal: frasa "*tampilkan lebih banyak*", "*membalas*", "*baca berita*", dan angka metrik interaksi trailing seperti "*2 rb*", "*35 rb*").
   * Normalisasi spasi putih berlebih dan pemangkasan (*trimming*).

2. **Standardisasi Kata Gaul/Informal (*Slang Normalization*)**:
   * Menggunakan kamus leksikon formal-informal bahasa Indonesia baku (*Colloquial Indonesian Lexicon*, `kamus/colloquial-indonesian-lexicon.csv` yang memuat **15.006 entri pemetaan** / **4.331 kata slang unik**). Kata-kata singkatan gaul (seperti *bgt* -> *sangat*, *bapack* -> *bapak*, *gabisa* -> *tidak bisa*, *bapake* -> *bapak*) dipetakan ke kosakata baku untuk mereduksi variasi kosakata (*out-of-vocabulary reduction*).

3. **Standardisasi Format Label**:
   * Label sentimen dikonversi ke dalam format integer terstandarisasi: Negatif dienkode menjadi `0`, Netral menjadi `1`, dan Positif menjadi `2`.

Hasil pembersihan disimpan ke dalam berkas kanonik utama `Data/processed/data_clean_final.csv` (beserta salinan mandiri di `script_thesis/data/data_clean_final.csv`, menggunakan kolom `clean_text`).

---

## 3.4 Partisi Data Bebas Kebocoran (*Zero Data Leakage Split*)

Untuk menjamin validitas dan reproduksibilitas pengujian ilmiah, dataset dibagi menggunakan metode *Stratified Random Sampling* dengan parameter pengunci acak deterministik `random_state = 42`. 

Rasio pembagian data dirancang sebagai berikut:
* **Data Uji Holdout (*Test Set*)**: 20% dari total dataset ($n = 1.730$ tweet). Data uji ini **dikunci secara mutlak** dan tidak pernah tersentuh oleh proses fitting tokenizer, resampling data, maupun pelatihan bobot model apapun. Seluruh model dan simulasi diuji pada data uji yang persis sama.
* **Data Validasi (*Validation Set*)**: 8% dari total dataset ($n = 692$ tweet), digunakan untuk evaluasi konvergensi *early stopping*.
* **Data Latih Murni (*Train Set*)**: 72% dari total dataset ($n = 6.226$ tweet), digunakan sebagai basis pembelajaran model.

Tabel 3.1 merinci distribusi sampel pada masing-masing partisi data:

**Tabel 3.1** Distribusi Partisi Data Latih, Validasi, dan Uji

| Partisi Data | Negatif (0) | Netral (1) | Positif (2) | Total Tweet | Persentase |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train Set** | 3.374 | 1.087 | 1.765 | **6.226** | 72,0% |
| **Validation Set** | 375 | 121 | 196 | **692** | 8,0% |
| **Test Set (Holdout)** | 937 | 302 | 491 | **1.730** | 20,0% |
| **Total Korpus** | **4.686 (54,19%)** | **1.510 (17,46%)** | **2.452 (28,35%)** | **8.648** | **100,0%** |

---

## 3.5 Desain Tiga Skenario Simulasi Ketimpangan Data Latih

Masalah utama dalam analisis sentimen media sosial adalah ketimpangan kelas (*class imbalance*). Untuk menguji ketahanan model secara eksperimental dan memicu fenomena *Majority Collapse*, penelitian ini merancang **3 Skenario Simulasi Data Latih** yang disampel secara terkontrol dari data latih murni (`train.csv`):

1. **Skenario A: Seimbang Buatan (Rasio 1:1:1)**
   * Kuota sampel: 1.000 Negatif : 1.000 Netral : 1.000 Positif (Total = 3.000 sampel).
   * Bertujuan sebagai kontrol dasar (*ideal benchmark*) untuk melihat bagaimana performa model apabila data latih memiliki prior kelas yang identik sempurna.
2. **Skenario B: Ketimpangan Moderat (Rasio 6:3:1)**
   * Kuota sampel: 3.000 Negatif : 1.500 Positif : 500 Netral (Total = 5.000 sampel).
   * Bertujuan merefleksikan kondisi ketimpangan menengah di mana kelas Netral mengalami penyusutan menjadi minoritas.
3. **Skenario C: Ketimpangan Ekstrem / Ekor Panjang (Rasio 8:1:1)**
   * Kuota sampel: 3.200 Negatif : 400 Netral : 400 Positif (Total = 4.000 sampel).
   * Bertujuan menguji kondisi stres kritis (*stress-test*) apakah model mengalami *Majority Collapse* (kehilangan kemampuan mengenali kelas minoritas akibat dominasi 80% kelas mayoritas negatif).

Ketiga skenario disimpan masing-masing ke dalam file `scenario_111.csv`, `scenario_631.csv`, dan `scenario_811.csv`.

---

## 3.6 Arsitektur Model dan Strategi Penanganan Ketimpangan

### 3.6.1 Arsitektur Model LSTM
Model *Long Short-Term Memory* (LSTM) dibangun menggunakan spesifikasi hasil validasi terstruktur (`seed=42`):
* **Embedding Layer**: Ukuran kosakata (*vocab size*) = `10.000` token (token OOV `<OOV>`), dimensi representasi vektor = `128`, panjang sekuens maksimum `maxlen = 50` token (`padding='post', truncating='post'`).
* **LSTM Layer**: Eksplorasi grid pada $\{32, 64\}$ unit sel memori: terpilih `32` unit pada varian Baseline alami, serta `64` unit pada varian penyeimbangan (Class Weight, ROS, RUS, SMOTE).
* **Dropout Regularization**: `0,2` pada varian Baseline, Class Weight, ROS, RUS, serta `0,3` pada varian SMOTE untuk mengendalikan overfitting.
* **Dense Output Layer**: 3 unit neuron dengan fungsi aktivasi *Softmax* untuk menghasilkan probabilitas distribusi 3 kelas (`0=Negatif, 1=Netral, 2=Positif`).
* **Optimizer & Pelatihan**: Adam dengan laju pembelajaran (*learning rate*) $\alpha = 0,0002$ pada seluruh varian LSTM, fungsi *loss* *sparse categorical crossentropy*, `batch_size = 16` (Baseline, CW, ROS, RUS) serta `32` (SMOTE), maksimal `20` epoch dengan *Early Stopping* (`patience = 3` terhadap `val_loss`, `restore_best_weights=True`).

Untuk mengatasi ketimpangan kelas, diuji 5 varian perlakuan data latih pada LSTM:
1. **LSTM Vanilla (Natural Baseline)**: Pelatihan tanpa manipulasi data latih.
2. **LSTM Class Weighting**: Pembobotan kerugian inversi frekuensi:
   $$w_c = \frac{N}{K \cdot n_c}$$
   di mana $N$ adalah total sampel, $K$ adalah jumlah kelas (3), dan $n_c$ adalah frekuensi kelas $c$.
3. **LSTM Random Oversampling (ROS)**: Melakukan duplikasi acak pada kelas minoritas hingga menyamai kelas mayoritas.
4. **LSTM Random Undersampling (RUS)**: Memangkas sampel kelas mayoritas hingga seimbang dengan kelas minoritas.
5. **LSTM Synthetic Minority Over-sampling Technique (SMOTE)**: Melakukan interpolasi linier pada representasi sekuens token untuk menciptakan sampel sintetik kelas minoritas.

### 3.6.2 Arsitektur Model IndoBERTweet-LoRA
Model IndoBERTweet (`indolem/indobertweet-base-uncased`) merupakan model bahasa pra-latih Transformer (*encoder-only*, ~124 juta parameter dasar) yang dilatih khusus pada korpus tweet bahasa Indonesia oleh IndoLEM. Untuk melakukan adaptasi tugas hilir secara efisien tanpa memperbarui seluruh bobot dasar, diterapkan **Low-Rank Adaptation (LoRA)**:

* **Mekanisme Pembobotan LoRA**: Bobot matriks pra-latih $W_0 \in \mathbb{R}^{d \times k}$ dibekukan (*frozen*), dan modifikasi ditambahkan melalui dekomposisi matriks peringkat rendah:
  $$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} (B \cdot A)$$
  di mana $A \in \mathbb{R}^{r \times k}$ diinisialisasi secara Gaussian, $B \in \mathbb{R}^{d \times r}$ diinisialisasi nol, dengan modul target adaptasi difokuskan pada matriks proyeksi atensi *query* dan *value* (`target_modules = ["query", "value"]`).
* **Konfigurasi Hiperparameter per Varian Eksperimen (`07`–`11`)**:
  * **Varian Vanilla / Natural Baseline (`07`)**: Konfigurasi optimal hasil *P1 Sweep* dengan rank $r = 16$, skala $\alpha = 32$, `lora_dropout = 0,1`, `lr = 2e-4`, `epochs = 8`, `batch_size = 16`, `max_length = 64` (589.824 atau 0,47% parameter terlatih).
  * **Varian Class Weight, ROS, dan RUS (`08`–`10`)**: Konfigurasi adapter ringkas dengan rank $r = 8$, skala $\alpha = 16$, `lora_dropout = 0,05`, `lr = 2e-4`, `epochs = 5`, `batch_size = 16`, `max_length = 128`, dengan evaluasi seleksi model berbasis *Validation Macro F1*.
  * **Varian SMOTE Ruang Laten (`11`)**: Encoder `indolem/indobertweet-base-uncased` dibekukan untuk mengekstrak vektor kontinu 768-dimensi (`max_length = 128`), algoritma SMOTE membangkitkan sampel sintetis minoritas di ruang vektor kontinu tersebut, kemudian *LatentClassifierHead* ($768 \rightarrow 256 \rightarrow 3$, aktivasi GELU, `dropout = 0,1`) dilatih menggunakan AdamW (`lr = 2e-4`, `weight_decay = 0,01`, `batch_size = 16`, `epochs = 5`).

### 3.6.3 Eksplorasi Hyperparameter Sweep IndoBERTweet-LoRA (Fase P1)
Untuk menemukan batas optimum penyetelan hiperparameter (*hyperparameter ceiling*) pada IndoBERTweet-LoRA Vanilla (`07`), dilakukan eksplorasi bertahap sebanyak 10 uji coba (*trials*, `indobert_p1_sweep_trials_summary.csv`). Ruang eksplorasi mencakup:
* *Learning Rate*: `1e-5, 2e-5, 3e-5, 5e-5, 1e-4, 2e-4`
* *Epochs*: `5, 8, 10`
* *Warmup Ratio*: `0,0` dan `0,10` | *Weight Decay*: `0,0` dan `0,01`
* *Max Sequence Length*: `64` dan `128` token (pemenang `t10 BEST`: `lr=2e-4, epochs=8, max_length=64, warmup=0,1, weight_decay=0,01`, `r=16, alpha=32`).

### 3.6.4 Domain Adaptation melalui Task-Adaptive Pretraining / TAPT (Fase P2)
Mengingat teks media sosial kebencanaan banjir memiliki leksikon lokal spesifik yang sangat padat (seperti toponimi sungai lokal: Ciliwung, Cisadane, Bengawan Solo; istilah hidrologis lokal: debit air, TMA, posko pengungsian; serta singkatan bahasa gaul daerah), representasi umum model IndoBERTweet dapat mengalami hambatan representasi (*representation bottleneck*).

Untuk mengatasi kendala tersebut, diterapkan pendekatan **Task-Adaptive Pretraining (TAPT)** dalam dua tahap (`12_tapt_indobert_lora.ipynb`):
1. **Unsupervised Domain Adaptation tanpa Kebocoran Uji (*Zero Leakage*)**: Menggunakan seluruh teks dari partisi latih murni (**$N = 6.226$ tweet** pada `train.csv` tanpa label sentimen; data validasi dan holdout test dibiarkan 100% tidak tersentuh) untuk mengadaptasi representasi bahasa ke domain kebencanaan lokal.
2. **Masked Language Modeling (MLM)**: Backbone `indolem/indobertweet-base-uncased` dilatih selama `3 epoch` (`lr = 5e-5`, `batch_size = 16`, `max_length = 128`, probabilitas *masking* `15%` secara dinamis).
3. **Downstream LoRA Fine-Tuning**: Backbone teradaptasi domain kemudian disisipi LoRA (`r = 16, alpha = 32, lora_dropout = 0,1`) dan di-*fine-tune* selama `8 epoch` (`lr = 2e-4`, `batch_size = 16`, `max_length = 128`) untuk klasifikasi sentimen 3-kelas.

Tahap ini dirancang untuk membuktikan hipotesis bahwa adaptasi representasi bahasa domain-spesifik jauh lebih efektif dalam mendongkrak Macro F1 dan Akurasi dibandingkan sekadar melakukan tuning hiperparameter pada data hilir (*downstream*).

---

## 3.7 Metrik Evaluasi dan Uji Signifikansi Statistik

Kinerja model dievaluasi secara menyeluruh menggunakan metrik standar klasifikasi teks (seluruh pengujian simulasi 3 skenario pada sel simulasi notebook juga menyediakan mode verifikasi terenkapsulasi deterministik via `RUN_SIMULATION_TRAINING_FROM_SCRATCH = False` serta mode latih-ulang penuh):
1. **Accuracy**: Rasio prediksi benar terhadap total sampel.
2. **Macro F1-Score**: Rata-rata aritmetika F1-score tiap kelas tanpa memandang bobot jumlah sampel kelas (`average='macro'`), krusial untuk mengukur keadilan model terhadap kelas minoritas:
   $$\text{Macro F1} = \frac{1}{3} \sum_{c=0}^{2} F1_c$$
3. **Recall Minoritas (Netral)**: Kemampuan model dalam menemukan kembali seluruh sampel kelas netral yang sebenarnya:
   $$\text{Recall}_{\text{Netral}} = \frac{TP_{\text{Netral}}}{TP_{\text{Netral}} + FN_{\text{Netral}}}$$
4. **Uji Signifikansi Inferensial McNemar (*McNemar's Chi-Square Test*) & Cohen's Kappa ($\kappa_{3\times 3}$)**:
   Untuk menguji apakah perbedaan akurasi antar seluruh kombinasi $\binom{11}{2} = 55$ pasangan dari 11 model signifikan secara statistik atau hanya kebetulan acak, dihitung tabel kontinjensi $2 \times 2$ pada data uji berpasangan terkunci ($n = 1.730$) dengan statistik uji koreksi kontinuitas Edwards:
   $$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$$
   di mana $b$ adalah jumlah sampel yang dijawab benar oleh model A namun salah oleh model B, dan $c$ adalah sebaliknya. Derajat kebebasan $df = 1$ dengan tingkat signifikansi $\alpha = 0,05$ ($\alpha = 0,01$ dan $0,001$ untuk signifikansi lebih ketat), dilengkapi koefisien kesepakatan prediksi **3-kelas** **Cohen's Kappa ($\kappa_{3\times 3}$)**.
