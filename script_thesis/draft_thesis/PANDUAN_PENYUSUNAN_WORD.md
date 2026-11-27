# PANDUAN PRAKTIS: MEMINDAHKAN HASIL DARI SCRIPT_THESIS KE MICROSOFT WORD

Dokumen ini memandu langkah demi langkah cara memindahkan seluruh tabel dan gambar hasil eksperimen dari folder `script_thesis/` ke template Microsoft Word naskah Skripsi / Tesis Anda.

---

## 1. Daftar Tabel untuk Disalin ke Word

| Nomor Tabel di Word | Judul Tabel di Word | File Sumber di `script_thesis/` |
| :--- | :--- | :--- |
| **Tabel 3.1** | Distribusi Partisi Data Latih, Validasi, dan Uji | `draft_thesis/BAB_3_METODOLOGI_PENELITIAN.md` (Tabel 3.1) |
| **Tabel 4.1** | Distribusi Frekuensi Sentimen Korpus Data V2 | `draft_thesis/BAB_4_HASIL_DAN_PEMBAHASAN.md` (Tabel 4.1) |
| **Tabel 4.2** | Hasil Evaluasi Performa Model pada Data Empiris (Tabel Master 11 Model) | `outputs/metrics/tabel_komparasi_seluruh_model.csv` |
| **Tabel 4.3** | Perbandingan Ketahanan Model Lintas Skenario Simulasi | `draft_thesis/BAB_4_HASIL_DAN_PEMBAHASAN.md` (Tabel 4.3) |
| **Tabel 4.4** | Tabel Kontinjensi & Hasil Uji McNemar Lengkap 55 Pasang ($\binom{11}{2}$) | `outputs/metrics/tabel_uji_mcnemar.csv` & `BAB_4` (Subbab 4.4) |

> 💡 **Tips Cepat untuk Word**: Buka file `tabel_komparasi_seluruh_model.csv` menggunakan Microsoft Excel, lalu tekan `Ctrl+A` -> `Ctrl+C`, dan *Paste* (`Ctrl+V`) langsung ke dokumen Microsoft Word. Format tabel akan otomatis rapi sesuai style tabel Word Anda.

---

## 2. Daftar Gambar Beresolusi Tinggi untuk Di-Insert ke Word

Semua gambar visualisasi utama tersimpan di dalam notebook atau folder gambar:

| Nomor Gambar di Word | Keterangan Gambar | Lokasi File Gambar di `script_thesis/` |
| :--- | :--- | :--- |
| **Gambar 4.1** | Visualisasi WordCloud 4 Panel (Keseluruhan, Positif, Negatif, Netral) | `outputs/figures/wordcloud_keseluruhan.png` & `wordcloud_per_kelas.png` (`01_data_processing.ipynb`) |
| **Gambar 4.2** | Confusion Matrix LSTM Baseline (Natural Imbalance) | `outputs/figures/cm_02_lstm_baseline.png` (`02_lstm_imbalance.ipynb`) |
| **Gambar 4.3** | Confusion Matrix LSTM Class Weighting | `outputs/figures/cm_03_lstm_class_weight.png` (`03_lstm_class_weight.ipynb`) |
| **Gambar 4.4** | Confusion Matrix LSTM Random Oversampling (ROS) | `outputs/figures/cm_04_lstm_oversampling.png` (`04_lstm_oversampling.ipynb`) |
| **Gambar 4.5** | Confusion Matrix LSTM Random Undersampling (RUS) | `outputs/figures/cm_05_lstm_undersampling.png` (`05_lstm_undersampling.ipynb`) |
| **Gambar 4.6** | Confusion Matrix LSTM SMOTE | `outputs/figures/cm_06_lstm_smote.png` (`06_lstm_smote.ipynb`) |
| **Gambar 4.7** | Confusion Matrix IndoBERTweet-LoRA Vanilla | `outputs/figures/cm_07_indobert_lora.png` (`07_indobert_lora.ipynb`) |
| **Gambar 4.8** | Confusion Matrix IndoBERTweet-LoRA CW, ROS, RUS, SMOTE | `outputs/figures/cm_08_indobert_class_weight.png` s.d. `cm_11_indobert_smote.png` (`08`–`11_*.ipynb`) |
| **Gambar 4.9** | Confusion Matrix TAPT IndoBERTweet-LoRA (Model Terbaik) & Grid 11 Model | `outputs/figures/cm_12_tapt_indobert_lora.png` & `outputs/figures/comparison_confusion_matrix_grid.png` |
| **Gambar 4.10** | Visualisasi 4-Panel Komparatif & Uji McNemar 55 Pasang ($\binom{11}{2}$) | `outputs/figures/model_comparison_metrics.png` & `outputs/figures/mcnemar_contingency_matrix.png` (`13_summary_model.ipynb`) |

---

## 3. Panduan Jawaban Cepat Saat Sidang / Bimbingan Dosen

1. **Ketika dosen bertanya mengenai proses pembersihan data**:
   Tunjukkan Notebook `01_data_processing.ipynb`. Jelaskan bahwa pembersihan artefak UI & penanganan teks terpotong, pembersihan regex, normalisasi slang leksikon (`kamus/colloquial-indonesian-lexicon.csv`: 15.006 entri pemetaan / 4.331 kata unik), dan konversi emoticon dilakukan secara non-destruktif dengan kunci `seed=42`.
2. **Ketika dosen bertanya mengapa akurasi Baseline LSTM (71,97%) lebih tinggi dari RUS (54,45%) dan SMOTE (63,87%)**:
   Jelaskan fenomena *The Accuracy Paradox*: Data didominasi kelas mayoritas (~82,5% Positif/Negatif). Model baseline yang bias mayoritas mudah meraih akurasi tinggi tetapi mengalami *Majority Collapse* (Recall Netral hanya 27,15%). RUS membuang >45% data sehingga terjadi *information loss*, sedangkan SMOTE merusak tata bahasa dengan token sintetis semu. Tujuan penyeimbangan adalah menyelamatkan kelas minoritas (Recall Netral naik ke 31,13% pada Class Weight dan 35,10% pada ROS, dengan Macro F1 naik ke 62,53% dan 63,16%).
3. **Ketika dosen bertanya model mana yang terbaik**:
   Tunjukkan Notebook `12_tapt_indobert_lora.ipynb` dan Notebook `13_summary_model.ipynb`. Jelaskan bahwa **TAPT IndoBERTweet-LoRA** adalah juara terbaik mutlak dengan **Akurasi 80,06%** dan **Macro F1 74,61%** berkat adaptasi kosakata kebencanaan via MLM 3 epoch.
4. **Ketika dosen bertanya apakah keunggulan Transformer signifikan secara statistik**:
   Tunjukkan Subbab 4.4 di `BAB_4_HASIL_DAN_PEMBAHASAN.md` (Tabel 4.4, $\binom{11}{2} = 55$ pasangan). Jelaskan bahwa Uji McNemar menghasilkan $\chi^2 = 51,3856$ dengan $p = 7,59 \times 10^{-13}$ (TAPT vs LSTM Baseline) serta $\chi^2 = 8,1667$ dengan $p = 0,0043$ (TAPT vs IndoBERT Vanilla), dan TAPT unggul signifikan atas seluruh 10 model lain (47/55 pasangan signifikan pada $\alpha = 0,05$).
