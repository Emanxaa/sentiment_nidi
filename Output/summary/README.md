# Panduan Berkas Aktif vs Arsip Fase Lama (`Output/summary/`)

## 1. Berkas Kanonik Aktif (11 Model Komparatif & 55 Pasang McNemar)
Seluruh dokumen aktif tesis (`BAB IV`, `SUMMARY_MODEL.md`, `13_summary_model.ipynb`) merujuk pada berkas resmi berikut:
- `master_model_comparison_empiris.csv` / `master_summary.csv` / `final_results_table.csv` — Tabel evaluasi 11 model lengkap (`Train/Test Acc`, `Macro P/R/F1`, `Gap`, `Recall Netral`).
- `tabel_crosscheck_simulasi.csv` / `master_model_comparison_simulasi.csv` — Ketahanan 11 model pada 3 skenario simulasi (`1:1:1`, `6:3:1`, `8:1:1`).
- `tabel_uji_mcnemar.csv` — Uji signifikansi McNemar (Edwards) & Cohen's Kappa ($\kappa_{3\times 3}$) seluruh $\binom{11}{2} = 55$ pasangan model ($n = 1.730$).
- `mcnemar_contingency_matrix.png` — Visualisasi matriks $11 \times 11$ p-value/Chi-Square serta 2 matriks kontingensi kunci $2 \times 2$.

## 2. Subfolder `legacy_archive/`
Berisi 11 artefak historis fase awal (`5 strategi / 3-seed` pra-penyatuan 11 model final) yang diarsipkan agar tidak bercampur dengan tabel & grafik resmi Bab IV.
