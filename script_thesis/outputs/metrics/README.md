# Panduan File Metrik Aktif vs Arsip Fase Sebelumnya (`script_thesis/outputs/metrics/`)

## 1. File Kanonik Aktif (11 Model Komparatif & 55 Pasang McNemar — Rujukan Resmi)
Seluruh tabel dan angka evaluasi resmi penelitian (Bab IV & `13_summary_model.ipynb`) bersumber dari file berikut:
- `experiment_metrics_summary.json` — Ringkasan metrik terstruktur 11 model komparatif.
- `tabel_komparasi_seluruh_model.csv` — Tabel evaluasi 11 model (format ekspor `13_summary_model.ipynb`).
- `master_model_comparison_empiris.csv` / `master_summary.csv` / `final_results_table.csv` — Tabel komparasi 11 model lengkap dengan catatan status.
- `tabel_crosscheck_simulasi.csv` / `master_model_comparison_simulasi.csv` — Cross-check ganda Train vs Test pada 3 skenario simulasi (1:1:1, 6:3:1, 8:1:1).
- `tabel_uji_mcnemar.csv` — Hasil uji signifikansi inferensial McNemar ($\chi^2$ Edwards) dan Cohen's Kappa ($\kappa_{3\times3}$) untuk seluruh $\binom{11}{2} = 55$ pasangan model ($n = 1.730$).
- `summary_analysis.md` — Ringkasan eksekutif temuan utama.

## 2. Artefak Arsip Fase Sebelumnya (*Legacy Intermediate Logs*)
File berikut disimpan semata-mata sebagai jejak historis fase eksekusi awal (*pre-expansion* sebelum penyatuan 11 model komparatif) dan **tidak** dipakai dalam Bab IV final:
- `master_model_comparison.csv`, `metrics_01..09_*.json`, `classification_report_01..09_*.csv`, `history_01..05_*.csv`, `simulasi_01..09_*.csv`, `simulated_scenarios_summary.csv`.
