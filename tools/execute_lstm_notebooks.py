"""
Skrip Eksekusi Live Notebook LSTM (02 s.d. 06) dan Summary Model (13)
Menggunakan NotebookClient dengan kernel py311 (Python 3.11 + TensorFlow 2.21 + Scikit-Learn)
untuk melatih model, serialisasi pickle, evaluasi Train vs Test, dan pencatatan metrik.
"""

import time
import shutil
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT / "notebooks"
SCRIPT_THESIS_DIR = ROOT / "script_thesis"

notebooks_to_run = [
    "01_data_processing.ipynb",
    "02_lstm_imbalance.ipynb",
    "03_lstm_class_weight.ipynb",
    "04_lstm_oversampling.ipynb",
    "05_lstm_undersampling.ipynb",
    "06_lstm_smote.ipynb",
    "13_summary_model.ipynb"
]

print("=" * 80)
print("MEMULAI EKSEKUSI RAW LIVE NOTEBOOK LOKAL (LSTM 02-06 & SUMMARY 13)")
print("Environment: py311 (TensorFlow 2.21.0, Python 3.11)")
print("=" * 80)

total_start = time.time()
results = {}

for name in notebooks_to_run:
    nb_path = NOTEBOOKS_DIR / name
    print(f"\n{'-'*75}")
    print(f"[*] EKSEKUSI LIVE: {nb_path.name}")
    print(f"{'-'*75}")
    
    nb = nbformat.read(nb_path, as_version=4)
    t0 = time.time()
    
    try:
        client = NotebookClient(nb, timeout=1200, kernel_name="py311")
        client.execute()
        elapsed = time.time() - t0
        
        # Simpan ke notebooks/
        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
            
        # Salin ke script_thesis/
        st_path = SCRIPT_THESIS_DIR / name
        with open(st_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
            
        print(f"[BERHASIL] {name} selesai dieksekusi secara live dalam {elapsed:.1f} detik!")
        results[name] = f"SUCCESS ({elapsed:.1f}s)"
    except Exception as e:
        elapsed = time.time() - t0
        print(f"[ERROR] {name} gagal dieksekusi setelah {elapsed:.1f} detik: {e}")
        results[name] = f"FAILED: {e}"
        # Simpan state saat error agar terlihat cell mana yang bermasalah
        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        break

total_elapsed = time.time() - total_start
print("\n" + "=" * 80)
print(f"REKAP EKSEKUSI LIVE (Total Waktu: {total_elapsed:.1f} detik)")
print("=" * 80)
for k, v in results.items():
    print(f" - {k:<32}: {v}")
print("=" * 80)
