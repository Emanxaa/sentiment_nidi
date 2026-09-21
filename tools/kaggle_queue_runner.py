"""
Kaggle Autonomous Queue Runner & Repo Updater
Memantau proses eksekusi GPU Kaggle, otomatis memicu kernel berikutnya saat slot terbuka,
menarik artefak hasil (notebooks, models, metrics), dan memperbarui repositori secara berkala.
"""

import os
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEPLOY_DIR = ROOT / "kaggle_deploy"
OUTPUT_DIR = ROOT / "kaggle_outputs"
NOTEBOOKS_DIR = ROOT / "notebooks"
SCRIPT_THESIS_DIR = ROOT / "script_thesis"
OUTPUTS_DIR = ROOT / "Output"

OUTPUT_DIR.mkdir(exist_ok=True)
SYNC_LOG_FILE = OUTPUT_DIR / "sync_status.json"

QUEUE = [
    {
        "id": "07",
        "folder": "07_indobert_baseline",
        "slug": "emanuelembuaijdak/thesis-07-indobert-baseline-natural-imbalance",
        "nb_file": "07_indobert_lora.ipynb"
    },
    {
        "id": "08",
        "folder": "08_indobert_class_weight",
        "slug": "emanuelembuaijdak/thesis-08-indobert-class-weight",
        "nb_file": "08_indobert_class_weight.ipynb"
    },
    {
        "id": "09",
        "folder": "09_indobert_oversampling",
        "slug": "emanuelembuaijdak/thesis-09-indobert-oversampling",
        "nb_file": "09_indobert_oversampling.ipynb"
    },
    {
        "id": "10",
        "folder": "10_indobert_undersampling",
        "slug": "emanuelembuaijdak/thesis-10-indobert-undersampling",
        "nb_file": "10_indobert_undersampling.ipynb"
    },
    {
        "id": "11",
        "folder": "11_indobert_smote",
        "slug": "emanuelembuaijdak/thesis-11-indobert-smote",
        "nb_file": "11_indobert_smote.ipynb"
    },
    {
        "id": "12",
        "folder": "12_indobert_tapt",
        "slug": "emanuelembuaijdak/thesis-12-indobert-tapt",
        "nb_file": "12_indobert_tapt_lora.ipynb"
    }
]

def load_sync_log():
    if SYNC_LOG_FILE.exists():
        with open(SYNC_LOG_FILE, "r") as f:
            return json.load(f)
    return {}

def save_sync_log(log_data):
    with open(SYNC_LOG_FILE, "w") as f:
        json.dump(log_data, f, indent=2)

def check_status(slug):
    try:
        res = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True, text=True, timeout=30)
        out = res.stdout.strip() if res.stdout else res.stderr.strip()
        if "RUNNING" in out:
            return "RUNNING"
        elif "COMPLETE" in out:
            return "COMPLETE"
        elif "QUEUED" in out:
            return "QUEUED"
        elif "ERROR" in out:
            return "ERROR"
        elif "denied" in out or "not found" in out.lower():
            return "NOT_STARTED"
        return "UNKNOWN"
    except Exception as e:
        return f"TIMEOUT/ERR: {e}"

def push_kernel(folder):
    p = DEPLOY_DIR / folder
    print(f"[*] [PUSH] Mendorong {folder} ke Kaggle...")
    res = subprocess.run(["kaggle", "kernels", "push", "-p", str(p)], capture_output=True, text=True)
    msg = res.stdout.strip() if res.stdout else res.stderr.strip()
    print(f"    --> {msg}")
    return "successfully pushed" in msg or "Kernel version" in msg

def pull_and_sync_repo(item):
    slug = item["slug"]
    folder = item["folder"]
    nb_file = item["nb_file"]
    dest = OUTPUT_DIR / folder
    dest.mkdir(exist_ok=True)
    
    print(f"[*] [PULL] Mengunduh output selesai dari {slug}...")
    subprocess.run(["kaggle", "kernels", "output", slug, "-p", str(dest)], capture_output=True, text=True)
    
    # Periksa file notebook hasil run
    # Kaggle output biasanya menamai notebook hasil run sama dengan code_file atau __notebook__.ipynb
    for candidate in [dest / nb_file, dest / "__notebook__.ipynb"]:
        if candidate.exists():
            print(f"[*] [SYNC] Memperbarui notebook repositori dengan output live: {nb_file}")
            shutil.copy2(candidate, NOTEBOOKS_DIR / nb_file)
            shutil.copy2(candidate, SCRIPT_THESIS_DIR / nb_file)
            break
            
    # Salin metrics atau predictions jika ada
    for f in dest.glob("*.csv"):
        print(f"[*] [SYNC] Menyimpan hasil CSV: {f.name} ke Output/predictions/")
        (OUTPUTS_DIR / "predictions").mkdir(exist_ok=True)
        shutil.copy2(f, OUTPUTS_DIR / "predictions" / f.name)
    for f in dest.glob("*.json"):
        if f.name != "sync_status.json":
            print(f"[*] [SYNC] Menyimpan metrik JSON: {f.name} ke Output/metrics/")
            (OUTPUTS_DIR / "metrics").mkdir(exist_ok=True)
            shutil.copy2(f, OUTPUTS_DIR / "metrics" / f.name)

def run_cycle():
    print("=" * 80)
    print("KAGGLE GPU ORCHESTRATOR & SYNC RUNNER")
    print("=" * 80)
    
    sync_log = load_sync_log()
    current_statuses = {}
    active_count = 0
    
    for item in QUEUE:
        slug = item["slug"]
        st = check_status(slug)
        current_statuses[slug] = st
        print(f" - [{item['id']}] {slug:<62}: {st}")
        if st in ["RUNNING", "QUEUED"]:
            active_count += 1
        elif st == "COMPLETE" and not sync_log.get(slug, {}).get("synced", False):
            print(f"    --> KERNEL SELESAI! Memulai sinkronisasi ke repositori...")
            pull_and_sync_repo(item)
            sync_log[slug] = {"status": "COMPLETE", "synced": True}
            save_sync_log(sync_log)

    print("-" * 80)
    print(f"Total Sesi GPU Aktif Saat Ini: {active_count}/2")
    
    # Jika slot GPU tersedia (< 2), dorong antrean berikutnya
    if active_count < 2:
        for item in QUEUE:
            slug = item["slug"]
            st = current_statuses.get(slug)
            if st in ["NOT_STARTED", "ERROR"] and not sync_log.get(slug, {}).get("synced", False):
                # Slot tersedia, lakukan push
                print(f"[*] Slot GPU tersedia ({active_count}/2). Mendorong kernel berikutnya: {item['folder']}")
                success = push_kernel(item["folder"])
                if success:
                    active_count += 1
                    if active_count >= 2:
                        break
    print("=" * 80)

if __name__ == "__main__":
    run_cycle()
