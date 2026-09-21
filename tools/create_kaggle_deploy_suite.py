"""
Script untuk menggenerasi paket deployment Kaggle lengkap (Push & Pull)
untuk seluruh varian IndoBERTweet-LoRA (Empiris & Simulasi).
"""

import os
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEPLOY_DIR = ROOT / "kaggle_deploy"
NOTEBOOKS_DIR = ROOT / "notebooks"
TEMP_KERNEL = ROOT / "temp_kernel"

DEPLOY_DIR.mkdir(exist_ok=True)

configs = [
    {
        "folder": "07_indobert_baseline",
        "id": "emanuelembuaijdak/thesis-07-indobert-baseline",
        "title": "Thesis 07 - IndoBERT Baseline Natural Imbalance",
        "code_file": "07_indobert_lora.ipynb",
        "source_nb": NOTEBOOKS_DIR / "07_indobert_lora.ipynb",
        "gpu": True,
        "type": "Empiris & 3 Skenario Simulasi"
    },
    {
        "folder": "08_indobert_class_weight",
        "id": "emanuelembuaijdak/thesis-08-indobert-class-weight",
        "title": "Thesis 08 - IndoBERT Class Weight Cost-Sensitive",
        "code_file": "08_indobert_class_weight.ipynb",
        "source_nb": NOTEBOOKS_DIR / "08_indobert_class_weight.ipynb",
        "gpu": True,
        "type": "Empiris & 3 Skenario Simulasi"
    },
    {
        "folder": "09_indobert_oversampling",
        "id": "emanuelembuaijdak/thesis-09-indobert-oversampling",
        "title": "Thesis 09 - IndoBERT Random Over-Sampling",
        "code_file": "09_indobert_oversampling.ipynb",
        "source_nb": NOTEBOOKS_DIR / "09_indobert_oversampling.ipynb",
        "gpu": True,
        "type": "Empiris & 3 Skenario Simulasi"
    },
    {
        "folder": "10_indobert_undersampling",
        "id": "emanuelembuaijdak/thesis-10-indobert-undersampling",
        "title": "Thesis 10 - IndoBERT Random Under-Sampling",
        "code_file": "10_indobert_undersampling.ipynb",
        "source_nb": NOTEBOOKS_DIR / "10_indobert_undersampling.ipynb",
        "gpu": True,
        "type": "Empiris & 3 Skenario Simulasi"
    },
    {
        "folder": "11_indobert_smote",
        "id": "emanuelembuaijdak/thesis-11-indobert-smote",
        "title": "Thesis 11 - IndoBERT SMOTE Latent Space",
        "code_file": "11_indobert_smote.ipynb",
        "source_nb": NOTEBOOKS_DIR / "11_indobert_smote.ipynb",
        "gpu": True,
        "type": "Empiris & 3 Skenario Simulasi"
    },
    {
        "folder": "12_indobert_tapt",
        "id": "emanuelembuaijdak/thesis-12-indobert-tapt",
        "title": "Thesis 12 - IndoBERT Task Adaptive Pretraining LoRA",
        "code_file": "12_tapt_indobert_lora.ipynb",
        "source_nb": NOTEBOOKS_DIR / "12_tapt_indobert_lora.ipynb",
        "gpu": True,
        "type": "Empiris Domain Adaptation"
    },
    {
        "folder": "simulasi_indobert_v2_suite",
        "id": "emanuelembuaijdak/thesis-indobert-v2",
        "title": "Thesis IndoBERT v2 - Simulasi Multi-Seed Suite",
        "code_file": "04_model_indobertweet_lora_data_baru_v2_simulasi.ipynb",
        "source_nb": TEMP_KERNEL / "04_model_indobertweet_lora_data_baru_v2_simulasi" / "04_model_indobertweet_lora_data_baru_v2_simulasi.ipynb",
        "gpu": True,
        "type": "Dedicated 15-Run Multi-Seed Simulasi"
    }
]

push_bat_lines = ["@echo off", "echo ====================================================", "echo PUSHING KAGGLE KERNELS - THESIS INDOBERTWEET-LORA", "echo ====================================================\n"]
pull_bat_lines = ["@echo off", "echo ====================================================", "echo PULLING KAGGLE OUTPUTS - THESIS INDOBERTWEET-LORA", "echo ====================================================\n"]

push_ps1_lines = ["Write-Host '====================================================' -ForegroundColor Cyan", "Write-Host 'PUSHING KAGGLE KERNELS - THESIS INDOBERTWEET-LORA' -ForegroundColor Cyan", "Write-Host '====================================================' -ForegroundColor Cyan\n"]
pull_ps1_lines = ["Write-Host '====================================================' -ForegroundColor Cyan", "Write-Host 'PULLING KAGGLE OUTPUTS - THESIS INDOBERTWEET-LORA' -ForegroundColor Cyan", "Write-Host '====================================================' -ForegroundColor Cyan\n"]

for item in configs:
    target_dir = DEPLOY_DIR / item["folder"]
    target_dir.mkdir(exist_ok=True)
    
    # 1. Tulis kernel-metadata.json
    meta = {
        "id": item["id"],
        "title": item["title"],
        "code_file": item["code_file"],
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true" if item["gpu"] else "false",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [
            "emanuelembuaijdak/thesis-indobert-processed-data"
        ],
        "competition_sources": [],
        "kernel_sources": []
    }
    
    meta_path = target_dir / "kernel-metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        
    # 2. Salin notebook
    if item["source_nb"].exists():
        dest_nb = target_dir / item["code_file"]
        shutil.copy2(item["source_nb"], dest_nb)
        print(f"[OK] {item['folder']}: metadata & {item['code_file']} disinkronkan.")
    else:
        print(f"[WARN] Source notebook not found: {item['source_nb']}")
        
    # 3. Baris CLI BAT
    push_bat_lines.append(f"echo [*] Pushing {item['folder']} ({item['id']})...")
    push_bat_lines.append(f"kaggle kernels push -p kaggle_deploy/{item['folder']}")
    push_bat_lines.append("if %errorlevel% neq 0 (echo [ERROR] Gagal push {item['folder']}! & pause)")
    push_bat_lines.append("")
    
    out_folder = f"kaggle_outputs/{item['folder']}"
    pull_bat_lines.append(f"echo [*] Pulling output {item['id']} -> {out_folder}...")
    pull_bat_lines.append(f"mkdir {out_folder} 2>nul")
    pull_bat_lines.append(f"kaggle kernels output {item['id']} -p {out_folder}")
    pull_bat_lines.append("")
    
    # 4. Baris CLI PS1
    push_ps1_lines.append(f"Write-Host '[*] Pushing {item['folder']} ({item['id']})...' -ForegroundColor Yellow")
    push_ps1_lines.append(f"kaggle kernels push -p kaggle_deploy/{item['folder']}")
    push_ps1_lines.append("")
    
    pull_ps1_lines.append(f"Write-Host '[*] Pulling output {item['id']} -> {out_folder}...' -ForegroundColor Green")
    pull_ps1_lines.append(f"New-Item -ItemType Directory -Force -Path '{out_folder}' | Out-Null")
    pull_ps1_lines.append(f"kaggle kernels output {item['id']} -p '{out_folder}'")
    pull_ps1_lines.append("")

# Simpan skrip BAT dan PS1
with open(ROOT / "kaggle_push_all.bat", "w", encoding="utf-8") as f:
    f.write("\n".join(push_bat_lines))
with open(ROOT / "kaggle_pull_all.bat", "w", encoding="utf-8") as f:
    f.write("\n".join(pull_bat_lines))
with open(ROOT / "kaggle_push_all.ps1", "w", encoding="utf-8") as f:
    f.write("\n".join(push_ps1_lines))
with open(ROOT / "kaggle_pull_all.ps1", "w", encoding="utf-8") as f:
    f.write("\n".join(pull_ps1_lines))

print("[BERHASIL] Seluruh struktur kaggle_deploy/, skrip push, dan skrip pull selesai dibuat!")
