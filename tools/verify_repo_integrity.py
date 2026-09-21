import os
import json
import nbformat
import pandas as pd

def main():
    print("=== 1. VERIFYING 13 NOTEBOOKS IN notebooks/ ===")
    notebook_dir = "notebooks"
    nb_files = sorted([f for f in os.listdir(notebook_dir) if f.endswith(".ipynb")])
    print(f"Total notebooks found: {len(nb_files)}")
    assert len(nb_files) == 13, f"Expected 13 notebooks, got {len(nb_files)}"
    for nb_file in nb_files:
        path = os.path.join(notebook_dir, nb_file)
        with open(path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
            print(f"  [OK] {nb_file}: {len(nb.cells)} cells")

    print("\n=== 2. VERIFYING SCRIPT_THESIS NOTEBOOKS ===")
    st_nb_files = sorted([f for f in os.listdir("script_thesis") if f.endswith(".ipynb")])
    print(f"Total notebooks in script_thesis: {len(st_nb_files)}")
    assert len(st_nb_files) == 13, f"Expected 13 notebooks in script_thesis, got {len(st_nb_files)}"

    print("\n=== 3. VERIFYING MASTER COMPARISON TABLE ===")
    df = pd.read_csv("Output/predictions/tabel_komparasi_seluruh_model.csv")
    print(f"Total models in master comparison table: {len(df)}")
    assert len(df) == 11, f"Expected 11 models, got {len(df)}"
    for idx, row in df.iterrows():
        print(f"  {row['No']}. {row['Model']}: Train Acc {row['Train Accuracy (%)']}%, Test Acc {row['Test Accuracy (%)']}%, Test F1 {row['Macro F1 (%)']}%, Recall Netral {row['Recall Netral (%)']}%")

    print("\n=== 4. VERIFYING EXPERIMENT METRICS SUMMARY JSON ===")
    for json_path in ["Output/metrics/experiment_metrics_summary.json", "script_thesis/outputs/metrics/experiment_metrics_summary.json"]:
        assert os.path.exists(json_path), f"File not found: {json_path}"
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"  [OK] {json_path}: {len(data)} models registered")
        assert len(data) == 11, f"Expected 11 models in {json_path}, got {len(data)}"
        numbers = sorted([m["No"] for m in data.values()])
        assert numbers == list(range(1, 12)), f"Expected models 1..11, got {numbers}"

    print("\n=== 5. VERIFYING SAVED MODELS IN Output/saved_models/ ===")
    saved_models_dir = "Output/saved_models"
    entries = os.listdir(saved_models_dir)
    print(f"Entries in {saved_models_dir}: {len(entries)}")
    for item in sorted(entries):
        full = os.path.join(saved_models_dir, item)
        if os.path.isdir(full):
            sub = os.listdir(full)
            print(f"  [DIR] {item}/ ({len(sub)} files)")
        else:
            size_mb = os.path.getsize(full) / (1024*1024)
            print(f"  [FILE] {item} ({size_mb:.2f} MB)")

    print("\n=== ALL INTEGRITY CHECKS PASSED PERFECTLY! ===")

if __name__ == "__main__":
    main()
