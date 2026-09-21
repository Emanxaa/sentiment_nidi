import nbformat
import os

def update_notebooks_in_dir(nb_dir):
    print(f"=== Updating notebooks in {nb_dir} ===")
    
    # 08
    path08 = os.path.join(nb_dir, "08_indobert_class_weight.ipynb")
    with open(path08, "r", encoding="utf-8") as f:
        nb08 = nbformat.read(f, as_version=4)
    for cell in nb08.cells:
        if cell.cell_type == "code" and "d.2. Evaluasi Ganda" in cell.source:
            if "metrics_file" not in cell.source:
                save_code = """

# Simpan Metrik ke File Master JSON untuk Dipanggil Dinamis di Summary Model
metrics_file = "Output/metrics/experiment_metrics_summary.json"
os.makedirs("Output/metrics", exist_ok=True)
summary_dict = {}
if os.path.exists(metrics_file):
    try:
        with open(metrics_file, "r", encoding="utf-8") as f:
            summary_dict = json.load(f)
    except Exception:
        summary_dict = {}

summary_dict["m08_indobert_cw"] = {
    "No": 7,
    "Model": "IndoBERTweet-LoRA CW",
    "Strategi Balancing": "Class Weight (Cost-Sensitive)",
    "Arsitektur / Backbone": "indolem/indobertweet-base",
    "Hiperparameter": "r: 8, a: 16, lr: 2e-4, ep: 5",
    "Train Accuracy (%)": round(train_acc * 100, 2),
    "Train Macro F1 (%)": round(train_f1 * 100, 2),
    "Test Accuracy (%)": round(test_acc * 100, 2),
    "Macro Precision (%)": round(test_prec * 100, 2),
    "Macro Recall (%)": round(test_rec * 100, 2),
    "Macro F1 (%)": round(test_f1 * 100, 2),
    "Generalization Gap Acc (%)": round(gap_acc, 2),
    "Generalization Gap F1 (%)": round(gap_f1, 2),
    "Recall Netral (%)": round(recall_netral * 100, 2)
}

with open(metrics_file, "w", encoding="utf-8") as f:
    json.dump(summary_dict, f, indent=4)
print(f"\\n[SAVE METRICS] Metrik Train and Test tersimpan di: {metrics_file}")
"""
                cell.source = cell.source.rstrip() + save_code
                print("  [UPDATED] 08_indobert_class_weight.ipynb cell d.2")
            break
    with open(path08, "w", encoding="utf-8") as f:
        nbformat.write(nb08, f)

    # 09
    path09 = os.path.join(nb_dir, "09_indobert_oversampling.ipynb")
    with open(path09, "r", encoding="utf-8") as f:
        nb09 = nbformat.read(f, as_version=4)
    for cell in nb09.cells:
        if cell.cell_type == "code" and "d.2. Evaluasi Ganda" in cell.source:
            if "metrics_file" not in cell.source:
                save_code = """

# Simpan Metrik ke File Master JSON untuk Dipanggil Dinamis di Summary Model
metrics_file = "Output/metrics/experiment_metrics_summary.json"
os.makedirs("Output/metrics", exist_ok=True)
summary_dict = {}
if os.path.exists(metrics_file):
    try:
        with open(metrics_file, "r", encoding="utf-8") as f:
            summary_dict = json.load(f)
    except Exception:
        summary_dict = {}

summary_dict["m09_indobert_ros"] = {
    "No": 8,
    "Model": "IndoBERTweet-LoRA ROS",
    "Strategi Balancing": "Random Over-Sampling (ROS)",
    "Arsitektur / Backbone": "indolem/indobertweet-base",
    "Hiperparameter": "r: 8, a: 16, lr: 2e-4, ep: 5",
    "Train Accuracy (%)": round(train_acc * 100, 2),
    "Train Macro F1 (%)": round(train_f1 * 100, 2),
    "Test Accuracy (%)": round(test_acc * 100, 2),
    "Macro Precision (%)": round(test_prec * 100, 2),
    "Macro Recall (%)": round(test_rec * 100, 2),
    "Macro F1 (%)": round(test_f1 * 100, 2),
    "Generalization Gap Acc (%)": round(gap_acc, 2),
    "Generalization Gap F1 (%)": round(gap_f1, 2),
    "Recall Netral (%)": round(recall_netral * 100, 2)
}

with open(metrics_file, "w", encoding="utf-8") as f:
    json.dump(summary_dict, f, indent=4)
print(f"\\n[SAVE METRICS] Metrik Train and Test tersimpan di: {metrics_file}")
"""
                cell.source = cell.source.rstrip() + save_code
                print("  [UPDATED] 09_indobert_oversampling.ipynb cell d.2")
            break
    with open(path09, "w", encoding="utf-8") as f:
        nbformat.write(nb09, f)

    # 10
    path10 = os.path.join(nb_dir, "10_indobert_undersampling.ipynb")
    with open(path10, "r", encoding="utf-8") as f:
        nb10 = nbformat.read(f, as_version=4)
    for cell in nb10.cells:
        if cell.cell_type == "code" and "d.2. Evaluasi Ganda" in cell.source:
            if "metrics_file" not in cell.source:
                save_code = """

# Simpan Metrik ke File Master JSON untuk Dipanggil Dinamis di Summary Model
metrics_file = "Output/metrics/experiment_metrics_summary.json"
os.makedirs("Output/metrics", exist_ok=True)
summary_dict = {}
if os.path.exists(metrics_file):
    try:
        with open(metrics_file, "r", encoding="utf-8") as f:
            summary_dict = json.load(f)
    except Exception:
        summary_dict = {}

summary_dict["m10_indobert_rus"] = {
    "No": 9,
    "Model": "IndoBERTweet-LoRA RUS",
    "Strategi Balancing": "Random Under-Sampling (RUS)",
    "Arsitektur / Backbone": "indolem/indobertweet-base",
    "Hiperparameter": "r: 8, a: 16, lr: 2e-4, ep: 5",
    "Train Accuracy (%)": round(train_acc * 100, 2),
    "Train Macro F1 (%)": round(train_f1 * 100, 2),
    "Test Accuracy (%)": round(test_acc * 100, 2),
    "Macro Precision (%)": round(test_prec * 100, 2),
    "Macro Recall (%)": round(test_rec * 100, 2),
    "Macro F1 (%)": round(test_f1 * 100, 2),
    "Generalization Gap Acc (%)": round(gap_acc, 2),
    "Generalization Gap F1 (%)": round(gap_f1, 2),
    "Recall Netral (%)": round(recall_netral * 100, 2)
}

with open(metrics_file, "w", encoding="utf-8") as f:
    json.dump(summary_dict, f, indent=4)
print(f"\\n[SAVE METRICS] Metrik Train and Test tersimpan di: {metrics_file}")
"""
                cell.source = cell.source.rstrip() + save_code
                print("  [UPDATED] 10_indobert_undersampling.ipynb cell d.2")
            break
    with open(path10, "w", encoding="utf-8") as f:
        nbformat.write(nb10, f)

    # 11
    path11 = os.path.join(nb_dir, "11_indobert_smote.ipynb")
    with open(path11, "r", encoding="utf-8") as f:
        nb11 = nbformat.read(f, as_version=4)
    for cell in nb11.cells:
        if cell.cell_type == "code" and "d.2. Evaluasi Ganda" in cell.source:
            if "metrics_file" not in cell.source:
                save_code = """

# Simpan Metrik ke File Master JSON untuk Dipanggil Dinamis di Summary Model
metrics_file = "Output/metrics/experiment_metrics_summary.json"
os.makedirs("Output/metrics", exist_ok=True)
summary_dict = {}
if os.path.exists(metrics_file):
    try:
        with open(metrics_file, "r", encoding="utf-8") as f:
            summary_dict = json.load(f)
    except Exception:
        summary_dict = {}

summary_dict["m11_indobert_smote"] = {
    "No": 10,
    "Model": "IndoBERTweet-LoRA SMOTE",
    "Strategi Balancing": "SMOTE (Sentence Latent Space)",
    "Arsitektur / Backbone": "indolem/indobertweet-base",
    "Hiperparameter": "r: 8, a: 16, lr: 2e-4, ep: 5",
    "Train Accuracy (%)": round(train_acc * 100, 2),
    "Train Macro F1 (%)": round(train_f1 * 100, 2),
    "Test Accuracy (%)": round(test_acc * 100, 2),
    "Macro Precision (%)": round(test_prec * 100, 2),
    "Macro Recall (%)": round(test_rec * 100, 2),
    "Macro F1 (%)": round(test_f1 * 100, 2),
    "Generalization Gap Acc (%)": round(gap_acc, 2),
    "Generalization Gap F1 (%)": round(gap_f1, 2),
    "Recall Netral (%)": round(recall_netral * 100, 2)
}

with open(metrics_file, "w", encoding="utf-8") as f:
    json.dump(summary_dict, f, indent=4)
print(f"\\n[SAVE METRICS] Metrik Train and Test tersimpan di: {metrics_file}")
"""
                cell.source = cell.source.rstrip() + save_code
                print("  [UPDATED] 11_indobert_smote.ipynb cell d.2")
            break
    with open(path11, "w", encoding="utf-8") as f:
        nbformat.write(nb11, f)

    # 12
    path12 = os.path.join(nb_dir, "12_tapt_indobert_lora.ipynb")
    with open(path12, "r", encoding="utf-8") as f:
        nb12 = nbformat.read(f, as_version=4)
    for cell in nb12.cells:
        if cell.cell_type == "code" and "d.2. Evaluasi Ganda" in cell.source:
            if "m08_tapt_indobert_lora" in cell.source:
                cell.source = cell.source.replace("m08_tapt_indobert_lora", "m12_tapt_indobert_lora")
                cell.source = cell.source.replace('"No": 7,', '"No": 11,')
                cell.source = cell.source.replace('"Strategi Balancing": "Domain Adaptation (MLM)",', '"Strategi Balancing": "Domain Adaptation (MLM) + LoRA",')
                print("  [UPDATED] 12_tapt_indobert_lora.ipynb cell d.2: changed key to m12_tapt_indobert_lora and No: 11")
            break
    with open(path12, "w", encoding="utf-8") as f:
        nbformat.write(nb12, f)

if __name__ == "__main__":
    update_notebooks_in_dir("notebooks")
    update_notebooks_in_dir("script_thesis")
    print("\nAll notebooks updated successfully!")
