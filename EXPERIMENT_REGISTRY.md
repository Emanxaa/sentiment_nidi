# Master Experiment Registry — Thesis Sentiment Benchmark

**Project:** Indonesian Disaster Sentiment Analysis (LSTM vs IndoBERTweet-LoRA)  
**Dataset:** `Data/processed/banjir_processed_v2.csv` ($n=8,648$, 80:20 Stratified Partition)  
**Hardware Baseline:** Nvidia Tesla T4 (Kaggle Cloud)  
**Primary Evaluation Metric:** Macro F1-Score  

---

## 1. Official Master Experiment Log

| Experiment ID | Architecture | Text Input | Balancing Technique | LoRA Config | Learning Rate | Test Macro F1 (%) | Test Accuracy (%) | Status |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **LSTM-M3** | BiLSTM | `processed_text_v2` | None (Natural) | N/A | 1e-3 | 64.95% | 72.45% | **COMPLETED (LSTM Ref)** |
| **LSTM-M4** | BiLSTM | `processed_text_v2` | Class Weight | N/A | 1e-3 | 63.26% | 71.21% | **COMPLETED (LSTM Ref)** |
| **LSTM-M5** | BiLSTM | `processed_text_v2` | Random Oversampling | N/A | 1e-3 | 64.81% | 72.83% | **COMPLETED (LSTM Ref)** |
| **LSTM-M6** | BiLSTM | `processed_text_v2` | Random Undersampling| N/A | 1e-3 | 62.01% | 68.96% | **COMPLETED (LSTM Ref)** |
| **LSTM-M7** | BiLSTM | `processed_text_v2` | SMOTE (Sequence) | N/A | 1e-3 | 64.12% | 71.85% | **COMPLETED (LSTM Ref)** |
| **IB-B03-LEG**| IndoBERT-LoRA | `text_with_emoticon`| None (Natural) | r=16, a=32, d=0.3 | 2e-4 | 73.45% | 78.73% | **COMPLETED (Legacy Trial)** |
| **IB-B1-BASE**| IndoBERT-LoRA | `processed_text_v2` | None (Natural) | r=16, a=32, d=0.1 | 2e-5 | 51.72% | 69.04% | **COMPLETED (B1 Default, 3 Seeds)** |
| **B1.1-clean** | IndoBERT-LoRA | `clean_text` | None (Natural) | r=16, a=32, d=0.1 | 2e-5 | 29.66% (Val: 27.81%) | 56.47% | **COMPLETED (B1.1 Ablation)** |
| **B1.1-v2**    | IndoBERT-LoRA | `processed_text_v2` | None (Natural) | r=16, a=32, d=0.1 | 2e-5 | 31.34% (Val: 30.28%) | 57.05% | **COMPLETED (B1.1 Official Selected Input)** |
| **IB-B2-LEG** | IndoBERT-LoRA | `text_with_emoticon`| None (Natural) | r=16, a=32, d=0.3 | 2e-4 | 54.44% (Val: 51.63%) | 68.21% | **COMPLETED (Legacy Reprod)** |
| **IB-B2-LR**  | IndoBERT-LoRA | `processed_text_v2` | None (Natural) | r=16, a=32, d=0.1 | Sweep [1e-5..2e-4] | Best 55.16% (Val: 52.55%) | 68.67% | **COMPLETED (LR Winner: 2e-4)** |
| **IB-B2-LORA**| IndoBERT-LoRA | `processed_text_v2` | None (Natural) | Sweep 6 Configs | 2e-4 | 55.16% (Val: 52.55%) | 68.67% | **COMPLETED (LoRA Winner: 8/16/0.05)**|
| **IB-B2-OPT** | IndoBERT-LoRA | `processed_text_v2` | None (Natural) | r=8, a=16, d=0.05 | 2e-4 | 55.16% (Val: 52.55%) | 68.67% | **COMPLETED (Official B2 Baseline)** |
| **IB-B2.5-FOR**| IndoBERT-LoRA | `text_bert` vs `v2` | None (Natural) | Forensic Audit | 2e-4 | 73.45% (Checkpoint-780) | 78.73% | **COMPLETED (Forensic Audit & Verification)** |
| **IB-B3-CW**  | IndoBERT-LoRA | `data_clean_final` | Class Weight | r=8, a=16, d=0.05 | 2e-4 | **73.10%** | **76.30%** | **COMPLETED (Kaggle GPU Seed 42)** |
| **IB-B4-ROS** | IndoBERT-LoRA | `data_clean_final` | Random Oversampling | r=8, a=16, d=0.05 | 2e-4 | **73.93%** | **77.57%** | **COMPLETED (Kaggle GPU Seed 42)** |
| **IB-B5-RUS** | IndoBERT-LoRA | `data_clean_final` | Random Undersampling| r=8, a=16, d=0.05 | 2e-4 | **72.67%** | **75.78%** | **COMPLETED (Kaggle GPU Seed 42)** |
| **IB-B6-SMOTE**| IndoBERT-LoRA | `data_clean_final` | SMOTE (Hidden 768d)| r=8, a=16, d=0.05 | 2e-4 | **71.35%** | **74.86%** | **COMPLETED (Kaggle GPU Seed 42)** |
| **IB-B7-TAPT** | TAPT IndoBERT | `data_clean_final` | Domain MLM + LoRA  | r=16, a=32, d=0.1 | 5e-5 / 2e-4 | **74.61%** | **80.06%** | **COMPLETED (Overall Champion)** |
| **IB-B8-SYN**  | Cross-Model   | Master Holdout ($n=1.730$) | All Strategies | All Architectures | — | **74.61%** (TAPT) | **80.06%** | **COMPLETED (McNemar & Kappa Verified)**|

---

## 2. Registry Update Protocol

1. **Immutability of Reference Rows:** Baseline LSTM rows (`LSTM-M3` through `LSTM-M7`) and historical benchmarks are locked and must never be altered.
2. **Automatic Metric Logging:** Future milestone execution scripts must populate the respective row upon passing verification checks.
3. **Status Taxonomy:**
   * `PLANNED`: Configuration specified; awaiting execution.
   * `RUNNING`: Kernel currently active on Kaggle GPU.
   * `COMPLETED`: 3 seeds verified, artifacts stored, report generated.
   * `REJECTED`: Gated failure (e.g. divergence or metric regression).
