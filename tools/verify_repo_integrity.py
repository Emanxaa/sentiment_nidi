"""Verifikasi integritas menyeluruh artefak eksperimen, metrik, McNemar, CM, dan naskah.

Menggunakan modul standar Python (`csv`, `json`, `math`, `re`, `hashlib`, `nbformat`, `PIL`)
tanpa ketergantungan pada `pyarrow` agar berjalan andal di seluruh lingkungan Windows maupun Linux.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path

import nbformat
from PIL import Image


def _read_csv_rows(path: str) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _sha256_valid_png(path: str) -> str:
    assert os.path.exists(path), f"Missing figure: {path}"
    with open(path, "rb") as f:
        raw = f.read()
    with Image.open(path) as img:
        img.verify()
    assert len(raw) > 1000, f"Suspiciously small PNG: {path} ({len(raw)} B)"
    return hashlib.sha256(raw).hexdigest()


def _cohen_kappa_3class(pa: list[str], pb: list[str]) -> float:
    n = len(pa)
    po = sum(x == y for x, y in zip(pa, pb)) / n
    labels = sorted(set(pa) | set(pb))
    pe = sum((pa.count(c) / n) * (pb.count(c) / n) for c in labels)
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def main() -> None:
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

    print("\n=== 2. VERIFYING SCRIPT_THESIS NOTEBOOKS MIRROR PARITY ===")
    st_nb_files = sorted([f for f in os.listdir("script_thesis") if f.endswith(".ipynb")])
    print(f"Total notebooks in script_thesis: {len(st_nb_files)}")
    assert st_nb_files == nb_files, f"Notebook filename mismatch: {st_nb_files} vs {nb_files}"
    for nb_file in nb_files:
        nb_a = nbformat.read(os.path.join("notebooks", nb_file), as_version=4)
        nb_b = nbformat.read(os.path.join("script_thesis", nb_file), as_version=4)
        assert nb_a == nb_b, f"Notebook mirror mismatch between notebooks/{nb_file} and script_thesis/{nb_file}"
    print("  [OK] All 13 notebook pairs in notebooks/ and script_thesis/ are 100% identical")

    print("\n=== 3. VERIFYING MASTER COMPARISON TABLE & 11-ROW PARITY ===")
    rows_master = _read_csv_rows("Output/predictions/tabel_komparasi_seluruh_model.csv")
    print(f"Total models in master comparison table: {len(rows_master)}")
    assert len(rows_master) == 11, f"Expected 11 models, got {len(rows_master)}"
    for row in rows_master:
        print(
            f"  {row['No']}. {row['Model']}: Train Acc {row['Train Accuracy (%)']}%, "
            f"Test Acc {row['Test Accuracy (%)']}%, Test F1 {row['Macro F1 (%)']}%, "
            f"Recall Netral {row['Recall Netral (%)']}%"
        )

    summary_11_paths = [
        "Output/metrics/tabel_komparasi_seluruh_model.csv",
        "script_thesis/outputs/metrics/tabel_komparasi_seluruh_model.csv",
        "Output/summary/master_summary.csv",
        "Output/summary/final_results_table.csv",
        "Output/metrics/master_model_comparison_empiris.csv",
        "Output/summary/master_model_comparison_empiris.csv",
        "script_thesis/outputs/metrics/master_model_comparison_empiris.csv",
        "script_thesis/outputs/metrics/master_summary.csv",
        "script_thesis/outputs/metrics/final_results_table.csv",
    ]
    for sp in summary_11_paths:
        srows = _read_csv_rows(sp)
        assert len(srows) == 11, f"Expected 11 rows in {sp}, got {len(srows)}"
        assert [int(r["No"]) for r in srows] == list(range(1, 12)), f"Bad model numbering in {sp}"
    print(f"  [OK] All {len(summary_11_paths) + 1} master/summary CSVs contain exactly 11 deduplicated models")

    print("\n=== 4. VERIFYING EXPERIMENT METRICS SUMMARY JSON ===")
    json_paths = [
        "Output/metrics/experiment_metrics_summary.json",
        "script_thesis/outputs/metrics/experiment_metrics_summary.json",
    ]
    json_ref = None
    for json_path in json_paths:
        assert os.path.exists(json_path), f"File not found: {json_path}"
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"  [OK] {json_path}: {len(data)} models registered")
        assert len(data) == 11, f"Expected 11 models in {json_path}, got {len(data)}"
        numbers = sorted(m["No"] for m in data.values())
        assert numbers == list(range(1, 12)), f"Expected models 1..11, got {numbers}"
        if json_ref is None:
            json_ref = data
        else:
            assert data == json_ref, f"JSON mirror mismatch in {json_path}"
    assert json_ref["m11_indobert_smote"]["Test Accuracy (%)"] == 73.82
    assert json_ref["m11_indobert_smote"]["Macro F1 (%)"] == 69.79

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
            size_mb = os.path.getsize(full) / (1024 * 1024)
            print(f"  [FILE] {item} ({size_mb:.2f} MB)")

    print("\n=== 6. VERIFYING COMPLETE 55-PAIR MCNEMAR TABLES (11C2) & KAPPA 3-CLASS ===")
    mcnemar_paths = [
        "Output/metrics/tabel_uji_mcnemar.csv",
        "Output/summary/tabel_uji_mcnemar.csv",
        "script_thesis/outputs/metrics/tabel_uji_mcnemar.csv",
    ]
    ref_rows = None
    for m_path in mcnemar_paths:
        assert os.path.exists(m_path), f"McNemar file missing: {m_path}"
        m_rows = _read_csv_rows(m_path)
        assert len(m_rows) == 55, f"Expected 55 pairs (11C2) in {m_path}, got {len(m_rows)}"
        seen_pairs = set()
        for r in m_rows:
            a = int(r["a (Keduanya Benar)"])
            b = int(r["b (A Benar, B Salah)"])
            c = int(r["c (A Salah, B Benar)"])
            d = int(r["d (Keduanya Salah)"])
            assert a + b + c + d == 1730, f"Contingency sum != 1730 in {m_path}"
            seen_pairs.add(r["Pasangan Model (A vs B)"])
            chi2_ed = ((abs(b - c) - 1.0) ** 2) / (b + c)
            assert abs(chi2_ed - float(r["Chi2 (Edwards)"])) < 1e-3, f"Chi2 mismatch in {r}"
        assert len(seen_pairs) == 55, f"Duplicate pairs in {m_path}"
        if ref_rows is None:
            ref_rows = m_rows
        else:
            assert m_rows == ref_rows, f"Mismatch between {m_path} and {mcnemar_paths[0]}"
        sig_cnt = sum(1 for r in m_rows if r["Keputusan Statistik"] == "H0 Ditolak (Signifikan)")
        print(f"  [OK] {m_path}: 55/55 pairs verified ({sig_cnt}/55 significant)")

    print("\n=== 7. VERIFYING 11 CANONICAL PREDICTION CSVs & DIRECT KAPPA RECOMPUTATION ===")
    name_to_file = {
        "LSTM Baseline": "pred_emp_lstm_baseline_s42.csv",
        "LSTM Class Weight": "pred_emp_lstm_class_weight_s42.csv",
        "LSTM ROS": "pred_emp_lstm_ros_s42.csv",
        "LSTM RUS": "pred_emp_lstm_rus_s42.csv",
        "LSTM SMOTE": "pred_emp_lstm_smote_s42.csv",
        "IndoBERTweet-LoRA (Vanilla)": "indobert_p1_sweep_test_predictions.csv",
        "IndoBERTweet-LoRA CW": "pred_emp_class_weight_s42.csv",
        "IndoBERTweet-LoRA ROS": "pred_emp_ros_s42.csv",
        "IndoBERTweet-LoRA RUS": "pred_emp_rus_s42.csv",
        "IndoBERTweet-LoRA SMOTE": "pred_emp_smote_s42.csv",
        "TAPT IndoBERT-LoRA": "indobert_p2_tapt_test_predictions.csv",
    }
    for pred_dir in ["Output/predictions", "script_thesis/outputs/predictions"]:
        for fn in name_to_file.values():
            fp = os.path.join(pred_dir, fn)
            assert os.path.exists(fp), f"Missing prediction CSV: {fp}"
            p_rows = _read_csv_rows(fp)
            assert len(p_rows) == 1730, f"Expected 1730 rows in {fp}, got {len(p_rows)}"
        print(f"  [OK] {pred_dir}: all 11 canonical prediction CSVs present (1,730 rows each)")

    preds_by_name = {
        m_name: [r["label_prediksi"] for r in _read_csv_rows(os.path.join("Output/predictions", fn))]
        for m_name, fn in name_to_file.items()
    }
    for r in ref_rows:
        ma, mb = r["Pasangan Model (A vs B)"].split(" vs ")
        k_exact = round(_cohen_kappa_3class(preds_by_name[ma], preds_by_name[mb]), 4)
        assert abs(k_exact - float(r["Cohen Kappa (kappa)"])) < 1e-4, f"Kappa mismatch on {r}"
    print("  [OK] All 55 Cohen Kappa (3-class) values match Output/predictions/*.csv to 4 decimals")

    print("\n=== 8. VERIFYING 11 CM PNGs, GRID, 4-PANEL CHART & MCNEMAR FIGURES ===")
    shared_figs = [
        "cm_02_lstm_baseline.png",
        "cm_03_lstm_class_weight.png",
        "cm_04_lstm_oversampling.png",
        "cm_05_lstm_undersampling.png",
        "cm_06_lstm_smote.png",
        "cm_07_indobert_lora.png",
        "cm_08_indobert_class_weight.png",
        "cm_09_indobert_oversampling.png",
        "cm_10_indobert_undersampling.png",
        "cm_11_indobert_smote.png",
        "cm_12_tapt_indobert_lora.png",
        "comparison_confusion_matrix_grid.png",
        "model_comparison_metrics.png",
    ]
    for fig_name in shared_figs:
        h_out = _sha256_valid_png(os.path.join("Output/figures", fig_name))
        h_st = _sha256_valid_png(os.path.join("script_thesis/outputs/figures", fig_name))
        assert h_out == h_st, f"Hash mismatch for {fig_name} between Output/figures and script_thesis/outputs/figures"
    h_mc_out = _sha256_valid_png("Output/summary/mcnemar_contingency_matrix.png")
    h_mc_st = _sha256_valid_png("script_thesis/outputs/figures/mcnemar_contingency_matrix.png")
    assert h_mc_out == h_mc_st, "Hash mismatch for mcnemar_contingency_matrix.png"
    print(f"  [OK] All {len(shared_figs)} Output/figures PNGs + mcnemar_contingency_matrix.png verified & SHA256-matched")

    print("\n=== 9. VERIFYING NOTEBOOK SCENARIO B/C TEXT, NOTEBOOK 11 d.2, NOTEBOOK 13 CELL 4, AND DOCS ===")
    for nb_file in nb_files:
        nb = nbformat.read(os.path.join("notebooks", nb_file), as_version=4)
        for cell in nb.cells:
            assert "Positif: 60%" not in cell.source, f"Inverted Scenario B text in {nb_file}"
            assert "Positif: 80%" not in cell.source, f"Inverted Scenario C text in {nb_file}"

    nb11 = nbformat.read("notebooks/11_indobert_smote.ipynb", as_version=4)
    txt13 = "".join(o.get("text", "") for o in nb11.cells[13].get("outputs", []) if o.get("output_type") == "stream")
    assert "73.82%" in txt13 and "69.79%" in txt13 and "74.86%" not in txt13, "Mismatch in 11_indobert_smote cell 13"

    nb13 = nbformat.read("notebooks/13_summary_model.ipynb", as_version=4)
    c4_out_text = "".join(o.get("text", "") for o in nb13.cells[4].get("outputs", []) if o.get("output_type") == "stream")
    assert "memuat 11 data evaluasi model" in c4_out_text, f"Unexpected Cell 4 stdout: {c4_out_text}"
    c4_html = nb13.cells[4].outputs[1]["data"]["text/html"]
    tr_cnt = len(re.findall(r"<tr\b", c4_html))
    assert tr_cnt == 12, f"Expected 12 <tr> (header + 11 models) in 13_summary cell 4 HTML, got {tr_cnt}"

    for doc_path in [
        "SUMMARY_MODEL.md",
        "script_thesis/SUMMARY_MODEL.md",
        "README.md",
        "script_thesis/README.md",
        "EXPERIMENT_REGISTRY.md",
        "PANDUAN_REPRODUKSI_LENGKAP.md",
        "script_thesis/PANDUAN_REPRODUKSI_LENGKAP.md",
        "script_thesis/PANDUAN_NAVIGASI_DAN_RUN.md",
        "docs/PANDUAN_ZOOM_REVIEW.md",
        "script_thesis/PANDUAN_ZOOM_REVIEW.md",
        "docs/PANDUAN_TEORITIS_DAN_METODOLOGIS_PELATIHAN_MODEL.md",
        "script_thesis/PANDUAN_TEORITIS_DAN_METODOLOGIS_PELATIHAN_MODEL.md",
        "script_thesis/draft_thesis/BAB_4_HASIL_DAN_PEMBAHASAN.md",
        "script_thesis/draft_thesis/BAB_4_HASIL_DAN_PEMBAHASAN.html",
    ]:
        txt = Path(doc_path).read_text(encoding="utf-8")
        assert "74.86" not in txt and "74,86" not in txt, f"Stale 74.86 found in {doc_path}"
        assert "71.35" not in txt and "71,35" not in txt, f"Stale 71.35 found in {doc_path}"
        assert r"P_o = \frac{a + d}{N}" not in txt, f"Stale 2x2 Po formula found in {doc_path}"
    print("  [OK] Active docs, notebooks 02..13, HTML Bab 4, and formulas are 100% consistent")

    print("\n=== ALL INTEGRITY CHECKS PASSED PERFECTLY! ===")


if __name__ == "__main__":
    main()
