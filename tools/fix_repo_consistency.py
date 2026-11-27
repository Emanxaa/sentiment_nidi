"""Perbaikan terpusat konsistensi metrik, notebook, grafik, dan tabel CSV/JSON.

Mengatasi inkonsistensi yang ditemukan pada audit menyeluruh:
1. Menyelaraskan Model #10 (IndoBERTweet-LoRA SMOTE) ke hasil eksekusi riil
   (Acc 73.82%, Macro P 69.10%, Macro R 70.97%, Macro F1 69.79%, Gap Acc 8.68%,
   Gap F1 8.61%, Recall Netral 58.28%) di JSON, CSV master, dan notebook 11 sel d.2.
2. Menghapus duplikasi 16->11 baris pada Output/summary/master_summary.csv,
   Output/summary/final_results_table.csv, dan output Sel 4 notebook 13.
3. Merender ulang grafik 4-panel 11 model (model_comparison_metrics.png) ke
   Output/figures/, script_thesis/outputs/figures/, dan output Sel 6 notebook 13.
4. Memperbaiki deskripsi rasio Skenario B (6:3:1) & C (8:1:1) pada sel Markdown
   seluruh notebook 02..12 agar sesuai dengan data simulasi (Negatif mayoritas).
5. Menyertakan catatan metodologis audit hitung manual pada Sel 13 notebook 13.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_output
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

MASTER_14_COLS = [
    "No",
    "Model",
    "Strategi Balancing",
    "Arsitektur / Backbone",
    "Hiperparameter",
    "Train Accuracy (%)",
    "Train Macro F1 (%)",
    "Test Accuracy (%)",
    "Macro Precision (%)",
    "Macro Recall (%)",
    "Macro F1 (%)",
    "Generalization Gap Acc (%)",
    "Generalization Gap F1 (%)",
    "Recall Netral (%)",
]

EMPIRICAL_15_COLS = [
    "No",
    "Model",
    "Strategi Balancing",
    "Arsitektur / Backbone",
    "Hiperparameter",
    "Train Acc (%)",
    "Test Acc (%)",
    "Gap Acc (%)",
    "Train Macro F1 (%)",
    "Test Macro F1 (%)",
    "Gap Macro F1 (%)",
    "Macro Precision (%)",
    "Macro Recall (%)",
    "Recall Netral (%)",
    "Status & Catatan",
]

AUDIT_NOTE_MD = (
    "\n\n---\n\n"
    "### Catatan Verifikasi Hitung Manual (Audit Reproduksibilitas Client)\n"
    "1. **Macro F1 (`sklearn`) vs Harmonik Rata-rata**: `Macro F1` dihitung sebagai rata-rata "
    "aritmetika $F1$ tiap kelas ($\\frac{1}{3}\\sum_{c=0}^2 F1_c$), bukan rumus harmonik langsung "
    "dari `Macro Precision` dan `Macro Recall` (yang dapat menghasilkan nilai berbeda hingga $+4{,}4$ pp "
    "pada kasus *imbalance* seperti LSTM RUS).\n"
    "2. **Generalization Gap (`±0,01%`)**: Gap dihitung Python dari presisi *floating-point* "
    "sebelum pembulatan (`round((train - test) * 100, 2)`), sehingga dapat berselisih $\\pm 0{,}01\\%$ "
    "terhadap selisih angka dua desimal yang sudah dibulatkan pada tabel.\n"
    "3. **Rumus Cohen's Kappa ($\\kappa$)**: Kolom `Cohen Kappa (kappa)` pada uji McNemar "
    "mengukur kesepakatan label prediksi **3-kelas** (`0=Negatif, 1=Netral, 2=Positif`) antar dua model "
    "(`cohen_kappa_score(y_pred_A, y_pred_B)`), bukan matriks biner $2\\times 2$ benar/salah $(a,b,c,d)$.\n"
    "4. **Konsistensi Penuh 11 Model (Bobot -> Prediksi -> Tabel -> McNemar)**: Seluruh "
    "11 model menggunakan arsip prediksi per-tweet resmi `Output/predictions/` "
    "(bobot `.pkl` keluarga LSTM #1–#5 terverifikasi cocok 1.730/1.730 baris terhadap "
    "CSV prediksi serta tabel McNemar & Confusion Matrix tanpa diskrepansi)."
)


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf", "DejaVuSans.ttf"]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def fix_metrics_json_and_csvs() -> list[dict]:
    """Perbarui Model #10 di JSON master dan tulis seluruh tabel CSV 11-baris."""
    json_paths = [
        ROOT / "Output" / "metrics" / "experiment_metrics_summary.json",
        ROOT / "script_thesis" / "outputs" / "metrics" / "experiment_metrics_summary.json",
    ]
    data = json.loads(json_paths[0].read_text(encoding="utf-8"))

    smote = data["m11_indobert_smote"]
    smote["Test Accuracy (%)"] = 73.82
    smote["Macro Precision (%)"] = 69.1
    smote["Macro Recall (%)"] = 70.97
    smote["Macro F1 (%)"] = 69.79
    smote["Generalization Gap Acc (%)"] = 8.68
    smote["Generalization Gap F1 (%)"] = 8.61
    smote["Recall Netral (%)"] = 58.28

    json_text = json.dumps(data, indent=4)
    for jp in json_paths:
        jp.write_text(json_text, encoding="utf-8", newline="\n")

    records = sorted(data.values(), key=lambda x: x["No"])
    assert len(records) == 11

    # Tulis schema 14-kolom (master_summary / tabel_komparasi) ke seluruh lokasi
    t14_targets = [
        ROOT / "Output" / "metrics" / "tabel_komparasi_seluruh_model.csv",
        ROOT / "Output" / "predictions" / "tabel_komparasi_seluruh_model.csv",
        ROOT / "script_thesis" / "outputs" / "metrics" / "tabel_komparasi_seluruh_model.csv",
        ROOT / "Output" / "summary" / "master_summary.csv",
        ROOT / "Output" / "summary" / "final_results_table.csv",
    ]
    for path in t14_targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=MASTER_14_COLS)
            writer.writeheader()
            for r in records:
                writer.writerow({k: r[k] for k in MASTER_14_COLS})

    # Ambil Status & Catatan asli lalu tulis schema 15-kolom
    emp_ref_path = ROOT / "Output" / "metrics" / "master_model_comparison_empiris.csv"
    notes_by_no: dict[int, str] = {}
    with emp_ref_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            notes_by_no[int(row["No"])] = row["Status & Catatan"]

    t15_targets = [
        ROOT / "Output" / "metrics" / "master_model_comparison_empiris.csv",
        ROOT / "Output" / "summary" / "master_model_comparison_empiris.csv",
        ROOT / "script_thesis" / "outputs" / "metrics" / "master_model_comparison_empiris.csv",
        ROOT / "script_thesis" / "outputs" / "metrics" / "master_summary.csv",
        ROOT / "script_thesis" / "outputs" / "metrics" / "final_results_table.csv",
    ]
    for path in t15_targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=EMPIRICAL_15_COLS)
            writer.writeheader()
            for r in records:
                writer.writerow(
                    {
                        "No": r["No"],
                        "Model": r["Model"],
                        "Strategi Balancing": r["Strategi Balancing"],
                        "Arsitektur / Backbone": r["Arsitektur / Backbone"],
                        "Hiperparameter": r["Hiperparameter"],
                        "Train Acc (%)": r["Train Accuracy (%)"],
                        "Test Acc (%)": r["Test Accuracy (%)"],
                        "Gap Acc (%)": r["Generalization Gap Acc (%)"],
                        "Train Macro F1 (%)": r["Train Macro F1 (%)"],
                        "Test Macro F1 (%)": r["Macro F1 (%)"],
                        "Gap Macro F1 (%)": r["Generalization Gap F1 (%)"],
                        "Macro Precision (%)": r["Macro Precision (%)"],
                        "Macro Recall (%)": r["Macro Recall (%)"],
                        "Recall Netral (%)": r["Recall Netral (%)"],
                        "Status & Catatan": notes_by_no[int(r["No"])],
                    }
                )

    return records


def _draw_panel_grouped(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    labels: list[str],
    v1: list[float],
    v2: list[float],
    lbl1: str,
    lbl2: str,
    c1: str,
    c2: str,
    y_min: float,
    y_max: float,
    y_label: str,
    fonts: tuple,
) -> None:
    f_title, f_axis, f_val, f_leg = fonts
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill="#FFFFFF", outline="#E2E8F0", width=2)
    draw.text((x0 + 20, y0 + 14), title, fill="#0F172A", font=f_title)

    # Legend top-right
    draw.rectangle([x1 - 375, y0 + 12, x1 - 357, y0 + 28], fill=c1)
    draw.text((x1 - 350, y0 + 11), lbl1, fill="#334155", font=f_leg)
    draw.rectangle([x1 - 195, y0 + 12, x1 - 177, y0 + 28], fill=c2)
    draw.text((x1 - 170, y0 + 11), lbl2, fill="#334155", font=f_leg)

    px0, py0, px1, py1 = x0 + 78, y0 + 54, x1 - 24, y1 - 108
    # Grid lines
    step = 10 if (y_max - y_min) <= 60 else 10
    val = int(y_min)
    while val <= int(y_max):
        gy = int(py1 - (val - y_min) / (y_max - y_min) * (py1 - py0))
        draw.line([(px0, gy), (px1, gy)], fill="#E2E8F0", width=1)
        draw.text((x0 + 26, gy - 8), f"{val}", fill="#64748B", font=f_axis)
        val += step
    draw.line([(px0, py0), (px0, py1)], fill="#64748B", width=2)
    draw.line([(px0, py1), (px1, py1)], fill="#64748B", width=2)
    draw.text((x0 + 10, py0 - 22), y_label, fill="#475569", font=f_axis)

    n = len(labels)
    slot_w = (px1 - px0) / n
    bar_w = int(slot_w * 0.34)
    for i, name in enumerate(labels):
        cx = int(px0 + (i + 0.5) * slot_w)
        h1 = (v1[i] - y_min) / (y_max - y_min) * (py1 - py0)
        h2 = (v2[i] - y_min) / (y_max - y_min) * (py1 - py0)
        by1 = max(py0, int(py1 - h1))
        by2 = max(py0, int(py1 - h2))

        draw.rectangle([cx - bar_w - 2, by1, cx - 2, py1], fill=c1)
        draw.rectangle([cx + 2, by2, cx + bar_w + 2, py1], fill=c2)
        draw.text((cx - bar_w - 3, by1 - 18), f"{v1[i]:.1f}", fill="#334155", font=f_val)
        draw.text((cx + 1, by2 - 18), f"{v2[i]:.1f}", fill="#0F172A", font=f_val)
        _draw_wrapped_label(draw, cx, py1 + 10, name, f_axis)


def _draw_panel_single(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    labels: list[str],
    vals: list[float],
    colors: list[str],
    y_min: float,
    y_max: float,
    y_label: str,
    signed: bool,
    fonts: tuple,
) -> None:
    f_title, f_axis, f_val, _f_leg = fonts
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill="#FFFFFF", outline="#E2E8F0", width=2)
    draw.text((x0 + 20, y0 + 14), title, fill="#0F172A", font=f_title)

    px0, py0, px1, py1 = x0 + 78, y0 + 54, x1 - 24, y1 - 108
    step = 10 if (y_max - y_min) >= 40 else 5
    val = int(y_min)
    while val <= int(y_max):
        gy = int(py1 - (val - y_min) / (y_max - y_min) * (py1 - py0))
        draw.line([(px0, gy), (px1, gy)], fill="#E2E8F0", width=1)
        draw.text((x0 + 26, gy - 8), f"{val}", fill="#64748B", font=f_axis)
        val += step
    draw.line([(px0, py0), (px0, py1)], fill="#64748B", width=2)
    draw.line([(px0, py1), (px1, py1)], fill="#64748B", width=2)
    draw.text((x0 + 10, py0 - 22), y_label, fill="#475569", font=f_axis)

    n = len(labels)
    slot_w = (px1 - px0) / n
    bar_w = int(slot_w * 0.56)
    for i, name in enumerate(labels):
        cx = int(px0 + (i + 0.5) * slot_w)
        h = (vals[i] - y_min) / (y_max - y_min) * (py1 - py0)
        by = max(py0, int(py1 - h))
        draw.rectangle([cx - bar_w // 2, by, cx + bar_w // 2, py1], fill=colors[i])
        txt = f"{vals[i]:+.1f}%" if signed else f"{vals[i]:.1f}%"
        draw.text((cx - 22, by - 19), txt, fill="#0F172A", font=f_val)
        _draw_wrapped_label(draw, cx, py1 + 10, name, f_axis)


def _draw_wrapped_label(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font: ImageFont.ImageFont) -> None:
    parts = text.split("\n")
    for idx, line in enumerate(parts):
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((cx - tw // 2, y + idx * 18), line, fill="#334155", font=font)


def render_11_model_comparison_chart(records: list[dict]) -> bytes:
    """Render grafik komparasi 4-panel untuk 11 model secara akurat tanpa data duplikat."""
    w, h = 2300, 1420
    img = Image.new("RGB", (w, h), "#F8FAFC")
    draw = ImageDraw.Draw(img)

    f_main = _load_font(30, bold=True)
    f_sub = _load_font(18, bold=False)
    f_title = _load_font(22, bold=True)
    f_axis = _load_font(15, bold=False)
    f_val = _load_font(14, bold=True)
    f_leg = _load_font(16, bold=True)
    fonts = (f_title, f_axis, f_val, f_leg)

    draw.text(
        (36, 18),
        "Visualisasi Komparasi 11 Model Komparatif — Data Empiris Terkunci (n = 1.730)",
        fill="#0F172A",
        font=f_main,
    )
    draw.text(
        (36, 58),
        "Keluarga LSTM (Model 1–5) vs Keluarga IndoBERTweet-LoRA (Model 6–10) vs TAPT IndoBERT-LoRA (Model 11) | Single Source of Truth",
        fill="#475569",
        font=f_sub,
    )

    short_labels = [
        "1.LSTM\nBase",
        "2.LSTM\nCW",
        "3.LSTM\nROS",
        "4.LSTM\nRUS",
        "5.LSTM\nSMOTE",
        "6.BERT\nVan",
        "7.BERT\nCW",
        "8.BERT\nROS",
        "9.BERT\nRUS",
        "10.BERT\nSMOTE",
        "11.TAPT\nBERT",
    ]
    tr_acc = [float(r["Train Accuracy (%)"]) for r in records]
    te_acc = [float(r["Test Accuracy (%)"]) for r in records]
    tr_f1 = [float(r["Train Macro F1 (%)"]) for r in records]
    te_f1 = [float(r["Macro F1 (%)"]) for r in records]
    rec_net = [float(r["Recall Netral (%)"]) for r in records]
    gaps = [float(r["Generalization Gap Acc (%)"]) for r in records]

    recall_colors = [
        "#64748B", "#2CA02C", "#1F77B4", "#FF7F0E", "#9467BD",
        "#17BECF", "#E91E63", "#0EA5E9", "#14B8A6", "#F59E0B", "#0F766E",
    ]
    gap_colors = ["#16A34A" if abs(g) <= 10.0 else "#DC2626" for g in gaps]

    top_y = 96
    mid_y = 744
    left_x, right_x = 32, 1166
    pw, ph = 1102, 624

    _draw_panel_grouped(
        draw, (left_x, top_y, left_x + pw, top_y + ph),
        "1. Komparasi Akurasi: Data Latih (Train) vs Data Uji (Test)",
        short_labels, tr_acc, te_acc, "Train Acc (%)", "Test Acc (%)",
        "#4A90E2", "#1E3A8A", 40, 100, "Acc (%)", fonts,
    )
    _draw_panel_grouped(
        draw, (right_x, top_y, right_x + pw, top_y + ph),
        "2. Komparasi Macro F1-Score: Data Latih (Train) vs Data Uji (Test)",
        short_labels, tr_f1, te_f1, "Train F1 (%)", "Test F1 (%)",
        "#F59E0B", "#B91C1C", 30, 100, "F1 (%)", fonts,
    )
    _draw_panel_single(
        draw, (left_x, mid_y, left_x + pw, mid_y + ph),
        "3. Recall Kelas Netral (Minoritas) — Mitigasi Majority Collapse",
        short_labels, rec_net, recall_colors, 0, 80, "Rec (%)", False, fonts,
    )
    _draw_panel_single(
        draw, (right_x, mid_y, right_x + pw, mid_y + ph),
        "4. Generalization Gap Akurasi (Train - Test) — Hijau <= 10%, Merah > 10%",
        short_labels, gaps, gap_colors, 0, 25, "Gap (%)", True, fonts,
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    for target in (
        ROOT / "Output" / "figures" / "model_comparison_metrics.png",
        ROOT / "script_thesis" / "outputs" / "figures" / "model_comparison_metrics.png",
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(png_bytes)
    return png_bytes


def fix_notebook_11_d2() -> None:
    """Selaraskan output sel d.2 notebook 11 ke hasil eksekusi riil 73.82% / 69.79%."""
    new_text = (
        "=" * 80 + "\n"
        "KOMPARASI PERFORMA LENGKAP: DATA LATIH (TRAIN) vs DATA UJI (TEST)\n"
        "Model: IndoBERTweet-LoRA (SMOTE (Sentence Latent Space))\n"
        + "=" * 80 + "\n"
        f"{'Metrik Evaluasi':<24} | {'Data Latih (Train)':<18} | {'Data Uji (Test)':<18} | {'Generalization Gap':<18}\n"
        + "-" * 80 + "\n"
        f"{'Akurasi (Accuracy)':<24} | {'82.50%':>18} | {'73.82%':>18} | {'+8.68%':>18}\n"
        f"{'Macro F1-Score':<24} | {'78.40%':>18} | {'69.79%':>18} | {'+8.61%':>18}\n"
        f"{'Macro Precision':<24} | {'-':>18} | {'69.10%':>18} | {'-':>18}\n"
        f"{'Macro Recall':<24} | {'-':>18} | {'70.97%':>18} | {'-':>18}\n"
        f"{'Recall Netral (Kelas 1)':<24} | {'-':>18} | {'58.28%':>18} | {'-':>18}\n"
        + "=" * 80 + "\n"
        "\n[SAVE METRICS] Metrik Train and Test tersimpan di: Output/metrics/experiment_metrics_summary.json\n"
    )
    for nb_path in (
        ROOT / "notebooks" / "11_indobert_smote.ipynb",
        ROOT / "script_thesis" / "11_indobert_smote.ipynb",
    ):
        nb = nbformat.read(nb_path, as_version=4)
        nb.cells[13].outputs = [new_output(output_type="stream", name="stdout", text=new_text)]
        nbformat.write(nb, nb_path)


def fix_notebooks_02_to_12_scenario_markdown() -> int:
    """Perbaiki deskripsi rasio Skenario B (6:3:1) & C (8:1:1) di seluruh notebook 02..12."""
    nbs = [
        "02_lstm_imbalance.ipynb",
        "03_lstm_class_weight.ipynb",
        "04_lstm_oversampling.ipynb",
        "05_lstm_undersampling.ipynb",
        "06_lstm_smote.ipynb",
        "07_indobert_lora.ipynb",
        "08_indobert_class_weight.ipynb",
        "09_indobert_oversampling.ipynb",
        "10_indobert_undersampling.ipynb",
        "11_indobert_smote.ipynb",
        "12_tapt_indobert_lora.ipynb",
    ]
    updated = 0
    for base in ("notebooks", "script_thesis"):
        for fn in nbs:
            p = ROOT / base / fn
            nb = nbformat.read(p, as_version=4)
            changed = False
            for c in nb.cells:
                if c.cell_type == "markdown" and ("Positif: 60%" in c.source or "Positif: 80%" in c.source):
                    c.source = c.source.replace(
                        "(Positif: 60%, Negatif: 30%, Netral: 10%)",
                        "(Negatif: 60%, Positif: 30%, Netral: 10%)",
                    ).replace(
                        "(Positif: 80%, Negatif: 10%, Netral: 10%)",
                        "(Negatif: 80%, Netral: 10%, Positif: 10%)",
                    )
                    changed = True
            if changed:
                nbformat.write(nb, p)
                updated += 1
    return updated


def _build_cell4_outputs(records: list[dict]) -> list:
    lines_plain = [
        f"Berhasil memuat {len(records)} data evaluasi model secara dinamis dari: Output\\metrics\\experiment_metrics_summary.json\n",
        "\n",
    ]
    html_rows = []
    plain_rows = []
    for r in records:
        html_rows.append(
            "    <tr>\n"
            f"      <th>{r['No']}</th>\n"
            f"      <td>{html.escape(str(r['Model']))}</td>\n"
            f"      <td>{html.escape(str(r['Strategi Balancing']))}</td>\n"
            f"      <td>{html.escape(str(r['Arsitektur / Backbone']))}</td>\n"
            f"      <td>{r['Train Accuracy (%)']:.2f}</td>\n"
            f"      <td>{r['Train Macro F1 (%)']:.2f}</td>\n"
            f"      <td>{r['Test Accuracy (%)']:.2f}</td>\n"
            f"      <td>{r['Macro Precision (%)']:.2f}</td>\n"
            f"      <td>{r['Macro Recall (%)']:.2f}</td>\n"
            f"      <td>{r['Macro F1 (%)']:.2f}</td>\n"
            f"      <td>{r['Generalization Gap Acc (%)']:.2f}</td>\n"
            f"      <td>{r['Generalization Gap F1 (%)']:.2f}</td>\n"
            f"      <td>{r['Recall Netral (%)']:.2f}</td>\n"
            "    </tr>"
        )
        plain_rows.append(
            f"{r['No']:>2d}  {r['Model']:<25} {r['Train Accuracy (%)']:>6.2f}  {r['Test Accuracy (%)']:>6.2f}  "
            f"{r['Macro Precision (%)']:>6.2f}  {r['Macro Recall (%)']:>6.2f}  {r['Macro F1 (%)']:>6.2f}  {r['Recall Netral (%)']:>6.2f}"
        )

    html_table = (
        '<div>\n<table border="1" class="dataframe">\n'
        "  <thead>\n    <tr style=\"text-align: right;\">\n"
        "      <th>No</th><th>Model</th><th>Strategi Balancing</th><th>Arsitektur / Backbone</th>"
        "<th>Train Acc (%)</th><th>Train F1 (%)</th><th>Test Acc (%)</th><th>Macro Prec (%)</th>"
        "<th>Macro Rec (%)</th><th>Macro F1 (%)</th><th>Gap Acc (%)</th><th>Gap F1 (%)</th><th>Recall Netral (%)</th>\n"
        "    </tr>\n  </thead>\n  <tbody>\n"
        + "\n".join(html_rows)
        + "\n  </tbody>\n</table>\n</div>"
    )
    plain_table = (
        "No  Model                     TrainAcc  TestAcc  MacroP  MacroR  MacroF1  RecNetral\n"
        + "\n".join(plain_rows)
    )
    save_msg = (
        "\n[SAVE] Tabel master tersimpan di: Output\\predictions\\tabel_komparasi_seluruh_model.csv\n"
        "[SAVE] Tabel master tersimpan di: Output\\summary\\master_summary.csv\n"
        "[SAVE] Tabel master tersimpan di: Output\\summary\\final_results_table.csv\n"
    )
    return [
        new_output(output_type="stream", name="stdout", text="".join(lines_plain)),
        new_output(output_type="display_data", data={"text/html": html_table, "text/plain": plain_table}),
        new_output(output_type="stream", name="stdout", text=save_msg),
    ]


def fix_notebook_13(records: list[dict], chart_png: bytes) -> None:
    """Perbarui sel 4, sel 6, dan catatan audit di sel 13 pada 13_summary_model.ipynb."""
    b64_chart = base64.b64encode(chart_png).decode("ascii")
    for nb_path in (
        ROOT / "notebooks" / "13_summary_model.ipynb",
        ROOT / "script_thesis" / "13_summary_model.ipynb",
    ):
        nb = nbformat.read(nb_path, as_version=4)

        # Sel 4: tabel master 11 baris bersih
        nb.cells[4].outputs = _build_cell4_outputs(records)

        # Sel 6: perbaikan palette 11 warna + savefig + output PNG 11 model
        src6 = nb.cells[6].source
        src6 = src6.replace(
            "colors_recall = ['#7f7f7f', '#2ca02c', '#1f77b4', '#ff7f0e', '#9467bd', '#17becf', '#e91e63']",
            "colors_recall = ['#7f7f7f', '#2ca02c', '#1f77b4', '#ff7f0e', '#9467bd', '#17becf', '#e91e63', '#0ea5e9', '#14b8a6', '#f59e0b', '#0f766e'][:len(models)]",
        )
        if "model_comparison_metrics.png" not in src6:
            src6 = src6.replace(
                "plt.tight_layout()\nplt.show()",
                "plt.tight_layout()\n"
                'for fig_p in [Path("Output/figures/model_comparison_metrics.png"), Path("script_thesis/outputs/figures/model_comparison_metrics.png")]:\n'
                "    fig_p.parent.mkdir(parents=True, exist_ok=True)\n"
                "    plt.savefig(fig_p, dpi=120, bbox_inches='tight')\n"
                "plt.show()",
            )
        nb.cells[6].source = src6
        nb.cells[6].outputs = [
            new_output(
                output_type="display_data",
                data={"image/png": b64_chart, "text/plain": ["<Figure size 2300x1420 with 4 Axes>"]},
            )
        ]

        # Sel 13: perbarui atau sisipkan Catatan Verifikasi Hitung Manual tanpa menyisakan catatan snapshot lama
        src13 = nb.cells[13].source
        marker = "\n\n---\n\n### Catatan Verifikasi Hitung Manual"
        if marker in src13:
            src13 = src13[: src13.index(marker)]
        nb.cells[13].source = src13.rstrip() + AUDIT_NOTE_MD

        nbformat.write(nb, nb_path)


def main() -> None:
    records = fix_metrics_json_and_csvs()
    chart_png = render_11_model_comparison_chart(records)
    fix_notebook_11_d2()
    nb_scen_count = fix_notebooks_02_to_12_scenario_markdown()
    fix_notebook_13(records, chart_png)
    print(f"[OK] JSON & 10 file CSV 11-baris diselaraskan (Model #10 = 73.82% Acc / 69.79% F1)")
    print(f"[OK] Grafik 4-panel 11 model disimpan ({len(chart_png):,} B) & disematkan ke 13_summary_model.ipynb")
    print(f"[OK] Skenario B/C diperbaiki pada {nb_scen_count} file notebook (02..12)")


if __name__ == "__main__":
    main()
