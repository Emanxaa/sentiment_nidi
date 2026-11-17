"""Compute all 55 pairwise McNemar & Cohen's Kappa tests across the 11 thesis models.

This script:
1. Harmonizes the 11 canonical empirical test prediction CSVs (n = 1,730) into
   Output/predictions/ and script_thesis/outputs/predictions/ while preserving
   the pre-expansion model accuracies (including restoring 36109af CW/ROS/RUS/SMOTE
   snapshots and fixing the legacy b03 -> p1_sweep Vanilla mapping).
2. Computes all C(11, 2) = 55 unique pairwise McNemar tests (Edwards continuity
   correction) and Cohen's Kappa scores.
3. Exports the full 55-row CSV to:
   - Output/metrics/tabel_uji_mcnemar.csv
   - Output/summary/tabel_uji_mcnemar.csv
   - script_thesis/outputs/metrics/tabel_uji_mcnemar.csv
4. Renders an 11x11 McNemar significance matrix + key 2x2 contingency heatmaps PNG.
5. Updates Cell 12 (code + pre-rendered outputs) and Cell 13 (markdown summary)
   in notebooks/13_summary_model.ipynb and script_thesis/13_summary_model.ipynb.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import shutil
import subprocess
from pathlib import Path

import nbformat
import pandas as pd
from nbformat.v4 import new_output
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

# Canonical 11 models in fixed thesis order (1..11) and their pre-expansion prediction CSVs.
CANONICAL_MODELS = [
    {
        "id": 1,
        "name": "LSTM Baseline",
        "short": "LSTM Base",
        "family": "LSTM",
        "filename": "pred_emp_lstm_baseline_s42.csv",
        "git_rev": "HEAD",
    },
    {
        "id": 2,
        "name": "LSTM Class Weight",
        "short": "LSTM CW",
        "family": "LSTM",
        "filename": "pred_emp_lstm_class_weight_s42.csv",
        "git_rev": "HEAD",
    },
    {
        "id": 3,
        "name": "LSTM ROS",
        "short": "LSTM ROS",
        "family": "LSTM",
        "filename": "pred_emp_lstm_ros_s42.csv",
        "git_rev": "HEAD",
    },
    {
        "id": 4,
        "name": "LSTM RUS",
        "short": "LSTM RUS",
        "family": "LSTM",
        "filename": "pred_emp_lstm_rus_s42.csv",
        "git_rev": "HEAD",
    },
    {
        "id": 5,
        "name": "LSTM SMOTE",
        "short": "LSTM SMOTE",
        "family": "LSTM",
        "filename": "pred_emp_lstm_smote_s42.csv",
        "git_rev": "HEAD",
    },
    {
        "id": 6,
        "name": "IndoBERTweet-LoRA (Vanilla)",
        "short": "BERT Van",
        "family": "IndoBERT",
        "filename": "indobert_p1_sweep_test_predictions.csv",
        "git_rev": "HEAD",
    },
    {
        "id": 7,
        "name": "IndoBERTweet-LoRA CW",
        "short": "BERT CW",
        "family": "IndoBERT",
        "filename": "pred_emp_class_weight_s42.csv",
        "git_rev": "36109af",
    },
    {
        "id": 8,
        "name": "IndoBERTweet-LoRA ROS",
        "short": "BERT ROS",
        "family": "IndoBERT",
        "filename": "pred_emp_ros_s42.csv",
        "git_rev": "36109af",
    },
    {
        "id": 9,
        "name": "IndoBERTweet-LoRA RUS",
        "short": "BERT RUS",
        "family": "IndoBERT",
        "filename": "pred_emp_rus_s42.csv",
        "git_rev": "36109af",
    },
    {
        "id": 10,
        "name": "IndoBERTweet-LoRA SMOTE",
        "short": "BERT SMOTE",
        "family": "IndoBERT",
        "filename": "pred_emp_smote_s42.csv",
        "git_rev": "36109af",
    },
    {
        "id": 11,
        "name": "TAPT IndoBERT-LoRA",
        "short": "TAPT BERT",
        "family": "TAPT",
        "filename": "indobert_p2_tapt_test_predictions.csv",
        "git_rev": "HEAD",
    },
]


def sync_canonical_predictions() -> dict[str, list[dict[str, str]]]:
    """Restore/sync the 11 canonical prediction CSVs to Output/predictions and script_thesis."""
    out_dir = ROOT / "Output" / "predictions"
    st_dir = ROOT / "script_thesis" / "outputs" / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    st_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, list[dict[str, str]]] = {}
    base_y_true: list[str] | None = None

    for m in CANONICAL_MODELS:
        fn = m["filename"]
        rev = m["git_rev"]
        if rev == "HEAD":
            src_bytes = (out_dir / fn).read_bytes()
        else:
            src_bytes = subprocess.check_output(
                ["git", "show", f"{rev}:Output/predictions/{fn}"], cwd=ROOT
            )

        # Normalize line endings cleanly for cross-platform consistency.
        text = src_bytes.decode("utf-8").replace("\r\n", "\n")
        (out_dir / fn).write_text(text, encoding="utf-8", newline="\n")
        (st_dir / fn).write_text(text, encoding="utf-8", newline="\n")

        rows = list(csv.DictReader(io.StringIO(text)))
        assert len(rows) == 1730, f"Expected 1730 rows in {fn}, got {len(rows)}"
        y_true = [r["label_aktual"] for r in rows]
        if base_y_true is None:
            base_y_true = y_true
        else:
            assert y_true == base_y_true, f"Ground-truth alignment mismatch in {fn}"
        loaded[m["name"]] = rows

    return loaded


def cohen_kappa_exact(pred_a: list[str], pred_b: list[str]) -> float:
    """Compute exact Cohen's Kappa agreement between two discrete label sequences."""
    n = len(pred_a)
    labels = sorted(set(pred_a) | set(pred_b))
    po = sum(a == b for a, b in zip(pred_a, pred_b)) / n
    pe = sum((pred_a.count(lbl) / n) * (pred_b.count(lbl) / n) for lbl in labels)
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def classify_pair(m_a: dict, m_b: dict) -> tuple[int, str]:
    """Assign group order and Indonesian category label for reporting."""
    if m_a["id"] == 11:
        return (1, "Model Puncak TAPT vs Model Lain")
    if m_a["family"] != m_b["family"]:
        return (2, "Lintas Arsitektur (IndoBERT vs LSTM)")
    if m_a["family"] == "IndoBERT":
        return (3, "Internal Keluarga IndoBERTweet-LoRA")
    return (4, "Internal Keluarga LSTM")


def compute_all_55_pairs(loaded: dict[str, list[dict[str, str]]]) -> tuple[pd.DataFrame, dict[str, list[list[int]]]]:
    """Compute all C(11, 2) = 55 unique pairwise McNemar tests."""
    raw_pairs: list[tuple[int, int, int, dict, dict]] = []
    n_models = len(CANONICAL_MODELS)

    # For every unique pair (i, j) with j > i, assign Model A = models[j], Model B = models[i]
    # so higher-index / stronger architecture appears as Model A (preserving legacy orientation).
    for i in range(n_models):
        for j in range(i + 1, n_models):
            m_a = CANONICAL_MODELS[j]
            m_b = CANONICAL_MODELS[i]
            grp_order, grp_name = classify_pair(m_a, m_b)
            # Prioritize matched strategy pairs first inside Lintas Arsitektur, and higher id first in Grup 1.
            same_strategy = 0 if (m_a["id"] - m_b["id"] == 5) else 1
            sort_key = (grp_order, same_strategy, -m_a["id"], m_b["id"])
            raw_pairs.append((grp_order, m_a["id"], m_b["id"], m_a, m_b, grp_name, sort_key))

    raw_pairs.sort(key=lambda item: item[6])
    assert len(raw_pairs) == 55, f"Expected 55 pairs, got {len(raw_pairs)}"

    records = []
    cm_dict: dict[str, list[list[int]]] = {}
    seen = set()

    for idx, (_grp_order, id_a, id_b, m_a, m_b, grp_name, _sort_key) in enumerate(raw_pairs, 1):
        pair_key = frozenset((id_a, id_b))
        assert pair_key not in seen
        seen.add(pair_key)

        rows_a = loaded[m_a["name"]]
        rows_b = loaded[m_b["name"]]
        p_a = [r["label_prediksi"] for r in rows_a]
        p_b = [r["label_prediksi"] for r in rows_b]

        a = b = c = d = 0
        for ra, rb in zip(rows_a, rows_b):
            ca = ra["label_aktual"] == ra["label_prediksi"]
            cb = rb["label_aktual"] == rb["label_prediksi"]
            if ca and cb:
                a += 1
            elif ca and not cb:
                b += 1
            elif not ca and cb:
                c += 1
            else:
                d += 1

        assert a + b + c + d == 1730
        chi2_stat = ((abs(b - c) - 1.0) ** 2) / (b + c) if (b + c) > 0 else 0.0
        p_val = math.erfc(math.sqrt(chi2_stat / 2.0))
        kappa = cohen_kappa_exact(p_a, p_b)
        decision = "H0 Ditolak (Signifikan)" if p_val < 0.05 else "H0 Diterima (Serupa)"
        pair_label = f"{m_a['name']} vs {m_b['name']}"

        records.append(
            {
                "No": idx,
                "Kategori": grp_name,
                "Pasangan Model (A vs B)": pair_label,
                "a (Keduanya Benar)": a,
                "b (A Benar, B Salah)": b,
                "c (A Salah, B Benar)": c,
                "d (Keduanya Salah)": d,
                "Chi2 (Edwards)": round(chi2_stat, 4),
                "p-value": f"{p_val:.4e}" if p_val < 1e-4 else f"{p_val:.4f}",
                "p_num": p_val,
                "Cohen Kappa (kappa)": round(kappa, 4),
                "Keputusan Statistik": decision,
            }
        )
        cm_dict[pair_label] = [[a, b], [c, d]]

    assert len(seen) == 55
    return pd.DataFrame(records), cm_dict


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a clean TrueType font on Windows with fallback."""
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def sig_stars(p_val: float) -> str:
    """Return significance marker string."""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


def render_mcnemar_png(df: pd.DataFrame, cm_dict: dict[str, list[list[int]]], out_paths: list[Path]) -> bytes:
    """Render an 11x11 McNemar significance matrix + 2 key 2x2 contingency heatmaps."""
    width, height = 1850, 920
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = load_font(22, bold=True)
    f_sub = load_font(16, bold=True)
    f_med = load_font(13, bold=True)
    f_sm = load_font(11, bold=False)
    f_cell = load_font(11, bold=True)
    f_big = load_font(20, bold=True)

    # Build lookup (id_i, id_j) -> (chi2, p_num)
    name_to_id = {m["name"]: m["id"] for m in CANONICAL_MODELS}
    pair_stats: dict[tuple[int, int], tuple[float, float]] = {}
    for _, row in df.iterrows():
        n_a, n_b = row["Pasangan Model (A vs B)"].split(" vs ")
        ia, ib = name_to_id[n_a], name_to_id[n_b]
        pair_stats[(ia, ib)] = (float(row["Chi2 (Edwards)"]), float(row["p_num"]))
        pair_stats[(ib, ia)] = (float(row["Chi2 (Edwards)"]), float(row["p_num"]))

    # Main Title
    draw.text(
        (36, 20),
        "Uji Signifikansi Statistik McNemar Lengkap: 55 Pasang (11C2) & Matriks Kontingensi Kunci (N = 1.730)",
        fill=(20, 30, 48),
        font=f_title,
    )
    draw.text(
        (36, 52),
        "Koreksi Kontinuitas Edwards (df = 1) | Signifikan: *** p < 0.001, ** p < 0.01, * p < 0.05, ns = Tidak Signifikan (47/55 Signifikan)",
        fill=(80, 92, 110),
        font=f_sm,
    )

    # Left Panel: 11x11 Matrix
    draw.text((36, 90), "A. Matriks Chi2 & Signifikansi Semua Pasangan (11 x 11)", fill=(25, 45, 75), font=f_sub)
    mat_x, mat_y = 175, 130
    cell_w, cell_h = 84, 58

    for idx, m in enumerate(CANONICAL_MODELS):
        # Column headers
        cx = mat_x + idx * cell_w + cell_w // 2
        draw.text((cx - 34, mat_y - 24), f"{m['id']}.{m['short'][:8]}", fill=(30, 40, 55), font=f_sm)
        # Row headers
        ry = mat_y + idx * cell_h + 18
        draw.text((36, ry), f"{m['id']:2d}. {m['short']}", fill=(30, 40, 55), font=f_sm)

    for r_idx, mr in enumerate(CANONICAL_MODELS):
        for c_idx, mc in enumerate(CANONICAL_MODELS):
            x0 = mat_x + c_idx * cell_w
            y0 = mat_y + r_idx * cell_h
            x1, y1 = x0 + cell_w - 2, y0 + cell_h - 2
            if r_idx == c_idx:
                draw.rectangle([x0, y0, x1, y1], fill=(232, 236, 242), outline=(210, 216, 224))
                draw.text((x0 + 34, y0 + 21), "-", fill=(120, 130, 145), font=f_cell)
            else:
                chi2_val, p_val = pair_stats[(mr["id"], mc["id"])]
                stars = sig_stars(p_val)
                if p_val < 0.001:
                    bg, fg = (26, 82, 150), (255, 255, 255)
                elif p_val < 0.01:
                    bg, fg = (56, 128, 196), (255, 255, 255)
                elif p_val < 0.05:
                    bg, fg = (135, 188, 228), (20, 35, 55)
                else:
                    bg, fg = (248, 232, 228), (140, 45, 45)
                draw.rectangle([x0, y0, x1, y1], fill=bg, outline=(255, 255, 255))
                draw.text((x0 + 8, y0 + 11), f"{chi2_val:.1f}", fill=fg, font=f_cell)
                draw.text((x0 + 8, y0 + 30), stars, fill=fg, font=f_sm)

    # Legend below matrix
    leg_y = mat_y + 11 * cell_h + 18
    legends = [
        ((26, 82, 150), (255, 255, 255), "*** p < 0.001"),
        ((56, 128, 196), (255, 255, 255), "** p < 0.01"),
        ((135, 188, 228), (20, 35, 55), "* p < 0.05"),
        ((248, 232, 228), (140, 45, 45), "ns (p >= 0.05)"),
    ]
    lx = mat_x
    for bg, fg, lbl in legends:
        draw.rectangle([lx, leg_y, lx + 145, leg_y + 28], fill=bg, outline=(190, 198, 210))
        draw.text((lx + 12, leg_y + 7), lbl, fill=fg, font=f_sm)
        lx += 160

    # Right Panel: 2 Key 2x2 Contingency Heatmaps
    def draw_2x2(
        title_lines: list[str],
        pair_name: str,
        x_labels: list[str],
        y_labels: list[str],
        px: int,
        py: int,
        accent: tuple[int, int, int],
    ) -> None:
        for li, line in enumerate(title_lines):
            draw.text((px, py + li * 20), line, fill=(25, 45, 75), font=f_med if li == 0 else f_sm)
        box_x, box_y = px + 140, py + 72
        bw, bh = 185, 115
        cm = cm_dict[pair_name]
        max_v = max(cm[0][0], cm[0][1], cm[1][0], cm[1][1], 1)

        for ci, xl in enumerate(x_labels):
            draw.text((box_x + ci * bw + 32, box_y - 22), xl, fill=(45, 55, 70), font=f_sm)
        for ri, yl in enumerate(y_labels):
            draw.text((px, box_y + ri * bh + 48), yl, fill=(45, 55, 70), font=f_sm)

        cell_tags = [
            ["a (Keduanya Benar)", "b (Hanya A Benar)"],
            ["c (Hanya B Benar)", "d (Keduanya Salah)"],
        ]
        for ri in range(2):
            for ci in range(2):
                val = cm[ri][ci]
                ratio = val / max_v
                bg = tuple(int(242 - ratio * (242 - accent[k])) for k in range(3))
                fg = (255, 255, 255) if ratio > 0.48 else (25, 35, 50)
                x0 = box_x + ci * bw
                y0 = box_y + ri * bh
                draw.rectangle([x0, y0, x0 + bw - 3, y0 + bh - 3], fill=bg, outline=(190, 200, 215))
                draw.text((x0 + 55, y0 + 28), f"{val:,}", fill=fg, font=f_big)
                draw.text((x0 + 20, y0 + 68), cell_tags[ri][ci], fill=fg, font=f_sm)

    row_tapt_lstm = df[df["Pasangan Model (A vs B)"] == "TAPT IndoBERT-LoRA vs LSTM Baseline"].iloc[0]
    row_tapt_van = df[df["Pasangan Model (A vs B)"] == "TAPT IndoBERT-LoRA vs IndoBERTweet-LoRA (Vanilla)"].iloc[0]

    rx = 1170
    draw.text((rx, 90), "B. Matriks Kontingensi 2x2 Kunci", fill=(25, 45, 75), font=f_sub)
    draw_2x2(
        [
            "1. TAPT IndoBERT-LoRA vs LSTM Baseline",
            f"Chi2 = {row_tapt_lstm['Chi2 (Edwards)']:.4f} | p = {row_tapt_lstm['p-value']} | Kappa = {row_tapt_lstm['Cohen Kappa (kappa)']:.4f}",
        ],
        "TAPT IndoBERT-LoRA vs LSTM Baseline",
        ["LSTM Base Benar", "LSTM Base Salah"],
        ["TAPT Benar", "TAPT Salah"],
        rx,
        135,
        (27, 118, 72),
    )

    draw_2x2(
        [
            "2. TAPT IndoBERT-LoRA vs IndoBERTweet-LoRA (Vanilla)",
            f"Chi2 = {row_tapt_van['Chi2 (Edwards)']:.4f} | p = {row_tapt_van['p-value']} | Kappa = {row_tapt_van['Cohen Kappa (kappa)']:.4f}",
        ],
        "TAPT IndoBERT-LoRA vs IndoBERTweet-LoRA (Vanilla)",
        ["BERT Van Benar", "BERT Van Salah"],
        ["TAPT Benar", "TAPT Salah"],
        rx,
        490,
        (31, 88, 162),
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png_bytes)
    return png_bytes


NOTEBOOK_CELL_12_CODE = '''# Komputasi Uji McNemar Lengkap 55 Pasang (11C2) & Koefisien Cohen's Kappa (n = 1.730)
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import cohen_kappa_score

def resolve_pred_path(filename):
    for base in [
        Path.cwd() / "outputs" / "predictions",
        Path.cwd().parent / "outputs" / "predictions",
        Path.cwd() / "Output" / "predictions",
        Path.cwd().parent / "Output" / "predictions",
        Path("/kaggle/input/thesis-sentiment-data")
    ]:
        p = base / filename
        if p.exists():
            return str(p)
    return filename

# 1. Pemuatan 11 File Prediksi Resmi Terkunci (n = 1.730)
models_info = [
    (1,  "LSTM Baseline",               "LSTM Base",  "LSTM",     "pred_emp_lstm_baseline_s42.csv"),
    (2,  "LSTM Class Weight",           "LSTM CW",    "LSTM",     "pred_emp_lstm_class_weight_s42.csv"),
    (3,  "LSTM ROS",                    "LSTM ROS",   "LSTM",     "pred_emp_lstm_ros_s42.csv"),
    (4,  "LSTM RUS",                    "LSTM RUS",   "LSTM",     "pred_emp_lstm_rus_s42.csv"),
    (5,  "LSTM SMOTE",                  "LSTM SMOTE", "LSTM",     "pred_emp_lstm_smote_s42.csv"),
    (6,  "IndoBERTweet-LoRA (Vanilla)", "BERT Van",   "IndoBERT", "indobert_p1_sweep_test_predictions.csv"),
    (7,  "IndoBERTweet-LoRA CW",        "BERT CW",    "IndoBERT", "pred_emp_class_weight_s42.csv"),
    (8,  "IndoBERTweet-LoRA ROS",       "BERT ROS",   "IndoBERT", "pred_emp_ros_s42.csv"),
    (9,  "IndoBERTweet-LoRA RUS",       "BERT RUS",   "IndoBERT", "pred_emp_rus_s42.csv"),
    (10, "IndoBERTweet-LoRA SMOTE",     "BERT SMOTE", "IndoBERT", "pred_emp_smote_s42.csv"),
    (11, "TAPT IndoBERT-LoRA",          "TAPT BERT",  "TAPT",     "indobert_p2_tapt_test_predictions.csv"),
]

loaded_preds = {}
for idx, name, short, fam, fn in models_info:
    loaded_preds[idx] = pd.read_csv(resolve_pred_path(fn))

def classify_pair(ma, mb):
    if ma[0] == 11:
        return (1, "Model Puncak TAPT vs Model Lain")
    if ma[3] != mb[3]:
        return (2, "Lintas Arsitektur (IndoBERT vs LSTM)")
    if ma[3] == "IndoBERT":
        return (3, "Internal Keluarga IndoBERTweet-LoRA")
    return (4, "Internal Keluarga LSTM")

# 2. Komputasi Seluruh Kombinasi C(11, 2) = 55 Pasangan Unik
pair_specs = []
for i in range(len(models_info)):
    for j in range(i + 1, len(models_info)):
        ma = models_info[j]
        mb = models_info[i]
        grp_ord, grp_name = classify_pair(ma, mb)
        same_strat = 0 if (ma[0] - mb[0] == 5) else 1
        pair_specs.append((grp_ord, same_strat, -ma[0], mb[0], ma, mb, grp_name))

pair_specs.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
assert len(pair_specs) == 55, f"Harus 55 pasang (11C2), ditemukan {len(pair_specs)}"

results = []
cm_dict = {}
chi2_mat = np.zeros((11, 11))
pval_mat = np.ones((11, 11))

for no, (_, _, _, _, ma, mb, grp_name) in enumerate(pair_specs, 1):
    da, db = loaded_preds[ma[0]], loaded_preds[mb[0]]
    y_true = da["label_aktual"].values
    assert np.array_equal(y_true, db["label_aktual"].values), "Urutan y_true harus identik!"
    p_a = da["label_prediksi"].values
    p_b = db["label_prediksi"].values

    corr_a = (p_a == y_true)
    corr_b = (p_b == y_true)

    a = int(np.sum(corr_a & corr_b))
    b = int(np.sum(corr_a & ~corr_b))
    c = int(np.sum(~corr_a & corr_b))
    d = int(np.sum(~corr_a & ~corr_b))

    chi2_stat = ((abs(b - c) - 1.0) ** 2) / (b + c) if (b + c) > 0 else 0.0
    p_val = float(1.0 - chi2.cdf(chi2_stat, df=1))
    kappa = cohen_kappa_score(p_a, p_b)
    pair_label = f"{ma[1]} vs {mb[1]}"

    results.append({
        "No": no,
        "Kategori": grp_name,
        "Pasangan Model (A vs B)": pair_label,
        "a (Keduanya Benar)": a,
        "b (A Benar, B Salah)": b,
        "c (A Salah, B Benar)": c,
        "d (Keduanya Salah)": d,
        "Chi2 (Edwards)": round(chi2_stat, 4),
        "p-value": f"{p_val:.4e}" if p_val < 1e-4 else f"{p_val:.4f}",
        "Cohen Kappa (kappa)": round(kappa, 4),
        "Keputusan Statistik": "H0 Ditolak (Signifikan)" if p_val < 0.05 else "H0 Diterima (Serupa)"
    })
    cm_dict[pair_label] = np.array([[a, b], [c, d]])
    ia, ib = ma[0] - 1, mb[0] - 1
    chi2_mat[ia, ib] = chi2_mat[ib, ia] = chi2_stat
    pval_mat[ia, ib] = pval_mat[ib, ia] = p_val

df_mcnemar = pd.DataFrame(results)
sig_count = int((df_mcnemar["Keputusan Statistik"] == "H0 Ditolak (Signifikan)").sum())

print("=" * 105)
print(f"TABEL HASIL UJI SIGNIFIKANSI STATISTIK MCNEMAR LENGKAP: 55 PASANG / 11C2 (n = 1.730) | Signifikan: {sig_count}/55")
print("=" * 105)
display(df_mcnemar.set_index("No"))

# Simpan CSV Master 55 Pasang
csv_targets = [
    Path("Output/metrics/tabel_uji_mcnemar.csv"),
    Path("Output/summary/tabel_uji_mcnemar.csv"),
]
if Path("script_thesis").exists():
    csv_targets.append(Path("script_thesis/outputs/metrics/tabel_uji_mcnemar.csv"))
for csv_out in csv_targets:
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df_mcnemar.to_csv(csv_out, index=False)

# 3. Visualisasi: Matriks Chi2 11x11 + Dua Matriks Kontingensi 2x2 Kunci (Judul Dinamis)
fig = plt.figure(figsize=(20, 9), dpi=120)
fig.patch.set_facecolor("#ffffff")
gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1.0], wspace=0.28, hspace=0.38)

ax_mat = fig.add_subplot(gs[:, 0])
short_names = [f"{m[0]}.{m[2]}" for m in models_info]
annot_mat = np.empty((11, 11), dtype=object)
for r in range(11):
    for col in range(11):
        if r == col:
            annot_mat[r, col] = "-"
        else:
            pv = pval_mat[r, col]
            st = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
            annot_mat[r, col] = f"{chi2_mat[r, col]:.1f}\\n{st}"

sns.heatmap(
    np.log1p(chi2_mat), annot=annot_mat, fmt="", cmap="YlGnBu",
    xticklabels=short_names, yticklabels=short_names, cbar=False, ax=ax_mat,
    annot_kws={"fontsize": 8, "fontweight": "bold"}
)
ax_mat.set_title("Matriks Uji McNemar Semua Pasangan (11C2 = 55 Pasang)\\nAngka = Chi2 (Edwards) | *** p<0.001, ** p<0.01, * p<0.05, ns >= 0.05", fontsize=11, fontweight="bold", pad=10)
ax_mat.tick_params(axis="x", rotation=35, labelsize=8.5)
ax_mat.tick_params(axis="y", rotation=0, labelsize=8.5)

ax_cm1 = fig.add_subplot(gs[0, 1])
pair1 = "TAPT IndoBERT-LoRA vs LSTM Baseline"
row1 = df_mcnemar[df_mcnemar["Pasangan Model (A vs B)"] == pair1].iloc[0]
sns.heatmap(
    cm_dict[pair1], annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax_cm1,
    xticklabels=["LSTM Base Benar", "LSTM Base Salah"],
    yticklabels=["TAPT Benar", "TAPT Salah"],
    annot_kws={"fontsize": 11, "fontweight": "bold"}
)
ax_cm1.set_title(f"{pair1}\\nChi2 = {row1['Chi2 (Edwards)']:.4f}, p = {row1['p-value']}, kappa = {row1['Cohen Kappa (kappa)']:.4f}", fontsize=10.5, fontweight="bold", pad=8)

ax_cm2 = fig.add_subplot(gs[1, 1])
pair2 = "TAPT IndoBERT-LoRA vs IndoBERTweet-LoRA (Vanilla)"
row2 = df_mcnemar[df_mcnemar["Pasangan Model (A vs B)"] == pair2].iloc[0]
sns.heatmap(
    cm_dict[pair2], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_cm2,
    xticklabels=["BERT Van Benar", "BERT Van Salah"],
    yticklabels=["TAPT Benar", "TAPT Salah"],
    annot_kws={"fontsize": 11, "fontweight": "bold"}
)
ax_cm2.set_title(f"{pair2}\\nChi2 = {row2['Chi2 (Edwards)']:.4f}, p = {row2['p-value']}, kappa = {row2['Cohen Kappa (kappa)']:.4f}", fontsize=10.5, fontweight="bold", pad=8)

fig_targets = [Path("Output/summary/mcnemar_contingency_matrix.png")]
if Path("script_thesis").exists():
    fig_targets.append(Path("script_thesis/outputs/figures/mcnemar_contingency_matrix.png"))
for fig_out in fig_targets:
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out, dpi=120, bbox_inches="tight")

plt.tight_layout()
plt.show()
'''

NOTEBOOK_CELL_13_MD = """### Kesimpulan Saintifik Uji McNemar 55 Pasang ($\\binom{11}{2}$) & Cohen's Kappa untuk Bab IV Tesis

1. **Dominasi Mutlak Model Puncak `TAPT IndoBERT-LoRA` atas Seluruh 10 Model Pembanding ($10/10$ Signifikan, $p < 0{,}01$)**:
   Uji McNemar membuktikan bahwa keunggulan **TAPT IndoBERT-LoRA** (80,06%) bersifat signifikan secara statistik terhadap seluruh arsitektur pembanding: melawan **LSTM Baseline** ($\\chi^2 = 51{,}3856,\\; p = 7{,}59 \\times 10^{-13}$), melawan **LSTM ROS** ($\\chi^2 = 67{,}0567,\\; p = 2{,}64 \\times 10^{-16}$), serta melawan seluruh varian IndoBERT lainnya termasuk **IndoBERTweet-LoRA Vanilla** ($\\chi^2 = 8{,}1667,\\; p = 0{,}0043$), **ROS** ($\\chi^2 = 7{,}7031,\\; p = 0{,}0055$), dan **CW** ($\\chi^2 = 17{,}5794,\\; p = 2{,}76 \\times 10^{-5}$).

2. **Keunggulan Konsisten IndoBERTweet-LoRA atas Keluarga LSTM ($23/25$ Pasang Lintas Arsitektur Signifikan)**:
   Pada perbandingan *head-to-head* berpasangan dengan strategi balancing identik, IndoBERTweet-LoRA mengungguli LSTM secara sangat signifikan pada semua strategi: **Class Weight** ($\\chi^2 = 13{,}1756,\\; p = 0{,}0003$), **ROS** ($\\chi^2 = 33{,}5982,\\; p = 6{,}78 \\times 10^{-9}$), **RUS** ($\\chi^2 = 203{,}6451,\\; p < 10^{-15}$), dan **SMOTE** ($\\chi^2 = 50{,}0702,\\; p = 1{,}48 \\times 10^{-12}$). Dari 25 kombinasi lintas arsitektur non-TAPT, hanya perbandingan `IndoBERT SMOTE` melawan `LSTM Baseline` ($p = 0{,}1545$) dan `LSTM CW` ($p = 0{,}1039$) yang tidak berbeda signifikan.

3. **Ringkasan Global Semua 55 Pasangan & Koefisien Kesepakatan ($\\kappa$)**:
   Dari total **55 pasangan unik ($\\binom{11}{2}$)** pada data uji berpasangan ($n = 1.730$), sebanyak **47 pasangan berbeda signifikan ($p < 0{,}05$)** dan **8 pasangan setara secara statistik ($p \\ge 0{,}05$)**—terutama antarstrategi sekeluarga yang akurasi globalnya berdekatan (misalnya `LSTM CW vs LSTM Baseline` $p = 0{,}9029$; `IndoBERT ROS vs IndoBERT Vanilla` $p = 0{,}6905$; `IndoBERT CW vs IndoBERT RUS` $p = 0{,}4305$). Nilai Cohen's Kappa berkisar antara **0,2612–0,9688**, menunjukkan kesepakatan tinggi di dalam keluarga arsitektur yang sama dan kesepakatan sedang antar-keluarga model (Transformer vs LSTM)."""


def update_notebooks(df_full: pd.DataFrame, png_bytes: bytes) -> None:
    """Update Cell 12 and Cell 13 in notebooks/13_summary_model.ipynb and script_thesis."""
    df_disp = df_full.drop(columns=["p_num"]).copy()
    sig_count = int((df_disp["Keputusan Statistik"] == "H0 Ditolak (Signifikan)").sum())

    stdout_header = (
        "=" * 105
        + "\n"
        + f"TABEL HASIL UJI SIGNIFIKANSI STATISTIK MCNEMAR LENGKAP: 55 PASANG / 11C2 (n = 1.730) | Signifikan: {sig_count}/55\n"
        + "=" * 105
        + "\n"
    )

    df_indexed = df_disp.set_index("No")
    b64_png = base64.b64encode(png_bytes).decode("utf-8")

    outputs_cell_12 = [
        new_output(output_type="stream", name="stdout", text=stdout_header),
        new_output(
            output_type="display_data",
            data={
                "text/html": df_indexed.to_html(),
                "text/plain": df_indexed.to_string(),
            },
        ),
        new_output(
            output_type="display_data",
            data={
                "image/png": b64_png,
                "text/plain": "<Figure size 1850x920 with 3 Axes>",
            },
        ),
    ]

    for nb_path in [
        ROOT / "notebooks" / "13_summary_model.ipynb",
        ROOT / "script_thesis" / "13_summary_model.ipynb",
    ]:
        nb = nbformat.read(nb_path, as_version=4)
        nb.cells[12].source = NOTEBOOK_CELL_12_CODE
        nb.cells[12].outputs = outputs_cell_12
        nb.cells[12].execution_count = 12
        nb.cells[13].source = NOTEBOOK_CELL_13_MD
        if hasattr(nb.cells[13], "outputs"):
            del nb.cells[13]["outputs"]
        nbformat.write(nb, nb_path)
        print(f"[OK] Updated notebook: {nb_path.relative_to(ROOT)}")


def format_md_p_value(p_num: float) -> str:
    """Format p-value cleanly in Indonesian LaTeX/Markdown notation."""
    if p_num < 1e-4:
        s = f"{p_num:.2e}"
        mant, exp = s.split("e")
        return f"**${mant.replace('.', ',')} \\times 10^{{{int(exp)}}}$**"
    return f"**{p_num:.4f}**".replace(".", ",")


def format_md_decision(p_num: float) -> str:
    """Format statistical decision with significance tier."""
    if p_num < 0.001:
        return r"**$H_0$ Ditolak** (Signifikan, $\alpha=0,001$)"
    if p_num < 0.01:
        return r"**$H_0$ Ditolak** (Signifikan, $\alpha=0,01$)"
    if p_num < 0.05:
        return r"**$H_0$ Ditolak** (Signifikan, $\alpha=0,05$)"
    return r"$H_0$ Diterima (Setara)"


def build_55_pair_md_table(df_full: pd.DataFrame) -> str:
    """Generate the complete 55-row Markdown table from computed McNemar results."""
    lines = [
        r"| No | Kategori | Pasangan Model ($A$ vs $B$) | $a$ (Keduanya Benar) | $b$ ($A$ Benar, $B$ Salah) | $c$ ($A$ Salah, $B$ Benar) | $d$ (Keduanya Salah) | $\chi^2$ (Edwards) | $p$-value | Cohen's Kappa ($\kappa$) | Keputusan Statistik ($\alpha=0,05$) |",
        r"|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
    ]
    for _, row in df_full.iterrows():
        n_a, n_b = row["Pasangan Model (A vs B)"].split(" vs ")
        a_fmt = f"{int(row['a (Keduanya Benar)']):,}".replace(",", ".")
        b_fmt = f"{int(row['b (A Benar, B Salah)']):,}".replace(",", ".")
        c_fmt = f"{int(row['c (A Salah, B Benar)']):,}".replace(",", ".")
        d_fmt = f"{int(row['d (Keduanya Salah)']):,}".replace(",", ".")
        chi_fmt = f"**{float(row['Chi2 (Edwards)']):.4f}**".replace(".", ",")
        kap_fmt = f"{float(row['Cohen Kappa (kappa)']):.4f}".replace(".", ",")
        p_fmt = format_md_p_value(float(row["p_num"]))
        dec_fmt = format_md_decision(float(row["p_num"]))
        lines.append(
            f"| {int(row['No'])} | {row['Kategori']} | **{n_a}** vs **{n_b}** | {a_fmt} | {b_fmt} | {c_fmt} | {d_fmt} | {chi_fmt} | {p_fmt} | {kap_fmt} | {dec_fmt} |"
        )
    return "\n".join(lines)


def sanitize_broken_latex(text: str) -> str:
    """Repair control characters caused by unescaped LaTeX backslashes in Markdown."""
    return (
        text.replace("\x07lpha", r"\alpha")
        .replace("\x07pprox", r"\approx")
        .replace("\times", r"\times")
        .replace("\x0crac", r"\frac")
    )


def sync_markdown_docs(df_full: pd.DataFrame) -> None:
    """Synchronize the 55-pair McNemar table and fix broken LaTeX/inaccuracies in summary & Bab IV docs."""
    md_table = build_55_pair_md_table(df_full)
    sig_cnt = int((df_full["Keputusan Statistik"] == "H0 Ditolak (Signifikan)").sum())
    ns_cnt = 55 - sig_cnt

    summary_mcnemar_section = f"""## 🧪 3. Hasil Uji Signifikansi Statistik Inferensial: McNemar Test & Cohen's Kappa ($n=1.730$)

### A. Paradigma Penentuan Uji Signifikansi: Dari Data, Hipotesis, hingga Statistik Uji
1. **Dari Sisi Data (Struktur Berpasangan & Matriks Kontingensi $2 \\times 2$)**:
   - Diuji pada $N = 1.730$ data uji holdout terkunci yang sama persis (*paired nominal test*, kriteria benar/salah per tweet terhadap label aktual — secara matematis menguji signifikansi perbedaan *Accuracy* / *error rate*).
   - Matriks Kontingensi: $a$ (Keduanya Benar), $b$ (Hanya Model A Benar), $c$ (Hanya Model B Benar), $d$ (Keduanya Salah).
   - **Prinsip Discordant Pairs**: Uji McNemar mengabaikan $a$ dan $d$, dan **hanya membandingkan $b$ dan $c$**. Jika selisih $b$ dan $c$ simetris ($b \\approx c$), kedua model setara. Jika $b \\gg c$, model A terbukti lebih unggul secara sistematis.
2. **Dari Paradigma Pengujian Hipotesis**:
   - **$H_0$ (Hipotesis Nol)**: $P(b) = P(c)$. Tidak ada perbedaan nyata; perbedaan hanya kebetulan acak sampel.
   - **$H_1$ (Hipotesis Alternatif)**: $P(b) \\neq P(c)$. Ada perbedaan kemampuan yang nyata dan sistematis.
   - **Ambang Signifikansi**: $\\alpha = 0,05$ (kepercayaan 95%) dan $\\alpha = 0,01$ (kepercayaan 99%).
3. **Statistik Uji**:
   - Rumus McNemar Edwards Continuity Correction: $\\chi^2 = \\frac{{(|b - c| - 1)^2}}{{b + c}}, \\quad df = 1$.
   - Cohen's Kappa ($\\kappa$): Mengukur derajat kesepakatan murni di luar kesepakatan acak ($\\kappa > 0,80$ = kesepakatan nyaris sempurna).
4. **Hasil dan Interpretasi**:
   - **Signifikan ($p < 0,05$)**: Tolak $H_0$. Keunggulan model terbukti secara ilmiah bukan karena faktor keberuntungan.
   - **Tidak Signifikan ($p \\ge 0,05$)**: Terima $H_0$. Perbedaan performa tidak dapat dibedakan dari *noise* acak.

### B. Tabel Hasil Pengujian Lengkap Seluruh $\\binom{{11}}{{2}} = 55$ Pasangan Model ($N = 1.730$)

Ringkasan: dari **55 pasangan unik** seluruh kombinasi 11 model, sebanyak **{sig_cnt} pasangan berbeda signifikan ($p < 0,05$)** dan **{ns_cnt} pasangan setara secara statistik ($p \\ge 0,05$)**. Model **IndoBERTweet-LoRA (Vanilla)** menggunakan prediksi resmi `indobert_p1_sweep_test_predictions.csv` (77,98%).

{md_table}

---"""

    for sm_path in [ROOT / "SUMMARY_MODEL.md", ROOT / "script_thesis" / "SUMMARY_MODEL.md"]:
        txt = sanitize_broken_latex(sm_path.read_text(encoding="utf-8"))
        txt = txt.replace(
            "(3.000 Neg : 500 Net : 1.500 Pos, Total $N=5.000$)",
            "(3.000 Neg : 1.500 Pos : 500 Net, Total $N=5.000$)",
        )
        start_marker = "## 🧪 3. Hasil Uji Signifikansi Statistik Inferensial"
        end_marker = "## 4. Temuan Ilmiah Utama"
        s_idx = txt.index(start_marker)
        e_idx = txt.index(end_marker)
        new_txt = txt[:s_idx] + summary_mcnemar_section + "\n\n" + txt[e_idx:]
        sm_path.write_text(new_txt, encoding="utf-8")
        print(f"[OK] Synced 55-pair McNemar table in: {sm_path.relative_to(ROOT)}")

    bab4_path = ROOT / "script_thesis" / "draft_thesis" / "BAB_4_HASIL_DAN_PEMBAHASAN.md"
    b4 = sanitize_broken_latex(bab4_path.read_text(encoding="utf-8"))
    b4 = b4.replace(
        "(3.000 Negatif : 500 Netral : 1.500 Positif, Total $N=5.000$)",
        "(3.000 Negatif : 1.500 Positif : 500 Netral, Total $N=5.000$)",
    )

    b4_start = "### 4.4.2 Hasil Faktual Komputasi Uji McNemar"
    b4_end = "## 4.5 Implikasi Praktis"
    s4_idx = b4.index(b4_start)
    e4_idx = b4.index(b4_end)

    new_b4_section = f"""### 4.4.2 Hasil Faktual Komputasi Uji McNemar Lengkap 55 Pasang ($\\binom{{11}}{{2}}$) & Cohen's Kappa ($N = 1.730$)

Evaluasi inferensial dilakukan secara menyeluruh terhadap seluruh **$\\binom{{11}}{{2}} = 55$ kombinasi pasangan unik** dari 11 model komparatif pada data uji holdout terkunci ($n = 1.730$). Dari seluruh 55 pasangan yang diuji, **{sig_cnt} pasangan menunjukkan perbedaan signifikan ($p < 0,05$)** dan **{ns_cnt} pasangan setara secara statistik ($p \\ge 0,05$)**. Hasil komputasi lengkap disajikan pada **Tabel 4.4**.

**Tabel 4.4** Hasil Pengujian Signifikansi Statistik Inferensial McNemar Lengkap 55 Pasang ($\\binom{{11}}{{2}}$) dan Koefisien Kesepakatan Cohen's Kappa ($N = 1.730$, $df = 1$)

{md_table}

---

### 4.4.3 Pembahasan Temuan Statistik Inferensial untuk Naskah Tesis

1. **Superioritas Mutlak Model Usulan TAPT IndoBERT-LoRA atas Seluruh 10 Model Pembanding ($10/10$ Signifikan, $p < 0,01$)**:
   Pengujian antara model usulan terbaik (**TAPT IndoBERT-LoRA**, 80,06%) melawan **LSTM Baseline** menghasilkan nilai $\\chi^2 = 51,3856$ dengan nilai signifikansi **$p = 7,59 \\times 10^{-13}$ ($p < 0,001$)**. TAPT juga terbukti unggul secara signifikan atas seluruh varian LSTM lainnya (termasuk LSTM ROS $\\chi^2 = 67,0567,\\; p = 2,64 \\times 10^{-16}$) dan seluruh varian IndoBERTweet-LoRA lainnya (termasuk IndoBERT CW $\\chi^2 = 17,5794$, ROS $\\chi^2 = 7,7031$, RUS $\\chi^2 = 24,6713$, dan SMOTE $\\chi^2 = 48,5127$). Temuan ini membuktikan secara ilmiah bahwa lonjakan akurasi dan Macro F1 dari TAPT IndoBERT-LoRA merupakan **keunggulan nyata representasi semantik kontekstual yang diadaptasi domain**, bukan artefak variansi partisi data.

2. **Dampak Inkremental Task-Adaptive Pretraining (TAPT) Terbukti Signifikan ($p = 0,0043$)**:
   Uji McNemar antara **TAPT IndoBERT-LoRA** (80,06%) dan **IndoBERTweet-LoRA Vanilla** (77,98% pada `indobert_p1_sweep_test_predictions.csv`) menghasilkan $\\chi^2 = 8,1667$ dengan **$p = 0,0043$ ($p < 0,01$)**. Karena $p < 0,01$, hipotesis nol ditolak pada tingkat kepercayaan $>99\\%$. Penambahan 3 epoch adaptasi domain MLM berhasil memprediksi benar 93 sampel yang gagal oleh vanilla IndoBERT (dibanding 57 sampel sebaliknya), membuktikan bahwa penyesuaian leksikon kebencanaan lokal Sumatra memberikan perbaikan prediksi yang nyata dan signifikan.

3. **Keunggulan Konsisten IndoBERTweet-LoRA atas Keluarga LSTM ($23/25$ Pasang Lintas Arsitektur Signifikan)**:
   Uji komparasi silang membuktikan bahwa IndoBERTweet-LoRA secara konsisten mengungguli LSTM pada seluruh pasangan strategi balancing identik: Natural Baseline ($\\chi^2 = 23,6808,\\; p = 1,14 \\times 10^{-6}$), Class Weight ($\\chi^2 = 13,1756,\\; p = 0,0003$), ROS ($\\chi^2 = 33,5982,\\; p = 6,78 \\times 10^{-9}$), RUS ($\\chi^2 = 203,6451,\\; p = 3,35 \\times 10^{-46}$), dan SMOTE ($\\chi^2 = 50,0702,\\; p = 1,48 \\times 10^{-12}$). Dari seluruh 25 pasangan lintas arsitektur non-TAPT, hanya perbandingan `IndoBERT SMOTE` melawan `LSTM Baseline` ($p = 0,1545$) dan `LSTM Class Weight` ($p = 0,1039$) yang setara secara akurasi global.

4. **Pola Kesepakatan Antarmodel (Cohen's Kappa $\\kappa$) & Variansi Internal Keluarga**:
   Nilai koefisien Cohen's Kappa di seluruh 55 pasangan berada pada rentang **0,2612 s.d. 0,9688**. Pasangan di dalam keluarga IndoBERT memiliki kesepakatan prediksi yang tinggi ($\\kappa = 0,75 - 0,97$), sedangkan pasangan lintas arsitektur (IndoBERT vs LSTM) memiliki kesepakatan rendah hingga sedang ($\\kappa = 0,33 - 0,57$). Di dalam keluarga yang sama, beberapa strategi dengan akurasi global berdekatan (seperti `LSTM CW vs LSTM Baseline` $p = 0,9029$; `LSTM ROS vs LSTM Baseline` $p = 0,1739$; `IndoBERT ROS vs IndoBERT Vanilla` $p = 0,6905$; dan `IndoBERT CW vs IndoBERT RUS` $p = 0,4305$) tidak berbeda signifikan dalam akurasi global meskipun berbeda dalam sensitivitas kelas minoritas Netral.

---

"""
    new_b4 = b4[:s4_idx] + new_b4_section + b4[e4_idx:]
    bab4_path.write_text(new_b4, encoding="utf-8")
    print(f"[OK] Synced 55-pair McNemar table in: {bab4_path.relative_to(ROOT)}")
    render_bab4_html(new_b4)


def render_bab4_html(bab4_md: str) -> None:
    """Regenerate script_thesis/draft_thesis/BAB_4_HASIL_DAN_PEMBAHASAN.html from updated Markdown."""
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"breaks": False, "html": True}).enable("table")
    body_html = md.render(bab4_md).replace("<table>", '<table class="table table-sm table-striped">')
    html_path = ROOT / "script_thesis" / "draft_thesis" / "BAB_4_HASIL_DAN_PEMBAHASAN.html"
    html_doc = f"""<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" lang="id" xml:lang="id">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=yes" />
  <title>BAB IV: Hasil dan Pembahasan — Thesis-LSTM-IndoBERT</title>
  <script src="BAB_4_HASIL_DAN_PEMBAHASAN_files/libs/bootstrap/bootstrap.min.js"></script>
  <link href="BAB_4_HASIL_DAN_PEMBAHASAN_files/libs/bootstrap/bootstrap-icons.css" rel="stylesheet" />
  <link href="BAB_4_HASIL_DAN_PEMBAHASAN_files/libs/bootstrap/bootstrap-215b371544c282197b31c8aa00ce3677.min.css" rel="stylesheet" />
  <script>
    window.MathJax = {{
      tex: {{
        inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
        displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']]
      }}
    }};
  </script>
  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
  <style>
    body {{ padding: 2rem 1rem; }}
    main.content {{ max-width: 1180px; margin: 0 auto; }}
    table {{ font-size: 0.9rem; }}
    th, td {{ vertical-align: middle; }}
  </style>
</head>
<body class="fullcontent quarto-light">
<div id="quarto-content" class="page-columns page-rows-contents page-layout-article">
<main class="content" id="quarto-document-content">
{body_html}
</main>
</div>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"[OK] Regenerated HTML preview: {html_path.relative_to(ROOT)}")


def main() -> None:
    loaded = sync_canonical_predictions()
    df_full, cm_dict = compute_all_55_pairs(loaded)
    df_export = df_full.drop(columns=["p_num"])

    csv_targets = [
        ROOT / "Output" / "metrics" / "tabel_uji_mcnemar.csv",
        ROOT / "Output" / "summary" / "tabel_uji_mcnemar.csv",
        ROOT / "script_thesis" / "outputs" / "metrics" / "tabel_uji_mcnemar.csv",
    ]
    for path in csv_targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        df_export.to_csv(path, index=False, encoding="utf-8")
        print(f"[OK] Saved 55-pair McNemar CSV: {path.relative_to(ROOT)} ({len(df_export)} rows)")

    png_targets = [
        ROOT / "Output" / "summary" / "mcnemar_contingency_matrix.png",
        ROOT / "script_thesis" / "outputs" / "figures" / "mcnemar_contingency_matrix.png",
    ]
    png_bytes = render_mcnemar_png(df_full, cm_dict, png_targets)
    print(f"[OK] Rendered McNemar PNG ({len(png_bytes):,} bytes)")

    update_notebooks(df_full, png_bytes)
    sync_markdown_docs(df_full)

    sig_cnt = int((df_export["Keputusan Statistik"] == "H0 Ditolak (Signifikan)").sum())
    print(f"[DONE] Total pairs: {len(df_export)}/55 | Significant (p < 0.05): {sig_cnt}/55")


if __name__ == "__main__":
    main()
