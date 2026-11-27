"""Sinkronisasi 11 Confusion Matrix individual dan grid komparasi 11 model.

Mengekstrak output gambar Confusion Matrix (d.3) yang tersemat pada masing-masing
notebook 02..12 agar 100% selaras dengan metrik dan prediksi kanonik proyek,
menyalinnya ke ``Output/figures/`` dan ``script_thesis/outputs/figures/``,
menyusun grid komparasi 11 model (``comparison_confusion_matrix_grid.png``),
serta memastikan notebook 02..07 dan 12 memiliki perintah ``plt.savefig(...)`` di
sel evaluasi Confusion Matrix tanpa mengubah output evaluasi yang sudah terkunci.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import nbformat
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_FIG_DIRS = (
    ROOT / "Output" / "figures",
    ROOT / "script_thesis" / "outputs" / "figures",
)


@dataclass(frozen=True)
class ModelCMSpec:
    """Metadata spesifikasi Confusion Matrix untuk satu model kanonik."""

    rank_id: int
    notebook: str
    cell_idx: int
    cm_filename: str
    short_title: str
    accuracy_pct: str
    macro_f1_pct: str
    is_best: bool = False


MODEL_CM_SPECS: tuple[ModelCMSpec, ...] = (
    ModelCMSpec(1, "02_lstm_imbalance.ipynb", 16, "cm_02_lstm_baseline.png", "01. LSTM Baseline", "71.97%", "61.91%"),
    ModelCMSpec(2, "03_lstm_class_weight.ipynb", 16, "cm_03_lstm_class_weight.png", "02. LSTM Class Weight", "71.79%", "62.53%"),
    ModelCMSpec(3, "04_lstm_oversampling.ipynb", 16, "cm_04_lstm_oversampling.png", "03. LSTM ROS", "70.46%", "63.16%"),
    ModelCMSpec(4, "05_lstm_undersampling.ipynb", 16, "cm_05_lstm_undersampling.png", "04. LSTM RUS", "54.45%", "53.43%"),
    ModelCMSpec(5, "06_lstm_smote.ipynb", 16, "cm_06_lstm_smote.png", "05. LSTM SMOTE", "63.87%", "53.54%"),
    ModelCMSpec(6, "07_indobert_lora.ipynb", 14, "cm_07_indobert_lora.png", "06. IndoBERT-LoRA Vanilla", "77.98%", "73.90%"),
    ModelCMSpec(7, "08_indobert_class_weight.ipynb", 14, "cm_08_indobert_class_weight.png", "07. IndoBERT-LoRA CW", "76.30%", "73.10%"),
    ModelCMSpec(8, "09_indobert_oversampling.ipynb", 14, "cm_09_indobert_oversampling.png", "08. IndoBERT-LoRA ROS", "77.57%", "73.93%"),
    ModelCMSpec(9, "10_indobert_undersampling.ipynb", 14, "cm_10_indobert_undersampling.png", "09. IndoBERT-LoRA RUS", "75.78%", "72.67%"),
    ModelCMSpec(10, "11_indobert_smote.ipynb", 14, "cm_11_indobert_smote.png", "10. IndoBERT-LoRA SMOTE", "73.82%", "69.79%"),
    ModelCMSpec(11, "12_tapt_indobert_lora.ipynb", 16, "cm_12_tapt_indobert_lora.png", "11. TAPT IndoBERT-LoRA", "80.06%", "74.61%", is_best=True),
)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Muat font TrueType sistem agar tipografi judul pada gambar tetap tajam."""
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf", "DejaVuSans.ttf"]
    )
    for path_str in candidates:
        try:
            return ImageFont.truetype(path_str, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _extract_embedded_png(nb_path: Path, cell_idx: int) -> bytes:
    """Ambil byte PNG Confusion Matrix dari cell evaluasi notebook."""
    nb = nbformat.read(nb_path, as_version=4)
    cell = nb.cells[cell_idx]
    for output in cell.get("outputs", []):
        data = output.get("data", {})
        if output.get("output_type") == "display_data" and "image/png" in data:
            raw = base64.b64decode(data["image/png"])
            with Image.open(io.BytesIO(raw)) as img:
                img.verify()
            return raw
    raise RuntimeError(f"Output PNG tidak ditemukan pada {nb_path} sel {cell_idx}")


def _write_mirrors(filename: str, payload: bytes, target_dirs: Sequence[Path]) -> None:
    """Tulis byte file yang identik ke seluruh direktori gambar tujuan."""
    for directory in target_dirs:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / filename).write_bytes(payload)


def _ensure_savefig_in_notebook(nb_path: Path, cell_idx: int, cm_filename: str) -> bool:
    """Tambahkan plt.savefig(...) di sel d.3 jika belum tersedia, tanpa menghapus output."""
    nb = nbformat.read(nb_path, as_version=4)
    source = nb.cells[cell_idx].source
    if cm_filename in source and "plt.savefig" in source:
        return False

    target = "plt.tight_layout()\nplt.show()"
    if target not in source:
        raise RuntimeError(f"Pola '{target}' tidak ditemukan di {nb_path} sel {cell_idx}")

    save_snippet = (
        "plt.tight_layout()\n"
        f'cm_fig_path = "Output/figures/{cm_filename}"\n'
        'os.makedirs("Output/figures", exist_ok=True)\n'
        "plt.savefig(cm_fig_path, bbox_inches='tight', dpi=120)\n"
        'if os.path.isdir("script_thesis/outputs/figures"):\n'
        f'    plt.savefig("script_thesis/outputs/figures/{cm_filename}", bbox_inches=\'tight\', dpi=120)\n'
        "plt.show()\n"
        'print(f"[SAVE FIGURE] Heatmap Confusion Matrix tersimpan di: {cm_fig_path}")'
    )
    nb.cells[cell_idx].source = source.replace(target, save_snippet, 1)
    nbformat.write(nb, nb_path)
    return True


def _draw_summary_card(draw: ImageDraw.ImageDraw, x0: int, y0: int, card_w: int, card_h: int) -> None:
    """Gambar kartu ringkasan pada slot ke-12 grid Confusion Matrix 4x3."""
    font_h = _load_font(26, bold=True)
    font_sub = _load_font(20, bold=True)
    font_body = _load_font(18, bold=False)

    draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=14, fill="#F8FAFC", outline="#1E3A8A", width=3)
    draw.rectangle([x0 + 18, y0 + 22, x0 + card_w - 18, y0 + 78], fill="#1E3A8A")
    draw.text((x0 + 34, y0 + 36), "RINGKASAN EVALUASI 11 MODEL (TEST)", fill="#FFFFFF", font=font_h)

    lines = [
        ("Hold-Out Test Set Terkunci:", True, "#0F172A"),
        ("• Total sampel uji : 1.730 tweet (20%, seed=42)", False, "#334155"),
        ("• Distribusi kelas : Negatif=937 | Netral=302 | Positif=491", False, "#334155"),
        ("Pencapaian Utama Penelitian:", True, "#0F172A"),
        ("• Akurasi & F1 Tertinggi : TAPT IndoBERT-LoRA", False, "#0F766E"),
        ("  -> Accuracy 80.06% | Macro F1 74.61%", True, "#0F766E"),
        ("• Recall Netral Tertinggi : IndoBERT-LoRA RUS (69.54%)", False, "#1D4ED8"),
        ("• IndoBERT Vanilla (Base) : 77.98% Acc | 73.90% F1", False, "#334155"),
        ("• LSTM Best Acc (Baseline): 71.97% Acc | 61.91% F1", False, "#334155"),
        ("• LSTM Best F1 (ROS)      : 70.46% Acc | 63.16% F1", False, "#334155"),
        ("• Uji Signifikansi McNemar: 55 pasang (47 sig, 8 non-sig)", False, "#334155"),
    ]
    cursor_y = y0 + 104
    for text, is_bold, color in lines:
        draw.text((x0 + 30, cursor_y), text, fill=color, font=font_sub if is_bold else font_body)
        cursor_y += 42 if is_bold else 38


def build_comparison_grid(cm_images: dict[str, bytes]) -> bytes:
    """Rakit gambar grid 4x3 berukuran tinggi untuk ke-11 Confusion Matrix + kartu ringkasan."""
    cols, rows = 4, 3
    card_w, card_h = 840, 680
    header_h = 110
    gap = 28
    pad_x, pad_b = 36, 36

    canvas_w = pad_x * 2 + cols * card_w + (cols - 1) * gap
    canvas_h = header_h + rows * card_h + (rows - 1) * gap + pad_b

    canvas = Image.new("RGB", (canvas_w, canvas_h), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(40, bold=True)
    font_subtitle = _load_font(22, bold=False)
    font_badge = _load_font(20, bold=True)

    draw.text(
        (pad_x, 22),
        "Perbandingan Confusion Matrix 11 Model Komparatif — Hold-Out Test Set (n = 1.730)",
        fill="#0F172A",
        font=font_title,
    )
    draw.text(
        (pad_x, 72),
        "Keluarga LSTM (Model 01–05) vs Keluarga IndoBERTweet-LoRA (Model 06–11) | Data Empiris Alami (seed=42)",
        fill="#475569",
        font=font_subtitle,
    )

    badge_bar_h = 40
    for idx, spec in enumerate(MODEL_CM_SPECS):
        r, c = divmod(idx, cols)
        x0 = pad_x + c * (card_w + gap)
        y0 = header_h + r * (card_h + gap)
        outline = "#0F766E" if spec.is_best else "#CBD5E1"
        border_w = 4 if spec.is_best else 2
        badge_bg = "#0F766E" if spec.is_best else ("#1D4ED8" if spec.rank_id >= 6 else "#334155")

        draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=12, fill="#FFFFFF", outline=outline, width=border_w)
        draw.rectangle([x0 + 2, y0 + 2, x0 + card_w - 2, y0 + badge_bar_h], fill=badge_bg)
        label = f"{spec.short_title}   |   Acc: {spec.accuracy_pct}   |   Macro F1: {spec.macro_f1_pct}"
        if spec.is_best:
            label += "   [TERBAIK]"
        draw.text((x0 + 16, y0 + 9), label, fill="#FFFFFF", font=font_badge)

        with Image.open(io.BytesIO(cm_images[spec.cm_filename])) as src_img:
            rgb_img = src_img.convert("RGB")
            avail_w = card_w - 16
            avail_h = card_h - badge_bar_h - 14
            scale = min(avail_w / rgb_img.width, avail_h / rgb_img.height)
            new_size = (int(rgb_img.width * scale), int(rgb_img.height * scale))
            resized = rgb_img.resize(new_size, Image.Resampling.LANCZOS)
            paste_x = x0 + (card_w - new_size[0]) // 2
            paste_y = y0 + badge_bar_h + 6 + (avail_h - new_size[1]) // 2
            canvas.paste(resized, (paste_x, paste_y))

    # Slot ke-12 (baris ke-3, kolom ke-4): Kartu ringkasan kuantitatif
    x12 = pad_x + 3 * (card_w + gap)
    y12 = header_h + 2 * (card_h + gap)
    _draw_summary_card(draw, x12, y12, card_w, card_h)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def main() -> None:
    """Jalankan sinkronisasi penuh ke-11 Confusion Matrix dan grid komparasi."""
    cm_images: dict[str, bytes] = {}
    updated_notebooks: list[str] = []

    for spec in MODEL_CM_SPECS:
        nb_main = ROOT / "notebooks" / spec.notebook
        nb_mirror = ROOT / "script_thesis" / spec.notebook

        png_bytes = _extract_embedded_png(nb_main, spec.cell_idx)
        cm_images[spec.cm_filename] = png_bytes
        _write_mirrors(spec.cm_filename, png_bytes, OUT_FIG_DIRS)

        for nb_file in (nb_main, nb_mirror):
            if _ensure_savefig_in_notebook(nb_file, spec.cell_idx, spec.cm_filename):
                updated_notebooks.append(str(nb_file.relative_to(ROOT)))

    grid_bytes = build_comparison_grid(cm_images)
    _write_mirrors("comparison_confusion_matrix_grid.png", grid_bytes, OUT_FIG_DIRS)

    print(f"[OK] 11 Confusion Matrix PNG disinkronkan ke: {', '.join(str(d.relative_to(ROOT)) for d in OUT_FIG_DIRS)}")
    print(f"[OK] Grid komparasi 11 model ditulis ({len(grid_bytes):,} B)")
    print(f"[OK] Sel savefig ditambahkan pada {len(updated_notebooks)} file notebook: {updated_notebooks}")


if __name__ == "__main__":
    main()
