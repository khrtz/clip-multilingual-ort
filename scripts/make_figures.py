"""Build the README figures in docs/images/ from docs/data/eval.json.

    python scripts/fetch_samples.py samples
    cargo run --release --example evaluate --features phash -- samples docs/data/eval.json \
        --teacher models/teacher
    CJK_FONT_DIR=fonts python scripts/make_figures.py samples

Needs matplotlib, numpy and Pillow. Japanese text needs a CJK font
(Noto Sans CJK JP / Noto Sans JP); the script looks for one and falls back to
DejaVu Sans.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
DATA = ROOT / "docs" / "data" / "eval.json"

ACCENT = "#257de0"
GRAY = "#9a9a9a"
LIGHT = "#ececec"
INK = "#191919"
INK2 = "#666666"
DPI = 100

GLOSS = {
    "雪の中に停めてある自転車": "a bicycle parked in the snow",
    "夜にライトアップされた建物": "a building lit up at night",
    "海の近くで休んでいる犬": "a dog resting near the sea",
}

EDIT_LABELS = {
    "jpeg_q30": "JPEG quality 30",
    "resize_50": "resize to 50%",
    "brightness_+20%": "brightness +20%",
    "crop_5%": "crop 5% per side",
    "crop_10%": "crop 10% per side",
    "corner_box_10%": "white box over 10%",
    "flip_horizontal": "horizontal flip",
    "rotate_90": "rotate 90°",
}


def setup_fonts() -> None:
    """Use Noto Sans CJK JP (static weights) for all text.

    Set CJK_FONT_DIR to a folder with NotoSansCJKjp-Regular.otf / -Bold.otf
    (https://github.com/notofonts/noto-cjk) if they are not installed.
    Variable-weight builds are avoided: matplotlib only sees their thinnest
    instance.
    """
    extra = os.environ.get("CJK_FONT_DIR")
    if extra:
        for f in sorted(Path(extra).glob("*.[ot][tt][fc]")):
            font_manager.fontManager.addfont(str(f))
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ("Noto Sans CJK JP", "Noto Sans JP") if n in names), None)
    plt.rcParams["font.family"] = [family, "DejaVu Sans"] if family else ["DejaVu Sans"]
    plt.rcParams["font.size"] = 13
    plt.rcParams["text.color"] = INK
    plt.rcParams["axes.labelcolor"] = INK2
    plt.rcParams["xtick.color"] = INK2
    plt.rcParams["ytick.color"] = INK2


def square(path: Path, size: int = 320) -> Image.Image:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((size, size), Image.LANCZOS)


# ---------------------------------------------------------------- hero


def hero(data: dict, samples: Path) -> None:
    rows = data["hero"]
    fig = plt.figure(figsize=(12, 1.0 + 2.55 * len(rows)), dpi=DPI)
    fig.patch.set_facecolor("white")
    top = 1 - 0.9 / fig.get_figheight()
    fig.text(0.03, top + 0.2 / fig.get_figheight(), "Japanese query  →  top 3 of 24 photos", fontsize=20, weight="bold")
    fig.text(
        0.03,
        top - 0.17 / fig.get_figheight(),
        "Score = cosine similarity in the shared 512-d space. Photos: Wikimedia Commons, CC0 / public domain.",
        fontsize=12,
        color=INK2,
    )
    row_h = (top - 0.06) / len(rows)
    for r, row in enumerate(rows):
        y0 = top - 0.06 - (r + 1) * row_h + 0.02
        q = row["query"]
        fig.text(0.03, y0 + row_h * 0.62, q, fontsize=21, weight="bold")
        fig.text(0.03, y0 + row_h * 0.42, GLOSS.get(q, ""), fontsize=13, color=INK2)
        fig.text(0.355, y0 + row_h * 0.5, "→", fontsize=26, color=GRAY, va="center")
        for i, hit in enumerate(row["hits"]):
            x0 = 0.40 + i * 0.20
            ax = fig.add_axes((x0, y0 + 0.13 * row_h, 0.17, row_h * 0.82))
            ax.imshow(square(samples / hit["file"]))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(ACCENT if i == 0 else LIGHT)
                s.set_linewidth(3 if i == 0 else 1)
            fig.text(
                x0,
                y0 + 0.02 * row_h,
                f"#{i + 1}   {hit['score']:.3f}",
                fontsize=13,
                color=ACCENT if i == 0 else INK2,
                weight="bold" if i == 0 else "normal",
            )
    fig.savefig(OUT / "hero.png", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- pipeline


def box(ax, x, y, w, h, title, sub, rust):
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor="white" if rust else LIGHT,
            edgecolor=ACCENT if rust else GRAY,
            linewidth=2.2 if rust else 1.2,
        )
    )
    ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=12.5, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=10.5, color=INK2)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=GRAY, linewidth=1.4)
    )


def pipeline() -> None:
    fig = plt.figure(figsize=(12, 4.4), dpi=DPI)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 120)
    ax.set_ylim(3, 48.6)
    ax.axis("off")
    ax.text(2, 44.6, "Two towers into one 512-d space", fontsize=19, weight="bold")

    w, h, gap = 16.0, 9.0, 1.9
    xs = [2 + i * (w + gap) for i in range(6)]
    ty, iy = 28.5, 9.5
    text_steps = [
        ("Text", "any of 50+ languages", None),
        ("Tokenizer", "≤128 tokens", True),
        ("DistilBERT", "ONNX, 768-d / token", False),
        ("Mean pooling", "skips padding", True),
        ("Dense 768→512", "Wx, no bias", True),
        ("L2 normalize", "unit length", True),
    ]
    for i, (t, s, rust) in enumerate(text_steps):
        if rust is None:
            ax.text(xs[i] + w / 2, ty + h * 0.63, t, ha="center", va="center", fontsize=14, weight="bold")
            ax.text(xs[i] + w / 2, ty + h * 0.3, s, ha="center", va="center", fontsize=11, color=INK2)
        else:
            box(ax, xs[i], ty, w, h, t, s, rust)
        if i:
            arrow(ax, xs[i - 1] + w + 0.2, ty + h / 2, xs[i] - 0.2, ty + h / 2)
    ax.text(2, ty + h + 2.0, "Text tower: sentence-transformers/clip-ViT-B-32-multilingual-v1", fontsize=12, color=INK2)

    img_steps = [
        (0, "Image", "jpg / png / webp ...", None),
        (1, "Preprocess", "short side 224, crop", True),
        (2, "CLIP ViT-B/32", "ONNX, 512-d", False),
        (5, "L2 normalize", "unit length", True),
    ]
    prev = None
    for col, t, s, rust in img_steps:
        x = xs[col]
        if rust is None:
            ax.text(x + w / 2, iy + h * 0.63, t, ha="center", va="center", fontsize=14, weight="bold")
            ax.text(x + w / 2, iy + h * 0.3, s, ha="center", va="center", fontsize=11, color=INK2)
        else:
            box(ax, x, iy, w, h, t, s, rust)
        if prev is not None:
            arrow(ax, prev + w + 0.2, iy + h / 2, x - 0.2, iy + h / 2)
        prev = x
    ax.text(2, iy - 3.2, "Image tower: openai/clip-vit-base-patch32 (ONNX export by Xenova)", fontsize=12, color=INK2)

    # merge
    mx = xs[5] + w + 0.8
    arrow(ax, mx, ty + h / 2, mx + 2.6, 24.0)
    arrow(ax, mx, iy + h / 2, mx + 2.6, 23.0)
    ax.text(mx + 2.9, 25.2, "cosine", fontsize=12.5, weight="bold")
    ax.text(mx + 2.9, 21.6, "top_k", fontsize=12.5, weight="bold")

    # legend
    ax.add_patch(Rectangle((60, 43.6), 3.2, 2.4, facecolor=LIGHT, edgecolor=GRAY, linewidth=1.2))
    ax.text(64.2, 44.8, "ONNX Runtime", va="center", fontsize=12)
    ax.add_patch(Rectangle((80, 43.6), 3.2, 2.4, facecolor="white", edgecolor=ACCENT, linewidth=2.2))
    ax.text(84.2, 44.8, "computed in Rust by this crate", va="center", fontsize=12)
    fig.savefig(OUT / "pipeline.png", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- phash


def dct_low(grid: np.ndarray) -> np.ndarray:
    n = np.arange(32)
    k = np.arange(8)[:, None]
    c = np.cos(np.pi * (2 * n + 1) * k / 64)  # (8, 32)
    return c @ grid @ c.T  # [v, u]


def phash_fig(data: dict, samples: Path) -> None:
    fig = plt.figure(figsize=(12, 10.4), dpi=DPI)
    fig.patch.set_facecolor("white")
    fig.text(0.03, 0.955, "Perceptual hash: 64-bit fingerprint, Hamming distance", fontsize=19, weight="bold")

    # Row 1: hash pipeline on one CC0 photo.
    src = samples / "forest_1.jpg"
    im = square(src, 256)
    gray = np.asarray(Image.open(src).convert("L").resize((32, 32), Image.LANCZOS), dtype=float)
    block = dct_low(gray)
    ac = block.flatten()[1:]
    bits = np.zeros(64)
    bits[1:] = (ac > np.median(ac)).astype(float)
    bits_grid = bits.reshape(8, 8)

    panels = [
        ("photo", im, None),
        ("32×32 grayscale", gray, "gray"),
        ("DCT, lowest 8×8", np.sign(block) * np.log1p(np.abs(block)), "Blues"),
        ("63 bits: coeff > median", bits_grid, None),
    ]
    pw, ph, y = 0.13, 0.20, 0.66
    for i, (title, arr, cmap) in enumerate(panels):
        ax = fig.add_axes((0.03 + i * 0.165, y, pw, ph))
        if title.startswith("63"):
            rgb = np.ones((8, 8, 3))
            rgb[bits_grid == 1] = matplotlib.colors.to_rgb(ACCENT)
            rgb[0, 0] = matplotlib.colors.to_rgb(LIGHT)
            ax.imshow(rgb, interpolation="nearest")
            for g in np.arange(-0.5, 8, 1):
                ax.axhline(g, color=LIGHT, lw=0.8)
                ax.axvline(g, color=LIGHT, lw=0.8)
            ax.text(0, 0, "DC", ha="center", va="center", fontsize=8, color=INK2)
        elif cmap == "Blues":
            ax.imshow(np.abs(arr), cmap=cmap, interpolation="nearest")
        else:
            ax.imshow(arr, cmap=cmap, interpolation="nearest" if cmap else None)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(LIGHT)
        ax.set_title(title, fontsize=12, color=INK, pad=6)
        if i:
            fig.text(0.03 + i * 0.165 - 0.024, y + ph / 2, "→", fontsize=20, color=GRAY, va="center")

    # Row 1 right: single-link grouping.
    ax = fig.add_axes((0.70, 0.62, 0.28, 0.28))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("single-link groups (threshold 8)", fontsize=12, pad=6)
    nodes = {"A": (1.2, 6.5), "B": (4.4, 8.2), "C": (7.6, 6.5), "D": (5.0, 1.8)}
    edges = [("A", "B", 5, True), ("B", "C", 6, True), ("A", "C", 11, False), ("C", "D", 29, False)]
    for a, b, d, link in edges:
        (x0, y0), (x1, y1) = nodes[a], nodes[b]
        ax.plot([x0, x1], [y0, y1], color=ACCENT if link else GRAY, lw=2.4 if link else 1.0, ls="-" if link else (0, (3, 3)), zorder=1)
        ax.text((x0 + x1) / 2 + (0 if link or b != "D" else 0.7), (y0 + y1) / 2 + (0.55 if link else -0.75), str(d), ha="center", fontsize=11, color=ACCENT if link else INK2, weight="bold" if link else "normal")
    for k, (x, yy) in nodes.items():
        grouped = k != "D"
        ax.scatter([x], [yy], s=620, color="white", edgecolor=ACCENT if grouped else GRAY, linewidth=2.2, zorder=2)
        ax.text(x, yy, k, ha="center", va="center", fontsize=13, weight="bold", zorder=3)
    ax.text(5, -0.6, "A, B, C form one group although A–C is 11 bits apart", ha="center", fontsize=10.5, color=INK2)

    # Row 2: measured distances.
    ph_data = data["phash"]
    cats = list(EDIT_LABELS)
    ax = fig.add_axes((0.20, 0.07, 0.68, 0.43))
    rng = np.random.default_rng(0)
    rows = [(EDIT_LABELS[c], ph_data["edits"][c]) for c in cats]
    rows.append((f"different photos ({len(ph_data['unrelated_pairs'])} pairs)", ph_data["unrelated_pairs"]))
    th = ph_data["default_threshold"]
    for i, (label, vals) in enumerate(rows):
        v = np.asarray(vals, dtype=float)
        yy = i + rng.uniform(-0.22, 0.22, len(v))
        inside = v <= th
        ax.scatter(v[inside], yy[inside], s=26, color=ACCENT, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(v[~inside], yy[~inside], s=26, color=GRAY, edgecolor="white", linewidth=0.6, zorder=3)
        ax.text(51.5, i, f"{inside.sum()}/{len(v)} ≤ {th}", va="center", fontsize=11.5, color=INK2)
    ax.axvline(th + 0.5, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(th + 1.0, -0.75, f"default threshold: ≤ {th} bits", fontsize=11.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=12, color=INK)
    ax.set_xlim(-1, 50)
    ax.set_ylim(len(rows) - 0.5, -1.2)
    ax.set_xlabel("Hamming distance (bits of 64)", fontsize=12)
    ax.grid(axis="x", color=LIGHT, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(axis="y", length=0)
    fig.text(
        0.03,
        0.555,
        "Measured: each of 24 CC0 photos (640 px) against an edited copy; bottom row: all pairs of different photos.",
        fontsize=12,
        color=INK2,
    )
    fig.savefig(OUT / "phash.png", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- teacher


def teacher_fig(data: dict) -> None:
    rows = data["teacher"]["rows"]
    fig = plt.figure(figsize=(12, 6.4), dpi=DPI)
    fig.patch.set_facecolor("white")
    fig.text(0.03, 0.93, "Agreement with OpenAI CLIP's own text encoder", fontsize=19, weight="bold")
    fig.text(
        0.03,
        0.875,
        "Cosine between the multilingual text embedding and CLIP ViT-B/32's text embedding of the same English query.",
        fontsize=12,
        color=INK2,
    )
    ax = fig.add_axes((0.27, 0.09, 0.62, 0.66))
    for i, r in enumerate(rows):
        ax.plot([r["cos_tanh"], r["cos_identity"]], [i, i], color=LIGHT, lw=2, zorder=1)
        ax.scatter([r["cos_identity"]], [i], s=70, color=ACCENT, zorder=3, edgecolor="white", linewidth=1)
        ax.scatter([r["cos_tanh"]], [i], s=70, color=GRAY, zorder=3, edgecolor="white", linewidth=1)
    mi = np.mean([r["cos_identity"] for r in rows])
    mt = np.mean([r["cos_tanh"] for r in rows])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["text"] for r in rows], fontsize=12, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("cosine similarity to the teacher", fontsize=12)
    ax.grid(axis="x", color=LIGHT, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(axis="y", length=0)
    # direct labels at the first row
    ax.text(rows[0]["cos_identity"] + 0.004, -0.75, f"identity (config.json)  mean {mi:.3f}", color=INK, fontsize=12, ha="right")
    ax.text(rows[0]["cos_tanh"] - 0.004, -0.75, f"tanh  mean {mt:.3f}", color=INK, fontsize=12, ha="left")
    ax.set_ylim(len(rows) - 0.5, -1.4)
    # legend
    ax.scatter([], [], s=70, color=ACCENT, label="Dense with identity (as the model's config.json says)")
    ax.scatter([], [], s=70, color=GRAY, label="Dense with tanh (sentence-transformers default)")
    fig.legend(loc="upper left", bbox_to_anchor=(0.025, 0.86), ncol=2, frameon=False, fontsize=11.5, handletextpad=0.3)
    fig.savefig(OUT / "teacher.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    samples = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "samples"
    setup_fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA.read_text(encoding="utf-8"))
    hero(data, samples)
    pipeline()
    phash_fig(data, samples)
    teacher_fig(data)
    for p in sorted(OUT.glob("*.png")):
        print(p.relative_to(ROOT), Image.open(p).size)


if __name__ == "__main__":
    main()
