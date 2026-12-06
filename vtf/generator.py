"""Difficulty-controlled bar chart generator.

Every chart is built from known data, so the ground truth is exact.
Difficulty is a single integer `level` (1 = easy ... 10 = very hard) that
drives several independent knobs (see `knobs`).
"""
import json
import random

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter

WORDS = [
    "Apples", "Bananas", "Cherries", "Dates", "Elderberries", "Figs",
    "Grapes", "Honeydew", "Kiwis", "Lemons", "Mangoes", "Nectarines",
    "Oranges", "Papayas", "Quinces", "Raspberries", "Strawberries", "Tangerines",
]
# Dark, clearly distinct colours (pixel verification relies on bars being dark).
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2",
           "#17becf", "#ff7f0e", "#393b79", "#637939", "#843c39", "#7b4173",
           "#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363", "#b5651d"]
BASE = "#1f4e79"
YMAX = 110.0
W, H, DPI = 6.0, 4.0, 100
MAX_LEVEL = 10


def knobs(level):
    """Map a difficulty level to concrete chart parameters."""
    level = max(1, min(MAX_LEVEL, int(level)))
    t = (level - 1) / (MAX_LEVEL - 1)
    return {
        "level": level,
        "n_bars": int(round(3 + 11 * t)),            # 3 .. 14 bars
        "margin": 0.30 - 0.27 * t,                   # gap between top-2 bars (fraction of max)
        "color_similarity": t,                       # 0 = distinct colours, 1 = all same colour
        "font_size": 12.0 - 6.0 * t,                 # 12 .. 6 pt
        "label_chars": int(round(5 + 7 * t)),        # longer labels -> overlap
        "noise_sigma": 20.0 * t,                     # pixel noise std
        "blur": 1.2 * t,                             # gaussian blur radius
        "value_labels": level <= 2,                  # numbers printed on bars (easy mode)
    }


def _lerp_color(c1, c2, s):
    a = np.array(matplotlib.colors.to_rgb(c1))
    b = np.array(matplotlib.colors.to_rgb(c2))
    return tuple(a * (1 - s) + b * s)


def make_values(n, margin, rng):
    top = rng.uniform(80, 100)
    second = top * (1 - margin)
    others = [rng.uniform(15, second * 0.93) for _ in range(n - 2)]
    vals = [top, second] + others
    rng.shuffle(vals)
    return [round(v, 1) for v in vals]


def make_labels(n, chars, rng):
    words = rng.sample(WORDS, n)
    return [w[:max(3, chars)] if len(w) > chars else w for w in words]


def swap_top_two(values):
    """Twin data for paired tasks: swap the two largest bars (tallest changes)."""
    v = list(values)
    order = sorted(range(len(v)), key=lambda i: v[i], reverse=True)
    i, j = order[0], order[1]
    v[i], v[j] = v[j], v[i]
    return v


def generate(level, seed, out_path, values=None, labels=None, style_seed=None):
    """Render one bar chart. Returns the ground-truth dict."""
    k = knobs(level)
    rng = random.Random(seed)
    srng = random.Random(seed if style_seed is None else style_seed)
    n = k["n_bars"]
    if labels is None:
        labels = make_labels(n, k["label_chars"], rng)
    if values is None:
        values = make_values(n, k["margin"], rng)
    colors_distinct = srng.sample(PALETTE, n)
    colors = [_lerp_color(c, BASE, k["color_similarity"]) for c in colors_distinct]

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0.12, 0.25, 0.85, 0.68])
    ax.bar(range(n), values, width=0.6, color=colors, edgecolor="none")
    ax.set_ylim(0, YMAX)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, fontsize=k["font_size"], rotation=0 if n <= 5 else 45,
                       ha="center" if n <= 5 else "right")
    ax.tick_params(axis="y", labelsize=max(6, k["font_size"]))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if k["value_labels"]:
        for i, v in enumerate(values):
            ax.annotate(f"{v:g}", (i, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=9)
    fig.canvas.draw()
    # Calibration for the independent pixel check (pixel coords, origin top-left).
    img_h = int(H * DPI)
    y0 = img_h - ax.transData.transform((0, 0))[1]
    yT = img_h - ax.transData.transform((0, YMAX))[1]
    xs = [float(ax.transData.transform((i, 0))[0]) for i in range(n)]
    px_per_bar = float(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)

    img = Image.fromarray(arr)
    if k["blur"] > 0.05:
        img = img.filter(ImageFilter.GaussianBlur(k["blur"]))
    arr = np.asarray(img).astype(np.float32)
    if k["noise_sigma"] > 0:
        nrng = np.random.default_rng(seed)
        arr = arr + nrng.normal(0, k["noise_sigma"], arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    img.save(out_path)

    tallest = labels[int(np.argmax(values))]
    return {
        "level": level, "seed": seed, "image": str(out_path),
        "labels": labels, "values": values, "tallest": tallest,
        "knobs": {k2: v for k2, v in k.items()},
        "geometry": {"y_zero_px": float(y0), "y_top_px": float(yT), "ymax": YMAX,
                     "bar_x_px": xs, "bar_width_px": 0.6 * px_per_bar},
    }


if __name__ == "__main__":
    import sys
    lvl = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    gt = generate(lvl, 1, f"sample_level{lvl}.png")
    print(json.dumps({k: gt[k] for k in ("labels", "values", "tallest")}, indent=1))
