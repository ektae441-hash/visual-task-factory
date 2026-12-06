"""Independent answer check: read bar heights back from the rendered pixels.

read_values_blind() uses ONLY the image (plus the number of bars): it finds the baseline, the
y-axis tick marks and the bars by itself. It does not use the generator's geometry.
Convention it relies on (stated openly): the y-axis ticks are spaced 20 units apart, the lowest
tick is 0. A reader that also OCRs the tick labels would remove this assumption.

read_values_from_pixels() is the older geometry-assisted reader, kept for comparison/tests.
"""
import numpy as np
from PIL import Image

TICK_STEP = 20.0


def read_values_from_pixels(image_path, geometry, bg_thresh=90):
    arr = np.asarray(Image.open(image_path).convert("RGB")).astype(np.float32)
    y0 = int(round(geometry["y_zero_px"]))
    yT = geometry["y_top_px"]
    ymax = geometry["ymax"]
    half = max(2, int(geometry["bar_width_px"] * 0.25))
    out = []
    for x in geometry["bar_x_px"]:
        x = int(round(x))
        band = arr[:, max(0, x - half): x + half + 1, :].mean(axis=1)
        dist = np.abs(band - 255.0).sum(axis=1)
        top = y0 - 2
        while top > 0 and dist[top] > bg_thresh:
            top -= 1
        out.append(round((y0 - top - 1) / (y0 - yT) * ymax, 1))
    return out


def _runs(b):
    d = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def read_values_blind(image_path, n_bars, bg_thresh=90):
    """Return bar values read from pixels only, or None if the chart cannot be read."""
    arr = np.asarray(Image.open(image_path).convert("RGB")).astype(np.float32)
    ink = np.abs(arr - 255.0).sum(axis=2)
    H, W = ink.shape
    mask = ink > bg_thresh

    # 1. y-axis spine: the longest dark vertical line in the left part of the image
    lo, hi = int(H * 0.05), int(H * 0.9)
    xs = int(np.argmax(mask[lo:hi, : int(W * 0.4)].sum(axis=0)))

    # 2. tick marks: short dark dashes just left of the spine
    tick_prof = ink[:, max(0, xs - 6): max(1, xs - 2)].mean(axis=1) > bg_thresh
    # baseline = the row with the most ink in the lower part (the x-axis line); ticks below it
    # (e.g. the corner of a rotated x label) are ignored
    low = int(H * 0.4)
    yb = low + int(np.argmax(mask[low: int(H * 0.95)].sum(axis=1)))
    centers = np.array([(a + b - 1) / 2 for a, b in _runs(tick_prof)
                        if b - a <= 8 and (a + b - 1) / 2 <= yb + 4])
    if len(centers) < 4:
        return None
    sp = np.diff(centers)
    med = float(np.median(sp))
    if med < 10 or np.std(sp) > 0.06 * med or abs(centers[-1] - yb) > 4:
        return None
    y0 = float(centers[-1])                      # lowest tick = 0
    units_per_px = TICK_STEP / med

    # 3. bars: dark columns just above the baseline, excluding the spine
    r0, r1 = int(y0) - 12, int(y0) - 3
    prof = ink[r0:r1, :].mean(axis=0) > bg_thresh
    prof[: xs + 4] = False
    segs = [[a, b] for a, b in _runs(prof)]
    merged = []
    for a, b in segs:                            # close tiny noise gaps
        if merged and a - merged[-1][1] < 3:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    merged = [s for s in merged if s[1] - s[0] >= 4]
    if len(merged) != n_bars:
        return None

    # 4. heights
    out = []
    for a, b in merged:
        w = b - a
        cols = ink[:, a + w // 4: max(a + w // 4 + 1, b - w // 4)].mean(axis=1)
        top = int(y0) - 2
        while top > 0 and cols[top] > bg_thresh:
            top -= 1
        out.append(round((y0 - top - 1) * units_per_px, 1))
    return out


def verify_task(gt, tol=2.5):
    """Chart-level check with the geometry-assisted reader (kept for backwards compatibility)."""
    px = read_values_from_pixels(gt["image"], gt["geometry"])
    true = gt["values"]
    err = max(abs(a - b) for a, b in zip(px, true))
    px_tallest = gt["labels"][int(np.argmax(px))]
    return {"pixel_values": px, "max_abs_err": round(float(err), 2),
            "tallest_agrees": px_tallest == gt["tallest"],
            "verified": bool(err <= tol and px_tallest == gt["tallest"])}
