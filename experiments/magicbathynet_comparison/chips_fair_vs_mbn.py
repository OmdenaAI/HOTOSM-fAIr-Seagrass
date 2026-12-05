"""Side-by-side chips: fAIr z23 vs MagicBathyNet aerial, with the fAIr chip footprint (4.72 m) drawn on MBN.

usage: python -I chips_fair_vs_mbn.py FAIR_Z23_DIR FAIR_PER_CHIP_COMBINED_CSV MBN_ROOT OUT_DIR
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import numpy as np
import pandas as pd
import rasterio
from PIL import Image

FAIR, FCSV, MBN, OUT = map(Path, sys.argv[1:5])
pts = pd.read_csv(OUT.parent / "out" / "label_points.csv")
fc = pd.read_csv(FCSV)
fc = fc[fc.group == "fair_train"].sort_values("pos_frac")
FP = 19  # fAIr chip width in MBN aerial px (4.72 m / 0.25 m)


def stretch(a):
    a = a.astype(float)
    out = np.zeros_like(a)
    for b in range(3):
        v = a[..., b][a[..., b] > 0]
        if v.size:
            lo, hi = np.percentile(v, [2, 98])
            out[..., b] = np.clip((a[..., b] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


fig, axes = plt.subplots(3, 6, figsize=(18, 9.6))
# row 0: fAIr chips across the seagrass-coverage range (raw colours, no stretch)
for k, q in enumerate(np.linspace(0.05, 0.95, 6)):
    r = fc.iloc[int(q * (len(fc) - 1))]
    a = np.asarray(Image.open(FAIR / "train/chips" / r.file).convert("RGB"))
    axes[0, k].imshow(a)
    axes[0, k].set_title(f"fAIr z23 {r.file[4:-4]}\n4.7 m wide, seagrass {100 * r.pos_frac:.0f}%", fontsize=7)
# rows 1-2: MBN aerial AN / PL labelled chips with seagrass points; full chip + fAIr-sized box, then crop
for row, (ab, ad) in enumerate([("AN", "agia_napa"), ("PL", "puck_lagoon")], start=1):
    p = pts[(pts.area == ab) & (pts["mod"] == "aerial") & (pts.cls == "seagrass")]
    ids = list(dict.fromkeys(p.id))[:3]
    for j, cid in enumerate(ids):
        with rasterio.open(MBN / ad / "img/aerial" / f"img_{cid}.tif") as s:
            a = s.read()[:3].transpose(1, 2, 0)
        with rasterio.open(MBN / ad / "gts/aerial" / f"gts_{cid}.tif") as s:
            gt = s.read()[:3].transpose(1, 2, 0)
        ys, xs = np.where(np.all(gt == (0, 128, 0), axis=2))
        y, x = int(ys[0]), int(xs[0])
        ax = axes[row, 2 * j]
        ax.imshow(a)
        ax.add_patch(mp.Rectangle((x - FP / 2, y - FP / 2), FP, FP, ec="yellow", fc="none", lw=1.2))
        for yy, xx in zip(*np.where(np.any(gt != 0, axis=2))):
            col = {(0, 128, 0): "lime", (255, 128, 0): "orange", (0, 0, 255): "blue", (255, 0, 0): "red"}.get(
                tuple(int(v) for v in gt[yy, xx]), "white")
            ax.plot(xx, yy, "o", ms=3, mfc="none", mec=col)
        ax.set_title(f"MBN {ab} aerial img_{cid}: 180 m, 720 px\n(yellow = one fAIr chip; circles = label points)",
                     fontsize=7)
        y0, x0 = max(0, y - FP // 2), max(0, x - FP // 2)
        crop = a[y0:y0 + FP, x0:x0 + FP]
        axes[row, 2 * j + 1].imshow(crop, interpolation="nearest")
        axes[row, 2 * j + 1].set_title(f"same crop at fAIr footprint\n(4.75 m = {FP}x{FP} px; fAIr has 256x256)",
                                       fontsize=7)
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle("fAIr z23 (Timor-Leste, 1.85 cm/px, dense polygons) vs MagicBathyNet aerial (25 cm/px, point labels). "
             "Raw colours, no stretch.", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "chips_fair_vs_mbn_aerial.png", dpi=85)
print("ok")
