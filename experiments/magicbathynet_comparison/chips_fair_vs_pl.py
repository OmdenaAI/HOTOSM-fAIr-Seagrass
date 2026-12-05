"""fAIr z23 vs MagicBathyNet Puck Lagoon: aerial chips (with fAIr footprint and 19 px crop) and the SPOT-6 / S2
views of the same chips. Raw colours for fAIr and aerial; satellite chips get a 2-98 % stretch (16-bit).

usage: python -I chips_fair_vs_pl.py FAIR_Z23_DIR FAIR_PER_CHIP_COMBINED_CSV MBN_ROOT OUT_DIR
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from PIL import Image

FAIR, FCSV, MBN, OUT = map(Path, sys.argv[1:5])
AREA = sys.argv[5] if len(sys.argv) > 5 else "PL"
AREA_NAME = {"PL": "Puck Lagoon", "AN": "Agia Napa"}[AREA]
HERE = Path(__file__).resolve().parent
pts = pd.read_csv(HERE / "out" / "label_points.csv")
pcc = pd.read_csv(HERE / "out" / "per_chip.csv")
fc = pd.read_csv(FCSV)
fc = fc[fc.group == "fair_train"].sort_values("pos_frac")
FP = 19
PL = MBN / {"PL": "puck_lagoon", "AN": "agia_napa"}[AREA]
COL = {(0, 128, 0): "lime", (255, 128, 0): "orange", (0, 0, 255): "blue", (255, 0, 0): "red"}


def stretch(a):
    a = a.astype(float)
    o = np.zeros_like(a)
    for b in range(3):
        v = a[..., b][a[..., b] > 0]
        if v.size:
            lo, hi = np.percentile(v, [2, 98])
            o[..., b] = np.clip((a[..., b] - lo) / max(hi - lo, 1e-6), 0, 1)
    return o


def read(mod, kind, cid):
    with rasterio.open(PL / kind / mod / f"{kind if kind != 'img' else 'img'}_{cid}.tif") as s:
        return s.read()[:3].transpose(1, 2, 0)


# pick 6 PL train chips with a seagrass point and a non-black aerial image, spread over depth
p = pts[(pts.area == AREA) & (pts["mod"] == "aerial") & (pts.cls == "seagrass") & (pts.split == "train")]
p = p.merge(pcc[(pcc.area == AREA) & (pcc["mod"] == "aerial")][["id", "img_nodata_frac", "depth_mean"]], on="id")
p = p[p.img_nodata_frac < (0.05 if AREA == "PL" else 0.4)].drop_duplicates("id").sort_values("depth_mean")
ids = list(p.id.iloc[np.linspace(0, len(p) - 1, 6).astype(int)])

fig, axes = plt.subplots(5, 6, figsize=(18, 16))
for k, q in enumerate(np.linspace(0.05, 0.95, 6)):
    r = fc.iloc[int(q * (len(fc) - 1))]
    axes[0, k].imshow(np.asarray(Image.open(FAIR / "train/chips" / r.file).convert("RGB")))
    axes[0, k].set_title(f"fAIr z23 train\n4.7 m, 256 px, seagrass {100 * r.pos_frac:.0f}%", fontsize=7)
for j, cid in enumerate(ids):
    a = read("aerial", "img", cid)
    gt = read("aerial", "gts", cid)
    dm = float(pcc[(pcc.area == AREA) & (pcc["mod"] == "aerial") & (pcc.id == cid)].depth_mean.iloc[0])
    ys, xs = np.where(np.all(gt == (0, 128, 0), axis=2))
    y, x = int(ys[0]), int(xs[0])
    row, col = 1 + j // 3, 2 * (j % 3)
    ax = axes[row, col]
    ax.imshow(a)
    ax.add_patch(mp.Rectangle((x - FP / 2, y - FP / 2), FP, FP, ec="yellow", fc="none", lw=1.2))
    for yy, xx in zip(*np.where(np.any(gt != 0, axis=2))):
        ax.plot(xx, yy, "o", ms=4, mfc="none", mec=COL.get(tuple(int(v) for v in gt[yy, xx]), "white"))
    ax.set_title(f"{AREA} aerial img_{cid} (180 m, 720 px)\nmean depth {dm:.1f} m; yellow = 1 fAIr chip", fontsize=7)
    y0, x0 = min(max(0, y - FP // 2), a.shape[0] - FP), min(max(0, x - FP // 2), a.shape[1] - FP)
    axes[row, col + 1].imshow(a[y0:y0 + FP, x0:x0 + FP], interpolation="nearest")
    axes[row, col + 1].set_title(f"crop at fAIr footprint (19x19 px)", fontsize=7)
    for mi, mod in enumerate(["spot6", "s2"]):
        im = read(mod, "img", cid)
        g2 = read(mod, "gts", cid)
        ax = axes[3 + mi, j]
        ax.imshow(stretch(im), interpolation="nearest")
        for yy, xx in zip(*np.where(np.any(g2 != 0, axis=2))):
            ax.plot(xx, yy, "s", ms=5, mfc="none", mec=COL.get(tuple(int(v) for v in g2[yy, xx]), "white"))
        ax.set_title(f"{AREA} {mod} img_{cid}: {im.shape[1]} px for 180 m\n(1 fAIr chip < 1 px)", fontsize=7)
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle(f"fAIr z23 (Timor-Leste) vs MagicBathyNet {AREA_NAME}. Rows: fAIr chips; {AREA} aerial chips + 19 px crop; "
             f"{AREA} SPOT-6; {AREA} Sentinel-2 (same chips). Label points: green seagrass, orange sand, blue rock, red macroalgae.",
             fontsize=9)
fig.tight_layout()
fig.savefig(OUT / f"chips_fair_vs_{AREA.lower()}.png", dpi=80)
print("ok", ids)
