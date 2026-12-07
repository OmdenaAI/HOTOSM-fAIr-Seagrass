"""Chip figure: option A vs option B for Olbergholmen 2021 / 2023, and 256-px chips at 1.85 cm next to fAIr z23.

Usage:
    python -I chips_a_vs_b.py <fair_z23_dir> <annotations_root> <masks_root> <b_image_dir> <chips_csv> <out_dir>
"""
import os
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]  # decoder next to this script (repo) or one level up (local)
from build_massimal_seagrass_masks import long_path  # noqa: E402

FAIR, ANN, MASKS, BDIR, CHIPS, OUT = sys.argv[1:7]
OUT = Path(OUT)
FAIR_GSD_M = 0.018455
GSD_M = {"OLB21": (0.045, 0.045), "OLB23": (0.03498, 0.03645)}


def walk(root, exts, must=""):
    out = {}
    for dp, _, fs in os.walk(root):
        if must and must not in dp:
            continue
        for f in fs:
            st, e = os.path.splitext(f)
            if e.lower() in exts:
                out[st] = os.path.join(dp, f)
    return out


a_idx = walk(long_path(ANN), {".png", ".tiff"}, "rgb_images")
m_idx = walk(long_path(MASKS), {".png"})
b_idx = {k: v for k, v in walk(long_path(BDIR), {".png"}).items() if "_radiance3_cache" not in v}


def contour(img, lab):
    sg = lab == 1
    e = np.zeros_like(sg)
    e[1:] |= sg[1:] != sg[:-1]
    e[:, 1:] |= sg[:, 1:] != sg[:, :-1]
    e = cv2.dilate(e.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    o = img.copy()
    o[e] = (255, 255, 0)
    return o


# figure 1: full images, A | B | B + seagrass outline
chips = pd.read_csv(CHIPS)
per_img = chips.groupby(["survey", "file"]).sg_px.sum().reset_index()
pick = []
for s in ("OLB21", "OLB23"):
    p = per_img[per_img.survey == s].sort_values("sg_px")
    pick += list(p.file.iloc[[len(p) // 2, -1]])
fig, axes = plt.subplots(len(pick), 3, figsize=(11, 4.6 * len(pick)))
for i, st in enumerate(pick):
    A = np.array(Image.open(a_idx[st]).convert("RGB"))
    B = np.array(Image.open(b_idx[st]))
    lab = np.array(Image.open(m_idx[st]))
    for ax, im, t in zip(axes[i], [A, B, contour(B, lab)], ["A (annotation RGB)", "B (cube, fixed scale)",
                                                           "B + seagrass outline"]):
        ax.imshow(im)
        ax.set_title(f"{st[-26:]}\n{t}", fontsize=8)
        ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "chips_A_vs_B_images.png", dpi=60)
plt.close(fig)

# figure 2: 256-px chips at 1.85 cm (A, B) for chips with most seagrass, next to fAIr chips
fig, axes = plt.subplots(3, 6, figsize=(15, 7.8))
sel = []
for s in ("OLB21", "OLB23"):
    c = chips[(chips.survey == s) & (chips.valid_frac > 0.95)].copy()
    c["sg_share"] = c.sg_px / (c.sg_px + c.other_px).clip(lower=1)
    c = c[(c.sg_px + c.other_px) > 0.3 * 256 * 256].sort_values("sg_share")
    sel += [c.iloc[len(c) // 2], c.iloc[-1], c.iloc[0]]
for k, r in enumerate(sel):
    gx, gy = GSD_M[r.survey]
    out = []
    for idx in (a_idx, b_idx):
        im = np.array(Image.open(idx[r.file]).convert("RGB"))
        W, Hh = int(round(im.shape[1] * gx / FAIR_GSD_M)), int(round(im.shape[0] * gy / FAIR_GSD_M))
        im = cv2.resize(im, (W, Hh), interpolation=cv2.INTER_LINEAR)[r.y0:r.y0 + 256, r.x0:r.x0 + 256]
        out.append(im)
    axes[0, k].imshow(out[0]); axes[0, k].set_title(f"A {r.survey} {r.file[-7:]}\nsg {100 * r.sg_share:.0f}% of annot.", fontsize=8)
    axes[1, k].imshow(out[1]); axes[1, k].set_title("B same chip", fontsize=8)
fair = sorted((Path(FAIR) / "train/chips").glob("*.tif"))
rng = np.random.default_rng(0)
for k, f in enumerate(rng.choice(fair, 6, replace=False)):
    axes[2, k].imshow(np.asarray(Image.open(f).convert("RGB")))
    axes[2, k].set_title(f"fAIr z23 train\n{f.stem[-18:]}", fontsize=8)
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle("256 px chips at 1.85 cm: MASSIMAL option A (row 1), option B (row 2), fAIr z23 train (row 3)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "chips_A_vs_B_vs_fair.png", dpi=70)
plt.close(fig)
print("done")
