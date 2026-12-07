"""Alignment check of option B against option A that tolerates glint and wave texture.

Both images are reduced to brightness (mean of R, G, B), smoothed (Gaussian sigma 4 px) and downsampled by 2.
Pixels outside the common valid area (A not black, B not 0, eroded by 10 px) are excluded. Pearson r is computed
for every shift within +-12 full-resolution pixels; the best shift should be (0, 0) if the grids line up.

Usage:
    python -I align_smoothed.py <annotations_root> <b_image_dir> <out_csv>
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]  # decoder next to this script (repo) or one level up (local)
from build_massimal_seagrass_masks import long_path  # noqa: E402

ANN, BDIR, OUT = sys.argv[1:4]
MAXS = 12

a_idx = {}
for dp, _, fs in os.walk(long_path(ANN)):
    if "rgb_images" in dp:
        for f in fs:
            a_idx[os.path.splitext(f)[0]] = os.path.join(dp, f)
cache = os.path.join(long_path(BDIR), "_radiance3_cache")
rows = []
for f in sorted(os.listdir(cache)):
    st = f[:-4]
    A = np.array(Image.open(a_idx[st]).convert("RGB")).astype(np.float64)
    B = np.load(os.path.join(cache, f)).astype(np.float64)
    v = ndimage.binary_erosion(~(A == 0).all(2) & (B > 0).any(2), iterations=10)
    x = ndimage.gaussian_filter(A.mean(2), 4)[::2, ::2]
    y = ndimage.gaussian_filter(B.mean(2), 4)[::2, ::2]
    v = v[::2, ::2]
    s = MAXS // 2
    best, r0 = (-2.0, 0, 0), np.nan
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            ys = np.roll(np.roll(y, dy, 0), dx, 1)
            vv = v & np.roll(np.roll(v, dy, 0), dx, 1)
            r = np.corrcoef(x[vv], ys[vv])[0, 1]
            if dy == 0 and dx == 0:
                r0 = r
            if r > best[0]:
                best = (r, dy, dx)
    rows.append({"survey": "OLB21" if "20210825" in st else "OLB23", "file": st,
                 "best_dy_px": 2 * best[1], "best_dx_px": 2 * best[2], "r_best": round(best[0], 3),
                 "r_at_0": round(r0, 3), "valid_px_halfres": int(v.sum())})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
