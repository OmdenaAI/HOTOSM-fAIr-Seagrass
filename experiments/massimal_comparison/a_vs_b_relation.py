"""How does option A (annotation RGB) relate to option B (cube radiance) pixel by pixel?

Per image and channel, on up to 200k valid annotated pixels: Pearson r (linear), Spearman rho (monotonic),
and the same restricted to seagrass pixels. If A were a per-channel linear stretch of B, Pearson ~ 1 and
per-image standardisation would make A and B identical. Lower Spearman means processing that is not monotonic
in the radiance band (glint correction, different bands, clipping).

Usage:
    python -I a_vs_b_relation.py <annotations_root> <masks_root> <b_image_dir> <out_csv>
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr, spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]  # decoder next to this script (repo) or one level up (local)
from build_massimal_seagrass_masks import long_path  # noqa: E402

ANN, MASKS, BDIR, OUT = sys.argv[1:5]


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
b_idx = walk(os.path.join(long_path(BDIR), "_radiance3_cache"), {".npy"})
rng = np.random.default_rng(0)
rows = []
for st in sorted(b_idx):
    A = np.array(Image.open(a_idx[st]).convert("RGB")).astype(np.float64)
    B = np.load(b_idx[st]).astype(np.float64)
    lab = np.array(Image.open(m_idx[st]))
    valid = ~(A == 0).all(2) & (B > 0).any(2) & (lab != 255)
    r = {"survey": "OLB21" if "20210825" in st else "OLB23", "file": st}
    for sub, m in (("annotated", valid), ("seagrass", valid & (lab == 1))):
        idx = np.flatnonzero(m)
        if len(idx) < 500:
            continue
        idx = rng.choice(idx, min(200000, len(idx)), replace=False)
        for c, cn in enumerate("RGB"):
            a, b = A[..., c].ravel()[idx], B[..., c].ravel()[idx]
            r[f"{sub}_{cn}_pearson"] = pearsonr(a, b)[0]
            r[f"{sub}_{cn}_spearman"] = spearmanr(a, b)[0]
    rows.append(r)
    print(st[-30:], {k: round(v, 2) for k, v in r.items() if k.startswith("annotated_G")}, flush=True)
d = pd.DataFrame(rows)
d.to_csv(OUT, index=False)
print(d.groupby("survey").median(numeric_only=True).round(3).T.to_string())
