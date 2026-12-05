"""Puck Lagoon only: KS D vs fAIr z23 train of seagrass / sand label points, split by depth band, after histogram
matching each modality onto fAIr (LUT built from all PL pixels of that modality, as in compare_fair_mbn.py).

usage: python -I pl_depth_strata.py COMPARE_OUT_DIR   (needs histograms.npz from compare_fair_mbn.py ... PL)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
z = np.load(OUT / "histograms.npz")
pts = pd.read_csv(HERE / "out" / "label_points.csv")
pts = pts[pts.area == "PL"]
F = {k: z[f"fair_train__{k}"] for k in ("pos", "neg", "all")}


def lut(src_all, ref_all):
    cs = np.cumsum(src_all) / src_all.sum()
    cr = np.cumsum(ref_all[:256]) / ref_all[:256].sum()
    return np.searchsorted(cr, cs, side="left").clip(0, 255)


def ks_vs_hist(vals, h):
    v = np.sort(vals)
    h = h[:256]
    c = np.cumsum(h) / h.sum()
    grid = np.arange(256)
    ec = np.searchsorted(v, grid, side="right") / len(v)
    return float(np.abs(ec - c).max())


BANDS = [(-99, -3), (-3, -2), (-2, -1), (-1, 99)]
rows = []
for mod, src in [(m, s_) for m in ["aerial", "spot6", "s2"] for s_ in ["all", "labelled"]]:
    hall = z[f"PL_{mod}:{src}__all"]
    L = [lut(hall[c], F["all"][c]) for c in range(3)]
    p = pts[pts["mod"] == mod].copy()
    for c, cn in enumerate("RGB"):
        p[f"m{cn}"] = L[c][p[cn].astype(int).values]
    for cls, key in [("seagrass", "pos"), ("sand", "neg")]:
        q = p[p.cls == cls]
        for lo, hi in BANDS + [(None, None)]:
            s = q if lo is None else q[(q.depth > lo) & (q.depth <= hi) & (q.depth != 0)]
            if len(s) < 10:
                continue
            r = dict(mod=mod, lut_from=f"PL {src} chips", cls=cls, depth_band="all" if lo is None else f"({lo}, {hi}] m".replace("-99", "-inf")
                     .replace("99", "+inf"), points=len(s), median_depth=round(s.depth[s.depth != 0].median(), 2),
                     crit_D_05=round(1.36 / np.sqrt(len(s)), 3))
            for cn in "RGB":
                r[f"D_{cn}"] = round(ks_vs_hist(s[f"m{cn}"].values, F[key]["RGB".index(cn)]), 3)
            rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(OUT / "ks_by_depth_band.csv", index=False)
print(df.to_string(index=False))
