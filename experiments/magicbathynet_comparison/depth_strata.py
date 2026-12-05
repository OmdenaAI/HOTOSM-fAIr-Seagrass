"""KS D vs fAIr z23 train of MagicBathyNet label points (per class), split by depth band, after histogram matching each
modality onto fAIr (LUT from all chips or from labelled chips of that area/modality, as in compare_fair_mbn.py).
Seagrass points are compared with fAIr seagrass; every other class with fAIr background.

usage: python -I depth_strata.py COMPARE_OUT_DIR AREA BAND_EDGES
   e.g. python -I depth_strata.py compare_fair_z23_agia_napa AN -5,-10,-15
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT, AREA = Path(sys.argv[1]), sys.argv[2]
EDGES = [float(x) for x in sys.argv[3].split(",")]
HERE = Path(__file__).resolve().parent
z = np.load(OUT / "histograms.npz")
pts = pd.read_csv(HERE / "out" / "label_points.csv")
pts = pts[pts.area == AREA]
F = {k: z[f"fair_train__{k}"][:, :256] for k in ("pos", "neg", "all")}
hi_edges = [99] + EDGES
lo_edges = EDGES + [-999]
BANDS = list(zip(lo_edges, hi_edges))  # (lo, hi]: shallow first


def lut(src_all, ref_all):
    cs = np.cumsum(src_all) / src_all.sum()
    cr = np.cumsum(ref_all) / ref_all.sum()
    return np.searchsorted(cr, cs, side="left").clip(0, 255)


def ks_vs_hist(vals, h):
    v = np.sort(vals)
    c = np.cumsum(h) / h.sum()
    ec = np.searchsorted(v, np.arange(256), side="right") / len(v)
    return float(np.abs(ec - c).max())


rows = []
for mod in ["aerial", "spot6", "s2"]:
    for src in ["all", "labelled"]:
        hall = z[f"{AREA}_{mod}:{src}__all"]
        L = [lut(hall[c], F["all"][c]) for c in range(3)]
        p = pts[pts["mod"] == mod].copy()
        for c, cn in enumerate("RGB"):
            p[f"m{cn}"] = L[c][p[cn].astype(int).values]
        classes = ["seagrass"] + sorted(set(p.cls) - {"seagrass"}) + ["background (all non-seagrass)"]
        for cls in classes:
            q = p[p.cls != "seagrass"] if cls.startswith("background") else p[p.cls == cls]
            key = "pos" if cls == "seagrass" else "neg"
            dv = q.depth.notna() & (q.depth != 0)
            for lo, hi in BANDS + [(None, None)]:
                s = q if lo is None else q[dv & (q.depth > lo) & (q.depth <= hi)]
                if len(s) < 10:
                    continue
                band = "all depths (incl. no depth)" if lo is None else \
                    f"{'deeper than ' + str(hi) if lo == -999 else ('shallower than ' + str(lo) if hi == 99 else f'{hi} to {lo}')} m"
                r = dict(mod=mod, lut_from=f"{AREA} {src} chips", cls=cls, depth_band=band, points=len(s),
                         median_depth=round(s.depth[s.depth.notna() & (s.depth != 0)].median(), 2),
                         crit_D_05=round(1.36 / np.sqrt(len(s)), 3))
                for c, cn in enumerate("RGB"):
                    r[f"D_{cn}"] = round(ks_vs_hist(s[f"m{cn}"].values, F[key][c]), 3)
                rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(OUT / "ks_by_depth_band.csv", index=False)
print(df.to_string(index=False))
