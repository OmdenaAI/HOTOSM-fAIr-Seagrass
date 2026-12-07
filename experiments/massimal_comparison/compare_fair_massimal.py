"""Option A vs option B on MASSIMAL Olbergholmen, and both vs fAIr z23.

A = annotation RGB images (per-image, per-channel stretched, probably glint corrected)
B = true-colour RGB from the radiance cubes (build_option_b.py): bands 640/550/460 nm, one fixed scale for all
    images, no per-image stretch. Statistics use the cached 16-bit radiance (microflicks, 65,536 bins), not the
    8-bit PNGs: with a fixed gain set by bright land/glint, water falls on only ~15-45 8-bit levels, which would
    make histogram matching step-limited. KS within B is independent of the gain; "raw vs fAIr" is not
    meaningful for B (arbitrary scale) and is reported only for completeness.

Pixels: only pixels valid in BOTH A and B (A not black, B not 0), so A and B are compared on the same pixels.
Seagrass = mask 1, other = mask 0, ignore (255) excluded.

Method (same as magicbathynet_analysis/compare_fair_mbn.py): exact histograms -> KS D from CDFs, for all /
seagrass / other pixels, at these levels:
  native                    MASSIMAL at its own GSD (3.5-4.5 cm); per-image z for the standardised level
  @1.85 cm                  MASSIMAL upsampled to the fAIr z23 GSD (bilinear image, nearest mask), cut into
                            256x256 chips (kept if >= 50 % valid); all levels below use these chips
    raw                     values as built
    histogram match         each MASSIMAL group's channel CDF (all valid px) mapped onto fAIr train's
    per-chip standardise    each chip's channel minus its mean, divided by its std (valid px only)

Usage:
    python -I compare_fair_massimal.py <fair_z23_dir> <annotations_root> <masks_root> <b_image_dir>
                                       <fair_per_chip_combined_csv> <out_dir>
"""
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import ks_2samp, kstwobign

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]  # decoder next to this script (repo) or one level up (local)
from build_massimal_seagrass_masks import long_path  # noqa: E402

FAIR, ANN, MASKS, BDIR, FAIRCSV, OUT = sys.argv[1:7]
FAIR, OUT = Path(FAIR), Path(OUT)
OUT.mkdir(parents=True, exist_ok=True)
TS = 256
FAIR_GSD_M = 0.018455
NB = 256
ZB, ZR = 400, 5.0
MIN_VALID = 0.5
GSD_M = {"OLB21": (0.045, 0.045), "OLB23": (0.03498, 0.03645)}  # cube header map info (x, y)
SURVEY_GROUPS = {"OLB21": ["OLB21"], "OLB23": ["OLB23"], "Olbergholmen": ["OLB21", "OLB23"]}


NB16 = 65536


class Hists(dict):
    def __missing__(self, g):
        nb = NB16 if g.startswith("B_") else NB
        self[g] = {k: np.zeros((3, nb), np.int64) for k in ("all", "pos", "neg")} | \
                  {f"z_{k}": np.zeros((3, ZB), np.int64) for k in ("all", "pos", "neg")}
        return self[g]


H = Hists()


def zbin(z):
    return np.clip(((z + ZR) / (2 * ZR) * ZB).astype(int), 0, ZB - 1)


def add(groups, v, valid, pos, neg):
    """v: HxWx3 uint8; valid/pos/neg: HxW bool. z uses mean/std of the valid pixels of this unit."""
    vv = v[valid].astype(np.int64)
    if not len(vv):
        return
    mu, sd = vv.mean(0), np.maximum(vv.std(0), 1e-6)
    for g in groups:
        h = H[g]
        nb = h["all"].shape[1]
        for k, m in (("all", valid), ("pos", pos & valid), ("neg", neg & valid)):
            x = v[m].astype(np.int64)
            if not len(x):
                continue
            z = (x - mu) / sd
            for c in range(3):
                h[k][c] += np.bincount(x[:, c], minlength=nb)[:nb]
                h[f"z_{k}"][c] += np.bincount(zbin(z[:, c]), minlength=ZB)


# ---------------- fAIr z23 train (as compare_fair_mbn.py) ----------------
def gpx(lon, lat, z):
    n = 2 ** z * TS
    lr = math.radians(lat)
    return (lon + 180) / 360 * n, (1 - math.log(math.tan(lr) + 1 / math.cos(lr)) / math.pi) / 2 * n


polys = []
for f in json.load(open(FAIR / "train/labels/labels.geojson"))["features"]:
    g = f["geometry"]
    for p in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
        rings = [np.array([gpx(lo, la, 23) for lo, la in r]) for r in p if len(r) >= 3]
        if rings:
            e = rings[0]
            polys.append((rings, (e[:, 0].min(), e[:, 1].min(), e[:, 0].max(), e[:, 1].max())))
bucket = defaultdict(list)
for i, (_, (x0, y0, x1, y1)) in enumerate(polys):
    for tx in range(int(x0 // TS), int(x1 // TS) + 1):
        for ty in range(int(y0 // TS), int(y1 // TS) + 1):
            bucket[(tx, ty)].append(i)

fair_rows = []
for f in sorted((FAIR / "train/chips").glob("*.tif")):
    _, x, y, _ = f.stem.split("-")
    tx, ty = int(x), int(y)
    m = Image.new("L", (TS, TS), 0)
    d = ImageDraw.Draw(m)
    for i in bucket.get((tx, ty), []):
        rings, _ = polys[i]
        d.polygon([(px - tx * TS, py - ty * TS) for px, py in rings[0]], fill=1)
        for hole in rings[1:]:
            d.polygon([(px - tx * TS, py - ty * TS) for px, py in hole], fill=0)
    a = np.asarray(Image.open(f).convert("RGB"))
    m = np.asarray(m).astype(bool)
    add(["fair_train"], a, np.ones(m.shape, bool), m, ~m)
    gg = a.astype(np.float64).mean(2)
    fair_rows.append({"bright": gg.mean(), "sharp": np.abs(np.diff(gg, axis=1)).mean(),
                      "sharp_rel": np.abs(np.diff(gg, axis=1)).mean() / max(gg.std(), 1e-6), "pos_frac": m.mean()})
print("fair done", flush=True)


# ---------------- MASSIMAL A and B ----------------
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
b_idx = walk(os.path.join(long_path(BDIR), "_radiance3_cache"), {".npy"})  # uint16 radiance, 3 bands

chip_rows = []
img_rows = []
for stem in sorted(b_idx):
    survey = "OLB21" if "20210825" in stem else "OLB23"
    A = np.array(Image.open(a_idx[stem]).convert("RGB"))
    B = np.load(b_idx[stem])  # uint16 microflicks
    lab = np.array(Image.open(m_idx[stem]))
    valid = ~(A == 0).all(2) & (B > 0).any(2)
    pos, neg = lab == 1, lab == 0
    img_rows.append({"survey": survey, "file": stem, "valid_frac": valid.mean(),
                     "seagrass_px_common_valid": int((pos & valid).sum()), "other_px_common_valid": int((neg & valid).sum()),
                     "seagrass_px_lost_vs_A": int((pos & ~(A == 0).all(2) & ~valid).sum())})
    for opt, im in (("A", A), ("B", B)):
        add([f"{opt}_{s}:native" for s, mem in SURVEY_GROUPS.items() if survey in mem], im, valid, pos, neg)
        # per-image stats (brightness / seagrass mean) for image-level KS
        g = im.astype(np.float64).mean(2)
        img_rows[-1][f"{opt}_bright"] = g[valid].mean()
        img_rows[-1][f"{opt}_sg_L"] = g[valid & pos].mean() if (valid & pos).any() else np.nan
        img_rows[-1][f"{opt}_other_L"] = g[valid & neg].mean() if (valid & neg).any() else np.nan

    # resample to fAIr GSD, cut into 256 chips
    gx, gy = GSD_M[survey]
    fx, fy = gx / FAIR_GSD_M, gy / FAIR_GSD_M
    W, Hh = int(round(A.shape[1] * fx)), int(round(A.shape[0] * fy))
    vr = cv2.resize(valid.astype(np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST).astype(bool)
    lr = cv2.resize(lab, (W, Hh), interpolation=cv2.INTER_NEAREST)
    Ar = cv2.resize(A, (W, Hh), interpolation=cv2.INTER_LINEAR)
    Br = cv2.resize(B, (W, Hh), interpolation=cv2.INTER_LINEAR)
    for y0 in range(0, Hh - TS + 1, TS):
        for x0 in range(0, W - TS + 1, TS):
            sl = (slice(y0, y0 + TS), slice(x0, x0 + TS))
            v = vr[sl]
            if v.mean() < MIN_VALID:
                continue
            l = lr[sl]
            p, n = (l == 1) & v, (l == 0) & v
            row = {"survey": survey, "file": stem, "x0": x0, "y0": y0, "valid_frac": v.mean(),
                   "sg_px": int(p.sum()), "other_px": int(n.sum()), "ignore_px": int(((l == 255) & v).sum())}
            for opt, im in (("A", Ar[sl]), ("B", Br[sl])):
                add([f"{opt}_{s}:1.85cm" for s, mem in SURVEY_GROUPS.items() if survey in mem], im, v, p, n)
                gg = im.astype(np.float64).mean(2)
                both = v[:, 1:] & v[:, :-1]
                row[f"{opt}_bright"] = gg[v].mean()
                row[f"{opt}_sharp"] = np.abs(np.diff(gg, axis=1))[both].mean()
                row[f"{opt}_sharp_rel"] = row[f"{opt}_sharp"] / max(gg[v].std(), 1e-6)
            chip_rows.append(row)
    print(survey, stem[-8:], f"chips so far {len(chip_rows)}", flush=True)

chips = pd.DataFrame(chip_rows)
imgs = pd.DataFrame(img_rows)
chips.to_csv(OUT / "massimal_chips_1.85cm.csv", index=False)
imgs.to_csv(OUT / "massimal_images.csv", index=False)


# ---------------- KS ----------------
def lut(src_all, ref_all):
    cs = np.cumsum(src_all) / max(src_all.sum(), 1)
    cr = np.cumsum(ref_all) / max(ref_all.sum(), 1)
    return np.searchsorted(cr, cs, side="left").clip(0, 255)


def matched(h, ref):
    """Map h (any number of value bins) onto ref's 256 levels via the all-pixel CDF."""
    out = {k: np.zeros((3, NB), np.int64) for k in ("all", "pos", "neg")} | \
          {f"z_{k}": h[f"z_{k}"] for k in ("all", "pos", "neg")}
    for c in range(3):
        L = lut(h["all"][c], ref["all"][c])
        for k in ("all", "pos", "neg"):
            out[k][c] = np.bincount(L, weights=h[k][c], minlength=NB)[:NB].astype(np.int64)
    return out


def ks(h1, h2):
    if h1.sum() == 0 or h2.sum() == 0:
        return np.nan
    n = max(len(h1), len(h2))
    h1, h2 = np.pad(h1, (0, n - len(h1))), np.pad(h2, (0, n - len(h2)))
    return float(np.abs(np.cumsum(h1) / h1.sum() - np.cumsum(h2) / h2.sum()).max())


def hmean(h):
    v = np.arange(len(h))
    return (h * v).sum() / max(h.sum(), 1)


F = H["fair_train"]
SUBS = (("all", "all"), ("pos", "seagrass"), ("neg", "other"))

# (1) 2021 vs 2023 consistency, A vs B
cons = []
LEVELS_CONS = [("native raw", ":native", "", False), ("native per-image standardise", ":native", "z_", False),
               ("@1.85 raw", ":1.85cm", "", False), ("@1.85 histogram match to fAIr", ":1.85cm", "", True),
               ("@1.85 per-chip standardise", ":1.85cm", "z_", False)]
for opt in ("A", "B"):
    for lvl, suf, pre, hm in LEVELS_CONS:
        h1, h2 = H[f"{opt}_OLB21{suf}"], H[f"{opt}_OLB23{suf}"]
        if hm:
            h1, h2 = matched(h1, F), matched(h2, F)
        r = {"option": opt, "level": lvl}
        for k, nm in SUBS:
            for c, cn in enumerate("RGB"):
                r[f"{nm}_{cn}"] = round(ks(h1[pre + k][c], h2[pre + k][c]), 3)
        cons.append(r)
cons = pd.DataFrame(cons)
cons.to_csv(OUT / "ks_2021_vs_2023.csv", index=False)

# image level: seagrass L per image 2021 vs 2023
il = []
for opt in ("A", "B"):
    for var in ("bright", "sg_L", "other_L"):
        x = imgs[imgs.survey == "OLB21"][f"{opt}_{var}"].dropna()
        y = imgs[imgs.survey == "OLB23"][f"{opt}_{var}"].dropna()
        r = ks_2samp(x, y)
        il.append({"option": opt, "var": var, "D": round(r.statistic, 3), "p": r.pvalue, "n_2021": len(x),
                   "n_2023": len(y), "median_2021": round(x.median(), 1), "median_2023": round(y.median(), 1)})
il = pd.DataFrame(il)
il.to_csv(OUT / "ks_2021_vs_2023_image_level.csv", index=False)

# (2) vs fAIr z23
rows = []
for opt in ("A", "B"):
    for s in SURVEY_GROUPS:
        levels = {
            "native raw (vs fAIr native)": (H[f"{opt}_{s}:native"], F, ""),
            "@1.85 raw": (H[f"{opt}_{s}:1.85cm"], F, ""),
            "@1.85 histogram match": (matched(H[f"{opt}_{s}:1.85cm"], F), F, ""),
            "@1.85 per-chip standardise": (H[f"{opt}_{s}:1.85cm"], F, "z_"),
        }
        for lvl, (a, b, pre) in levels.items():
            hh = H[f"{opt}_{s}:1.85cm"] if lvl.startswith("@") else H[f"{opt}_{s}:native"]
            r = {"option": opt, "group": s, "level": lvl, "pixels": int(hh["all"][0].sum()),
                 "seagrass_px": int(hh["pos"][0].sum()), "other_px": int(hh["neg"][0].sum())}
            for k, nm in SUBS:
                for c, cn in enumerate("RGB"):
                    r[f"{nm}_{cn}"] = round(ks(a[pre + k][c], b[pre + k][c]), 3)
            rows.append(r)
ksdf = pd.DataFrame(rows)
ksdf.to_csv(OUT / "ks_pixel_vs_fair_train.csv", index=False)

# separability inside each dataset (seagrass vs other)
sep = []
for g in ["fair_train"] + [f"{o}_{s}:1.85cm" for o in ("A", "B") for s in SURVEY_GROUPS]:
    h = H[g]
    r = {"group": g}
    for c, cn in enumerate("RGB"):
        r[f"raw_{cn}"] = round(ks(h["pos"][c], h["neg"][c]), 3)
        r[f"z_{cn}"] = round(ks(h["z_pos"][c], h["z_neg"][c]), 3)
    for c, cn in enumerate("RGB"):
        vals = np.arange(h["neg"].shape[1])  # 0-255 (A, fAIr) or microflicks (B)
        mp, mn = hmean(h["pos"][c]), hmean(h["neg"][c])
        sn = math.sqrt(max((h["neg"][c] * (vals - mn) ** 2).sum() / max(h["neg"][c].sum(), 1), 1e-9))
        r[f"mean_sg_{cn}"], r[f"mean_other_{cn}"], r[f"effect_{cn}"] = round(mp, 1), round(mn, 1), round((mp - mn) / sn, 2)
    sep.append(r)
sep = pd.DataFrame(sep)
sep.to_csv(OUT / "seagrass_vs_other.csv", index=False)

# chip level vs fAIr (brightness, sharpness at 1.85 cm)
fc = pd.DataFrame(fair_rows)
fcsv = pd.read_csv(FAIRCSV)
fcsv = fcsv[fcsv.group == "fair_train"]
print(f"fAIr check: chips {len(fc)} vs csv {len(fcsv)}; bright median {fc.bright.median():.2f} vs csv "
      f"{fcsv.bright.median():.2f}; pos_frac median {fc.pos_frac.median():.3f} vs csv {fcsv.pos_frac.median():.3f}")
crow = []
for s, mem in SURVEY_GROUPS.items():
    c = chips[chips.survey.isin(mem)]
    for opt in ("A", "B"):
        vars_ = (("bright", "bright"), ("sharp", "sharp"), ("sharp_rel", "sharp_rel")) if opt == "A" else \
                (("sharp_rel", "sharp_rel"),)  # B brightness/sharpness are in microflicks: only the scale-free one
        for var, fvar in vars_:
            fv = fc[fvar]
            mv = c[f"{opt}_{var}"].dropna()
            crow.append({"option": opt, "group": s, "var": var, "chips": len(mv),
                         "D_vs_fair": round(ks_2samp(mv, fv).statistic, 3),
                         "massimal_median": round(mv.median(), 3), "fair_median": round(fv.median(), 3)})
    sh = (c.sg_px / (c.sg_px + c.other_px)).dropna()
    crow.append({"option": "-", "group": s, "var": "seagrass share of annotated px (fAIr: of chip px)",
                 "chips": len(sh), "D_vs_fair": round(ks_2samp(sh, fc.pos_frac).statistic, 3),
                 "massimal_median": round(sh.median(), 3), "fair_median": round(fc.pos_frac.median(), 3)})
    crow.append({"option": "-", "group": s, "var": "annotated share of chip", "chips": len(c),
                 "D_vs_fair": np.nan, "massimal_median": round(((c.sg_px + c.other_px) / TS ** 2).median(), 3),
                 "fair_median": 1.0})
crow = pd.DataFrame(crow)
crow.to_csv(OUT / "ks_chip_vs_fair_train.csv", index=False)

# resolution table
res = [{"group": "fAIr z23 train", "gsd_cm": FAIR_GSD_M * 100, "upsample_x": 1, "upsample_y": 1,
        "chips_256": int(len(fc))}]
for s in ("OLB21", "OLB23"):
    gx, gy = GSD_M[s]
    res.append({"group": f"MASSIMAL {s}", "gsd_cm": f"{gx * 100:.2f} x {gy * 100:.2f}",
                "upsample_x": round(gx / FAIR_GSD_M, 2), "upsample_y": round(gy / FAIR_GSD_M, 2),
                "chips_256": int((chips.survey == s).sum()),
                "fair_chip_in_native_px": f"{4.7245 / gx:.0f} x {4.7245 / gy:.0f}"})
pd.DataFrame(res).to_csv(OUT / "resolution.csv", index=False)
np.savez_compressed(OUT / "histograms.npz", **{f"{g}__{k}": v for g, h in H.items() for k, v in h.items()})


# ---------------- figures ----------------
def plot(ax, h, label, color, ls="-", x=None):
    hh = h.astype(float)
    if hh.sum():
        ax.plot(np.arange(len(hh)) if x is None else x, hh / hh.sum(), color=color, ls=ls, lw=1.1, label=label)


cols = {"OLB21": "tab:blue", "OLB23": "tab:orange"}
for name, pre, xs, hm, ttl in (("histograms_matched.png", "", None, True, "Histogram-matched to fAIr"),
                                ("histograms_standardised.png", "z_", np.linspace(-ZR, ZR, ZB), False,
                                 "Per-chip standardised")):
    get = (lambda g: matched(H[g], F)) if hm else (lambda g: H[g])
    fig, axes = plt.subplots(3, 4, figsize=(20, 11))
    for c, cn in enumerate("RGB"):
        for j, (opt, k, title) in enumerate([("A", "pos", "A seagrass"), ("B", "pos", "B seagrass"),
                                             ("A", "neg", "A other"), ("B", "neg", "B other")]):
            ax = axes[c, j]
            plot(ax, F[pre + k][c], "fAIr z23 train", "black", x=xs)
            hs = {s: get(f"{opt}_{s}:1.85cm")[pre + k][c] for s in cols}
            for s, col in cols.items():
                plot(ax, hs[s], f"{s} (D vs fAIr {ks(hs[s], F[pre + k][c]):.2f})", col, x=xs)
            ax.set_title(f"{cn} - {title}; 2021 vs 2023 D={ks(hs['OLB21'], hs['OLB23']):.2f}", fontsize=9)
            ax.set_xlim(-3.5, 3.5) if xs is not None else ax.set_xlim(40, 240)
            ax.legend(fontsize=7)
    fig.suptitle(f"{ttl} histograms @1.85 cm: option A vs B, Olbergholmen 2021/2023 vs fAIr z23 train",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=80)
    plt.close(fig)

print(cons.to_string(index=False))
print(il.to_string(index=False))
print(ksdf.to_string(index=False))
print(sep.to_string(index=False))
print(crow.to_string(index=False))
print("done")
