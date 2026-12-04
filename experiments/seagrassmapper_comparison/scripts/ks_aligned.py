"""KS gap between fAIr z23 and SeagrassMapper after aligning them, step by step.

The ticket's edge case says the statistics only make sense after aligning the datasets. This script measures the
pixel KS D between fAIr z23 train and the SeagrassMapper drone train set at three alignment levels:

  raw          SeagrassMapper drone train chips as downloaded (512 px at about 3 cm/px)
  resolution   the same chips as prepared for training by data_prep/prepare_seagrassmapper.py: resampled to the
               fAIr z23 ground resolution (about 1.85 cm/px) and cut into 256 px tiles
  colour       resolution + colour alignment, two ways:
               - histogram match: each SeagrassMapper channel mapped onto fAIr train's distribution (all pixels).
                 KS on all pixels is then about 0 by construction; what is left in the seagrass and background
                 pixels is the gap that colour alignment cannot remove.
               - per-chip standardise: each chip's channel minus its mean, divided by its spread (removes brightness
                 and contrast per chip; what is left is the shape of the colour distribution).

KS is computed for all, seagrass and background pixels, overall and per SeagrassMapper site.
Exact: from full 256-bin histograms (raw, resolution, histogram match) or 400 bins over [-5, 5] (standardise).

usage: python -I ks_aligned.py FAIR_Z23_DIR SM_DIR SM_PREPARED_DIR RAW_HISTOGRAMS_NPZ OUT_DIR
"""
import json, math, sys
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

FAIR, SM, PREP, RAWNPZ, OUT = map(Path, sys.argv[1:6]); OUT.mkdir(parents=True, exist_ok=True)
TS = 256
ZB = 400; ZR = 5.0  # bins and range for per-chip standardised values


def gpx(lon, lat, z):
    n = 2 ** z * TS
    lr = math.radians(lat)
    return (lon + 180) / 360 * n, (1 - math.log(math.tan(lr) + 1 / math.cos(lr)) / math.pi) / 2 * n


def new_h():
    return {k: np.zeros((3, 256), np.int64) for k in ("all", "pos", "neg")} | \
           {f"z_{k}": np.zeros((3, ZB), np.int64) for k in ("all", "pos", "neg")}


H = defaultdict(new_h)


def add(groups, a, pos):
    flat = a.reshape(-1, 3); pf = pos.reshape(-1)
    z = flat.astype(np.float64)
    z = (z - z.mean(0)) / np.maximum(z.std(0), 1e-6)
    zi = np.clip(((z + ZR) / (2 * ZR) * ZB).astype(int), 0, ZB - 1)
    for g in groups:
        h = H[g]
        for c in range(3):
            for k, sel in (("all", slice(None)), ("pos", pf), ("neg", ~pf)):
                v = flat[sel, c]
                if v.size:
                    h[k][c] += np.bincount(v, minlength=256)
                    h[f"z_{k}"][c] += np.bincount(zi[sel, c], minlength=ZB)


# ---- fAIr z23 train: chips + rasterised labels
polys = []
for f in json.load(open(FAIR / "train/labels/labels.geojson"))["features"]:
    g = f["geometry"]
    for p in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
        rings = [np.array([gpx(lo, la, 23) for lo, la in r]) for r in p if len(r) >= 3]
        if rings:
            e = rings[0]; polys.append((rings, (e[:, 0].min(), e[:, 1].min(), e[:, 0].max(), e[:, 1].max())))
bucket = defaultdict(list)
for i, (_, (x0, y0, x1, y1)) in enumerate(polys):
    for tx in range(int(x0 // TS), int(x1 // TS) + 1):
        for ty in range(int(y0 // TS), int(y1 // TS) + 1):
            bucket[(tx, ty)].append(i)
for f in sorted((FAIR / "train/chips").glob("*.tif")):
    _, x, y, _ = f.stem.split("-"); tx, ty = int(x), int(y)
    m = Image.new("L", (TS, TS), 0); d = ImageDraw.Draw(m)
    for i in bucket.get((tx, ty), []):
        rings, _ = polys[i]
        d.polygon([(px - tx * TS, py - ty * TS) for px, py in rings[0]], fill=1)
        for hole in rings[1:]: d.polygon([(px - tx * TS, py - ty * TS) for px, py in hole], fill=0)
    add(["fair_train"], np.asarray(Image.open(f).convert("RGB")), np.asarray(m).astype(bool))
print("fair_train", flush=True)

# ---- SeagrassMapper prepared train tiles (resolution-aligned); masks rebuilt exactly as the prepare script does
man = json.loads((PREP / "manifest.json").read_text())
size = man["resampled_chip_px"]
tiles = pd.read_csv(PREP / "tiles.csv")
tiles = tiles[tiles.split == "train"]
for src, grp in tiles.groupby("source"):
    msk = np.asarray(Image.open(SM / "source_data/masks" / src))
    if msk.ndim == 3: msk = msk[..., 0]
    msk = cv2.resize((msk > 0).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    for r in grp.itertuples():
        a = np.asarray(Image.open(PREP / "train/chips" / f"{r.tile}.tif").convert("RGB"))
        add(["sm_res", f"sm_res:{r.site}"], a, msk[r.top_px:r.top_px + TS, r.left_px:r.left_px + TS])
print("sm prepared train", flush=True)


def ks(h1, h2):
    c1 = np.cumsum(h1) / max(h1.sum(), 1); c2 = np.cumsum(h2) / max(h2.sum(), 1)
    return float(np.abs(c1 - c2).max())


def lut(src_all, ref_all):
    """Per-value mapping that sends the source CDF onto the reference CDF (classic histogram matching)."""
    cs = np.cumsum(src_all) / src_all.sum(); cr = np.cumsum(ref_all) / ref_all.sum()
    return np.searchsorted(cr, cs, side="left").clip(0, 255)


def matched(h, ref):
    out = {k: np.zeros((3, 256), np.int64) for k in ("all", "pos", "neg")}
    for c in range(3):
        L = lut(h["all"][c], ref["all"][c])
        for k in out:
            out[k][c] = np.bincount(L, weights=h[k][c], minlength=256).astype(np.int64)
    return out


raw = np.load(RAWNPZ)
F = H["fair_train"]
rows = []
groups = ["sm_res"] + sorted(g for g in H if g.startswith("sm_res:"))
for g in groups:
    h = H[g]; m = matched(h, F); site = g.split(":")[1] if ":" in g else "all sites"
    levels = {"resolution": (h, F, ""), "colour: histogram match": (m, F, ""), "colour: per-chip standardise": (h, F, "z_")}
    if g == "sm_res":
        rh = {k: raw[f"sm_drone_train__{k}"] for k in ("all", "pos", "neg")}
        rf = {k: raw[f"fair_train__{k}"] for k in ("all", "pos", "neg")}
        levels = {"raw": (rh, rf, ""), **levels}
    for lvl, (a, b, pre) in levels.items():
        r = dict(site=site, level=lvl, sm_tiles=int(h["all"][0].sum() // TS ** 2) if lvl != "raw" else "raw chips")
        for k, name in (("all", "all"), ("pos", "seagrass"), ("neg", "background")):
            for c, cn in enumerate("RGB"):
                r[f"{name}_{cn}"] = round(ks(a[pre + k][c], b[pre + k][c]), 3)
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(OUT / "ks_aligned_vs_fair_train.csv", index=False)
np.savez(OUT / "histograms_aligned.npz", **{f"{g}__{k}": v for g, h in H.items() for k, v in h.items()})
print(df.to_string(index=False))
