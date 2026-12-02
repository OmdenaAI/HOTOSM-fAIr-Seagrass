"""Compare fAIr z23 (Timor-Leste, OAM tiles + geojson) with SeagrassMapper (Denmark).
Chip-level stats + exact full-pixel histograms -> KS from CDFs.
usage: python -I compare_fair_sm.py FAIR_DIR SM_DIR SM_PERCHIP_CSV OUT
"""
import json, math, sys, re
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import ks_2samp

FAIR, SM, SMCSV, OUT = map(Path, sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
TS = 256
# SeagrassMapper PNGs carry no georeference: ground resolution is taken from the paper
# (Pawar et al. 2025, Sec. 2: UAV about 3 cm, airplane orthophotos 12.5 cm).
SM_GSD_CM = {"sm_drone_train": 3.0, "sm_drone_val": 3.0, "sm_air_horsens": 12.5,
             "sm_air_skive": 12.5, "sm_air_lovns": 12.5}
SM_PX = 512

def tile_gsd_cm(ty, z=23):
    """Ground size of one pixel (cm) at the centre latitude of Web-Mercator tile row ty."""
    n = 2 ** z
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty + 0.5) / n))))
    return 100 * 156543.03392 * math.cos(math.radians(lat)) / n

def gpx(lon, lat, z):
    n = 2 ** z * TS
    x = (lon + 180) / 360 * n
    lr = math.radians(lat)
    y = (1 - math.log(math.tan(lr) + 1 / math.cos(lr)) / math.pi) / 2 * n
    return x, y

# ---- load all fAIr polygons (union of splits) in global pixel coords at z23
polys = []  # (rings_px list, bbox, split)
for s in ["train", "validation", "test"]:
    for f in json.load(open(FAIR / s / "labels/labels.geojson"))["features"]:
        g = f["geometry"]
        parts = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for p in parts:
            rings = [np.array([gpx(lo, la, 23) for lo, la in r[:]]) if len(r) else None for r in p]
            rings = [r for r in rings if r is not None and len(r) >= 3]
            if not rings: continue
            ext = rings[0]
            polys.append((rings, (ext[:, 0].min(), ext[:, 1].min(), ext[:, 0].max(), ext[:, 1].max()), s))
# bucket by tile
bucket = defaultdict(list)
for i, (_, (x0, y0, x1, y1), _) in enumerate(polys):
    for tx in range(int(x0 // TS), int(x1 // TS) + 1):
        for ty in range(int(y0 // TS), int(y1 // TS) + 1):
            bucket[(tx, ty)].append(i)

def fair_mask(tx, ty, which=None):
    m = Image.new("L", (TS, TS), 0); d = ImageDraw.Draw(m)
    for i in bucket.get((tx, ty), []):
        rings, _, s = polys[i]
        if which and s != which: continue
        ox, oy = tx * TS, ty * TS
        d.polygon([(x - ox, y - oy) for x, y in rings[0]], fill=1)
        for h in rings[1:]:
            d.polygon([(x - ox, y - oy) for x, y in h], fill=0)
    return np.asarray(m)

H = {}  # group -> dict(all, pos, neg) each (3,256) counts
def addh(g, a, pos):
    if g not in H: H[g] = {k: np.zeros((3, 256), np.int64) for k in ("all", "pos", "neg")}
    flat = a.reshape(-1, 3); pf = pos.reshape(-1)
    for c in range(3):
        H[g]["all"][c] += np.bincount(flat[:, c], minlength=256)
        if pf.any(): H[g]["pos"][c] += np.bincount(flat[pf, c], minlength=256)
        if (~pf).any(): H[g]["neg"][c] += np.bincount(flat[~pf, c], minlength=256)

def chipstats(a, pos):
    r = dict(pos_frac=float(pos.mean()), black_frac=float((a.sum(-1) == 0).mean()))
    for ci, c in enumerate("RGB"):
        ch = a[..., ci].astype(np.float64); mx, mn = ch.max(), ch.min()
        r[f"{c}_mean"] = ch.mean(); r[f"{c}_std"] = ch.std()
        r[f"{c}_contrast"] = (mx - mn) / (mx + mn) if mx + mn > 0 else 0.0
    gray = a.astype(np.float64).mean(-1); r["bright"] = gray.mean()
    r["gx_sharp"] = float(np.abs(np.diff(gray, axis=1)).mean())
    return r

rows = []
own_vs_union = []
for s, g in [("train", "fair_train"), ("validation", "fair_val"), ("test", "fair_test")]:
    for f in sorted((FAIR / s / "chips").glob("*.tif")):
        _, x, y, z = f.stem.split("-"); tx, ty = int(x), int(y)
        a = np.asarray(Image.open(f).convert("RGB"))
        m = fair_mask(tx, ty).astype(bool)
        mo = fair_mask(tx, ty, s).astype(bool)
        own_vs_union.append((g, m.mean(), mo.mean()))
        r = chipstats(a, m); r.update(group=g, file=f.name, tx=tx, ty=ty)
        gsd = tile_gsd_cm(ty, int(z)); r.update(px=a.shape[1], gsd_cm=gsd, chip_width_m=gsd * a.shape[1] / 100,
                                                chip_area_m2=(gsd * a.shape[1] / 100) * (gsd * a.shape[0] / 100))
        rows.append(r)
        addh(g, a, m)
    print(g, "done", flush=True)

# SeagrassMapper: reuse chip stats, recompute exact histograms
sm = pd.read_csv(SMCSV)
smdirs = {"sm_drone_train": "source_data/images/train", "sm_drone_val": "source_data/images/val",
          "sm_air_horsens": "target_data/horsens/images", "sm_air_skive": "target_data/skive_fjord/images",
          "sm_air_lovns": "target_data/lovns_b/images"}
oldname = {"sm_drone_train": "src_train", "sm_drone_val": "src_val", "sm_air_horsens": "tgt_horsens",
           "sm_air_skive": "tgt_skive", "sm_air_lovns": "tgt_lovns"}
for g, d in smdirs.items():
    for f in sorted((SM / d).glob("*.png")):
        a = np.asarray(Image.open(f).convert("RGB"))
        mm = np.asarray(Image.open(SM / d.replace("images", "masks") / f.name))
        if mm.ndim == 3: mm = mm[..., 0]
        addh(g, a, mm > 0)
    sub = sm[sm.group == oldname[g]].copy(); sub["group"] = g
    sub["px"] = SM_PX; sub["gsd_cm"] = SM_GSD_CM[g]
    sub["chip_width_m"] = SM_GSD_CM[g] * SM_PX / 100; sub["chip_area_m2"] = sub["chip_width_m"] ** 2
    rows += sub.to_dict("records")
    print(g, "done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "per_chip_combined.csv", index=False)
G = ["fair_train", "fair_val", "fair_test"] + list(smdirs)

def ks_hist(h1, h2):
    c1 = np.cumsum(h1) / h1.sum(); c2 = np.cumsum(h2) / h2.sum()
    return float(np.abs(c1 - c2).max())

out = {}
for g in G:
    sub = df[df.group == g]; pf = sub.pos_frac; h = H[g]
    o = dict(n=len(sub), pixels=int(h["all"][0].sum()),
             pixel_pos_pct=100 * h["pos"][0].sum() / h["all"][0].sum(),
             empty=int((pf == 0).sum()), full=int((pf == 1).sum()),
             bins=[int(((pf > a) & (pf <= b)).sum()) for a, b in [(0, .01), (.01, .1), (.1, .5), (.5, .9), (.9, .9999999)]],
             chip_pos_median=pf.median(), black_chips=int((sub.black_frac > 0).sum()),
             black_pix_pct=100 * sub.black_frac.mean(),
             bright=sub.bright.mean(), sharp=sub.gx_sharp.mean(),
             px=int(sub.px.iloc[0]), gsd_cm_mean=sub.gsd_cm.mean(), gsd_cm_min=sub.gsd_cm.min(), gsd_cm_max=sub.gsd_cm.max(),
             chip_width_m=sub.chip_width_m.mean(), chip_area_m2=sub.chip_area_m2.mean(),
             total_area_m2=sub.chip_area_m2.sum())
    v = np.arange(256)
    for ci, c in enumerate("RGB"):
        for k in ("all", "pos", "neg"):
            hh = h[k][ci]; o[f"{c}_{k}_mean"] = float((hh * v).sum() / hh.sum()) if hh.sum() else None
        o[f"{c}_contrast_med"] = sub[f"{c}_contrast"].median(); o[f"{c}_std_within"] = sub[f"{c}_std"].mean()
        o[f"{c}_ks_pos_neg"] = ks_hist(h["pos"][ci], h["neg"][ci]) if h["pos"][ci].sum() else None
    out[g] = o
summary = pd.DataFrame(out).T
summary.to_csv(OUT / "summary_combined.csv")
res_cols = ["n", "px", "gsd_cm_mean", "gsd_cm_min", "gsd_cm_max", "chip_width_m", "chip_area_m2", "total_area_m2"]
summary[res_cols].to_csv(OUT / "resolution.csv")

mats = {}
for name, kind in [("pixel_all", "all"), ("pixel_seagrass", "pos"), ("pixel_background", "neg")]:
    for ci, c in enumerate("RGB"):
        t = pd.DataFrame(index=G, columns=G, dtype=float)
        for a in G:
            for b in G:
                t.loc[a, b] = ks_hist(H[a][kind][ci], H[b][kind][ci]) if H[a][kind][ci].sum() and H[b][kind][ci].sum() else np.nan
        mats[f"{name}_{c}"] = t
chipks = []
for i, a in enumerate(G):
    for b in G[i + 1:]:
        r = dict(a=a, b=b)
        for feat in ["pos_frac", "bright", "gx_sharp", "R_contrast", "G_contrast", "B_contrast"]:
            k = ks_2samp(df[df.group == a][feat], df[df.group == b][feat]); r[f"{feat}_D"] = k.statistic; r[f"{feat}_p"] = k.pvalue
        for ci, c in enumerate("RGB"):
            r[f"pix{c}_D"] = mats[f"pixel_all_{c}"].loc[a, b]
            r[f"pix{c}_sg_D"] = mats[f"pixel_seagrass_{c}"].loc[a, b]
            r[f"pix{c}_bg_D"] = mats[f"pixel_background_{c}"].loc[a, b]
        chipks.append(r)
pd.DataFrame(chipks).to_csv(OUT / "ks_pairs_combined.csv", index=False)
with open(OUT / "ks_matrices_combined.txt", "w") as fh:
    for k, t in mats.items(): fh.write(f"\n== KS D {k}\n{t.round(3).to_string()}\n")
np.savez(OUT / "histograms.npz", **{f"{g}__{k}": H[g][k] for g in G for k in H[g]})

# split geography / overlap
fd = df[df.group.str.startswith("fair")]
geo = {g: dict(tx=(int(s.tx.min()), int(s.tx.max())), ty=(int(s.ty.min()), int(s.ty.max()))) for g, s in fd.groupby("group")}
ov = pd.DataFrame(own_vs_union, columns=["g", "union", "own"])
geo["label_spill"] = {g: dict(chips_union_gt_own=int((s.union > s.own + 1e-9).sum()), mean_union=float(s.union.mean()), mean_own=float(s.own.mean())) for g, s in ov.groupby("g")}
keys = {g: set(zip(s.tx, s.ty)) for g, s in fd.groupby("group")}
geo["tile_overlap"] = {f"{a}&{b}": len(keys[a] & keys[b]) for a in keys for b in keys if a < b}
# adjacency: tiles in val/test that touch a train tile (8-neighbourhood)
tr = keys["fair_train"]
for g in ("fair_val", "fair_test"):
    geo[f"{g}_touching_train"] = sum(any((x + dx, y + dy) in tr for dx in (-1, 0, 1) for dy in (-1, 0, 1)) for x, y in keys[g])
geo["n_label_polys"] = len(polys)
json.dump(geo, open(OUT / "fair_geo.json", "w"), indent=1)

# chip grid for fAIr splits
for g, s in [("fair_train", "train"), ("fair_val", "validation"), ("fair_test", "test")]:
    sub = fd[fd.group == g].sort_values("pos_frac")
    picks = sub.iloc[np.linspace(0, len(sub) - 1, 8).astype(int)]
    tiles = []
    for _, r in picks.iterrows():
        img = np.asarray(Image.open(FAIR / s / "chips" / r.file).convert("RGB").resize((192, 192)))
        mk = np.asarray(Image.fromarray(fair_mask(int(r.tx), int(r.ty)) * 255).resize((192, 192), Image.NEAREST)) > 0
        ov_ = img.copy(); ov_[mk] = (0.5 * ov_[mk] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        col = np.concatenate([img, np.repeat(mk[..., None] * 255, 3, -1).astype(np.uint8), ov_], 0)
        tiles.append(np.pad(col, ((0, 0), (2, 2), (0, 0)), constant_values=255))
    Image.fromarray(np.concatenate(tiles, 1)).save(OUT / f"chips_{g}.png")
# fAIr split map
allk = fd[["tx", "ty", "group"]]
x0, y0 = allk.tx.min(), allk.ty.min(); W, Hh = allk.tx.max() - x0 + 1, allk.ty.max() - y0 + 1
mp = np.full((Hh, W, 3), 255, np.uint8)
col = {"fair_train": (70, 110, 200), "fair_val": (230, 150, 30), "fair_test": (200, 50, 50)}
for _, r in allk.iterrows(): mp[r.ty - y0, r.tx - x0] = col[r.group]
Image.fromarray(mp).resize((W * 6, Hh * 6), Image.NEAREST).save(OUT / "fair_split_map.png")
print("done")
