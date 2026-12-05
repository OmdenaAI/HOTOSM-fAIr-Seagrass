"""Compare fAIr z23 (Timor-Leste drone, dense polygons) with MagicBathyNet (Cyprus + Poland; aerial, SPOT-6, Sentinel-2;
sparse point labels). Same method as the SeagrassMapper comparison (compare_fair_sm.py + ks_aligned.py):
exact full-pixel histograms -> KS D from CDFs, for all / seagrass / background pixels, at three alignment levels:

  raw                     values as shipped (only meaningful for MagicBathyNet aerial, which is 8-bit RGB like fAIr)
  resolution              fAIr train chips downsampled to the MagicBathyNet aerial ground resolution (25 cm, 19 px)
  colour: histogram match each MagicBathyNet group's channel CDF (all valid pixels) mapped onto fAIr train's
  colour: per-chip z      each chip's channel minus its mean, divided by its std (valid pixels only)

MagicBathyNet "seagrass" pixels are its labelled seagrass points; "background" pixels are its other labelled points
(sand, rock, macroalgae). fAIr seagrass/background are the rasterised polygons (as in ks_aligned.py).

usage: python -I compare_fair_mbn.py FAIR_Z23_DIR MBN_ROOT MBN_PER_CHIP_CSV FAIR_PER_CHIP_COMBINED_CSV OUT_DIR
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw
from scipy.stats import ks_2samp

FAIR, MBN, MBNCSV, FAIRCSV, OUT = map(Path, sys.argv[1:6])
AREAS_SEL = sys.argv[6].split(",") if len(sys.argv) > 6 else ["AN", "PL"]  # optional area filter, e.g. PL
OUT.mkdir(parents=True, exist_ok=True)
TS = 256
NB = 65536          # value bins (uint16 covers uint8)
ZB, ZR = 400, 5.0   # bins / range for per-chip standardised values
AREA_DIR = {"AN": "agia_napa", "PL": "puck_lagoon"}
MODS = ["aerial", "spot6", "s2"]
SG = (0, 128, 0)
BG = {"AN": [(0, 0, 255), (255, 0, 0), (255, 128, 0)], "PL": [(255, 128, 0)]}
MBN_RES_M = 0.25
FAIR_DOWN_PX = 19   # 4.72 m chip / 0.25 m


def new_h(nb=NB):
    return {k: np.zeros((3, nb), np.int64) for k in ("all", "pos", "neg")} | \
           {f"z_{k}": np.zeros((3, ZB), np.int64) for k in ("all", "pos", "neg")}


H = defaultdict(new_h)


def zbin(z):
    return np.clip(((z + ZR) / (2 * ZR) * ZB).astype(int), 0, ZB - 1)


def add(groups, vals_all, z_all, vals_pos, z_pos, vals_neg, z_neg):
    """vals_*: (N,3) integer arrays; z_*: (N,3) float arrays."""
    for g in groups:
        h = H[g]
        for c in range(3):
            for k, v, z in (("all", vals_all, z_all), ("pos", vals_pos, z_pos), ("neg", vals_neg, z_neg)):
                if len(v):
                    h[k][c] += np.bincount(v[:, c], minlength=NB)[:NB]
                    h[f"z_{k}"][c] += np.bincount(zbin(z[:, c]), minlength=ZB)


# ---------------- fAIr z23 train ----------------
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

fair_down_rows = []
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
    for grp, aa, mm in [("fair_train", a, m),
                        ("fair_train@25cm", cv2.resize(a, (FAIR_DOWN_PX,) * 2, interpolation=cv2.INTER_AREA),
                         cv2.resize(m.astype(np.float32), (FAIR_DOWN_PX,) * 2, interpolation=cv2.INTER_AREA) > 0.5)]:
        v = aa.reshape(-1, 3).astype(np.int64)
        z = (v - v.mean(0)) / np.maximum(v.std(0), 1e-6)
        pf = mm.reshape(-1)
        add([grp], v, z, v[pf], z[pf], v[~pf], z[~pf])
        if grp == "fair_train@25cm":
            g_ = aa.astype(np.float64).mean(-1)
            fair_down_rows.append(dict(bright=g_.mean(), gx_sharp=np.abs(np.diff(g_, axis=1)).mean(),
                                       pos_frac=mm.mean(), R_std=aa[..., 0].std(), G_std=aa[..., 1].std(),
                                       B_std=aa[..., 2].std()))
print("fair done", flush=True)

# ---------------- MagicBathyNet ----------------
pc = pd.read_csv(MBNCSV)
pc = pc[pc.area.isin(AREAS_SEL)]
for (ab, mod), sub in pc.groupby(["area", "mod"]):
    for r in sub.itertuples():
        d = MBN / AREA_DIR[ab]
        with rasterio.open(d / "img" / mod / f"img_{r.id}.tif") as s:
            img = s.read()[:3].transpose(1, 2, 0).astype(np.int64)
        valid = np.any(img != 0, axis=2)
        if not valid.any():
            continue
        v = img[valid]
        mu, sd = v.mean(0), np.maximum(v.std(0), 1e-6)
        zall = (v - mu) / sd
        vp = vn = np.zeros((0, 3), np.int64)
        zp = zn = np.zeros((0, 3))
        if r.split_pc in ("train", "test"):
            try:
                with rasterio.open(d / "gts" / mod / f"gts_{r.id}.tif") as s:
                    gt = s.read()[:3].transpose(1, 2, 0)
                ps = np.all(gt == SG, axis=2) & valid
                ns = np.zeros_like(ps)
                for c in BG[ab]:
                    ns |= np.all(gt == c, axis=2)
                ns &= valid
                vp, vn = img[ps], img[ns]
                zp, zn = (vp - mu) / sd, (vn - mu) / sd
            except Exception:
                pass
        groups = [f"{ab}_{mod}:all"]
        if r.split_pc in ("train", "test"):
            groups += [f"{ab}_{mod}:{r.split_pc}", f"{ab}_{mod}:labelled"]
        add(groups, v, zall, vp, zp, vn, zn)
    print(ab, mod, "done", flush=True)


# ---------------- KS ----------------
def ks(h1, h2):
    if h1.sum() == 0 or h2.sum() == 0:
        return np.nan
    n = max(len(h1), len(h2))
    h1 = np.pad(h1, (0, n - len(h1)))
    h2 = np.pad(h2, (0, n - len(h2)))
    return float(np.abs(np.cumsum(h1) / h1.sum() - np.cumsum(h2) / h2.sum()).max())


def lut(src_all, ref_all):
    cs = np.cumsum(src_all) / max(src_all.sum(), 1)
    cr = np.cumsum(ref_all[:256]) / max(ref_all[:256].sum(), 1)
    return np.searchsorted(cr, cs, side="left").clip(0, 255)


def matched(h, ref):
    out = {k: np.zeros((3, 256), np.int64) for k in ("all", "pos", "neg")}
    for c in range(3):
        L = lut(h["all"][c], ref["all"][c])
        for k in out:
            out[k][c] = np.bincount(L, weights=h[k][c], minlength=256)[:256].astype(np.int64)
    return out


F, F25 = H["fair_train"], H["fair_train@25cm"]
rows = []
mbn_groups = sorted(g for g in H if not g.startswith("fair"))
for g in mbn_groups:
    h = H[g]
    ab_mod, sub = g.split(":")
    mod = ab_mod.split("_", 1)[1]
    levels = {}
    if mod == "aerial":
        levels["raw (vs fAIr native)"] = (h, F, "")
        levels["resolution (vs fAIr @25 cm)"] = (h, F25, "")
    levels["colour: histogram match"] = (matched(h, F), F, "")
    levels["colour: per-chip standardise"] = (h, F, "z_")
    for lvl, (a, b, pre) in levels.items():
        r = dict(group=ab_mod, subset=sub, level=lvl, pixels=int(h["all"][0].sum()),
                 seagrass_px=int(h["pos"][0].sum()), background_px=int(h["neg"][0].sum()))
        for k, name in (("all", "all"), ("pos", "seagrass"), ("neg", "background")):
            for c, cn in enumerate("RGB"):
                r[f"{name}_{cn}"] = round(ks(a[pre + k][c], b[pre + k][c]), 3)
        rows.append(r)
# reference: fAIr native vs fAIr@25cm
r = dict(group="fair_train@25cm", subset="ref", level="resolution only (fAIr vs itself)",
         pixels=int(F25["all"][0].sum()), seagrass_px=int(F25["pos"][0].sum()), background_px=int(F25["neg"][0].sum()))
for k, name in (("all", "all"), ("pos", "seagrass"), ("neg", "background")):
    for c, cn in enumerate("RGB"):
        r[f"{name}_{cn}"] = round(ks(F25[k][c], F[k][c]), 3)
rows.append(r)
ksdf = pd.DataFrame(rows)
ksdf.to_csv(OUT / "ks_pixel_vs_fair_train.csv", index=False)
np.savez_compressed(OUT / "histograms.npz", **{f"{g}__{k}": v
                                               for g, h in H.items() for k, v in h.items()})

# ---------------- seagrass vs background separability inside each dataset ----------------
sep = []
for g in ["fair_train", "fair_train@25cm"] + [x for x in mbn_groups if x.endswith(":labelled")]:
    h = H[g]
    r = {"group": g}
    for c, cn in enumerate("RGB"):
        r[f"raw_{cn}"] = round(ks(h["pos"][c], h["neg"][c]), 3)
        r[f"z_{cn}"] = round(ks(h["z_pos"][c], h["z_neg"][c]), 3)
    # mean contrast seagrass - background, in units of the background std
    for c, cn in enumerate("RGB"):
        vals = np.arange(h["pos"].shape[1])
        mp = (h["pos"][c] * vals).sum() / max(h["pos"][c].sum(), 1)
        mn = (h["neg"][c] * vals).sum() / max(h["neg"][c].sum(), 1)
        sn = math.sqrt(max((h["neg"][c] * (vals - mn) ** 2).sum() / max(h["neg"][c].sum(), 1), 1e-9))
        r[f"mean_sg_{cn}"], r[f"mean_bg_{cn}"], r[f"effect_{cn}"] = round(mp, 1), round(mn, 1), round((mp - mn) / sn, 2)
    sep.append(r)
pd.DataFrame(sep).to_csv(OUT / "seagrass_vs_background.csv", index=False)

# ---------------- chip-level KS (aerial only + all modalities for seagrass share) ----------------
fc = pd.read_csv(FAIRCSV)
fc = fc[fc.group == "fair_train"]
fd = pd.DataFrame(fair_down_rows)
pc["sg_of_annotated"] = np.where(pc.annotated_frac > 0, pc.cls_seagrass / pc.annotated_frac, np.nan)
crow = []
for ab in AREAS_SEL:
    for mod in MODS:
        s = pc[(pc.area == ab) & (pc["mod"] == mod)]
        sl = s[s.split_pc == "train"]
        for var, fv_native, fv_down in [("bright", fc.bright, fd.bright), ("gx_sharp", fc.gx_sharp, fd.gx_sharp)]:
            if mod != "aerial":
                continue
            mv = s[s.img_nodata_frac < 1][var]
            crow.append(dict(group=f"{ab}_{mod}", var=var, vs="fAIr native", D=ks_2samp(mv, fv_native).statistic,
                             mbn_median=mv.median(), fair_median=fv_native.median()))
            crow.append(dict(group=f"{ab}_{mod}", var=var, vs="fAIr @25cm", D=ks_2samp(mv, fv_down).statistic,
                             mbn_median=mv.median(), fair_median=fv_down.median()))
        crow.append(dict(group=f"{ab}_{mod}", var="seagrass share (MBN: of labelled points; fAIr: of chip px)",
                         vs="fAIr native", D=ks_2samp(sl.sg_of_annotated.dropna(), fc.pos_frac).statistic,
                         mbn_median=sl.sg_of_annotated.median(), fair_median=fc.pos_frac.median()))
pd.DataFrame(crow).round(3).to_csv(OUT / "ks_chip_vs_fair_train.csv", index=False)

# ---------------- resolution table ----------------
res = []
lat_fair = -8.53
for name, n, px, gsd_m, lat in [("fAIr z23 train", 2217, 256, 0.018455, lat_fair),
                                ("fAIr z23 val", 363, 256, 0.018455, lat_fair),
                                ("fAIr z23 test", 409, 256, 0.018455, lat_fair)]:
    res.append(dict(group=name, chips=n, px=px, gsd_cm=gsd_m * 100, chip_width_m=px * gsd_m, lat=lat))
LAT = {"AN": 34.98, "PL": 54.72}
for (ab, mod), s in pc.groupby(["area", "mod"]):
    gsd = float(s.img_res.median())
    res.append(dict(group=f"MagicBathyNet {ab} {mod}", chips=len(s), labelled=int((s.split_pc != "none").sum()),
                    px=int(s.img_w.iloc[0]), gsd_cm=gsd * 100, chip_width_m=gsd * s.img_w.iloc[0], lat=LAT[ab]))
res = pd.DataFrame(res)
res["chip_area_m2"] = res.chip_width_m ** 2
res["area_vs_fair_chip"] = res.chip_area_m2 / (256 * 0.018455) ** 2
res["gsd_vs_fair"] = res.gsd_cm / 1.8455
res["native_zoom_equiv"] = np.log2(156543.03392 * np.cos(np.radians(res.lat)) / (res.gsd_cm / 100))
res["fair_detail_zoom_equiv"] = np.log2(156543.03392 * np.cos(np.radians(lat_fair)) / (res.gsd_cm / 100))
res["fair_chip_width_px_at_this_gsd"] = 4.7245 / (res.gsd_cm / 100)
res.round(3).to_csv(OUT / "resolution.csv", index=False)


# ---------------- plots ----------------
def cdf_plot(ax, h, label, color, ls="-", nb=256, x=None):
    hh = h[:nb].astype(float)
    if hh.sum() == 0:
        return
    xx = np.arange(nb) if x is None else x
    ax.plot(xx, hh / hh.sum(), color=color, ls=ls, lw=1, label=label)


fig, axes = plt.subplots(3, 3, figsize=(16, 11))
for c, cn in enumerate("RGB"):
    for j, (k, title) in enumerate([("all", "all pixels"), ("pos", "seagrass"), ("neg", "background")]):
        ax = axes[c, j]
        cdf_plot(ax, F[k][c], "fAIr z23 train", "black")
        cdf_plot(ax, F25[k][c], "fAIr @25 cm", "grey", "--")
        for g, col in [(f"{ab}_aerial:{'labelled' if k != 'all' else 'all'}", c_) for ab, c_ in
                       [("AN", "tab:blue"), ("PL", "tab:orange")] if ab in AREAS_SEL]:
            hh = H[g][k][c][:256]
            cdf_plot(ax, hh, f"{g} (D={ks(hh, F[k][c]):.2f})", col)
        ax.set_title(f"{cn} - {title} (raw 0-255)")
        ax.legend(fontsize=7)
fig.suptitle("Raw per-band histograms: fAIr z23 train vs MagicBathyNet aerial "
             "(MBN seagrass/background = labelled points only)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "histograms_raw_aerial.png", dpi=85)
plt.close(fig)

fig, axes = plt.subplots(3, 3, figsize=(16, 11))
zx = np.linspace(-ZR, ZR, ZB)
cols = {"AN_aerial": "tab:blue", "PL_aerial": "tab:orange", "AN_spot6": "tab:green", "PL_spot6": "tab:red",
        "AN_s2": "tab:purple", "PL_s2": "tab:brown"}
cols = {k: v for k, v in cols.items() if k.split("_")[0] in AREAS_SEL}
for c, cn in enumerate("RGB"):
    for j, (k, title) in enumerate([("all", "all pixels"), ("pos", "seagrass"), ("neg", "background")]):
        ax = axes[c, j]
        cdf_plot(ax, F["z_" + k][c], "fAIr z23 train", "black", nb=ZB, x=zx)
        for gm, col in cols.items():
            g = f"{gm}:{'all' if k == 'all' else 'labelled'}"
            hh = H[g]["z_" + k][c]
            cdf_plot(ax, hh, f"{gm} (D={ks(hh, F['z_' + k][c]):.2f})", col, nb=ZB, x=zx)
        ax.set_title(f"{cn} - {title} (per-chip standardised)")
        ax.set_xlim(-3.5, 3.5)
        ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "histograms_standardised_all_modalities.png", dpi=85)
plt.close(fig)

fig, axes = plt.subplots(3, 3, figsize=(16, 11))
for c, cn in enumerate("RGB"):
    for j, (k, title) in enumerate([("all", "all pixels"), ("pos", "seagrass"), ("neg", "background")]):
        ax = axes[c, j]
        cdf_plot(ax, F[k][c], "fAIr z23 train", "black")
        for gm, col in cols.items():
            g = f"{gm}:{'all' if k == 'all' else 'labelled'}"
            hm = matched(H[g], F)[k][c]
            cdf_plot(ax, hm, f"{gm} matched (D={ks(hm, F[k][c]):.2f})", col)
        ax.set_title(f"{cn} - {title} (histogram-matched to fAIr train)")
        ax.set_xlim(60, 230)
        ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "histograms_matched_all_modalities.png", dpi=85)
plt.close(fig)

print(ksdf.to_string(index=False))
print(pd.DataFrame(sep).to_string(index=False))
print(pd.DataFrame(crow).round(3).to_string(index=False))
print(res.round(2).to_string(index=False))
