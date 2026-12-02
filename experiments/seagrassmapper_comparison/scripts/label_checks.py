"""Label-quality checks for both datasets, so label uncertainty is measured, not only described.

SeagrassMapper has no uncertainty field (binary PNG masks only), so we test its labels against its own
annotation protocol (paper, Appendix A: eelgrass and sand patches under 1 m diameter are not annotated):
  - mask values (must be 0/1)
  - patches smaller than the 1 m minimum mapping unit (MMU), for seagrass and for background holes,
    counted only when they do not touch the chip edge (edge patches may be cut by the tiling)
fAIr: the same patch-size checks, plus the label features flagged with a note (unsure / please validate),
measured as chips touched and share of seagrass pixels.

usage: python -I label_checks.py FAIR_DIR SM_DIR OUT_DIR
"""
import json, math, sys
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

FAIR, SM, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
TS = 256
MMU_AREA_M2 = math.pi * 0.5 ** 2  # a 1 m diameter patch


def gpx(lon, lat, z):
    n = 2 ** z * TS
    lr = math.radians(lat)
    return (lon + 180) / 360 * n, (1 - math.log(math.tan(lr) + 1 / math.cos(lr)) / math.pi) / 2 * n


def tile_gsd_m(ty, z=23):
    n = 2 ** z
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty + 0.5) / n))))
    return 156543.03392 * math.cos(math.radians(lat)) / n


def small_patches(mask, min_px):
    """Count interior (not touching the edge) connected patches below min_px, for seagrass (1) and holes (0)."""
    out = {}
    for name, m in (("sg", mask), ("bg", ~mask)):
        lab, n = ndimage.label(m)  # 4-connectivity
        if n == 0:
            out[f"{name}_small"] = 0; out[f"{name}_small_px"] = 0; out[f"{name}_patches"] = 0
            continue
        sizes = np.bincount(lab.ravel())[1:]
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        interior = np.ones(n, bool); interior[edge[edge > 0] - 1] = False
        small = interior & (sizes < min_px)
        out[f"{name}_patches"] = int(n)
        out[f"{name}_small"] = int(small.sum())
        out[f"{name}_small_px"] = int(sizes[small].sum())
    return out


rows = []
# ---- SeagrassMapper (drone train/val and aerial targets; 3 cm and 12.5 cm from the paper)
sm_groups = {"sm_drone_train": ("source_data/images/train", 0.03), "sm_drone_val": ("source_data/images/val", 0.03),
             "sm_air_horsens": ("target_data/horsens/images", 0.125), "sm_air_skive": ("target_data/skive_fjord/images", 0.125),
             "sm_air_lovns": ("target_data/lovns_b/images", 0.125)}
for g, (d, gsd) in sm_groups.items():
    min_px = MMU_AREA_M2 / gsd ** 2
    for f in sorted((SM / d.replace("images", "masks")).glob("*.png")):
        m = np.asarray(Image.open(f))
        if m.ndim == 3: m = m[..., 0]
        vals = np.unique(m)
        r = dict(group=g, file=f.name, gsd_m=gsd, mmu_px=min_px, non_binary=int(not set(vals.tolist()) <= {0, 1}),
                 pos_frac=float((m > 0).mean()), flagged_px=0)
        r.update(small_patches(m > 0, min_px)); rows.append(r)
    print(g, flush=True)

# ---- fAIr z23: rasterise polygons, flagged (noted) polygons separately
polys = []
for s in ["train", "validation", "test"]:
    for f in json.load(open(FAIR / s / "labels/labels.geojson"))["features"]:
        g = f["geometry"]; flagged = "note" in f["properties"]
        for p in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            rings = [np.array([gpx(lo, la, 23) for lo, la in r]) for r in p if len(r) >= 3]
            if rings:
                e = rings[0]; polys.append((rings, (e[:, 0].min(), e[:, 1].min(), e[:, 0].max(), e[:, 1].max()), flagged))
bucket = defaultdict(list)
for i, (_, (x0, y0, x1, y1), _) in enumerate(polys):
    for tx in range(int(x0 // TS), int(x1 // TS) + 1):
        for ty in range(int(y0 // TS), int(y1 // TS) + 1):
            bucket[(tx, ty)].append(i)


def raster(tx, ty, only_flagged=False):
    m = Image.new("L", (TS, TS), 0); d = ImageDraw.Draw(m)
    for i in bucket.get((tx, ty), []):
        rings, _, fl = polys[i]
        if only_flagged and not fl: continue
        d.polygon([(x - tx * TS, y - ty * TS) for x, y in rings[0]], fill=1)
        for h in rings[1:]: d.polygon([(x - tx * TS, y - ty * TS) for x, y in h], fill=0)
    return np.asarray(m).astype(bool)


for s, g in [("train", "fair_train"), ("validation", "fair_val"), ("test", "fair_test")]:
    for f in sorted((FAIR / s / "chips").glob("*.tif")):
        _, x, y, z = f.stem.split("-"); tx, ty = int(x), int(y)
        gsd = tile_gsd_m(ty, int(z)); min_px = MMU_AREA_M2 / gsd ** 2
        m = raster(tx, ty); fl = raster(tx, ty, True) & m
        r = dict(group=g, file=f.name, gsd_m=gsd, mmu_px=min_px, non_binary=0,
                 pos_frac=float(m.mean()), flagged_px=int(fl.sum()))
        r.update(small_patches(m, min_px)); rows.append(r)
    print(g, flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "label_checks_per_chip.csv", index=False)
summ = []
for g, s in df.groupby("group", sort=False):
    pos_px = (s.pos_frac * TS * TS).sum() if g.startswith("fair") else (s.pos_frac * 512 * 512).sum()
    summ.append(dict(group=g, chips=len(s), mmu_px=round(float(s.mmu_px.mean()), 1),
                     non_binary_masks=int(s.non_binary.sum()),
                     chips_with_small_seagrass=int((s.sg_small > 0).sum()),
                     small_seagrass_patches=int(s.sg_small.sum()),
                     small_seagrass_pct_of_seagrass_px=round(100 * s.sg_small_px.sum() / max(pos_px, 1), 3),
                     chips_with_small_holes=int((s.bg_small > 0).sum()),
                     small_holes=int(s.bg_small.sum()),
                     chips_with_flagged_labels=int((s.flagged_px > 0).sum()),
                     flagged_pct_of_seagrass_px=round(100 * s.flagged_px.sum() / max(pos_px, 1), 3)))
pd.DataFrame(summ).to_csv(OUT / "label_checks_summary.csv", index=False)
print(pd.DataFrame(summ).to_string())
