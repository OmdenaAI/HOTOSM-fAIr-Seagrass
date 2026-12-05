"""Extract every labelled point (single-pixel label) of MagicBathyNet with its class, image values and depth.

Writes <out_dir>/label_points.csv: one row per labelled pixel and modality, with columns
area, mod, split (pixel-class split), id, cls, img_zero (image pixel is black/no-data), R, G, B, depth
(depth = value of the same modality's depth raster at that pixel, NaN if there is no depth file).

usage: python -I extract_label_points.py <dataset_root> <out_dir>     (needs <out_dir>/per_chip.csv)
"""
import os
import sys

import numpy as np
import pandas as pd
import rasterio

ROOT, OUT = sys.argv[1], sys.argv[2]
d = pd.read_csv(os.path.join(OUT, "per_chip.csv"))
lab = d[d.annotated_frac > 0]
PAL = {"agia_napa": {(0, 128, 0): "seagrass", (0, 0, 255): "rock", (255, 0, 0): "macroalgae", (255, 128, 0): "sand"},
       "puck_lagoon": {(0, 128, 0): "seagrass", (255, 128, 0): "sand"}}
rows = []
for _, r in lab.iterrows():
    a = {"AN": "agia_napa", "PL": "puck_lagoon"}[r.area]
    m = r["mod"]
    gt = rasterio.open(f"{ROOT}/{a}/gts/{m}/gts_{r.id}.tif").read()
    im = rasterio.open(f"{ROOT}/{a}/img/{m}/img_{r.id}.tif").read()
    dp = f"{ROOT}/{a}/depth/{m}/depth_{r.id}.tif"
    dep = rasterio.open(dp).read(1) if os.path.exists(dp) else None
    for col, name in PAL[a].items():
        ys, xs = np.where(np.all(gt[:3].transpose(1, 2, 0) == col, axis=2))
        for y, x in zip(ys, xs):
            rows.append(dict(area=r.area, mod=m, split=r.split_pc, id=r.id, cls=name,
                             img_zero=bool((im[:3, y, x] == 0).all()), R=im[0, y, x], G=im[1, y, x], B=im[2, y, x],
                             depth=float(dep[y, x]) if dep is not None else np.nan))
p = pd.DataFrame(rows)
p.to_csv(os.path.join(OUT, "label_points.csv"), index=False)
p["depth_valid"] = p.depth.notna() & (p.depth != 0)
print(p.groupby(["area", "mod", "cls"]).agg(points=("id", "size"), on_black_img=("img_zero", "sum"),
                                            depth_valid=("depth_valid", "sum")).to_string())
