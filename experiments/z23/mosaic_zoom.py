"""Mosaic zoom-24 chips into zoom-22 / zoom-23 chips.

For each parent tile at the target zoom, the child z24 chips (4x4 for z22,
2x2 for z23) are stitched into one image and resampled (area average) back to
256x256, so the output is a true z22/z23 tile in EPSG:3857. Missing children
(edge / buffer tiles) are filled with black. Labels are copied per split
(they are lon/lat polygons, independent of zoom). Split membership is kept:
no parent tile mixes splits.

usage: python mosaic_zoom.py <src_fair_v2_dir> <out_dir> <zoom>
"""
import json
import os
import shutil
import sys
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, TiffImagePlugin

SRC_ZOOM = 24
TILE = 256
WORLD = 40075016.68557849
ORIGIN = WORLD / 2
SPLITS = ["train", "validation", "test"]


def geotiff_info(x, y, z):
    size_m = WORLD / (1 << z)
    left = -ORIGIN + x * size_m
    top = ORIGIN - y * size_m
    res = size_m / TILE
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[33550] = (res, res, 0.0)
    ifd.tagtype[33550] = 12
    ifd[33922] = (0.0, 0.0, 0.0, left, top, 0.0)
    ifd.tagtype[33922] = 12
    ifd[34735] = (1, 1, 0, 7, 1024, 0, 1, 1, 1025, 0, 1, 1, 1026, 34737, 25, 0,
                  2049, 34737, 7, 25, 2054, 0, 1, 9102, 3072, 0, 1, 3857,
                  3076, 0, 1, 9001)
    ifd.tagtype[34735] = 3
    ifd[34737] = "WGS 84 / Pseudo-Mercator|WGS 84|"
    ifd.tagtype[34737] = 2
    return ifd


def main(src, out, zoom):
    shift = SRC_ZOOM - zoom
    n = 1 << shift
    manifest = {"source": os.path.abspath(src), "source_zoom": SRC_ZOOM,
                "zoom": zoom, "children_per_side": n,
                "resampling": "INTER_AREA to 256x256",
                "missing_children": "filled with black", "splits": {}}
    for split in SPLITS:
        cdir = os.path.join(src, split, "chips")
        odir = os.path.join(out, split, "chips")
        os.makedirs(odir, exist_ok=True)
        parents = defaultdict(list)
        for f in os.listdir(cdir):
            if not f.endswith(".tif"):
                continue
            prefix, x, y, z = f[:-4].rsplit("-", 3)
            assert int(z) == SRC_ZOOM, f
            x, y = int(x), int(y)
            parents[(prefix, x >> shift, y >> shift)].append((x, y, f))
        hist = defaultdict(int)
        for (prefix, px, py), kids in parents.items():
            canvas = np.zeros((n * TILE, n * TILE, 3), np.uint8)
            for x, y, f in kids:
                im = np.asarray(Image.open(os.path.join(cdir, f)).convert("RGB"))
                cx, cy = x - (px << shift), y - (py << shift)
                canvas[cy * TILE:(cy + 1) * TILE, cx * TILE:(cx + 1) * TILE] = im
            small = cv2.resize(canvas, (TILE, TILE), interpolation=cv2.INTER_AREA)
            Image.fromarray(small).save(
                os.path.join(odir, f"{prefix}-{px}-{py}-{zoom}.tif"),
                compression="tiff_adobe_deflate",
                tiffinfo=geotiff_info(px, py, zoom))
            hist[len(kids)] += 1
        ldir = os.path.join(out, split, "labels")
        os.makedirs(ldir, exist_ok=True)
        shutil.copy2(os.path.join(src, split, "labels", "labels.geojson"), ldir)
        manifest["splits"][split] = {
            "chips": len(parents),
            "complete": hist.get(n * n, 0),
            "children_count_hist": dict(sorted(hist.items()))}
        print(split, manifest["splits"][split])
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
