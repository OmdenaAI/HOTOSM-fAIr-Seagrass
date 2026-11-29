"""Mosaic zoom-24 chips into coarser chips (zoom 23, 22, ...) in the fAIr layout.

For each parent tile at the target zoom, its child z24 chips (2x2 for z23, 4x4 for z22) are stitched into one
image and resampled (cv2 INTER_AREA, i.e. pixel averaging) back to 256 x 256, so every output chip is a true
target-zoom XYZ tile in EPSG:3857 with the matching GeoTIFF georeference. Missing children (project edges, the
dropped buffer ring) are filled with black.

Splits: the z24 split is made of whole 16 x 16-tile blocks, so a parent tile never mixes splits; it takes the split
of its children. The z24 buffer ring (2 tiles) is narrower than a z22 tile, so at z22 parents of different splits
would touch; by default a target-zoom buffer ring is redone: a train parent next to (8-neighbour) a validation or
test parent, and a test parent next to a validation parent, is dropped. ``--no-buffer`` keeps them (leaky).
``--complete-only`` keeps only parents whose children are all present (no black fill).

Labels: each split's labels.geojson is copied as it is (lon/lat polygons, independent of zoom).

usage: python mosaic_zoom.py <src_dir> <out_dir> <zoom> [--no-buffer] [--complete-only]
"""

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image, TiffImagePlugin

SRC_ZOOM = 24
TILE = 256
WORLD = 40075016.68557849
ORIGIN = WORLD / 2
SPLITS = ["train", "validation", "test"]
PRIORITY = {"validation": 0, "test": 1, "train": 2}  # the lower one keeps a contested border


def geotiff_info(x, y, z):
    size_m = WORLD / (1 << z)
    left = -ORIGIN + x * size_m
    top = ORIGIN - y * size_m
    res = size_m / TILE
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[33550] = (res, res, 0.0)  # ModelPixelScale
    ifd.tagtype[33550] = 12
    ifd[33922] = (0.0, 0.0, 0.0, left, top, 0.0)  # ModelTiepoint
    ifd.tagtype[33922] = 12
    ifd[34735] = (1, 1, 0, 7, 1024, 0, 1, 1, 1025, 0, 1, 1, 1026, 34737, 25, 0,
                  2049, 34737, 7, 25, 2054, 0, 1, 9102, 3072, 0, 1, 3857,
                  3076, 0, 1, 9001)  # GeoKeyDirectory: EPSG:3857, same as the source chips  # fmt: skip
    ifd.tagtype[34735] = 3
    ifd[34737] = "WGS 84 / Pseudo-Mercator|WGS 84|"
    ifd.tagtype[34737] = 2
    return ifd


def collect_parents(src, shift):
    """{(prefix, px, py): (split, [(x, y, path), ...])} over all splits."""
    parents = {}
    for split in SPLITS:
        cdir = os.path.join(src, split, "chips")
        for f in os.listdir(cdir):
            if not f.endswith(".tif"):
                continue
            prefix, x, y, z = f[:-4].rsplit("-", 3)
            if int(z) != SRC_ZOOM:
                raise SystemExit(f"{f}: expected zoom {SRC_ZOOM}")
            x, y = int(x), int(y)
            key = (prefix, x >> shift, y >> shift)
            got = parents.setdefault(key, (split, []))
            if got[0] != split:
                raise SystemExit(f"parent {key} mixes {got[0]} and {split}")
            got[1].append((x, y, os.path.join(cdir, f)))
    return parents


def buffer_ring(parents):
    """Parents dropped so that no two parents of different splits touch."""
    where = {(px, py): s for (_, px, py), (s, _) in parents.items()}
    drop = set()
    for key, (s, _) in parents.items():
        _, px, py = key
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                other = where.get((px + dx, py + dy))
                if other is not None and PRIORITY[other] < PRIORITY[s]:
                    drop.add(key)
    return drop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("zoom", type=int)
    ap.add_argument("--no-buffer", action="store_true", help="keep parents that touch another split")
    ap.add_argument("--complete-only", action="store_true", help="keep only parents with every child")
    a = ap.parse_args()
    shift = SRC_ZOOM - a.zoom
    if shift < 1:
        raise SystemExit("zoom must be below 24")
    n = 1 << shift

    parents = collect_parents(a.src, shift)
    dropped_incomplete = set()
    if a.complete_only:
        dropped_incomplete = {k for k, (_, kids) in parents.items() if len(kids) < n * n}
        parents = {k: v for k, v in parents.items() if k not in dropped_incomplete}
    dropped_buffer = set() if a.no_buffer else buffer_ring(parents)

    manifest = {
        "source": os.path.basename(os.path.normpath(a.src)), "source_zoom": SRC_ZOOM, "zoom": a.zoom,
        "children_per_side": n, "resampling": "cv2 INTER_AREA to 256x256",
        "missing_children": "filled with black", "buffer_ring": not a.no_buffer,
        "complete_only": a.complete_only, "dropped_buffer": len(dropped_buffer),
        "dropped_incomplete": len(dropped_incomplete), "splits": {},
    }  # fmt: skip
    hist = defaultdict(Counter)
    for split in SPLITS:
        os.makedirs(os.path.join(a.out, split, "chips"), exist_ok=True)
    for key, (split, kids) in sorted(parents.items()):
        if key in dropped_buffer:
            continue
        prefix, px, py = key
        canvas = np.zeros((n * TILE, n * TILE, 3), np.uint8)
        for x, y, path in kids:
            cx, cy = x - (px << shift), y - (py << shift)
            canvas[cy * TILE : (cy + 1) * TILE, cx * TILE : (cx + 1) * TILE] = np.asarray(
                Image.open(path).convert("RGB")
            )
        small = cv2.resize(canvas, (TILE, TILE), interpolation=cv2.INTER_AREA)
        Image.fromarray(small).save(
            os.path.join(a.out, split, "chips", f"{prefix}-{px}-{py}-{a.zoom}.tif"),
            compression="tiff_adobe_deflate", tiffinfo=geotiff_info(px, py, a.zoom),
        )  # fmt: skip
        hist[split][len(kids)] += 1
    for split in SPLITS:
        ldir = os.path.join(a.out, split, "labels")
        os.makedirs(ldir, exist_ok=True)
        shutil.copy2(os.path.join(a.src, split, "labels", "labels.geojson"), ldir)
        manifest["splits"][split] = {
            "chips": sum(hist[split].values()), "complete": hist[split].get(n * n, 0),
            "children_count_hist": {str(k): v for k, v in sorted(hist[split].items())},
        }  # fmt: skip
        print(split, manifest["splits"][split])
    print("dropped: buffer", len(dropped_buffer), "incomplete", len(dropped_incomplete))
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)


if __name__ == "__main__":
    main()
