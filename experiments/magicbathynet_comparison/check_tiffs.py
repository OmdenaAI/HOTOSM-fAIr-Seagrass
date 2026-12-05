"""List MagicBathyNet GeoTIFFs that GDAL cannot open or read, and images that have no matching label file.

usage: python -I check_tiffs.py <dataset_root>
"""
import glob
import os
import sys

import rasterio

root = sys.argv[1]
bad = []
for f in glob.glob(os.path.join(root, "*", "*", "*", "*.tif")):
    try:
        with rasterio.open(f) as s:
            s.read(1, window=((0, 1), (0, 1)))
    except Exception as e:
        bad.append((f, str(e)[:60]))
print(f"unreadable files: {len(bad)}")
for b in bad:
    print("  ", b)
for area in ("agia_napa", "puck_lagoon"):
    for mod in ("aerial", "spot6", "s2"):
        imgs = {os.path.basename(p)[4:] for p in glob.glob(os.path.join(root, area, "img", mod, "*.tif"))}
        gts = {os.path.basename(p)[4:] for p in glob.glob(os.path.join(root, area, "gts", mod, "*.tif"))}
        missing = sorted(imgs - gts)
        if missing:
            print(f"{area}/{mod}: images without gts file: {missing[:10]}")
