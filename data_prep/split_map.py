"""Draw a split map of a fAIr-layout dataset: one pixel block per chip, coloured by split.

usage: python split_map.py <dataset_dir> <out.png> [--cell 4]
train = blue, validation = orange, test = green, empty = white.
"""
import argparse
import os

from PIL import Image, ImageDraw

COLOURS = {"train": (66, 133, 244), "validation": (244, 160, 0), "test": (15, 157, 88)}

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--cell", type=int, default=4, help="pixels per chip")
a = ap.parse_args()
where = {}
for split in COLOURS:
    for f in os.listdir(os.path.join(a.root, split, "chips")):
        _, x, y, z = f[:-4].rsplit("-", 3)
        where[(int(x), int(y))] = split
xs = [p[0] for p in where]
ys = [p[1] for p in where]
x0, y0 = min(xs), min(ys)
c = a.cell
img = Image.new("RGB", ((max(xs) - x0 + 1) * c, (max(ys) - y0 + 1) * c + 20), "white")
d = ImageDraw.Draw(img)
for (x, y), s in where.items():
    d.rectangle([(x - x0) * c, (y - y0) * c, (x - x0 + 1) * c - 1, (y - y0 + 1) * c - 1], fill=COLOURS[s])
h = img.size[1] - 16
for i, (s, col) in enumerate(COLOURS.items()):
    d.rectangle([4 + i * 90, h, 14 + i * 90, h + 10], fill=col)
    d.text((18 + i * 90, h - 1), s, fill="black")
img.save(a.out)
print(a.out, img.size, len(where), "chips")
