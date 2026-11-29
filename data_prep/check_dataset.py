"""Sanity checks for a dataset in the fAIr layout (stdlib + Pillow only).

Checks, for ``<root>/<split>/chips/*.tif`` and ``<root>/<split>/labels/labels.geojson``:

* every chip is named ``<prefix>-<x>-<y>-<z>`` and all chips share one zoom;
* chip size and band count (256 x 256 RGB expected);
* the GeoTIFF origin and pixel size match the XYZ tile in the name (EPSG:3857), on a sample;
* no chip is in two splits, and no chip of one split touches (8-neighbour) a chip of another;
* each split has a labels file with at least one feature.

usage: python check_dataset.py <root> [--sample 200]
Exit code 1 if a check fails.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

WORLD = 40075016.68557849
SPLITS = ("train", "validation", "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--sample", type=int, default=200, help="chips per split whose georeference is checked")
    a = ap.parse_args()
    root = Path(a.root)
    errors, where, zooms = [], {}, Counter()

    for split in SPLITS:
        chips = sorted((root / split / "chips").glob("*.tif"))
        if not chips:
            errors.append(f"{split}: no chips")
            continue
        for p in chips:
            try:
                prefix, x, y, z = p.stem.rsplit("-", 3)
                x, y, z = int(x), int(y), int(z)
            except ValueError:
                errors.append(f"{p.name}: bad name")
                continue
            zooms[z] += 1
            if (x, y) in where:
                errors.append(f"{p.name}: also in {where[(x, y)]}")
            where[(x, y)] = split
        bad_geo = 0
        for p in random.Random(0).sample(chips, min(a.sample, len(chips))):
            im = Image.open(p)
            if im.size != (256, 256) or im.mode != "RGB":
                errors.append(f"{p.name}: {im.size} {im.mode}")
            _, x, y, z = p.stem.rsplit("-", 3)
            x, y, z = int(x), int(y), int(z)
            size = WORLD / 2**z
            tie, scale = im.tag_v2.get(33922), im.tag_v2.get(33550)
            if not tie or not scale:
                bad_geo += 1
                continue
            ok = (abs(tie[3] - (-WORLD / 2 + x * size)) < 1e-3 and abs(tie[4] - (WORLD / 2 - y * size)) < 1e-3
                  and abs(scale[0] - size / im.size[0]) < 1e-6)  # fmt: skip
            bad_geo += not ok
        if bad_geo:
            errors.append(f"{split}: {bad_geo} sampled chips with a georeference that does not match the name")
        labels = root / split / "labels" / "labels.geojson"
        n_feat = len(json.load(open(labels))["features"]) if labels.exists() else 0
        if not n_feat:
            errors.append(f"{split}: no labels.geojson or no features")
        print(f"{split:<11} chips {len(chips):>6}  label features {n_feat:>6}")

    if len(zooms) > 1:
        errors.append(f"several zooms: {dict(zooms)}")
    touching = sum(
        1 for (x, y), s in where.items() for dx in (-1, 0, 1) for dy in (-1, 0, 1)
        if where.get((x + dx, y + dy), s) != s
    ) // 2  # fmt: skip
    if touching:
        errors.append(f"{touching} pairs of touching chips in different splits")
    print(f"zoom {dict(zooms)}  touching pairs {touching}")
    for e in errors[:50]:
        print("FAIL", e)
    print("OK" if not errors else f"{len(errors)} problem(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
