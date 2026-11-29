"""Block-spatial train / validation / test split with a buffer ring, written in the fAIr layout.

Two modes:

* ``--apply splits.json``: reproduce an existing split exactly (e.g. ``data_prep/fair_v2/splits.json``, which
  is the split the experiments use). Every chip named in the file goes to its split; ``buffer`` chips are dropped.
* no ``--apply``: make a new split.
    1. Tiles are grouped per project (``--projects``: a JSON ``{chip_stem: project_id}``; without it, all tiles
       are one project).
    2. Each project is cut into square blocks of ``--block-tiles`` x ``--block-tiles`` tiles
       (``(x // B, y // B)``); blocks are shuffled with ``--seed`` and whole blocks are given to validation until it
       holds ``--val-share`` of the project's tiles, then to test (``--test-share``); the rest is train.
    3. Buffer ring: a train tile within ``--buffer-tiles`` (Chebyshev distance, in tiles) of a validation or test
       tile, and a test tile within that distance of a validation tile, becomes ``buffer`` and is dropped, so no chip
       of one split touches a chip of another.
  ``--drop-projects`` removes whole projects first (fair_v2 dropped project 55909, see README).

Output (``--out``): ``<split>/chips/*.tif``, ``<split>/labels/labels.geojson``, ``splits.json``, ``manifest.json``.
Labels: every feature whose lon/lat bounding box overlaps a chip of the split is written to that split's file
(features are not clipped; the mask is drawn per chip at training time).

usage:
  python split_blocks.py --chips <pool>/chips --labels <pool>/labels.geojson --out fair_v2 --apply fair_v2/splits.json
  python split_blocks.py --chips <pool>/chips --labels <pool>/labels.geojson --out fair_v3 \
      --projects projects.json --drop-projects 55909 --seed 55
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

NAME_RE = re.compile(r"^(?P<prefix>.+)-(?P<x>\d+)-(?P<y>\d+)-(?P<z>\d+)$")
SPLITS = ("train", "validation", "test")


def parse(stem):
    m = NAME_RE.match(stem)
    if not m:
        raise ValueError(f"chip {stem!r} is not <prefix>-<x>-<y>-<z>")
    return int(m["x"]), int(m["y"]), int(m["z"])


def tile_bounds(x, y, z):
    """(west, south, east, north) in degrees of an XYZ tile."""
    n = 2**z
    lat = lambda yy: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yy / n))))
    return x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y)


def lonlat_to_tile(lon, lat, z):
    n = 2**z
    lat = max(min(lat, 85.0511), -85.0511)
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def make_split(stems, projects, block, val_share, test_share, buffer, seed):
    by_project = defaultdict(list)
    for s in stems:
        by_project[projects.get(s, "all")].append(s)
    split = {}
    for pid in sorted(by_project, key=str):
        blocks = defaultdict(list)
        for s in by_project[pid]:
            x, y, _ = parse(s)
            blocks[(x // block, y // block)].append(s)
        keys = sorted(blocks)
        random.Random(f"{seed}-{pid}").shuffle(keys)
        total = len(by_project[pid])
        counts = Counter()
        for k in keys:
            if counts["validation"] < val_share * total:
                name = "validation"
            elif counts["test"] < test_share * total:
                name = "test"
            else:
                name = "train"
            counts[name] += len(blocks[k])
            for s in blocks[k]:
                split[s] = name
    # buffer ring
    where = {parse(s)[:2]: v for s, v in split.items()}
    near = lambda xy, target: any(
        where.get((xy[0] + dx, xy[1] + dy)) == target
        for dx in range(-buffer, buffer + 1) for dy in range(-buffer, buffer + 1)
    )  # fmt: skip
    out = {}
    for s, v in split.items():
        xy = parse(s)[:2]
        if v == "train" and (near(xy, "validation") or near(xy, "test")):
            out[s] = "buffer"
        elif v == "test" and near(xy, "validation"):
            out[s] = "buffer"
        else:
            out[s] = v
    return out


def touching_pairs(split):
    where = {parse(s)[:2]: v for s, v in split.items() if v != "buffer"}
    n = 0
    for (x, y), v in where.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                w = where.get((x + dx, y + dy))
                if w is not None and w != v:
                    n += 1
    return n // 2


def write_labels(features, chips_by_split, zoom, out):
    tiles = {s: {parse(c)[:2] for c in chips} for s, chips in chips_by_split.items()}
    counts = {}
    for s in SPLITS:
        keep = []
        for f in features:
            xs, ys = [], []
            stack = [f["geometry"]["coordinates"]]
            while stack:
                c = stack.pop()
                if c and isinstance(c[0], (int, float)):
                    xs.append(c[0])
                    ys.append(c[1])
                else:
                    stack.extend(c)
            if not xs:
                continue
            x0, y0 = lonlat_to_tile(min(xs), max(ys), zoom)
            x1, y1 = lonlat_to_tile(max(xs), min(ys), zoom)
            if any((x, y) in tiles[s] for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)):
                keep.append(f)
        d = out / s / "labels"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "labels.geojson", "w") as fh:
            json.dump({"type": "FeatureCollection", "features": keep}, fh)
        counts[s] = len(keep)
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chips", required=True, nargs="+", help="folder(s) holding the pooled chips")
    ap.add_argument("--labels", required=True, nargs="+", help="labels GeoJSON file(s); features merged by id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--apply", help="existing splits.json to reproduce")
    ap.add_argument("--projects", help="JSON {chip_stem: project_id}")
    ap.add_argument("--drop-projects", nargs="*", default=[])
    ap.add_argument("--block-tiles", type=int, default=16)
    ap.add_argument("--buffer-tiles", type=int, default=2)
    ap.add_argument("--val-share", type=float, default=0.1)
    ap.add_argument("--test-share", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=55)
    ap.add_argument("--link", action="store_true", help="hard-link chips instead of copying")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)

    paths = {}
    for folder in a.chips:
        for p in Path(folder).glob("*.tif"):
            paths[p.stem] = p
    projects = json.load(open(a.projects)) if a.projects else {}
    drop = set(map(str, a.drop_projects))
    stems = [s for s in paths if str(projects.get(s, "")) not in drop]
    zooms = {parse(s)[2] for s in stems}
    if len(zooms) != 1:
        raise SystemExit(f"chips of several zooms in the pool: {sorted(zooms)}")
    zoom = zooms.pop()

    if a.apply:
        given = json.load(open(a.apply))
        missing = [s for s, v in given.items() if v != "buffer" and s not in paths]
        if missing:
            raise SystemExit(f"{len(missing)} chips of {a.apply} are not in the pool, e.g. {missing[:3]}")
        split = {s: given[s] for s in given if s in set(stems)}
    else:
        split = make_split(stems, projects, a.block_tiles, a.val_share, a.test_share, a.buffer_tiles, a.seed)

    chips_by_split = {s: sorted(k for k, v in split.items() if v == s) for s in SPLITS}
    for s, chips in chips_by_split.items():
        d = out / s / "chips"
        d.mkdir(parents=True, exist_ok=True)
        for c in chips:
            dst = d / paths[c].name
            if dst.exists():
                continue
            if a.link:
                os.link(paths[c], dst)
            else:
                shutil.copy2(paths[c], dst)

    features, seen = [], set()
    for f in a.labels:
        for feat in json.load(open(f))["features"]:
            key = feat.get("id") or json.dumps(feat["geometry"])[:200]
            if key not in seen:
                seen.add(key)
                features.append(feat)
    label_counts = write_labels(features, chips_by_split, zoom, out)

    with open(out / "splits.json", "w") as fh:
        json.dump(dict(sorted(split.items())), fh, indent=0)
    per_project = defaultdict(Counter)
    for s, v in split.items():
        per_project[str(projects.get(s, "all"))][v] += 1
    manifest = {
        "method": "applied " + os.path.basename(a.apply) if a.apply
        else "per-project square blocks, whole blocks held out, buffer ring between splits",
        "zoom": zoom, "block_tiles": a.block_tiles, "buffer_tiles": a.buffer_tiles,
        "val_share": a.val_share, "test_share": a.test_share, "seed": a.seed,
        "dropped_projects": sorted(drop),
        "splits": {s: {"chips": len(chips_by_split[s]), "label_features": label_counts[s]} for s in SPLITS},
        "buffer_tiles_dropped": sum(v == "buffer" for v in split.values()),
        "per_project": {p: dict(c) for p, c in per_project.items()},
        "touching_pairs": touching_pairs(split),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0),
    }  # fmt: skip
    with open(out / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest["splits"]), "buffer", manifest["buffer_tiles_dropped"],
          "touching_pairs", manifest["touching_pairs"])  # fmt: skip


if __name__ == "__main__":
    main()
