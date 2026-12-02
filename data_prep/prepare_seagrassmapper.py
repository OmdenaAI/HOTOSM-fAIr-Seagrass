"""Turn SeagrassMapper (CoastalEcology/SeagrassMapper) into a fAIr-layout pretraining set.

The output has the same layout as `fair_v2_z23`, so `ss_hot` trains on it unchanged and every chip is already at the
fAIr resolution (`chip_scale` = 1.0):

    <out>/train/chips/OAM-<x>-<y>-<z>.tif    256 x 256 RGB GeoTIFF, EPSG:3857, deflate
    <out>/train/labels/labels.geojson        seagrass polygons (seamark:type=seagrass), EPSG:4326
    <out>/validation/...                     same
    <out>/tiles.csv                          every tile -> source file, site, parent group, window, seagrass share
    <out>/manifest.json                      parameters, counts per split and site, mask check

What it does (see experiments/seagrassmapper_comparison/README.md for why):

1. Keeps the drone chips only (`source_data/images/{train,val}`, about 3 cm/px). Drops `source_data/test` (a byte copy
   of the aerial Horsens set) and all aerial `target_data` sites (12.5 cm/px, no overlap with fAIr).
2. Binarises every mask with `mask > 0` (1,040 masks are 16-bit) and drops byte-identical duplicate images.
3. Re-splits train / validation by parent group, per site, so no parent image has pieces on both sides. The
   `<name>_<1-4>` quarters of one image form one group (40 of the 58 original val parents had quarters in train). The
   other files have no parent marker, so consecutive file numbers are grouped in blocks of `--block` as a precaution
   (neighbouring crops of one orthomosaic are likely numbered in sequence).
4. Resamples each 512 px chip from its ground resolution (3 cm, from the paper; the PNGs carry no georeference) to
   the fAIr resolution at `--zoom` and cuts it into `--tile` px tiles (z23: 512 px -> 832 px -> 3 x 3 tiles of 256 px,
   4.7 m each, like a fAIr z23 chip). Images use linear (up) or area (down) resampling, masks nearest neighbour.
5. Optionally drops whole sites (`--drop-sites south ns_south`, the undocumented groups furthest from fAIr) and thins
   empty train tiles (`--empty-keep`).

Colour is NOT changed here: harmonise it at training time with `photometric` and `histogram_prob` augmentation, so
the stored data stays the real SeagrassMapper imagery.

Georeference: SeagrassMapper has none. Each tile gets a SYNTHETIC Web-Mercator tile address at `--zoom`, on the same
tile row (latitude) as the fAIr z23 data so the ground resolution read from the name is the fAIr one, and far west of
the fAIr area (`--x-origin`). The address only carries the resolution and keeps tiles of different source chips apart
(one empty tile column/row between source chips); it is NOT a real location. tiles.csv maps every tile to its source.

usage:
    python data_prep/prepare_seagrassmapper.py <SeagrassMapper_dir> <out_dir> [--zoom 23] [--drop-sites south ns_south]
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WEB_MERCATOR_WIDTH_M = 40075016.68558
HALF = WEB_MERCATOR_WIDTH_M / 2
SRC_GSD_M = 0.03  # SeagrassMapper drone chips (Pawar et al. 2025, Sec. 2)
FAIR_Z23_ROW = 4393840  # a tile row inside the fAIr z23 data (8.53 deg S); scaled to other zooms below
SITES = ("horsens_htr", "horsens_num", "nissum", "mors", "lovns", "south", "ns_south")


def site_of(stem: str) -> str:
    if stem.startswith("htr"):
        return "horsens_htr"
    if re.fullmatch(r"\d+_\d+", stem):
        return "horsens_num"
    if stem.startswith("m_reproj"):
        return "nissum"
    if re.fullmatch(r"\d+m_Clip\d+", stem):
        return "mors"
    if stem.startswith("_south_"):
        return "south"
    if stem.startswith("ns_south"):
        return "ns_south"
    if re.fullmatch(r"\d+", stem):
        return "lovns"
    raise ValueError(f"unknown SeagrassMapper file pattern: {stem}")


def group_of(stem: str, site: str, block: int) -> str:
    """Parent group: the image a quarter came from, or a block of consecutive file numbers."""
    m = re.fullmatch(r"(.+)_([1-4])", stem)
    if site in ("horsens_htr", "horsens_num") and m:
        return f"{site}:{m.group(1)}"
    num = int(re.findall(r"\d+", stem)[-1])
    return f"{site}:block{num // block}"


def tile_gsd_m(row: int, zoom: int, tile_px: int) -> float:
    lat = math.atan(math.sinh(math.pi * (1 - 2 * (row + 0.5) / 2**zoom)))
    return WEB_MERCATOR_WIDTH_M * math.cos(lat) / 2**zoom / tile_px


def merc_to_lonlat(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon = x / HALF * 180.0
    lat = np.degrees(2 * np.arctan(np.exp(y / HALF * math.pi)) - math.pi / 2)
    return lon, lat


def window_starts(size: int, tile: int) -> list[int]:
    """Non-overlapping windows spread evenly over `size` (the small remainder falls between them)."""
    n = size // tile
    if n == 0:
        raise ValueError(f"resampled chip ({size} px) is smaller than one tile ({tile} px); use a finer --zoom")
    if n == 1:
        return [(size - tile) // 2]
    return [round(i * (size - tile) / (n - 1)) for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sm_dir", type=Path, help="SeagrassMapper download (with source_data/)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--zoom", type=int, default=23, help="fAIr zoom to match (default 23)")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--val-share", type=float, default=0.15, help="share of each site's chips held out (by group)")
    ap.add_argument("--block", type=int, default=10, help="consecutive file numbers grouped for non-quarter files")
    ap.add_argument("--drop-sites", nargs="*", default=[], choices=SITES)
    ap.add_argument("--empty-keep", type=float, default=1.0, help="share of empty TRAIN tiles kept (1 = all)")
    ap.add_argument("--seed", type=int, default=55)
    ap.add_argument("--x-origin", type=int, default=None, help="first synthetic tile column (default: far west)")
    ap.add_argument("--cols", type=int, default=64, help="source chips per synthetic row")
    a = ap.parse_args()

    import rasterio
    from rasterio.features import rasterize, shapes
    from rasterio.transform import from_origin

    rng = np.random.default_rng(a.seed)
    row0 = FAIR_Z23_ROW * 2 ** (a.zoom - 23) if a.zoom >= 23 else FAIR_Z23_ROW // 2 ** (23 - a.zoom)
    x0 = a.x_origin if a.x_origin is not None else 2**a.zoom // 8  # 135 deg W: open Pacific, far from fAIr
    dst_gsd = tile_gsd_m(row0, a.zoom, a.tile)
    factor = SRC_GSD_M / dst_gsd

    # ---- 1-2. collect drone chips, binarise masks, drop duplicates
    chips, seen, dupes = [], {}, []
    for orig in ("train", "val"):
        for img_path in sorted((a.sm_dir / "source_data/images" / orig).glob("*.png")):
            stem = img_path.stem
            site = site_of(stem)
            digest = hashlib.md5(img_path.read_bytes()).hexdigest()
            if digest in seen:
                dupes.append((f"{orig}/{img_path.name}", seen[digest]))
                continue
            seen[digest] = f"{orig}/{img_path.name}"
            chips.append(dict(path=img_path, mask=a.sm_dir / "source_data/masks" / orig / img_path.name,
                              orig_split=orig, stem=stem, site=site, group=group_of(stem, site, a.block)))
    n_found = len(chips) + len(dupes)
    chips = [c for c in chips if c["site"] not in a.drop_sites]

    # ---- 3. re-split by group, per site
    by_site = defaultdict(lambda: defaultdict(list))
    for c in chips:
        by_site[c["site"]][c["group"]].append(c)
    for site, groups in sorted(by_site.items()):
        names = sorted(groups)
        rng.shuffle(names)
        target, held = a.val_share * sum(len(v) for v in groups.values()), 0
        for g in names:
            split = "validation" if held < target else "train"
            held += len(groups[g]) if split == "validation" else 0
            for c in groups[g]:
                c["split"] = split

    # ---- 4. resample, tile, write
    for split in ("train", "validation"):
        (a.out / split / "chips").mkdir(parents=True, exist_ok=True)
        (a.out / split / "labels").mkdir(parents=True, exist_ok=True)
    size = round(512 * factor)
    starts = window_starts(size, a.tile)
    n = len(starts)
    step = n + 1  # one empty synthetic tile between source chips
    tile_m = WEB_MERCATOR_WIDTH_M / 2**a.zoom
    features = {"train": [], "validation": []}
    rows, check = [], []
    interp = cv2.INTER_LINEAR if factor >= 1 else cv2.INTER_AREA
    for i, c in enumerate(chips):
        rgb = np.asarray(Image.open(c["path"]).convert("RGB"))
        m = np.asarray(Image.open(c["mask"]))
        if m.ndim == 3:
            m = m[..., 0]
        m = (m > 0).astype(np.uint8)
        if rgb.shape[:2] != (512, 512) or m.shape != (512, 512):
            raise ValueError(f"{c['path'].name}: expected 512 x 512, got {rgb.shape[:2]} / {m.shape}")
        rgb = cv2.resize(rgb, (size, size), interpolation=interp)
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
        bx, by = x0 + (i % a.cols) * step, row0 + (i // a.cols) * step
        for r_, top in enumerate(starts):
            for c_, left in enumerate(starts):
                img = rgb[top:top + a.tile, left:left + a.tile]
                msk = m[top:top + a.tile, left:left + a.tile]
                pos = float(msk.mean())
                if c["split"] == "train" and pos == 0 and rng.random() >= a.empty_keep:
                    continue
                tx, ty = bx + c_, by + r_
                name = f"OAM-{tx}-{ty}-{a.zoom}"
                transform = from_origin(-HALF + tx * tile_m, HALF - ty * tile_m, tile_m / a.tile, tile_m / a.tile)
                with rasterio.open(a.out / c["split"] / "chips" / f"{name}.tif", "w", driver="GTiff",
                                   height=a.tile, width=a.tile, count=3, dtype="uint8", crs="EPSG:3857",
                                   transform=transform, compress="deflate") as dst:
                    dst.write(np.moveaxis(img, -1, 0))
                for geom, _ in shapes(msk, mask=msk > 0, transform=transform, connectivity=4):
                    rings = []
                    for ring in geom["coordinates"]:
                        xy = np.asarray(ring, dtype=np.float64)
                        lon, lat = merc_to_lonlat(xy[:, 0], xy[:, 1])
                        rings.append(np.round(np.stack([lon, lat], 1), 10).tolist())
                    features[c["split"]].append({"type": "Feature", "properties": {
                        "seamark:type": "seagrass", "area": "yes", "source": "SeagrassMapper",
                        "tile": name}, "geometry": {"type": "Polygon", "coordinates": rings}})
                rows.append(dict(tile=name, split=c["split"], site=c["site"], group=c["group"],
                                 source=f"{c['orig_split']}/{c['path'].name}", window_row=r_, window_col=c_,
                                 top_px=top, left_px=left, seagrass=round(pos, 5)))
                if len(check) < 200 and rng.random() < 0.02:
                    check.append((c["split"], name, msk, transform))
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(chips)} chips", flush=True)

    for split, feats in features.items():
        (a.out / split / "labels" / "labels.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")

    # ---- mask check: the labels redrawn on the tile give back the mask
    agree = []
    for split, name, msk, transform in check:
        geoms = [f["geometry"] for f in features[split] if f["properties"]["tile"] == name]
        if geoms:
            from pyproj import Transformer
            tr = Transformer.from_crs(4326, 3857, always_xy=True)
            geoms = [{"type": "Polygon", "coordinates": [list(zip(*tr.transform(*zip(*r)))) for r in g["coordinates"]]}
                     for g in geoms]
            redrawn = rasterize([(g, 1) for g in geoms], out_shape=msk.shape, transform=transform, dtype="uint8")
        else:
            redrawn = np.zeros_like(msk)
        agree.append(float((redrawn == msk).mean()))

    # ---- tiles.csv and manifest
    import csv
    with open(a.out / "tiles.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    per = defaultdict(lambda: defaultdict(lambda: {"tiles": 0, "empty": 0, "seagrass_sum": 0.0}))
    for r in rows:
        d = per[r["split"]][r["site"]]
        d["tiles"] += 1
        d["empty"] += r["seagrass"] == 0
        d["seagrass_sum"] += r["seagrass"]
    splits = {}
    for split, sites in per.items():
        tot = {"tiles": sum(d["tiles"] for d in sites.values()), "empty": sum(d["empty"] for d in sites.values())}
        tot["seagrass"] = round(sum(d["seagrass_sum"] for d in sites.values()) / max(tot["tiles"], 1), 4)
        tot["label_features"] = len(features[split])
        tot["source_chips"] = sum(1 for c in chips if c["split"] == split)
        tot["per_site"] = {s: {"tiles": d["tiles"], "empty": d["empty"],
                               "seagrass": round(d["seagrass_sum"] / max(d["tiles"], 1), 4)}
                           for s, d in sorted(sites.items())}
        splits[split] = tot
    groups_split = defaultdict(set)
    for c in chips:
        groups_split[c["group"]].add(c["split"])
    manifest = {
        "source": "CoastalEcology/SeagrassMapper, source_data/images/{train,val} (drone, about 3 cm/px)",
        "zoom": a.zoom, "tile_px": a.tile, "src_gsd_m": SRC_GSD_M, "dst_gsd_m": round(dst_gsd, 6),
        "resample_factor": round(factor, 4), "resampled_chip_px": size, "windows_per_side": n,
        "window_starts_px": starts, "tile_ground_m": round(dst_gsd * a.tile, 3),
        "georeference": "SYNTHETIC tile addresses (resolution only, not a real location); see tiles.csv",
        "synthetic_origin": {"x": x0, "y": row0, "chips_per_row": a.cols, "step_tiles": step},
        "val_share": a.val_share, "block": a.block, "seed": a.seed, "drop_sites": a.drop_sites,
        "empty_keep": a.empty_keep,
        "chips_found": n_found, "duplicates_dropped": len(dupes), "duplicates": dupes[:50],
        "chips_used": len(chips), "groups": len(groups_split),
        "groups_in_both_splits": sum(len(s) > 1 for s in groups_split.values()),
        "splits": splits,
        "mask_check": {"checked": len(agree), "mean": round(float(np.mean(agree)), 5) if agree else None,
                       "worst": round(float(np.min(agree)), 5) if agree else None},
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("chips_found", "duplicates_dropped", "chips_used", "groups",
                                                "groups_in_both_splits", "resampled_chip_px", "windows_per_side",
                                                "dst_gsd_m", "mask_check")}, indent=1))
    for split, t in splits.items():
        print(split, t["source_chips"], "chips ->", t["tiles"], "tiles, empty", t["empty"], "seagrass", t["seagrass"])


if __name__ == "__main__":
    main()
