"""Explore hotosm/vhr-seagrass-segmentation: distributions, label quality and fAIr fit.

Usage:
    pip install datasets pillow numpy shapely pandas
    python explore_seagrass.py            # full dataset (downloads ~all parquet shards)
    python explore_seagrass.py --limit 300  # quick look on the first 300 rows per split

Prints a report and writes per-tile stats to seagrass_tile_stats.csv.
"""

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from datasets import load_dataset
from shapely.geometry import shape

DATASET = "hotosm/vhr-seagrass-segmentation"


def geom_stats(label_geojson: str) -> dict:
    """Geometry types, validity and polygon areas (m^2, rough equirectangular) for one chip."""
    fc = json.loads(label_geojson) if label_geojson else {"features": []}
    types, areas, invalid = Counter(), [], 0
    for f in fc.get("features", []):
        g = f.get("geometry")
        if not g:
            continue
        types[g["type"]] += 1
        geom = shape(g)
        if not geom.is_valid:
            invalid += 1
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            lat = geom.centroid.y
            # degrees^2 -> m^2 near the equator (Timor-Leste ~ -8.5 deg)
            areas.append(geom.area * (111_320**2) * np.cos(np.radians(lat)))
    return {"types": types, "areas": areas, "invalid": invalid}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="rows per split (default: all)")
    args = ap.parse_args()

    ds = load_dataset(DATASET)
    rows, all_areas, geom_types = [], [], Counter()
    ch_sum, ch_sq, ch_n = np.zeros(3), np.zeros(3), 0
    band_info = Counter()

    for split in ds:
        # Random sample (not the first N rows): the parquet is ordered by project and location,
        # so the first N rows cover one small area of one project.
        part = ds[split] if args.limit is None else ds[split].shuffle(seed=42).select(range(min(args.limit, len(ds[split]))))
        for r in part:
            img = np.asarray(r["image"])
            mask = np.asarray(r["mask"])
            band_info[f"{img.shape} {img.dtype}"] += 1
            rgb = img[..., :3].reshape(-1, 3).astype(np.float64)
            ch_sum += rgb.sum(0)
            ch_sq += (rgb**2).sum(0)
            ch_n += rgb.shape[0]
            m = mask if mask.ndim == 2 else mask[..., 0]
            gs = geom_stats(r["label_geojson"])
            geom_types.update(gs["types"])
            all_areas += gs["areas"]
            rows.append(
                {
                    "split": split,
                    "tile_id": r["tile_id"],
                    "project_id": r["project_id"],
                    "tile_x": r["tile_x"],
                    "tile_y": r["tile_y"],
                    "tile_z": r["tile_z"],
                    "num_features": r["num_features"],
                    "seagrass_pixel_frac": float((m > 0).mean()),
                    "mask_values": ",".join(map(str, np.unique(m)[:5])),
                    "invalid_geoms": gs["invalid"],
                    "median_poly_area_m2": float(np.median(gs["areas"])) if gs["areas"] else np.nan,
                    "rgb_std": float(rgb.std()),
                    "black_frac": float((img[..., :3].sum(-1) == 0).mean()),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv("seagrass_tile_stats.csv", index=False)
    mean = ch_sum / ch_n
    std = np.sqrt(ch_sq / ch_n - mean**2)

    print("=== Image format ===")
    print(dict(band_info))
    print("zoom levels:", df.tile_z.value_counts().to_dict())
    print(f"RGB mean (0-255): {mean.round(2)}  std: {std.round(2)}")

    print("\n=== Split sizes ===")
    print(df.split.value_counts().to_dict())
    print("\n=== Split x project (tiles) ===")
    print(pd.crosstab(df.project_id, df.split, margins=True))

    print("\n=== Class balance (seagrass pixel fraction per tile) ===")
    print(df.groupby("split").seagrass_pixel_frac.describe().round(3))
    print("overall seagrass pixel share:", round(df.seagrass_pixel_frac.mean(), 4))
    print("empty tiles (no seagrass pixels):", int((df.seagrass_pixel_frac == 0).sum()), "of", len(df))
    print("mask value sets seen:", df.mask_values.value_counts().head(5).to_dict())

    print("\n=== Features per tile ===")
    print(df.groupby("project_id").num_features.describe().round(2))

    print("\n=== Geometry ===")
    print("types:", dict(geom_types))
    print("invalid geometries:", int(df.invalid_geoms.sum()))
    if all_areas:
        a = np.array(all_areas)
        print("polygon area m^2 percentiles [5,25,50,75,95]:", np.percentile(a, [5, 25, 50, 75, 95]).round(2))
        print("tiny polygons (<0.5 m^2):", int((a < 0.5).sum()))

    print("\n=== Data issues ===")
    print("duplicate tile_ids across rows:", int(df.tile_id.duplicated().sum()))
    print("tiles with >20% black/no-data pixels:", int((df.black_frac > 0.2).sum()))
    print("mask/label disagreement (features>0 but empty mask):",
          int(((df.num_features > 0) & (df.seagrass_pixel_frac == 0)).sum()))

    # Spatial leakage: val/test tiles that touch a train tile (8-neighbourhood).
    train = set(zip(df[df.split == "train"].tile_x, df[df.split == "train"].tile_y))
    for s in ("validation", "test"):
        sub = df[df.split == s]
        touching = sum(
            any((x + dx, y + dy) in train for dx in (-1, 0, 1) for dy in (-1, 0, 1))
            for x, y in zip(sub.tile_x, sub.tile_y)
        )
        print(f"{s} tiles adjacent to a train tile: {touching} of {len(sub)}")

    # How far (in tiles, ~9.45 m each at z22) val/test sit from the nearest train tile.
    tr = df[df.split == "train"][["tile_x", "tile_y"]].to_numpy()
    for s in ("validation", "test"):
        v = df[df.split == s][["tile_x", "tile_y"]].to_numpy()
        if len(v) and len(tr):
            d = np.array([np.abs(tr - p).max(1).min() for p in v])
            print(f"{s} distance to nearest train tile (tiles): min {d.min()}, median {np.median(d):.0f}")

    print("\n=== Per project: empty tiles, seagrass share, polygon size, image contrast ===")
    print(
        df.groupby("project_id")
        .agg(
            tiles=("tile_id", "size"),
            empty_share=("seagrass_pixel_frac", lambda s: (s == 0).mean()),
            seagrass_share=("seagrass_pixel_frac", "mean"),
            median_poly_area_m2=("median_poly_area_m2", "median"),
            rgb_std=("rgb_std", "mean"),
        )
        .round(3)
    )
    print("\n=== Per split: share of empty (negative) tiles ===")
    print(df.groupby("split").seagrass_pixel_frac.apply(lambda s: round((s == 0).mean(), 3)).to_dict())


if __name__ == "__main__":
    main()
