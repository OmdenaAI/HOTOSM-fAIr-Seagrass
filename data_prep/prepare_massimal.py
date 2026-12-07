"""Turn MASSIMAL (NIRD 10.11582/2025.00041) into a fAIr-layout pretraining set: option B, per-chip normalised.

Task 1 (experiments/massimal_comparison/) decided how MASSIMAL is used: for fAIr z23 pretraining only, as true-colour
RGB built from the radiance cubes at fixed bands (option B), normalised per chip. The annotation RGB images (option A)
are not used: each one has its own colour stretch.

The output has the layout of `fair_v2_z23`, so `ss_hot` trains on it unchanged and every chip is at the fAIr z23
resolution (`chip_scale` = 1.0):

    <out>/train/chips/OAM-<x>-<y>-<z>.tif    256 x 256 RGB GeoTIFF, EPSG:3857, deflate
    <out>/train/labels/labels.geojson        seagrass polygons, plus `"label": "ignore"` polygons (not annotated)
    <out>/validation/...                     same
    <out>/tiles.csv                          every tile -> survey, source image, window, valid / annotated / seagrass
    <out>/manifest.json                      parameters, per-survey resolution and counts, fAIr statistics, mask check

What it does:

1. Surveys with seagrass only: Olbergholmen 2021 and 2023, Juvika 2022, Sandsund 2021 (`--surveys`). Each annotated
   image needs its radiance cube (`*_radiance.bip` + `.hdr`) under `hsi_root` and its 1/0/255 mask from
   `experiments/massimal_comparison/build_massimal_seagrass_masks.py` under `masks_root`; sizes must match.
2. Option B: the single cube bands nearest `--bands` (640 / 550 / 460 nm) as 16-bit radiance. Spectra the cube
   marks as saturated (all bands 0) are no-data: their label becomes 255 (ignore).
3. Resamples each image from its own pixel size (cube `map info`, x and y apart; 3.4-5 cm) to the fAIr resolution at `--zoom`
   (bilinear for radiance, after filling no-data with the image median so it does not bleed; nearest for the mask
   and the no-data map) and cuts non-overlapping `--tile` px windows. A window is kept when at least `--min-valid` of
   it has data and `--min-annotated` of it is annotated.
4. Per-chip normalisation, from the 16-bit radiance: each channel is standardised over the chip's valid pixels, then
   given the per-channel mean and standard deviation of a fAIr train chip (`--target sample`: a random one per
   MASSIMAL chip, seeded; `median`: the median fAIr chip). So the stored chips look like fAIr chips in their first two
   moments, and fine-tuning and serving on fAIr need no change. No-data pixels get the target mean.
5. Labels: 1 = seagrass, 0 = other annotated class, 255 = not annotated or no data. Seagrass and ignore regions are
   written as polygons; `ss_hot` draws ignore polygons as 255 and leaves them out of the loss and the scores.
6. Train / validation split by source image within each survey (`--block` consecutive images form one group), so
   no image has tiles on both sides; about `--val-share` of each survey's annotated pixels go to validation.

Georeference: as for SeagrassMapper, SYNTHETIC Web-Mercator tile addresses at `--zoom` on the fAIr z23 tile row
(so the resolution read from the name is the fAIr one), far from the fAIr area and from the SeagrassMapper block.
They are NOT real locations; tiles.csv maps every tile to its source image and window.

usage:
    python data_prep/prepare_massimal.py <hsi_root> <masks_root> <fair_z23_dir> <out_dir> [--target sample]
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_seagrassmapper import FAIR_Z23_ROW, HALF, WEB_MERCATOR_WIDTH_M, merc_to_lonlat, tile_gsd_m, window_starts  # noqa: E402

SURVEYS = {  # (site, year) in the MASSIMAL file name -> survey code used in Task 1
    ("olbergholmen", "2021"): "OLB21",
    ("olbergholmen", "2023"): "OLB23",
    ("juvika", "2022"): "JUV22",
    ("sandsund", "2021"): "SAN21",
}
STEM_RE = re.compile(r"massimal_[a-z]+_([a-z]+)_(\d{4})\d{8}.*_hsi_(\d+)$")
ENVI_DTYPES = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 12: "u2", 13: "u4"}
SEAGRASS, OTHER, IGNORE = 1, 0, 255
STD_FLOOR = 1e-6


def long_path(p: str | Path) -> str:
    """Absolute path that also works past Windows' 260-character limit (MASSIMAL paths are long)."""
    p = os.path.abspath(str(p))
    return "\\\\?\\" + p if os.name == "nt" and not p.startswith("\\\\?\\") else p


def walk(root: str | Path, suffix: str) -> dict[str, str]:
    """`stem -> path` for every file under `root` ending in `suffix` (os.walk: works with long Windows paths)."""
    out = {}
    for dirpath, _, files in os.walk(long_path(root)):
        for f in files:
            if f.endswith(suffix):
                out[f[: -len(suffix)]] = os.path.join(dirpath, f)
    return out


def read_hdr(path: str) -> dict:
    text = open(path, encoding="utf-8", errors="replace").read()

    def get(key, default=None):
        m = re.search(rf"^\s*{key}\s*=\s*(\S+)", text, re.M | re.I)
        return m.group(1) if m else default

    wl = re.search(r"wavelength\s*=\s*\{([^}]*)\}", text, re.I)
    mi = re.search(r"map info\s*=\s*\{([^}]*)\}", text, re.I)
    if wl is None or mi is None:
        raise ValueError(f"{path}: needs 'wavelength' and 'map info' (for the pixel size)")
    parts = [p.strip() for p in mi.group(1).split(",")]
    interleave = (get("interleave") or "").lower()
    if interleave != "bip":
        raise ValueError(f"{path}: interleave {interleave!r}, expected bip")
    return dict(
        samples=int(get("samples")), lines=int(get("lines")), bands=int(get("bands")),
        dtype=("<" if int(get("byte order", "0")) == 0 else ">") + ENVI_DTYPES[int(get("data type"))],
        offset=int(get("header offset", "0")), wavelengths=np.array([float(x) for x in wl.group(1).split(",")]),
        pixel_m=(float(parts[5]), float(parts[6])),
    )  # fmt: skip


def read_bands(hdr_path: str, bands_nm: list[float], cache_dir: str | None) -> tuple[np.ndarray, list[float], dict]:
    """The cube bands nearest `bands_nm` as `(lines, samples, 3)` radiance, read once and cached as .npy."""
    hdr = read_hdr(hdr_path)
    idx = [int(np.argmin(np.abs(hdr["wavelengths"] - nm))) for nm in bands_nm]
    used = [float(hdr["wavelengths"][i]) for i in idx]
    stem = os.path.basename(hdr_path)[: -len("_radiance.bip.hdr")]
    cache = (
        os.path.join(cache_dir, f"{stem}_{'_'.join(f'{nm:.2f}' for nm in used)}.npy") if cache_dir else None
    )
    if cache and os.path.exists(cache):
        return np.load(cache), used, hdr
    cube = np.memmap(hdr_path[: -len(".hdr")], dtype=hdr["dtype"], mode="r", offset=hdr["offset"],
                     shape=(hdr["lines"], hdr["samples"], hdr["bands"]))  # fmt: skip
    rgb = np.ascontiguousarray(cube[:, :, idx])
    del cube
    if cache:
        np.save(cache, rgb)
    return rgb, used, hdr


def fair_chip_stats(fair_dir: Path) -> tuple[list[str], np.ndarray]:
    """Per-channel mean and std of every fAIr train chip: names and a `(n, 2, 3)` array (mean, std) x (R, G, B)."""
    import rasterio

    names, stats = [], []
    for path in sorted((fair_dir / "train" / "chips").glob("*.tif")):
        with rasterio.open(path) as src:
            rgb = src.read([1, 2, 3]).reshape(3, -1).astype(np.float64)
        names.append(path.name)
        stats.append([rgb.mean(1), rgb.std(1)])
    if not names:
        raise FileNotFoundError(f"no fAIr train chips in {fair_dir / 'train' / 'chips'}")
    return names, np.array(stats)


def normalise(chip: np.ndarray, valid: np.ndarray, mean_t: np.ndarray, std_t: np.ndarray) -> np.ndarray | None:
    """Standardise each channel over the valid pixels, then give it the target mean and std; uint8. None if flat."""
    out = np.empty(chip.shape, dtype=np.uint8)
    for c in range(3):
        v = chip[..., c][valid]
        sd = v.std()
        if sd < STD_FLOOR:
            return None
        z = (chip[..., c] - v.mean()) / sd
        channel = np.where(valid, z * std_t[c] + mean_t[c], mean_t[c])
        out[..., c] = np.clip(np.round(channel), 0, 255).astype(np.uint8)
    return out


def polygons(mask: np.ndarray, transform, properties: dict) -> list[dict]:
    """GeoJSON features (EPSG:4326) of the pixel regions where `mask` is true."""
    from rasterio.features import shapes

    feats = []
    for geom, _ in shapes(mask.astype(np.uint8), mask=mask, transform=transform, connectivity=4):
        rings = []
        for ring in geom["coordinates"]:
            xy = np.asarray(ring, dtype=np.float64)
            lon, lat = merc_to_lonlat(xy[:, 0], xy[:, 1])
            rings.append(np.round(np.stack([lon, lat], 1), 10).tolist())
        feats.append({"type": "Feature", "properties": dict(properties),
                      "geometry": {"type": "Polygon", "coordinates": rings}})  # fmt: skip
    return feats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hsi_root", type=Path, help="extracted *_hsi.zip files (radiance cubes)")
    ap.add_argument("masks_root", type=Path, help="masks from build_massimal_seagrass_masks.py (1 / 0 / 255 PNGs)")
    ap.add_argument("fair_dir", type=Path, help="fair_v2_z23 (its train chips give the per-chip target statistics)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--surveys", nargs="*", default=list(SURVEYS.values()), choices=list(SURVEYS.values()))
    ap.add_argument("--bands", nargs=3, type=float, default=[640.0, 550.0, 460.0], help="R G B wavelengths, nm")
    ap.add_argument("--zoom", type=int, default=23)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--min-valid", type=float, default=0.5, help="share of a tile with data (default 0.5)")
    ap.add_argument("--min-annotated", type=float, default=0.05, help="share of a tile annotated (default 0.05)")
    ap.add_argument("--target", choices=("sample", "median"), default="sample",
                    help="fAIr statistics per chip: a random fAIr train chip's (default) or the median chip's")
    ap.add_argument("--val-share", type=float, default=0.15, help="share of each survey's annotated pixels")
    ap.add_argument("--block", type=int, default=1, help="consecutive images per split group (default 1)")
    ap.add_argument("--seed", type=int, default=55)
    ap.add_argument("--band-cache", type=Path, default=None, help="folder for the 3-band .npy cache (reruns)")
    ap.add_argument("--x-origin", type=int, default=None, help="first synthetic tile column")
    a = ap.parse_args()

    import rasterio
    from rasterio.transform import from_origin

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from ss_hot.dataset import LabelSource

    rng = np.random.default_rng(a.seed)
    row0 = FAIR_Z23_ROW * 2 ** (a.zoom - 23) if a.zoom >= 23 else FAIR_Z23_ROW // 2 ** (23 - a.zoom)
    x0 = a.x_origin if a.x_origin is not None else 2**a.zoom // 8 + 2**a.zoom // 16  # east of the SeagrassMapper block
    dst_gsd = tile_gsd_m(row0, a.zoom, a.tile)
    tile_m = WEB_MERCATOR_WIDTH_M / 2**a.zoom
    if a.band_cache:
        a.band_cache.mkdir(parents=True, exist_ok=True)

    # ---- fAIr per-chip statistics (the normalisation target)
    fair_names, fair_stats = fair_chip_stats(a.fair_dir)
    median_stats = np.median(fair_stats, axis=0)
    print(f"fAIr train chips: {len(fair_names)}; median chip mean {median_stats[0].round(1)}, "
          f"std {median_stats[1].round(1)}", flush=True)  # fmt: skip

    # ---- 1. pair annotated images with their cubes
    hdrs = walk(a.hsi_root, "_radiance.bip.hdr")
    masks = walk(a.masks_root, ".png")
    images = []
    for stem in sorted(masks):
        m = STEM_RE.match(stem)
        if not m or SURVEYS.get((m.group(1), m.group(2))) not in a.surveys:
            continue
        survey = SURVEYS[(m.group(1), m.group(2))]
        if stem not in hdrs:
            raise FileNotFoundError(f"{survey} {stem}: mask found but no radiance cube under {a.hsi_root}")
        index = int(m.group(3))
        images.append(dict(stem=stem, survey=survey, index=index, mask=masks[stem], hdr=hdrs[stem],
                           group=f"{survey}:{index // a.block}"))  # fmt: skip
    missing = sorted(set(a.surveys) - {im["survey"] for im in images})
    if missing:
        raise FileNotFoundError(f"no annotated images with cubes for {missing}")

    # ---- 6. split by group within each survey, by annotated pixels (masks only, so before reading any cube)
    by_survey = defaultdict(lambda: defaultdict(int))
    for im in images:
        lab = np.asarray(Image.open(im["mask"]))
        im["annotated_px"] = int((lab != IGNORE).sum())
        by_survey[im["survey"]][im["group"]] += im["annotated_px"]
    split_of = {}
    for survey, groups in sorted(by_survey.items()):
        names = sorted(groups)
        rng.shuffle(names)
        target, held = a.val_share * sum(groups.values()), 0
        for g in names:  # random groups that fit under 1.25 x the target, so one large image cannot take it all
            to_val = held + groups[g] <= 1.25 * target and len(names) > 1
            split_of[g] = "validation" if to_val else "train"
            held += groups[g] if to_val else 0
        if held == 0 and len(names) > 1:  # nothing fitted (few, large images): hold out the smallest group
            split_of[min(names, key=groups.get)] = "validation"
    for split in ("train", "validation"):
        (a.out / split / "chips").mkdir(parents=True, exist_ok=True)
        (a.out / split / "labels").mkdir(parents=True, exist_ok=True)

    # ---- 2-5. bands, resample, tile, normalise, write
    features = {"train": [], "validation": []}
    rows, per_image, check, bands_used = [], [], [], set()
    next_x = x0
    for n_img, im in enumerate(images, 1):
        split = split_of[im["group"]]
        rad, used, hdr = read_bands(im["hdr"], a.bands, str(a.band_cache) if a.band_cache else None)
        bands_used.add(tuple(round(b, 2) for b in used))
        lab = np.asarray(Image.open(im["mask"]))
        if lab.shape != rad.shape[:2]:
            raise ValueError(f"{im['stem']}: mask {lab.shape} vs cube {rad.shape[:2]}")
        valid = (rad > 0).any(axis=2)
        lab = np.where(valid, lab, IGNORE).astype(np.uint8)
        rad = rad.astype(np.float32)
        for c in range(3):  # fill no-data with the image median so bilinear resampling does not darken edges
            rad[..., c][~valid] = np.median(rad[..., c][valid])
        px_x, px_y = hdr["pixel_m"]
        new_w, new_h = round(rad.shape[1] * px_x / dst_gsd), round(rad.shape[0] * px_y / dst_gsd)
        rad = cv2.resize(rad, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        lab = cv2.resize(lab, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        valid = cv2.resize(valid.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        if new_w < a.tile or new_h < a.tile:
            print(f"skip {im['stem']}: {new_w} x {new_h} px after resampling is smaller than a tile", flush=True)
            continue
        tops, lefts = window_starts(new_h, a.tile), window_starts(new_w, a.tile)
        kept = 0
        for r_, top in enumerate(tops):
            for c_, left in enumerate(lefts):
                v = valid[top:top + a.tile, left:left + a.tile]
                m = lab[top:top + a.tile, left:left + a.tile]
                if v.mean() < a.min_valid or (m != IGNORE).mean() < a.min_annotated:
                    continue
                if a.target == "sample":
                    ref = int(rng.integers(len(fair_names)))
                    mean_t, std_t, ref_name = fair_stats[ref, 0], fair_stats[ref, 1], fair_names[ref]
                else:
                    mean_t, std_t, ref_name = median_stats[0], median_stats[1], "median"
                img = normalise(rad[top:top + a.tile, left:left + a.tile], v, mean_t, std_t)
                if img is None:
                    continue
                tx, ty = next_x + c_, row0 + r_
                name = f"OAM-{tx}-{ty}-{a.zoom}"
                transform = from_origin(-HALF + tx * tile_m, HALF - ty * tile_m, tile_m / a.tile, tile_m / a.tile)
                with rasterio.open(a.out / split / "chips" / f"{name}.tif", "w", driver="GTiff", height=a.tile,
                                   width=a.tile, count=3, dtype="uint8", crs="EPSG:3857", transform=transform,
                                   compress="deflate") as dst:  # fmt: skip
                    dst.write(np.moveaxis(img, -1, 0))
                base = {"source": "MASSIMAL", "tile": name}
                features[split] += polygons(m == SEAGRASS, transform, {"seamark:type": "seagrass", **base})
                features[split] += polygons(m == IGNORE, transform, {"label": "ignore", **base})
                annotated = int((m != IGNORE).sum())
                rows.append(dict(
                    tile=name, split=split, survey=im["survey"], image=im["stem"], group=im["group"],
                    window_row=r_, window_col=c_, top_px=top, left_px=left, valid=round(float(v.mean()), 4),
                    annotated=round(annotated / m.size, 4), seagrass=round(float((m == SEAGRASS).mean()), 5),
                    seagrass_of_annotated=round(int((m == SEAGRASS).sum()) / annotated, 4) if annotated else 0.0,
                    fair_ref=ref_name,
                ))  # fmt: skip
                if rng.random() < 0.1:
                    check.append((split, name, m))
                kept += 1
        per_image.append(dict(stem=im["stem"], survey=im["survey"], split=split, pixel_m=[px_x, px_y],
                              resampled_px=[new_w, new_h], factor=[round(px_x / dst_gsd, 4), round(px_y / dst_gsd, 4)],
                              windows=len(tops) * len(lefts), tiles_kept=kept))  # fmt: skip
        next_x += len(lefts) + 1  # one empty synthetic tile column between source images
        print(f"{n_img}/{len(images)} {im['survey']} {im['stem'][-12:]} {split}: {kept} tiles "
              f"(x {px_x / dst_gsd:.2f}, {new_w} x {new_h} px)", flush=True)  # fmt: skip

    for split, feats in features.items():
        (a.out / split / "labels" / "labels.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")

    # ---- mask check through the library: the written labels, drawn by ss_hot, give back every checked tile's mask
    agree = []
    sources = {split: LabelSource.from_path(a.out / split / "labels" / "labels.geojson") for split in features}
    for split, name, m in check:
        drawn = sources[split].mask(a.out / split / "chips" / f"{name}.tif", a.tile, a.tile)
        agree.append(float((drawn == m).mean()))

    with open(a.out / "tiles.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    splits = {}
    for split in ("train", "validation"):
        rs = [r for r in rows if r["split"] == split]
        per = {}
        for survey in a.surveys:
            sr = [r for r in rs if r["survey"] == survey]
            per[survey] = {"images": len({r["image"] for r in sr}), "tiles": len(sr),
                           "with_seagrass": sum(r["seagrass"] > 0 for r in sr),
                           "seagrass_px": int(round(sum(r["seagrass"] for r in sr) * a.tile**2)),
                           "annotated_px": int(round(sum(r["annotated"] for r in sr) * a.tile**2))}  # fmt: skip
        splits[split] = {"tiles": len(rs), "with_seagrass": sum(r["seagrass"] > 0 for r in rs),
                         "seagrass_px": sum(p["seagrass_px"] for p in per.values()),
                         "annotated_px": sum(p["annotated_px"] for p in per.values()),
                         "label_features": len(features[split]), "per_survey": per}  # fmt: skip
    groups_split = defaultdict(set)
    for r in rows:
        groups_split[r["group"]].add(r["split"])
    manifest = {
        "source": "MASSIMAL (NIRD 10.11582/2025.00041), radiance cubes + COCO annotations; option B (Task 1)",
        "surveys": a.surveys, "bands_requested_nm": a.bands, "bands_used_nm": sorted(bands_used),
        "zoom": a.zoom, "tile_px": a.tile, "dst_gsd_m": round(dst_gsd, 6), "tile_ground_m": round(dst_gsd * a.tile, 3),
        "normalisation": {
            "method": "per chip and channel: standardise over valid pixels (16-bit radiance), then the target "
                      "mean / std; no-data pixels get the target mean",
            "target": a.target, "fair_train_chips": len(fair_names),
            "fair_chip_mean_median_rgb": median_stats[0].round(2).tolist(),
            "fair_chip_std_median_rgb": median_stats[1].round(2).tolist(),
        },
        "labels": "1 = seagrass, 0 = other annotated class, 255 = not annotated or no data ('label': 'ignore')",
        "min_valid": a.min_valid, "min_annotated": a.min_annotated, "val_share": a.val_share, "block": a.block,
        "seed": a.seed,
        "georeference": "SYNTHETIC tile addresses (resolution only, not a real location); see tiles.csv",
        "synthetic_origin": {"x": x0, "y": row0},
        "images": len(per_image), "groups": len(groups_split),
        "groups_in_both_splits": sum(len(s) > 1 for s in groups_split.values()),
        "splits": splits, "per_image": per_image,
        "mask_check": {"checked": len(agree), "mean": round(float(np.mean(agree)), 6) if agree else None,
                       "worst": round(float(np.min(agree)), 6) if agree else None},
    }  # fmt: skip
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("images", "groups", "groups_in_both_splits", "bands_used_nm",
                                               "dst_gsd_m", "mask_check")}, indent=1))  # fmt: skip
    for split, t in splits.items():
        print(split, t["tiles"], "tiles,", t["with_seagrass"], "with seagrass,", t["seagrass_px"], "seagrass px,",
              {s: (p["tiles"], p["seagrass_px"]) for s, p in t["per_survey"].items()})


if __name__ == "__main__":
    main()
