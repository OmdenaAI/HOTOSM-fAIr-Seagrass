"""Distribution analysis of MagicBathyNet (Agrafiotis et al., IGARSS 2024).

Usage:
    python -I analyze_magicbathynet.py <dataset_root> <out_dir>

<dataset_root> is the folder holding agia_napa/ and puck_lagoon/.

Groups are area x modality x split, where split comes from the dataset's own
[modality]_split_pixel_class.txt / [modality]_split_bathymetry.txt files.
Writes per_chip.csv, summary_*.csv, ks_*.csv/txt, chip montages and summary.json.
"""

import json
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.stats import ks_2samp

AREAS = {"agia_napa": "AN", "puck_lagoon": "PL"}
MODS = ["aerial", "spot6", "s2"]
PALETTES = {
    "agia_napa": {(0, 128, 0): "seagrass", (0, 0, 255): "rock", (255, 0, 0): "macroalgae",
                  (255, 128, 0): "sand", (0, 0, 0): "undefined"},
    "puck_lagoon": {(255, 128, 0): "sand", (0, 128, 0): "seagrass", (0, 0, 0): "undefined"},
}
CLASS_COLORS = {"seagrass": (0, 128, 0), "rock": (0, 0, 255), "macroalgae": (255, 0, 0),
                "sand": (255, 128, 0), "undefined": (0, 0, 0), "off_palette": (255, 0, 255)}
RNG = np.random.default_rng(0)
PIX_SAMPLE = 1500  # pixels sampled per chip for pixel-level KS


def chip_id(name):
    m = re.search(r"(\d+)", Path(name).stem)
    return int(m.group(1)) if m else None


def read_split(path):
    """Return {'train': set(ids), 'test': set(ids)} from a split txt; format is detected loosely."""
    if not path.exists():
        return None
    # Format: "annotated sample:\n[...]\nnumber of annotated samples:\nN\ntrain sample:\n[...]\ntest sample:\n[...]"
    out, cur = {}, None
    for line in path.read_text(errors="replace").splitlines():
        low = line.strip().lower()
        if low.startswith("annotated sample"):
            cur = "annotated"
        elif low.startswith("train sample"):
            cur = "train"
        elif low.startswith("test sample"):
            cur = "test"
        elif low.startswith("["):
            if cur:
                out.setdefault(cur, [])
                out[cur] += [int(n) for n in re.findall(r"(\d+)", line)]
            cur = None
    return {k: set(v) for k, v in out.items()} | {f"{k}_list": v for k, v in out.items()}


def read_raster(p):
    with rasterio.open(p) as src:
        arr = src.read()
        meta = {"crs": str(src.crs) if src.crs else "", "res": src.res[0],
                "left": src.bounds.left, "top": src.bounds.top, "right": src.bounds.right,
                "bottom": src.bounds.bottom, "dtype": arr.dtype.name, "bands": arr.shape[0],
                "h": arr.shape[1], "w": arr.shape[2], "nodata": src.nodata}
    return arr, meta


def label_fractions(gt, area):
    rgb = gt[:3].transpose(1, 2, 0).reshape(-1, 3)
    n = len(rgb)
    fr, matched = {}, np.zeros(n, bool)
    for col, name in PALETTES[area].items():
        m = np.all(rgb == col, axis=1)
        fr[name] = m.sum() / n
        matched |= m
    fr["off_palette"] = (~matched).sum() / n
    return fr


def label_index(gt, area):
    rgb = gt[:3].transpose(1, 2, 0)
    idx = np.full(rgb.shape[:2], -1, np.int16)
    names = list(PALETTES[area].values())
    for i, (col, _) in enumerate(PALETTES[area].items()):
        idx[np.all(rgb == col, axis=2)] = i
    return idx, names


def main(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, pix = [], defaultdict(lambda: defaultdict(list))  # pix[group][var] -> arrays
    split_info = {}

    for area, ab in AREAS.items():
        ad = root / area
        for mod in MODS:
            sp_pc = read_split(ad / f"{mod}_split_pixel_class.txt")
            sp_ba = read_split(ad / f"{mod}_split_bathymetry.txt")
            split_info[f"{ab}_{mod}"] = {
                "pixel_class": {k: len(v) for k, v in (sp_pc or {}).items()},
                "pixel_class_overlap_train_test": len((sp_pc or {}).get("train", set()) & (sp_pc or {}).get("test", set())),
                "pixel_class_dupes": {k: len(v) - len(set(v)) for k, v in (sp_pc or {}).items() if k.endswith("_list")},
                "bathymetry": {k: len(v) for k, v in (sp_ba or {}).items()},
            }
            imgs = sorted((ad / "img" / mod).glob("*.tif"))
            for ip in imgs:
                cid = chip_id(ip.name)
                img, im = read_raster(ip)
                r = {"area": ab, "mod": mod, "id": cid, **{f"img_{k}": v for k, v in im.items()}}
                f = img[:3].astype(np.float64)
                valid = np.any(img[:3] != 0, axis=0)
                r["img_nodata_frac"] = 1 - valid.mean()
                for b, c in enumerate("RGB"):
                    v = f[b][valid]
                    r[f"{c}_mean"] = v.mean() if v.size else np.nan
                    r[f"{c}_std"] = v.std() if v.size else np.nan
                    r[f"{c}_p2"] = np.percentile(v, 2) if v.size else np.nan
                    r[f"{c}_p98"] = np.percentile(v, 98) if v.size else np.nan
                r["bright"] = np.nanmean([r["R_mean"], r["G_mean"], r["B_mean"]])
                gray = f.mean(0)
                r["gx_sharp"] = np.abs(np.diff(gray, axis=1)).mean()

                # splits
                r["split_pc"] = ("train" if sp_pc and cid in sp_pc.get("train", ()) else
                                 "test" if sp_pc and cid in sp_pc.get("test", ()) else "none")
                r["split_ba"] = ("train" if sp_ba and cid in sp_ba.get("train", ()) else
                                 "test" if sp_ba and cid in sp_ba.get("test", ()) else "none")

                # labels
                gp = ad / "gts" / mod / f"gts_{cid}.tif"
                r["has_gts"] = gp.exists()
                idx = None
                gt = None
                if gp.exists():
                    try:
                        gt, gm = read_raster(gp)
                    except Exception as e:
                        r["gts_error"] = str(e)[:80]
                if gt is not None:
                    r["gts_dtype"], r["gts_bands"] = gm["dtype"], gm["bands"]
                    r["gts_shape_match"] = (gm["h"], gm["w"]) == (im["h"], im["w"])
                    for k, v in label_fractions(gt, area).items():
                        r[f"cls_{k}"] = v
                    r["annotated_frac"] = 1 - r["cls_undefined"] - r["cls_off_palette"]
                    r["gts_empty"] = r["annotated_frac"] == 0
                    idx, names = label_index(gt, area)
                    r["gts_n_colors"] = len(np.unique(gt[:3].reshape(3, -1), axis=1).T)

                # depth
                dp = ad / "depth" / mod / f"depth_{cid}.tif"
                r["has_depth"] = dp.exists()
                dep = None
                if dp.exists():
                    d, dm = read_raster(dp)
                    d = d[0].astype(np.float64)
                    dvalid = (d != 0) & np.isfinite(d)
                    if dm["nodata"] is not None:
                        dvalid &= d != dm["nodata"]
                    r["depth_dtype"] = dm["dtype"]
                    r["depth_valid_frac"] = dvalid.mean()
                    if dvalid.any():
                        dv = d[dvalid]
                        r.update(depth_min=dv.min(), depth_max=dv.max(), depth_mean=dv.mean(),
                                 depth_std=dv.std(), depth_pos_frac=(dv > 0).mean())
                    dep = np.where(dvalid, d, np.nan)

                # pixel samples
                g = f"{ab}_{mod}"
                vi = np.flatnonzero(valid.ravel())
                if vi.size:
                    s = RNG.choice(vi, min(PIX_SAMPLE, vi.size), replace=False)
                    for b, c in enumerate("RGB"):
                        pix[g][c].append(f[b].ravel()[s].astype(np.float32))
                        pix[(g, r["split_pc"])][c].append(f[b].ravel()[s].astype(np.float32))
                    if idx is not None:
                        li = idx.ravel()
                        for ci, nm in enumerate(names):
                            sel = vi[li[vi] == ci]
                            if sel.size:
                                ss = RNG.choice(sel, min(PIX_SAMPLE // 4, sel.size), replace=False)
                                for b, c in enumerate("RGB"):
                                    pix[(g, nm)][c].append(f[b].ravel()[ss].astype(np.float32))
                if dep is not None:
                    dd = dep.ravel()
                    dd = dd[np.isfinite(dd)]
                    if dd.size:
                        sd = RNG.choice(dd, min(PIX_SAMPLE, dd.size), replace=False).astype(np.float32)
                        pix[g]["depth"].append(sd)
                        pix[(g, r["split_ba"])]["depth"].append(sd)
                        if idx is not None and idx.shape == dep.shape:
                            for ci, nm in enumerate(names):
                                m = (idx == ci) & np.isfinite(dep)
                                if m.any():
                                    pix[(g, nm)]["depth"].append(dep[m][:PIX_SAMPLE // 4].astype(np.float32))
                rows.append(r)
                del img, f
            print(f"{ab} {mod}: {len(imgs)} images", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_chip.csv", index=False)
    pixc = {k: {v: np.concatenate(a) for v, a in d.items()} for k, d in pix.items()}
    np.savez_compressed(out / "pixel_samples.npz",
                        **{f"{'|'.join(k) if isinstance(k, tuple) else k}::{v}": a
                           for k, d in pixc.items() for v, a in d.items()})
    json.dump(split_info, open(out / "split_files.json", "w"), indent=2)
    print("rows", len(df))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
