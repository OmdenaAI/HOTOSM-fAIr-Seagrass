"""Stage 1 of the MASSIMAL distribution review: one pass over every annotated image.

Reads only the annotation RGB images, the COCO JSON (for original class names) and the
seagrass masks built by build_massimal_seagrass_masks.py (1 = seagrass, 0 = other,
255 = not annotated).

Writes to <out_dir>:
    per_image.csv        one row per image: size, no-data, pixel counts, RGB stats per class,
                         brightness, sharpness, stretch diagnostics
    class_pixels.csv     one row per image x original class: pixel count after overlap rule
    histograms.npz       exact 256-bin histograms per survey x subset x channel (R, G, B, L)
                         subsets: valid, seagrass, other, ignore, cls:<original class>

Usage:
    python -I analyze_massimal.py <annotations_root> <masks_root> <out_dir>
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy import ndimage

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]  # decoder next to this script (repo) or one level up (local)
from build_massimal_seagrass_masks import decode_rle, long_path, SEAGRASS_CLASSES  # noqa: E402

SURVEYS = {  # coco prefix -> (short name, location, site, date, split)
    "massimal_larvik_olbergholmen_20210825": ("OLB21", "Larvik", "Olbergholmen", "2021-08-25", "train"),
    "massimal_larvik_olbergholmen_20230830": ("OLB23", "Larvik", "Olbergholmen", "2023-08-30", "train"),
    "massimal_larvik_kongsbakkebukta_20230830": ("KON23", "Larvik", "Kongsbakkebukta", "2023-08-30", "train"),
    "massimal_bodo_juvika_20220624": ("JUV22", "Bodo", "Juvika", "2022-06-24", "test"),
    "massimal_bodo_sandsund_20210602": ("SAN21", "Bodo", "Sandsund", "2021-06-02", "test"),
    "massimal_smola_maholmen_20230621": ("SMO23", "Smola", "Maholmen", "2023-06-21", "none"),
    "massimal_vega_sola_20220823": ("VEG22", "Vega", "Sola", "2022-08-23", "none"),
}
CH = ["R", "G", "B", "L"]  # L = (R+G+B)//3


def walk(root, suffix_set, must=""):
    out = {}
    for dp, _, fs in os.walk(root):
        if must and must not in dp:
            continue
        for f in fs:
            stem, ext = os.path.splitext(f)
            if ext.lower() in suffix_set:
                out[stem] = os.path.join(dp, f)
    return out


def pct(h, q):
    """Percentile from a 256-bin histogram (lower value convention)."""
    c = np.cumsum(h)
    if c[-1] == 0:
        return np.nan
    return float(np.searchsorted(c, q / 100 * c[-1]))


def hstats(h):
    n = h.sum()
    if n == 0:
        return dict(mean=np.nan, std=np.nan, p2=np.nan, p98=np.nan)
    v = np.arange(256)
    m = (h * v).sum() / n
    return dict(mean=m, std=np.sqrt((h * (v - m) ** 2).sum() / n), p2=pct(h, 2), p98=pct(h, 98))


def main(ann_root, mask_root, out_dir):
    ann_root, mask_root = long_path(ann_root), long_path(mask_root)
    os.makedirs(out_dir, exist_ok=True)
    rgb_index = walk(ann_root, {".png", ".tiff", ".tif"}, must="rgb_images")
    mask_index = walk(mask_root, {".png"})
    cocos = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(ann_root) for f in fs if f.endswith("_coco.json"))

    rows, cls_rows = [], []
    hists = defaultdict(lambda: np.zeros((4, 256), np.int64))
    for cp in cocos:
        key = os.path.basename(cp)[: -len("_coco.json")]
        short, loc, site, date, split = SURVEYS[key]
        coco = json.load(open(cp))
        cats = {int(c["id"]): c["name"] for c in coco["categories"]}
        by_img = defaultdict(list)
        for a in coco["annotations"]:
            by_img[int(a["image_id"])].append(a)
        for img in coco["images"]:
            anns = by_img.get(int(img["id"]))
            if not anns:
                continue  # listed in COCO, never annotated, not shipped
            stem = os.path.splitext(img["file_name"])[0]
            pil = Image.open(rgb_index[stem])
            arr = np.array(pil)
            alpha0 = np.zeros(arr.shape[:2], bool)
            if arr.ndim == 3 and arr.shape[2] == 4:
                alpha0 = arr[..., 3] == 0
            rgb = arr[..., :3].astype(np.uint8)
            h, w = rgb.shape[:2]
            black = (rgb == 0).all(axis=2)
            valid = ~(black | alpha0)
            # black regions touching the image edge = real no-data (georef border, masked land);
            # interior black = dark pixels clipped to 0 by the per-channel stretch
            comp, _ = ndimage.label(~valid)
            edge_ids = np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))
            edge_nodata = np.isin(comp, edge_ids[edge_ids > 0])
            lab = np.array(Image.open(mask_index[stem]))
            assert lab.shape == (h, w), stem

            # original class per pixel: non-seagrass annotations painted in order, seagrass on top
            cls = np.full((h, w), -1, np.int16)
            sg = np.zeros((h, w), bool)
            cover = np.zeros((h, w), np.uint8)
            sg_other_overlap = np.zeros((h, w), bool)
            for a in anns:
                m = decode_rle(a["segmentation"])
                cover += m
                cid = int(a["category_id"])
                if cats[cid] in SEAGRASS_CLASSES:
                    sg |= m
                else:
                    cls[m] = cid
            sg_other_overlap = sg & (cls >= 0)
            cls[sg] = -2  # seagrass
            assert ((cls != -1) == (lab != 255)).all() and (sg == (lab == 1)).all(), stem

            L = (rgb.astype(np.uint16).sum(axis=2) // 3).astype(np.uint8)
            chans = [rgb[..., 0], rgb[..., 1], rgb[..., 2], L]
            subsets = {"valid": valid, "seagrass": valid & (lab == 1), "other": valid & (lab == 0),
                       "ignore": valid & (lab == 255)}
            for cid in np.unique(cls[cls >= 0]):
                subsets[f"cls:{cats[int(cid)]}"] = valid & (cls == cid)

            r = {"survey": short, "location": loc, "site": site, "date": date, "split": split,
                 "file": stem, "w": w, "h": h, "px": h * w, "mode": pil.mode, "ext": os.path.splitext(rgb_index[stem])[1],
                 "nodata_frac": 1 - valid.mean(), "black_frac": black.mean(), "alpha0_frac": alpha0.mean(),
                 "edge_nodata_frac": edge_nodata.mean(), "interior_black_frac": (~valid & ~edge_nodata).mean(),
                 "annotated_on_edge_nodata_px": int(((lab != 255) & edge_nodata).sum()),
                 "seagrass_px": int((lab == 1).sum()), "other_px": int((lab == 0).sum()),
                 "ignore_px": int((lab == 255).sum()),
                 "annotated_on_nodata_px": int(((lab != 255) & ~valid).sum()),
                 "overlap_px": int((cover > 1).sum()), "sg_other_overlap_px": int(sg_other_overlap.sum()),
                 "n_annotations": len(anns)}
            ann_px = r["seagrass_px"] + r["other_px"]
            r["sg_of_annotated"] = r["seagrass_px"] / ann_px if ann_px else np.nan
            r["sg_of_image"] = r["seagrass_px"] / r["px"]
            r["annotated_of_valid"] = ((lab != 255) & valid).sum() / max(valid.sum(), 1)

            for sname, sm in subsets.items():
                n = int(sm.sum())
                hh = np.stack([np.bincount(c[sm], minlength=256) for c in chans]) if n else np.zeros((4, 256), np.int64)
                hists[f"{short}|{sname}"] += hh
                if sname in ("valid", "seagrass", "other"):
                    for ci, c in enumerate(CH):
                        for k, v in hstats(hh[ci]).items():
                            r[f"{sname}_{c}_{k}"] = v
                if sname == "valid":
                    for ci, c in enumerate("RGB"):
                        r[f"sat255_{c}"] = hh[ci, 255] / max(n, 1)
                        r[f"zero_{c}"] = hh[ci, 0] / max(n, 1)  # 0 in one channel but pixel not all-black
                        r[f"p0.5_{c}"] = pct(hh[ci], 0.5)
                        r[f"p99.5_{c}"] = pct(hh[ci], 99.5)
            r["bright"] = np.nanmean([r[f"valid_{c}_mean"] for c in "RGB"])
            g = rgb.astype(np.float32).mean(axis=2)
            both = valid[:, 1:] & valid[:, :-1]
            r["sharp"] = float(np.abs(np.diff(g, axis=1))[both].mean()) if both.any() else np.nan
            rows.append(r)

            for cid in np.unique(cls[cls >= 0]):
                cls_rows.append({"survey": short, "file": stem, "class": cats[int(cid)],
                                 "px": int((cls == cid).sum()), "px_valid": int(((cls == cid) & valid).sum())})
            print(f"{short} {stem[-30:]} {w}x{h} nodata {100 * r['nodata_frac']:.1f}%  sg {100 * r['sg_of_image']:.1f}%", flush=True)

    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "per_image.csv"), index=False)
    pd.DataFrame(cls_rows).to_csv(os.path.join(out_dir, "class_pixels.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "histograms.npz"), channels=np.array(CH), **dict(hists))
    print(f"done: {len(rows)} images")


if __name__ == "__main__":
    main(*sys.argv[1:4])
