"""Build seagrass label masks from MASSIMAL HSI annotation COCO JSON files.

Output PNGs (single-channel uint8, same size/name as the RGB images):
    1   = seagrass (COCO classes "Zostera marina" or "Seagrass")
    0   = annotated, but some other class (sand, algae, rockweed, ...)
    255 = not annotated -> ignore in loss/metrics

Usage:
    python -I build_massimal_seagrass_masks.py <annotations_root> <out_dir> [--check] [--ignore-class NAME ...]

<annotations_root> is searched recursively for *_coco.json. With --check, the result
is compared with the color PNGs in segmentation_masks/.

--ignore-class NAME (COCO category name, repeatable) writes that class as 255 instead of 0:
seagrass still wins where annotations overlap, the ignored class wins over other classes.
Task 1 used no ignored class. Task 2 (pretraining) uses --ignore-class Algae: the generic
"Algae" class shares the seagrass colour in the MASSIMAL PNGs and is vaguer than the named
algae classes, so it is not trusted as a "not seagrass" example.
"""
import argparse
import ast
import json
import os

import numpy as np
from PIL import Image

SEAGRASS_CLASSES = {"Zostera marina", "Seagrass"}
SEAGRASS, OTHER, IGNORE = 1, 0, 255


def long_path(p):
    """Windows: prefix with \\\\?\\ so paths longer than 260 chars work."""
    p = os.path.abspath(p)
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        p = "\\\\?\\" + p
    return p


def rle_string_to_counts(s):
    """Decode a compressed COCO RLE string (same algorithm as pycocotools rleFrString)."""
    counts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def decode_rle(seg):
    if isinstance(seg, str):
        seg = ast.literal_eval(seg)
    h, w = seg["size"]
    counts = seg["counts"]
    if isinstance(counts, str):
        counts = rle_string_to_counts(counts)
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for n in counts:
        if val:
            flat[pos:pos + n] = True
        pos += n
        val = not val
    if pos != h * w:
        raise ValueError(f"RLE length {pos} != {h}*{w}")
    return flat.reshape((w, h)).T  # COCO RLE is column-major


def build(coco_path, out_dir, check, ignore_classes=()):
    coco = json.load(open(coco_path))
    cats = {int(c["id"]): c["name"] for c in coco["categories"]}
    seg_dir = os.path.join(os.path.dirname(os.path.dirname(coco_path)), "segmentation_masks")
    # Index color masks by file stem; some sites have several subfolders, and COCO
    # file_name extensions do not always match disk (e.g. .tiff RGB vs .png mask).
    seg_index = {}
    for dp, _, fs in os.walk(seg_dir):
        for f in fs:
            if f.endswith(".png"):
                stem = os.path.splitext(f)[0]
                assert stem not in seg_index, f"duplicate mask name {stem}"
                seg_index[stem] = (os.path.relpath(dp, seg_dir), os.path.join(dp, f))
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(int(a["image_id"]), []).append(a)

    stats = []
    skipped = 0
    for img in coco["images"]:
        if not anns_by_img.get(int(img["id"])):
            skipped += 1  # listed in COCO but never annotated (and not shipped as image)
            continue
        stem = os.path.splitext(img["file_name"])[0]
        subdir, seg_png = seg_index[stem]
        h, w = int(img["height"]), int(img["width"])
        label = np.full((h, w), IGNORE, dtype=np.uint8)
        sg = np.zeros((h, w), dtype=bool)
        ign = np.zeros((h, w), dtype=bool)
        for a in anns_by_img.get(int(img["id"]), []):
            m = decode_rle(a["segmentation"])
            if m.shape != (h, w):
                raise ValueError(f"{img['file_name']}: mask {m.shape} != image {(h, w)}")
            label[m] = OTHER
            if cats[int(a["category_id"])] in SEAGRASS_CLASSES:
                sg |= m
            elif cats[int(a["category_id"])] in ignore_classes:
                ign |= m
        label[ign] = IGNORE  # an ignored class wins over other classes
        label[sg] = SEAGRASS  # seagrass wins where annotations overlap
        os.makedirs(os.path.join(out_dir, subdir), exist_ok=True)
        Image.fromarray(label).save(os.path.join(out_dir, subdir, stem + ".png"))

        row = {"file": os.path.join(subdir, stem + ".png"), "h": h, "w": w,
               "seagrass": int((label == SEAGRASS).sum()),
               "other": int((label == OTHER).sum()),
               "ignore": int((label == IGNORE).sum())}
        if check:
            png = np.array(Image.open(seg_png).convert("RGB"))
            if png.shape[:2] != (h, w):
                raise ValueError(f"{stem}: PNG mask {png.shape[:2]} != COCO size {(h, w)}")
            labeled_png = png.any(axis=2)
            green_png = (png == (65, 117, 5)).all(axis=2)  # Algae/Seagrass/Zostera share this color
            row["labeled_mismatch"] = int((labeled_png != ((label != IGNORE) | ign)).sum())
            row["seagrass_not_green"] = int((sg & ~green_png).sum())
            row["green_not_seagrass"] = int((green_png & ~sg).sum())  # expected: generic "Algae"
        stats.append(row)
    if skipped:
        print(f"  skipped {skipped} COCO images with no annotations")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotations_root")
    ap.add_argument("out_dir")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ignore-class", action="append", default=[], metavar="NAME")
    a = ap.parse_args()
    check, ignore_classes = a.check, set(a.ignore_class)
    root, out_root = long_path(a.annotations_root), long_path(a.out_dir)
    if ignore_classes:
        print(f"classes written as 255 (ignore): {sorted(ignore_classes)}")
    cocos = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs if f.endswith("_coco.json"))
    all_stats = {}
    for cp in cocos:
        name = os.path.basename(cp)[: -len("_coco.json")]
        stats = build(cp, os.path.join(out_root, name), check, ignore_classes)
        all_stats[name] = stats
        tot = {k: sum(r[k] for r in stats) for k in ("seagrass", "other", "ignore")}
        n = sum(tot.values())
        print(f"{name}: {len(stats)} masks | seagrass {100*tot['seagrass']/n:.2f}%  "
              f"other {100*tot['other']/n:.2f}%  ignore {100*tot['ignore']/n:.2f}%  "
              f"| seagrass share of labeled px {100*tot['seagrass']/(tot['seagrass']+tot['other']):.1f}%")
        if check:
            for k in ("labeled_mismatch", "seagrass_not_green", "green_not_seagrass"):
                print(f"    check {k}: {sum(r[k] for r in stats)} px")
    with open(os.path.join(out_root, "stats.json"), "w") as f:
        json.dump(all_stats, f, indent=1)


if __name__ == "__main__":
    main()
