"""Check that MASSIMAL hyperspectral cubes line up with the seagrass masks.

For every seagrass mask, find the matching radiance cube header
(<stem>_radiance.bip.hdr) and compare samples x lines with the mask's width x height.
If sizes match, also correlate the annotation RGB image with the cube's quicklook PNG
to confirm the pixel grids are aligned (not just the same size).

Usage:
    python -I check_massimal_hsi_vs_masks.py <hsi_root> <annotations_root> <masks_root>
"""
import os
import re
import sys

import numpy as np
from PIL import Image


def long_path(p):
    p = os.path.abspath(p)
    return "\\\\?\\" + p if os.name == "nt" and not p.startswith("\\\\?\\") else p


def walk(root, suffix):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(suffix):
                out[f[: -len(suffix)]] = os.path.join(dp, f)
    return out


def read_hdr(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    def field(k):
        m = re.search(rf"^\s*{k}\s*=\s*(\S+)", txt, re.M | re.I)
        return m.group(1) if m else None
    return {k: field(k) for k in ("samples", "lines", "bands", "interleave", "data type", "byte order")}


def gray(a):
    a = a.astype(np.float64)
    return a[..., :3].mean(axis=2) if a.ndim == 3 else a


def corr(a, b):
    valid = (a > 0) & (b > 0)  # ignore no-data borders
    if valid.sum() < 1000:
        return float("nan")
    x, y = a[valid], b[valid]
    return float(np.corrcoef(x, y)[0, 1])


def main():
    hsi_root, ann_root, mask_root = (long_path(p) for p in sys.argv[1:4])
    hdrs = walk(hsi_root, "_radiance.bip.hdr")
    quick = walk(hsi_root, "_quicklook.png")
    rgb_ann = {**walk(ann_root, ".png"), **walk(ann_root, ".tiff")}
    masks = walk(mask_root, ".png")
    masks = {k: v for k, v in masks.items() if not os.path.basename(v).startswith("preview")}

    # Only check masks whose flight has been downloaded.
    flights = {re.sub(r"_\d{3}$", "", k) for k in hdrs}
    todo = sorted(k for k in masks if re.sub(r"_\d{3}$", "", k) in flights)
    print(f"cubes found: {len(hdrs)}  masks for downloaded flights: {len(todo)}\n")

    n_ok = 0
    for stem in todo:
        mh, mw = np.array(Image.open(masks[stem])).shape[:2]
        if stem not in hdrs:
            print(f"MISSING CUBE  {stem}")
            continue
        h = read_hdr(hdrs[stem])
        cw, ch, nb = int(h["samples"]), int(h["lines"]), int(h["bands"])
        size_ok = (cw, ch) == (mw, mh)
        msg = f"{'OK  ' if size_ok else 'DIFF'}  {stem[-34:]:34} mask {mw}x{mh}  cube {cw}x{ch}x{nb} ({h['interleave']}, type {h['data type']})"
        if size_ok and stem in quick and stem in rgb_ann:
            r = corr(gray(np.array(Image.open(rgb_ann[stem]))), gray(np.array(Image.open(quick[stem]))))
            msg += f"  rgb~quicklook r={r:.3f}"
        n_ok += size_ok
        print(msg)
    print(f"\n{n_ok}/{len(todo)} sizes match")


if __name__ == "__main__":
    main()
