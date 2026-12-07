"""Check that the MASSIMAL masks line up with option B (cube bands) before `prepare_massimal.py` uses them.

The masks were drawn on the annotation RGB images (option A), which come from the same cubes, so A and B share
their pixel grid and the masks should line up with B with no shift. For every annotated image of the chosen
surveys this compares A with B (the 640 / 550 / 460 nm bands) three ways:

1. size: cube samples x lines = mask size = annotation image size;
2. gradient shift: best integer shift of B against A by cross-correlation of gradient magnitude (+-15 px), as in
   Task 1 (`experiments/massimal_comparison/build_option_b.py`). Glint and waves can make it unreliable;
3. smoothed-brightness shift: Pearson r of Gaussian-smoothed (sigma 4 px) brightness for every shift within
   +-12 px, on the common valid area eroded by 10 px (`align_smoothed.py` in Task 1). Tolerates glint.

An image passes when the sizes match and either test puts the best shift within `--tol` px of (0, 0). The others are
listed for a visual check: a low score usually means glint correction or land masking in A, not a shift.

usage:
    python data_prep/check_massimal_alignment.py <hsi_root> <annotations_root> <masks_root> <out_csv>
        [--surveys OLB21 OLB23 JUV22 SAN21] [--band-cache DIR]
"""

import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_massimal import STEM_RE, SURVEYS, long_path, read_bands, walk  # noqa: E402


def grad_shift(a: np.ndarray, b: np.ndarray, maxs: int = 15) -> tuple[int, int, float]:
    """Best integer shift of `b` against `a` by normalised cross-correlation of gradient magnitude, and its score."""
    def ng(x):
        gy, gx = np.gradient(x.astype(np.float64))
        g = np.hypot(gx, gy)
        return (g - g.mean()) / (g.std() + 1e-9)

    A, B = ng(a), ng(b)
    cc = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(A) * np.conj(np.fft.fft2(B)))) / A.size)
    cy, cx = np.array(cc.shape) // 2
    win = cc[cy - maxs : cy + maxs + 1, cx - maxs : cx + maxs + 1]
    iy, ix = np.unravel_index(np.argmax(win), win.shape)
    return int(iy - maxs), int(ix - maxs), float(win.max())


def smooth_shift(a: np.ndarray, b: np.ndarray, valid: np.ndarray, maxs: int = 12) -> tuple[int, int, float, float]:
    """Best shift (full-resolution px) of smoothed brightness, its r, and r at (0, 0); computed at half resolution."""
    v = ndimage.binary_erosion(valid, iterations=10)[::2, ::2]
    x = ndimage.gaussian_filter(a, 4)[::2, ::2]
    y = ndimage.gaussian_filter(b, 4)[::2, ::2]
    s = maxs // 2
    best, r0 = (-2.0, 0, 0), float("nan")
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            ys = np.roll(np.roll(y, dy, 0), dx, 1)
            vv = v & np.roll(np.roll(v, dy, 0), dx, 1)
            if vv.sum() < 100:
                continue
            r = float(np.corrcoef(x[vv], ys[vv])[0, 1])
            if dy == 0 and dx == 0:
                r0 = r
            if r > best[0]:
                best = (r, dy, dx)
    return 2 * best[1], 2 * best[2], best[0], r0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hsi_root")
    ap.add_argument("annotations_root", help="extracted *_hsi_annotation.zip files (rgb_images = option A)")
    ap.add_argument("masks_root")
    ap.add_argument("out_csv")
    ap.add_argument("--surveys", nargs="*", default=list(SURVEYS.values()), choices=list(SURVEYS.values()))
    ap.add_argument("--bands", nargs=3, type=float, default=[640.0, 550.0, 460.0])
    ap.add_argument("--band-cache", default=None)
    ap.add_argument("--tol", type=int, default=4, help="largest shift (px) that still counts as aligned")
    a = ap.parse_args()

    hdrs = walk(a.hsi_root, "_radiance.bip.hdr")
    masks = walk(a.masks_root, ".png")
    rgb = {}  # filtered while walking: segmentation_masks/ holds PNGs with the same names
    for dirpath, _, files in os.walk(long_path(a.annotations_root)):
        if f"{os.sep}rgb_images" in dirpath:
            rgb.update({os.path.splitext(f)[0]: os.path.join(dirpath, f) for f in files
                        if f.lower().endswith((".png", ".tif", ".tiff"))})
    rows = []
    for stem in sorted(masks):
        m = STEM_RE.match(stem)
        survey = SURVEYS.get((m.group(1), m.group(2))) if m else None
        if survey not in a.surveys:
            continue
        if stem not in hdrs or stem not in rgb:
            raise FileNotFoundError(f"{stem}: cube {'found' if stem in hdrs else 'MISSING'}, "
                                    f"annotation RGB {'found' if stem in rgb else 'MISSING'}")
        rad, _, _ = read_bands(hdrs[stem], a.bands, a.band_cache)
        img_a = np.asarray(Image.open(rgb[stem]).convert("RGB"), dtype=np.float64)
        lab = np.asarray(Image.open(masks[stem]))
        sizes_ok = rad.shape[:2] == lab.shape == img_a.shape[:2]
        row = {"survey": survey, "image": stem, "lines": rad.shape[0], "samples": rad.shape[1], "sizes_match": sizes_ok}
        if sizes_ok:
            la, lb = img_a.mean(2), rad.astype(np.float64).mean(2)
            gdy, gdx, gscore = grad_shift(la, lb)
            sdy, sdx, r_best, r0 = smooth_shift(la, lb, ~(img_a == 0).all(2) & (rad > 0).any(2))
            grad_ok, smooth_ok = max(abs(gdy), abs(gdx)) <= a.tol, max(abs(sdy), abs(sdx)) <= a.tol
            row.update(grad_dy=gdy, grad_dx=gdx, grad_score=round(gscore, 4), smooth_dy=sdy, smooth_dx=sdx,
                       smooth_r_best=round(r_best, 3), smooth_r_at_0=round(r0, 3),
                       aligned=grad_ok or smooth_ok)  # fmt: skip
        else:
            row["aligned"] = False
        rows.append(row)
        print({k: v for k, v in row.items() if k != "image"}, stem[-8:], flush=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for survey in a.surveys:
        sr = [r for r in rows if r["survey"] == survey]
        print(f"{survey}: {len(sr)} images, sizes match {sum(r['sizes_match'] for r in sr)}, "
              f"aligned {sum(r['aligned'] for r in sr)}; check by eye: "
              f"{[r['image'][-7:] for r in sr if not r['aligned']]}")


if __name__ == "__main__":
    main()
