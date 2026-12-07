"""Option B: true-colour RGB from MASSIMAL radiance cubes, fixed scaling for all images.

For every seagrass mask whose radiance cube is on disk:
  - take the single band nearest 640 / 550 / 460 nm (same wavelengths as the annotation RGB, option A)
  - cache the 3 radiance bands (uint16, microflicks) as .npy so each cube is read once
  - one linear gain per channel for ALL images and both dates: 255 / pooled p99.5 of valid radiance
  - write 8-bit PNGs (no per-image stretch, no gamma) and an alignment check against the masks and option A

Valid B pixel = any of the 3 bands > 0 (cube no-data and saturated spectra are 0 in all bands).

Usage:
    python -I build_option_b.py <hsi_root> <annotations_root> <masks_root> <b_image_dir> <table_dir>
"""
import json
import os
import re
import sys

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]  # decoder next to this script (repo) or one level up (local)
from build_massimal_seagrass_masks import long_path  # noqa: E402

TARGET_NM = (640.0, 550.0, 460.0)
P_HI = 99.5


def walk(root, suffix, must=""):
    return {f[: -len(suffix)]: os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs
            if f.endswith(suffix) and must in dp}


def read_hdr(path):
    t = open(path, encoding="utf-8", errors="replace").read()
    g = lambda k: re.search(rf"^\s*{k}\s*=\s*(\S+)", t, re.M | re.I).group(1)
    wl = np.array([float(x) for x in re.search(r"wavelength\s*=\s*\{([^}]*)\}", t, re.I).group(1).split(",")])
    mi = re.search(r"map info\s*=\s*\{([^}]*)\}", t, re.I)
    px = None
    if mi:
        parts = [p.strip() for p in mi.group(1).split(",")]
        px = (float(parts[5]), float(parts[6]))
    return int(g("samples")), int(g("lines")), int(g("bands")), int(g("data type")), wl, px


def grad_ncc_shift(a, b, maxs=15):
    """Best integer shift of b relative to a by normalised cross-correlation of gradient magnitude."""
    def ng(x):
        gy, gx = np.gradient(x.astype(np.float64))
        g = np.hypot(gx, gy)
        return (g - g.mean()) / (g.std() + 1e-9)
    A, B = ng(a), ng(b)
    cc = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(A) * np.conj(np.fft.fft2(B)))) / A.size)
    cy, cx = np.array(cc.shape) // 2
    win = cc[cy - maxs: cy + maxs + 1, cx - maxs: cx + maxs + 1]
    iy, ix = np.unravel_index(np.argmax(win), win.shape)
    return int(iy - maxs), int(ix - maxs), float(win.max()), float(cc[cy, cx])


def main(hsi_root, ann_root, mask_root, b_dir, table_dir):
    import pandas as pd
    hsi_root, ann_root, mask_root = (long_path(p) for p in (hsi_root, ann_root, mask_root))
    os.makedirs(b_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)
    cache = os.path.join(b_dir, "_radiance3_cache")
    os.makedirs(cache, exist_ok=True)
    hdrs = walk(hsi_root, "_radiance.bip.hdr")
    masks = walk(mask_root, ".png")
    a_imgs = {**walk(ann_root, ".png", "rgb_images"), **walk(ann_root, ".tiff", "rgb_images")}
    stems = sorted(s for s in masks if s in hdrs)
    print(f"{len(stems)} masks with a cube on disk")

    meta = []
    for s in stems:  # pass 1: extract + cache 3 bands
        w, h, nb, dt, wl, px = read_hdr(hdrs[s])
        assert dt == 12, s
        idx = [int(np.argmin(np.abs(wl - t))) for t in TARGET_NM]
        cp = os.path.join(cache, s + ".npy")
        if not os.path.exists(cp):
            cube = np.memmap(hdrs[s][: -len(".hdr")], dtype="<u2", mode="r", shape=(h, w, nb))
            np.save(cp, np.ascontiguousarray(cube[:, :, idx]))
            del cube
        meta.append({"file": s, "survey": "OLB21" if "20210825" in s else "OLB23" if "20230830" in s else s[:20],
                     "w": w, "h": h, "band_idx": idx, "band_nm": [round(float(wl[i]), 2) for i in idx],
                     "px_x_m": px[0] if px else np.nan, "px_y_m": px[1] if px else np.nan})
        print("cached", s[-34:], flush=True)

    # pooled per-channel p99.5 over valid ANNOTATED pixels (water/seabed) of all images -> fixed gains.
    # Using all valid pixels lets bright land and glint set the gain, which leaves water on ~15-45 levels.
    hist = np.zeros((3, 65536), np.int64)
    for m in meta:
        r = np.load(os.path.join(cache, m["file"] + ".npy"))
        lab = np.array(Image.open(masks[m["file"]]))
        v = r[(r > 0).any(axis=2) & (lab != 255)]
        for c in range(3):
            hist[c] += np.bincount(v[:, c], minlength=65536)
    hi = []
    for c in range(3):
        cdf = np.cumsum(hist[c]) / hist[c].sum()
        hi.append(int(np.searchsorted(cdf, P_HI / 100)))
    gains = [255.0 / x for x in hi]
    json.dump({"target_nm": TARGET_NM, "band_nm": meta[0]["band_nm"], "pooled_p99.5_annotated_microflicks": hi,
               "gain_per_channel": gains, "images": len(meta),
               "pooled_median_annotated_microflicks": [int(np.searchsorted(np.cumsum(hist[c]) / hist[c].sum(), .5))
                                             for c in range(3)]},
              open(os.path.join(table_dir, "option_b_scaling.json"), "w"), indent=1)
    print("p99.5 (microflicks) R/G/B:", hi)

    rows = []
    for m in meta:  # pass 2: write PNG + alignment check
        s = m["file"]
        r = np.load(os.path.join(cache, s + ".npy")).astype(np.float32)
        valid_b = (r > 0).any(axis=2)
        b8 = np.clip(np.rint(r * np.array(gains, np.float32)), 0, 255).astype(np.uint8)
        b8[~valid_b] = 0
        sub = os.path.join(b_dir, m["survey"])
        os.makedirs(sub, exist_ok=True)
        Image.fromarray(b8).save(os.path.join(sub, s + ".png"))

        lab = np.array(Image.open(masks[s]))
        a = np.array(Image.open(a_imgs[s]).convert("RGB"))
        valid_a = ~(a == 0).all(axis=2)
        ann = lab != 255
        dy, dx, peak, zero = grad_ncc_shift(a.mean(axis=2), b8.astype(np.float32).mean(axis=2))
        rows.append({**{k: m[k] for k in ("survey", "file", "w", "h", "px_x_m", "px_y_m")},
                     "band_nm": "/".join(map(str, m["band_nm"])),
                     "size_match_mask": lab.shape == b8.shape[:2], "size_match_A": a.shape == b8.shape,
                     "shift_dy": dy, "shift_dx": dx, "ncc_best": round(peak, 3), "ncc_at_0": round(zero, 3),
                     "validB_frac": valid_b.mean(), "validA_frac": valid_a.mean(),
                     "annotated_px": int(ann.sum()),
                     "annotated_invalid_in_B": int((ann & ~valid_b).sum()),
                     "annotated_invalid_in_A": int((ann & ~valid_a).sum()),
                     "validA_not_validB": int((valid_a & ~valid_b).sum()),
                     "sat255_R": (b8[valid_b, 0] == 255).mean(), "sat255_G": (b8[valid_b, 1] == 255).mean(),
                     "sat255_B": (b8[valid_b, 2] == 255).mean()})
        print(f"{s[-34:]} size ok={rows[-1]['size_match_mask']} shift=({dy},{dx}) ncc={peak:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(table_dir, "option_b_alignment.csv"), index=False)
    print("done")


if __name__ == "__main__":
    main(*sys.argv[1:6])
