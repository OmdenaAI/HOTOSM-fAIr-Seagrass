"""Exact per-band pixel histograms for each SeagrassMapper drone site (train + val pooled),
split into all / seagrass / background pixels. Site = the `prefix` column written by analyze_sm.py.
usage: python -I site_histograms.py SM_DIR PER_CHIP_CSV OUT_NPZ
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

SM, CSV, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
DIRS = {"src_train": "source_data/images/train", "src_val": "source_data/images/val"}

df = pd.read_csv(CSV)
df = df[df.group.isin(list(DIRS))]
H = {}
for (g, site), sub in df.groupby(["group", "prefix"]):
    key = f"site_{site}"
    if key not in H:
        H[key] = {k: np.zeros((3, 256), np.int64) for k in ("all", "pos", "neg")}
    for name in sub.file:
        a = np.asarray(Image.open(SM / DIRS[g] / name).convert("RGB")).reshape(-1, 3)
        m = np.asarray(Image.open(SM / DIRS[g].replace("images", "masks") / name))
        if m.ndim == 3:
            m = m[..., 0]
        pos = (m > 0).reshape(-1)
        for c in range(3):
            H[key]["all"][c] += np.bincount(a[:, c], minlength=256)
            H[key]["pos"][c] += np.bincount(a[pos, c], minlength=256)
            H[key]["neg"][c] += np.bincount(a[~pos, c], minlength=256)
    print(key, g, len(sub), flush=True)
np.savez(OUT, **{f"{g}__{k}": v for g, d in H.items() for k, v in d.items()})
print("saved", OUT)
