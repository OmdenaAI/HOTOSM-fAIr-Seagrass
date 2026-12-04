"""Plot fAIr z23 train vs SeagrassMapper drone train per band, before and after colour alignment (section 4.1.1).

usage: python -I plot_aligned.py compare_fair_z23/histograms_aligned.npz OUT_PNG
"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = np.load(sys.argv[1])


def lut(src, ref):
    cs = np.cumsum(src) / src.sum(); cr = np.cumsum(ref) / ref.sum()
    return np.searchsorted(cr, cs, side="left").clip(0, 255)


F = {k: H[f"fair_train__{k}"] for k in ("all", "pos", "neg")}
S = {k: H[f"sm_res__{k}"] for k in ("all", "pos", "neg")}
fig, ax = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
for i, (k, name) in enumerate((("pos", "Seagrass pixels"), ("neg", "Background pixels"))):
    for c, cn in enumerate("RGB"):
        a = ax[i, c]; L = lut(S["all"][c], F["all"][c])
        m = np.bincount(L, weights=S[k][c], minlength=256)
        for h, lab, st in ((F[k][c], "fAIr z23 train", dict(color="#1f4e79", lw=2)),
                           (S[k][c], "SeagrassMapper, resolution aligned", dict(color="#c0504d", lw=1.2, ls="--")),
                           (m, "SeagrassMapper, + histogram match", dict(color="#c0504d", lw=2))):
            a.plot(np.arange(256), h / h.sum(), label=lab, **st)
        a.set_title(f"{name}, {cn}"); a.set_yticks([])
        if i == 1: a.set_xlabel("pixel value")
ax[0, 0].legend(fontsize=8, frameon=False)
fig.suptitle("fAIr z23 train vs SeagrassMapper drone train after alignment (seagrass and background pixels)")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=110)
