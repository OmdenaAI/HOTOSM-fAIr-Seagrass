"""Per-band histogram small multiples for many groups (one column per group, one row per band).
Each panel: seagrass and background pixels of that group, plus fAIr train (all pixels) as a dashed reference.
Also writes KS D of every group vs fAIr train for all / seagrass / background pixels.

usage: python -I plot_hist_groups.py OUT_PNG OUT_CSV TITLE NPZ[,NPZ...] key=Label [key=Label ...]
  keys are the group names inside the npz files (e.g. fair_val, sm_air_skive, site_S3_nissum);
  the reference fair_train must be in one of the npz files.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out_png, out_csv, title, npzs = sys.argv[1:5]
groups = [a.split("=", 1) for a in sys.argv[5:]]
H = {}
for p in npzs.split(","):
    d = np.load(p)
    for k in d.files:
        H[k] = d[k]

BANDS = ["Red", "Green", "Blue"]
SG, BG, REF = "#f47230", "#257de0", "#666666"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def cdf(h):
    return np.cumsum(h) / h.sum()


def ks(h1, h2):
    return float(np.abs(cdf(h1) - cdf(h2)).max()) if h1.sum() and h2.sum() else np.nan


rows = []
for g, label in groups:
    r = dict(group=g, label=label)
    for ci, b in enumerate("RGB"):
        for k, name in (("all", "all"), ("pos", "sg"), ("neg", "bg")):
            r[f"{b}_{name}_D_vs_fair_train"] = ks(H[f"{g}__{k}"][ci], H[f"fair_train__{k}"][ci])
    rows.append(r)
pd.DataFrame(rows).round(4).to_csv(out_csv, index=False)

plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2})
n = len(groups)
fig, axs = plt.subplots(3, n, figsize=(2.1 * n + 0.8, 6.6), sharex=True, squeeze=False)
x = np.arange(256)
for c, (g, label) in enumerate(groups):
    for r_, band in enumerate(BANDS):
        ax = axs[r_, c]
        ref = H["fair_train__all"][r_].astype(float)
        if g != "fair_train":
            ax.plot(x, 100 * ref / ref.sum(), color=REF, lw=1.2, ls=(0, (3, 2)))
        for k, col in (("neg", BG), ("pos", SG)):
            h = H[f"{g}__{k}"][r_].astype(float)
            if h.sum():
                ax.plot(x, 100 * h / h.sum(), color=col, lw=1.8, solid_capstyle="round")
        d = rows[c][f"{'RGB'[r_]}_all_D_vs_fair_train"]
        if g != "fair_train":
            ax.text(0.97, 0.95, f"D={d:.2f}", transform=ax.transAxes, ha="right", va="top", color=TXT, fontsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, 255); ax.set_ylim(bottom=0)
        ax.set_xticks([0, 128, 255])
        if r_ == 0:
            ax.set_title(label, color=TXT, fontsize=8.5, loc="left")
        if c == 0:
            ax.set_ylabel(f"{band}\n% of pixels")
        if r_ == 2:
            ax.set_xlabel("Pixel value")
handles = [plt.Line2D([], [], color=SG, lw=2), plt.Line2D([], [], color=BG, lw=2),
           plt.Line2D([], [], color=REF, lw=1.2, ls=(0, (3, 2)))]
fig.legend(handles, ["Seagrass pixels", "Background pixels", "fAIr z23 train, all pixels (reference)"],
           loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.965))
fig.suptitle(title + "   (D = KS distance of all pixels vs fAIr train)", x=0.01, y=1.0, ha="left",
             color=TXT, fontsize=11, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(out_png, dpi=120, bbox_inches="tight", facecolor="white")
print("saved", out_png, out_csv)
