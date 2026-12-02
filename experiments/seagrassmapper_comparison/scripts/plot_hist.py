"""Per-band histograms: fAIr z23 train vs SeagrassMapper drone train (all / seagrass / background).
usage: python -I plot_hist.py HIST_NPZ OUT_PNG"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

npz, out = sys.argv[1:3]
H = np.load(npz)
GROUPS = [("fair_train", "fAIr z23 train", "#257de0"), ("sm_drone_train", "SeagrassMapper drone train", "#f47230")]
KINDS = [("all", "All pixels"), ("pos", "Seagrass pixels"), ("neg", "Background pixels")]
BANDS = ["Red", "Green", "Blue"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(3, 3, figsize=(12, 8.2), sharex=True)
x = np.arange(256)
for r, band in enumerate(BANDS):
    for c, (k, kname) in enumerate(KINDS):
        ax = axs[r, c]
        cdfs = []
        for g, _, col in GROUPS:
            h = H[f"{g}__{k}"][r].astype(float)
            cdfs.append(np.cumsum(h) / h.sum())
            ax.plot(x, 100 * h / h.sum(), color=col, lw=2, solid_capstyle="round")
        d = np.abs(cdfs[0] - cdfs[1]).max()
        ax.text(0.98, 0.94, f"KS D = {d:.2f}", transform=ax.transAxes, ha="right", va="top", color=TXT, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_xlim(0, 255); ax.set_ylim(bottom=0)
        if r == 0: ax.set_title(kname, color=TXT, fontsize=11, loc="left")
        if c == 0: ax.set_ylabel(f"{band}\n% of pixels")
        if r == 2: ax.set_xlabel("Pixel value (0–255)")
handles = [plt.Line2D([], [], color=col, lw=2) for _, _, col in GROUPS]
fig.legend(handles, [n for _, n, _ in GROUPS], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.suptitle("fAIr is a narrow grey peak near 144; SeagrassMapper drone is wide and green-shifted",
             x=0.01, y=1.04, ha="left", color=TXT, fontsize=12, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
print("saved", out)
