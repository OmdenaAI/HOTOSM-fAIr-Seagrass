"""Stage 2 of the MASSIMAL distribution review: tables, KS tests and figures.

Reads per_image.csv, class_pixels.csv and histograms.npz from analyze_massimal.py.
Pixel-level KS uses the exact 256-bin histograms (every valid pixel, no sampling).

Usage:
    python -I summarize_massimal.py <annotations_root> <masks_root> <out_dir>
"""
import json
import os
import sys
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import kstwobign, ks_2samp, spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]  # decoder next to this script (repo) or one level up (local)
from build_massimal_seagrass_masks import long_path  # noqa: E402

SURVEY_NAME = {"OLB21": "Olbergholmen 2021", "OLB23": "Olbergholmen 2023", "JUV22": "Juvika 2022",
               "SAN21": "Sandsund 2021", "KON23": "Kongsbakkebukta 2023", "SMO23": "Smola Maholmen 2023",
               "VEG22": "Vega Sola 2022"}
GROUPS = {  # group -> member surveys
    "OLB21": ["OLB21"], "OLB23": ["OLB23"], "JUV22": ["JUV22"], "SAN21": ["SAN21"], "KON23": ["KON23"],
    "SMO23": ["SMO23"], "VEG22": ["VEG22"],
    "Olbergholmen": ["OLB21", "OLB23"], "Bodo": ["JUV22", "SAN21"],
    "train": ["OLB21", "OLB23", "KON23"], "test": ["JUV22", "SAN21"],
}
GSD = {  # source noted; annotation PNGs carry no georeferencing
    "OLB21": "4.5 cm (cube header map info; georeferenced grid)",
    "OLB23": "3.5 x 3.6 cm (cube header map info; raw sensor grid)",
    "SAN21": "nominal 3.5-4.0 cm (readme); georeferenced grid, exact size unknown",
}
GSD_DEFAULT = "nominal 3.5-4.0 cm (readme); raw sensor grid"
CH = ["R", "G", "B", "L"]
PAIRS = [("OLB21", "OLB23"), ("Olbergholmen", "Bodo"), ("train", "test"), ("JUV22", "SAN21")]
SG_GROUPS = ["OLB21", "OLB23", "JUV22", "SAN21", "Olbergholmen", "Bodo", "train", "test"]


# ---------------------------------------------------------------- helpers
def load_hists(out):
    z = np.load(os.path.join(out, "histograms.npz"))
    return {k: z[k] for k in z.files if k != "channels"}


def ghist(H, group, subset):
    tot = np.zeros((4, 256), np.int64)
    for s in GROUPS[group]:
        if f"{s}|{subset}" in H:
            tot += H[f"{s}|{subset}"]
    return tot


def hstats(h):
    n = h.sum()
    if n == 0:
        return {"n_px": 0, "mean": np.nan, "std": np.nan, "p2": np.nan, "median": np.nan, "p98": np.nan}
    v = np.arange(256)
    m = (h * v).sum() / n
    c = np.cumsum(h)
    q = lambda p: float(np.searchsorted(c, p / 100 * n))
    return {"n_px": int(n), "mean": m, "std": np.sqrt((h * (v - m) ** 2).sum() / n),
            "p2": q(2), "median": q(50), "p98": q(98)}


def ks_hist(ha, hb):
    na, nb = ha.sum(), hb.sum()
    if na == 0 or nb == 0:
        return np.nan, np.nan, int(na), int(nb)
    D = float(np.abs(np.cumsum(ha) / na - np.cumsum(hb) / nb).max())
    p = float(kstwobign.sf(D * np.sqrt(na * nb / (na + nb))))
    return D, p, int(na), int(nb)


def med_range(s, pct=False):
    s = s.dropna()
    if not len(s):
        return ""
    f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.1f}")
    return f"{f(s.median())} ({f(s.min())}-{f(s.max())})"


# ---------------------------------------------------------------- main
def main(ann_root, mask_root, out):
    df = pd.read_csv(os.path.join(out, "per_image.csv"))
    cp = pd.read_csv(os.path.join(out, "class_pixels.csv"))
    H = load_hists(out)
    sel = lambda g: df[df.survey.isin(GROUPS[g])]
    res = {}

    # 1. inventory
    inv = []
    for g in GROUPS:
        d = sel(g)
        inv.append({
            "group": g, "surveys": "+".join(GROUPS[g]), "images": len(d),
            "width_px": f"{d.w.min()}-{d.w.max()} (median {int(d.w.median())})",
            "height_px": f"{d.h.min()}-{d.h.max()} (median {int(d.h.median())})",
            "megapixels": round(d.px.sum() / 1e6, 2),
            "modes": json.dumps(d["mode"].value_counts().to_dict()),
            "gsd": "; ".join(f"{s}: {GSD.get(s, GSD_DEFAULT)}" for s in GROUPS[g]),
            "nodata_%px": round(100 * (d.nodata_frac * d.px).sum() / d.px.sum(), 2),
            "nodata_per_image_median(min-max)": med_range(d.nodata_frac, pct=True),
            "edge_nodata_%px": round(100 * (d.edge_nodata_frac * d.px).sum() / d.px.sum(), 2),
            "interior_black_%px": round(100 * (d.interior_black_frac * d.px).sum() / d.px.sum(), 2),
            "alpha0_%px": round(100 * (d.alpha0_frac * d.px).sum() / d.px.sum(), 2),
            "images_nodata>50%": int((d.nodata_frac > 0.5).sum()),
            "annotated_px_on_nodata": int(d.annotated_on_nodata_px.sum()),
            "annotated_px_on_nodata_%": round(100 * d.annotated_on_nodata_px.sum() /
                                              max((d.seagrass_px + d.other_px).sum(), 1), 2),
        })
    inv = pd.DataFrame(inv)
    inv.to_csv(os.path.join(out, "inventory.csv"), index=False)

    # 2. pixel breakdown
    pb = []
    for g in GROUPS:
        d = sel(g)
        sgp, otp, igp = d.seagrass_px.sum(), d.other_px.sum(), d.ignore_px.sum()
        tot = sgp + otp + igp
        has_sg, has_ot = d.seagrass_px > 0, d.other_px > 0
        pb.append({
            "group": g, "images": len(d), "seagrass_px": int(sgp), "other_px": int(otp), "ignore_px": int(igp),
            "seagrass_%": round(100 * sgp / tot, 2), "other_%": round(100 * otp / tot, 2),
            "ignore_%": round(100 * igp / tot, 2),
            "seagrass_%_of_annotated": round(100 * sgp / max(sgp + otp, 1), 1),
            "annotated_%_of_valid": round(100 * ((1 - d.ignore_px / d.px) * d.px).sum() /
                                          ((1 - d.nodata_frac) * d.px).sum(), 1),
            "per_image_sg_%_of_annotated_median(min-max)": med_range(d.sg_of_annotated, pct=True),
            "per_image_sg_%_of_annotated_median(min-max)|images_with_sg":
                med_range(d.sg_of_annotated[has_sg], pct=True),
            "per_image_sg_%_of_image_median(min-max)": med_range(d.sg_of_image, pct=True),
            "per_image_annotated_%_median(min-max)": med_range(1 - d.ignore_px / d.px, pct=True),
            "images_with_seagrass": int(has_sg.sum()),
            "images_seagrass_and_other": int((has_sg & has_ot).sum()),
            "images_seagrass_no_other": int((has_sg & ~has_ot).sum()),
            "images_other_no_seagrass": int((~has_sg & has_ot).sum()),
            "seagrass_no_other_files": " ".join(d.file[has_sg & ~has_ot].str.extract(r"(hsi_\d+)$")[0]),
        })
    pb = pd.DataFrame(pb)
    pb.to_csv(os.path.join(out, "pixel_breakdown.csv"), index=False)
    df[["survey", "file", "w", "h", "seagrass_px", "other_px", "ignore_px", "sg_of_annotated", "sg_of_image",
        "nodata_frac"]].to_csv(os.path.join(out, "per_image_pixels.csv"), index=False)

    # 3. other by original class
    oc = []
    for g in GROUPS:
        c = cp[cp.survey.isin(GROUPS[g])]
        tot = c.px.sum()
        if not tot:
            continue
        for cls, cc in c.groupby("class"):
            oc.append({"group": g, "class": cls, "px": int(cc.px.sum()), "%_of_other": round(100 * cc.px.sum() / tot, 2),
                       "px_valid": int(cc.px_valid.sum()), "images": cc.file.nunique()})
    oc = pd.DataFrame(oc).sort_values(["group", "px"], ascending=[True, False])
    oc["group"] = pd.Categorical(oc.group, list(GROUPS))
    oc = oc.sort_values(["group", "px"], ascending=[True, False])
    oc.to_csv(os.path.join(out, "other_classes.csv"), index=False)

    # 4. RGB statistics per class (exact, from histograms) + per-image brightness/sharpness
    rs = []
    for g in GROUPS:
        for sub in ["valid", "seagrass", "other"]:
            h = ghist(H, g, sub)
            for ci, c in enumerate(CH):
                rs.append({"group": g, "subset": sub, "channel": c, **hstats(h[ci])})
    rs = pd.DataFrame(rs)
    rs.to_csv(os.path.join(out, "rgb_class_stats.csv"), index=False)
    # also per original class (classes >= 1% of "other" in a group)
    rcs = []
    for g in GROUPS:
        for cls in oc[(oc.group == g) & (oc["%_of_other"] >= 1)]["class"]:
            h = ghist(H, g, f"cls:{cls}")
            for ci, c in enumerate(CH):
                rcs.append({"group": g, "class": cls, "channel": c, **hstats(h[ci])})
    pd.DataFrame(rcs).to_csv(os.path.join(out, "rgb_original_class_stats.csv"), index=False)

    ims = []
    for g in GROUPS:
        d = sel(g)
        r = {"group": g, "images": len(d)}
        for v in ["bright", "sharp", "valid_R_mean", "valid_G_mean", "valid_B_mean"]:
            r[f"{v}_median"] = d[v].median()
            r[f"{v}_p25"] = d[v].quantile(.25)
            r[f"{v}_p75"] = d[v].quantile(.75)
            r[f"{v}_min"] = d[v].min()
            r[f"{v}_max"] = d[v].max()
        r["bright_sd_between_images"] = d.bright.std()
        ims.append(r)
    ims = pd.DataFrame(ims)
    ims.to_csv(os.path.join(out, "image_stats.csv"), index=False)

    # 5. KS
    kp = []
    for a, b in PAIRS:
        for sub in ["valid", "seagrass", "other"]:
            ha, hb = ghist(H, a, sub), ghist(H, b, sub)
            for ci, c in enumerate(CH):
                D, p, na, nb = ks_hist(ha[ci], hb[ci])
                kp.append({"comparison": f"{a} vs {b}", "subset": sub, "channel": c, "D": D, "p_asymptotic": p,
                           "n_a": na, "n_b": nb,
                           "median_a": hstats(ha[ci])["median"], "median_b": hstats(hb[ci])["median"]})
    kp = pd.DataFrame(kp)
    kp.to_csv(os.path.join(out, "ks_pixel_level.csv"), index=False)

    ki = []
    img_vars = ["bright", "sharp", "valid_R_mean", "valid_G_mean", "valid_B_mean", "seagrass_L_mean",
                "other_L_mean", "sg_of_annotated", "nodata_frac"]
    for a, b in PAIRS:
        A, B = sel(a), sel(b)
        for v in img_vars:
            x, y = A[v].dropna(), B[v].dropna()
            if len(x) >= 2 and len(y) >= 2:
                r = ks_2samp(x, y)
                ki.append({"comparison": f"{a} vs {b}", "var": v, "D": r.statistic, "p": r.pvalue,
                           "n_a": len(x), "n_b": len(y), "median_a": x.median(), "median_b": y.median()})
    ki = pd.DataFrame(ki)
    ki.to_csv(os.path.join(out, "ks_image_level.csv"), index=False)

    sep = []
    for g in SG_GROUPS:
        hs = ghist(H, g, "seagrass")
        targets = [("other (all)", ghist(H, g, "other"))]
        for cls in oc[(oc.group == g) & (oc["%_of_other"] >= 5)]["class"]:
            targets.append((cls, ghist(H, g, f"cls:{cls}")))
        for tname, ht in targets:
            for ci, c in enumerate(CH):
                D, p, na, nb = ks_hist(hs[ci], ht[ci])
                sep.append({"group": g, "seagrass_vs": tname, "channel": c, "D": D, "n_seagrass": na, "n_other": nb,
                            "median_seagrass": hstats(hs[ci])["median"], "median_other": hstats(ht[ci])["median"],
                            "seagrass_darker": hstats(hs[ci])["median"] < hstats(ht[ci])["median"]})
    sep = pd.DataFrame(sep)
    sep.to_csv(os.path.join(out, "separability.csv"), index=False)

    # 7. stretch diagnostics
    st = []
    for s in GROUPS:
        if len(GROUPS[s]) > 1:
            continue
        d = sel(s)
        r = {"survey": s, "images": len(d)}
        for c in "RGB":
            r[f"{c}_p2_median"] = d[f"valid_{c}_p2"].median()
            r[f"{c}_p98_median"] = d[f"valid_{c}_p98"].median()
            r[f"{c}_sat255_%_median"] = 100 * d[f"sat255_{c}"].median()
            r[f"{c}_zero_%_median"] = 100 * d[f"zero_{c}"].median()
            r[f"{c}_mean_sd_between_images"] = d[f"valid_{c}_mean"].std()
        r["images_p98_eq_255_all_channels"] = int(((d.valid_R_p98 >= 254) & (d.valid_G_p98 >= 254) &
                                                   (d.valid_B_p98 >= 254)).sum())
        w = d[d.seagrass_px > 0]
        if len(w) >= 4:
            rho = spearmanr(w.sg_of_image, w.seagrass_L_mean)
            r["spearman_sg_share_vs_seagrass_L"] = rho.correlation
            r["spearman_p"] = rho.pvalue
            rho2 = spearmanr(w.sg_of_image, w.other_L_mean, nan_policy="omit")
            r["spearman_sg_share_vs_other_L"] = rho2.correlation
        st.append(r)
    st = pd.DataFrame(st)
    # pooled across all seagrass images
    w = df[df.seagrass_px > 0]
    pooled = spearmanr(w.sg_of_image, w.seagrass_L_mean)
    pooled_b = spearmanr(w.valid_L_mean, w.seagrass_L_mean)
    st.to_csv(os.path.join(out, "stretch.csv"), index=False)

    # figures
    plot_hist(H, out)
    plot_stretch(df, out)
    for s in [g for g in GROUPS if len(GROUPS[g]) == 1]:
        plot_chips(df, s, ann_root, mask_root, out)

    res = {"inventory": inv.to_dict("records"), "pixel_breakdown": pb.to_dict("records"),
           "stretch_pooled": {"spearman_sg_share_vs_seagrass_L": pooled.correlation, "p": pooled.pvalue,
                              "spearman_image_L_vs_seagrass_L": pooled_b.correlation, "p_b": pooled_b.pvalue,
                              "n_images": len(w)}}
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print("done")


# ---------------------------------------------------------------- figures
def plot_hist(H, out):
    groups = ["OLB21", "OLB23", "JUV22", "SAN21", "KON23", "train", "test"]
    fig, axes = plt.subplots(len(groups), 4, figsize=(17, 2.6 * len(groups)), sharex=True)
    for i, g in enumerate(groups):
        for j, c in enumerate(CH):
            ax = axes[i, j]
            for sub, col in [("valid", "grey"), ("seagrass", "tab:green"), ("other", "tab:orange")]:
                h = ghist(H, g, sub)[j].astype(float)
                if h.sum():
                    ax.plot(np.arange(256), h / h.sum(), color=col, label=sub, lw=1.2)
            ax.set_title(f"{g} {c}", fontsize=9)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Pixel histograms per group (density; valid = all non-black pixels)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "histograms_groups.png"), dpi=80)
    plt.close(fig)


def plot_stretch(df, out):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    surveys = list(SURVEY_NAME)
    cols = plt.cm.tab10(np.arange(len(surveys)))
    for s, col in zip(surveys, cols):
        d = df[df.survey == s]
        for k, c in enumerate("RGB"):
            axes[0].scatter(d[f"valid_{c}_p2"] + k * 0.3, d[f"valid_{c}_p98"], s=10, color=col,
                            marker="o^s"[k], label=s if k == 0 else None)
        axes[1].scatter(d.bright, d.sharp, s=12, color=col, label=s)
        w = d[d.seagrass_px > 0]
        if len(w):
            axes[2].scatter(100 * w.sg_of_image, w.seagrass_L_mean, s=18, color=col, label=s)
    axes[0].set(xlabel="per-image p2 (o R, ^ G, s B)", ylabel="per-image p98", title="Per-channel stretch end points")
    axes[1].set(xlabel="brightness (mean of R,G,B over valid px)", ylabel="sharpness (mean |dx|)",
                title="Brightness vs sharpness per image")
    axes[2].set(xlabel="seagrass % of image", ylabel="seagrass mean L", title="Seagrass brightness vs seagrass share")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "stretch_diagnostics.png"), dpi=80)
    plt.close(fig)


def find_file(root, stem, must, exts):
    for dp, _, fs in os.walk(root):
        if must in dp:
            for e in exts:
                if stem + e in fs:
                    return os.path.join(dp, stem + e)


def plot_chips(df, s, ann_root, mask_root, out, n=6):
    ann_root, mask_root = long_path(ann_root), long_path(mask_root)
    d = df[df.survey == s]
    if (d.seagrass_px > 0).any():
        pool = d[d.seagrass_px > 0].sort_values("sg_of_image")
        key = "sg_of_image"
    else:
        pool = d.assign(oth=d.other_px / d.px).sort_values("oth")
        key = "oth"
    pick = pool.iloc[np.unique(np.linspace(0, len(pool) - 1, min(n, len(pool))).astype(int))]
    fig, axes = plt.subplots(3, len(pick), figsize=(2.6 * len(pick), 12), squeeze=False)
    for k, (_, r) in enumerate(pick.iterrows()):
        img = np.array(Image.open(find_file(ann_root, r.file, "rgb_images", [".png", ".tiff"])).convert("RGB"))
        lab = np.array(Image.open(find_file(mask_root, r.file, "", [".png"])))
        nod = (img == 0).all(2)
        m = np.full(img.shape, 70, np.uint8)
        m[lab == 1] = (40, 200, 70)
        m[lab == 0] = (230, 140, 30)
        m[nod] = 0
        ov = img.astype(float) * 0.55
        ov[lab == 1] = ov[lab == 1] * 0.35 + np.array([40, 230, 70]) * 0.65
        ov[lab == 0] = ov[lab == 0] * 0.5 + np.array([230, 140, 30]) * 0.5
        for ax, im in zip(axes[:, k], [img, m, ov.astype(np.uint8)]):
            ax.imshow(im, interpolation="nearest")
            ax.axis("off")
        axes[0, k].set_title(f"{r.file[-7:]} {r.w}x{r.h}\nsg {100 * r.sg_of_image:.1f}% oth "
                             f"{100 * r.other_px / r.px:.1f}% nd {100 * r.nodata_frac:.0f}%", fontsize=8)
    fig.suptitle(f"{SURVEY_NAME[s]}: image as shipped / mask (green seagrass, orange other, grey ignore, "
                 f"black no-data) / overlay", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"chips_{s}.png"), dpi=70)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:4])
