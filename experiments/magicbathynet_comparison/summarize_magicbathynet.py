"""Stage 2: summaries, KS statistics, leakage checks and chip montages from analyze_magicbathynet.py output.

Usage:
    python -I summarize_magicbathynet.py <dataset_root> <out_dir>
"""

import hashlib
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, spearmanr

AREA_DIR = {"AN": "agia_napa", "PL": "puck_lagoon"}
MODS = ["aerial", "spot6", "s2"]
CLASSES = {"AN": ["seagrass", "rock", "macroalgae", "sand"], "PL": ["seagrass", "sand"]}
CHIP_M = 180.0
BINS = [-1e-9, 0.01, 0.10, 0.50, 0.90, 0.999999, 1.0]
BIN_LABELS = ["0-1%", "1-10%", "10-50%", "50-90%", "90-<100%", "100%"]


def ks(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, len(a), len(b)
    r = ks_2samp(a, b)
    return r.statistic, r.pvalue, len(a), len(b)


def load_pix(out):
    z = np.load(out / "pixel_samples.npz")
    pix = defaultdict(dict)
    for k in z.files:
        g, v = k.split("::")
        pix[g][v] = z[k]
    return pix


def main(root, out):
    root, out = Path(root), Path(out)
    df = pd.read_csv(out / "per_chip.csv")
    for c in ["cls_seagrass", "cls_rock", "cls_macroalgae", "cls_sand", "cls_undefined", "cls_off_palette"]:
        if c not in df:
            df[c] = np.nan
    ann = df["annotated_frac"]
    df["sg_of_annotated"] = np.where(ann > 0, df["cls_seagrass"] / ann, np.nan)
    df["labelled"] = ann > 0
    res = {}

    # ---------- 1. inventory ----------
    inv = []
    for (a, m), g in df.groupby(["area", "mod"], sort=False):
        inv.append({
            "area": a, "mod": m, "images": len(g), "has_gts_file": int(g.has_gts.sum()),
            "gts_labelled(>0 annotated px)": int(g.labelled.sum()),
            "in_pc_split": int((g.split_pc != "none").sum()),
            "pc_train": int((g.split_pc == "train").sum()), "pc_test": int((g.split_pc == "test").sum()),
            "labelled_not_in_split": int((g.labelled & (g.split_pc == "none")).sum()),
            "in_split_but_unlabelled": int((~g.labelled & (g.split_pc != "none")).sum()),
            "has_depth_file": int(g.has_depth.sum()),
            "depth_with_valid_px": int((g.depth_valid_frac > 0).sum()),
            "ba_train": int((g.split_ba == "train").sum()), "ba_test": int((g.split_ba == "test").sum()),
            "img_all_zero": int((g.img_nodata_frac == 1).sum()),
            "img_partly_zero(>1%)": int(((g.img_nodata_frac > 0.01) & (g.img_nodata_frac < 1)).sum()),
            "size_px": f"{int(g.img_w.iloc[0])}x{int(g.img_h.iloc[0])}", "res_m": round(g.img_res.iloc[0], 3),
            "dtype": g.img_dtype.iloc[0], "crs": g.img_crs.iloc[0],
        })
    inv = pd.DataFrame(inv)
    inv.to_csv(out / "inventory.csv", index=False)

    # ---------- 2. class distribution by group (labelled chips only) ----------
    lab = df[df.labelled].copy()
    lab["grp"] = lab.area + "_" + lab["mod"] + "_" + lab.split_pc
    cls_rows = []
    for keys, g in list(lab.groupby(["area", "mod", "split_pc"], sort=False)) + \
            [((a, m, "all"), g) for (a, m), g in lab.groupby(["area", "mod"], sort=False)]:
        a, m, s = keys
        npx = (g.img_w * g.img_h)
        tot = npx.sum()
        row = {"area": a, "mod": m, "split": s, "chips": len(g)}
        for c in ["seagrass", "rock", "macroalgae", "sand", "undefined", "off_palette"]:
            if c in CLASSES[a] or c in ("undefined", "off_palette"):
                row[f"{c}_%px"] = 100 * (g[f"cls_{c}"] * npx).sum() / tot
        ap = (g.annotated_frac * npx).sum()
        for c in CLASSES[a]:
            row[f"{c}_%annot"] = 100 * (g[f"cls_{c}"] * npx).sum() / ap
        row["annotated_%px"] = 100 * ap / tot
        sg = g.sg_of_annotated
        row["no_seagrass_chips"] = int((sg == 0).sum())
        row["median_chip_sg_%annot"] = 100 * sg.median()
        row["mean_chip_sg_%annot"] = 100 * sg.mean()
        cnt = pd.cut(sg, BINS, labels=BIN_LABELS).value_counts().reindex(BIN_LABELS).fillna(0).astype(int)
        row.update({f"bin_{k}": v for k, v in cnt.items()})
        row["chips_with_k_classes"] = json.dumps(
            g[[f"cls_{c}" for c in CLASSES[a]]].gt(0).sum(1).value_counts().sort_index().to_dict())
        cls_rows.append(row)
    cls = pd.DataFrame(cls_rows).sort_values(["area", "mod", "split"])
    cls.to_csv(out / "class_distribution.csv", index=False)

    # ---------- 3. image + depth stats per group ----------
    def grp_stats(g):
        r = {"chips": len(g)}
        for c in "RGB":
            r[f"{c}_mean"] = g[f"{c}_mean"].mean()
            r[f"{c}_std(in-chip)"] = g[f"{c}_std"].mean()
        r["bright"] = g.bright.mean()
        r["bright_sd(between-chip)"] = g.bright.std()
        r["sharp"] = g.gx_sharp.mean()
        r["nodata_%"] = 100 * g.img_nodata_frac.mean()
        d = g[g.depth_valid_frac > 0]
        r["depth_chips"] = len(d)
        if len(d):
            r["depth_valid_%"] = 100 * d.depth_valid_frac.mean()
            r["depth_min"] = d.depth_min.min()
            r["depth_p50_of_chip_means"] = d.depth_mean.median()
            r["depth_max"] = d.depth_max.max()
            r["depth_chip_std"] = d.depth_std.mean()
            r["depth_pos_%"] = 100 * d.depth_pos_frac.mean()
        return pd.Series(r)

    st_rows = []
    for split_col, tag in [("split_pc", "pixel_class"), ("split_ba", "bathymetry")]:
        for (a, m, s), g in df.groupby(["area", "mod", split_col], sort=False):
            st_rows.append({"task_split": tag, "area": a, "mod": m, "split": s, **grp_stats(g).to_dict()})
    for (a, m), g in df.groupby(["area", "mod"], sort=False):
        st_rows.append({"task_split": "all", "area": a, "mod": m, "split": "all", **grp_stats(g).to_dict()})
    stats = pd.DataFrame(st_rows).sort_values(["task_split", "area", "mod", "split"])
    stats.to_csv(out / "group_stats.csv", index=False)

    # ---------- 4. KS: chip level ----------
    chip_vars = ["sg_of_annotated", "annotated_frac", "bright", "R_mean", "G_mean", "B_mean", "gx_sharp",
                 "depth_mean", "depth_std"]
    ks_rows = []

    def add(kind, an, bn, A, B):
        for v in chip_vars:
            D, p, na, nb = ks(A[v], B[v])
            if np.isfinite(D):
                ks_rows.append({"comparison": kind, "a": an, "b": bn, "var": v, "D": D, "p": p, "n_a": na, "n_b": nb})

    for (a, m), g in df.groupby(["area", "mod"], sort=False):
        nm = f"{a}_{m}"
        add("pc train vs test", nm + "_train", nm + "_test", g[g.split_pc == "train"], g[g.split_pc == "test"])
        add("ba train vs test", nm + "_train", nm + "_test", g[g.split_ba == "train"], g[g.split_ba == "test"])
        add("pc labelled vs unlabelled pool", nm + "_labelled", nm + "_unlabelled",
            g[g.split_pc != "none"], g[g.split_pc == "none"])
    for m in MODS:
        add("AN vs PL (all chips)", f"AN_{m}", f"PL_{m}", df[(df.area == "AN") & (df["mod"] == m)],
            df[(df.area == "PL") & (df["mod"] == m)])
        add("AN vs PL (pc train)", f"AN_{m}_train", f"PL_{m}_train",
            df[(df.area == "AN") & (df["mod"] == m) & (df.split_pc == "train")],
            df[(df.area == "PL") & (df["mod"] == m) & (df.split_pc == "train")])
    ksc = pd.DataFrame(ks_rows)
    ksc.to_csv(out / "ks_chip_level.csv", index=False)

    # ---------- 5. KS: pixel level ----------
    pix = load_pix(out)
    pk = []

    def padd(kind, an, bn):
        if an not in pix or bn not in pix:
            return
        for v in ["R", "G", "B", "depth"]:
            if v in pix[an] and v in pix[bn]:
                D, p, na, nb = ks(pix[an][v], pix[bn][v])
                pk.append({"comparison": kind, "a": an, "b": bn, "var": v, "D": D, "p": p, "n_a": na, "n_b": nb})

    for a in AREA_DIR:
        for m in MODS:
            g = f"{a}_{m}"
            padd("train vs test (pc)", f"{g}|train", f"{g}|test")
            padd("labelled pool vs unlabelled", f"{g}|train", f"{g}|none")
            cl = CLASSES[a]
            for c1, c2 in combinations(cl, 2):
                padd(f"class vs class ({a})", f"{g}|{c1}", f"{g}|{c2}")
    for m in MODS:
        padd("AN vs PL (all px)", f"AN_{m}", f"PL_{m}")
        padd("AN vs PL (seagrass px)", f"AN_{m}|seagrass", f"PL_{m}|seagrass")
        padd("AN vs PL (sand px)", f"AN_{m}|sand", f"PL_{m}|sand")
    ksp = pd.DataFrame(pk)
    ksp.to_csv(out / "ks_pixel_level.csv", index=False)

    # ---------- 6. spatial leakage / adjacency ----------
    leak = []
    df["cx"] = (df.img_left + df.img_right) / 2
    df["cy"] = (df.img_top + df.img_bottom) / 2
    for (a, m), g in df.groupby(["area", "mod"], sort=False):
        for col, tag in [("split_pc", "pixel_class"), ("split_ba", "bathymetry")]:
            tr, te = g[g[col] == "train"], g[g[col] == "test"]
            if not len(tr) or not len(te):
                continue
            tree = cKDTree(tr[["cx", "cy"]].values)
            d, _ = tree.query(te[["cx", "cy"]].values)
            # chips overlapping in footprint (centre distance < chip width) and touching (<= 1.5 chip widths incl. diagonal)
            leak.append({"area": a, "mod": m, "task": tag, "test_chips": len(te),
                         "test_overlapping_a_train_chip": int((d < CHIP_M * 0.999).sum()),
                         "test_touching_a_train_chip(edge/corner)": int((d <= CHIP_M * 1.42).sum()),
                         "median_dist_to_nearest_train_m": float(np.median(d)),
                         "max_dist_to_nearest_train_m": float(d.max())})
        # grid overlap among all chips
        tree = cKDTree(g[["cx", "cy"]].values)
        pairs = tree.query_pairs(CHIP_M * 0.999)
        leak.append({"area": a, "mod": m, "task": "all chips", "test_chips": len(g),
                     "test_overlapping_a_train_chip": len(pairs), "test_touching_a_train_chip(edge/corner)": np.nan,
                     "median_dist_to_nearest_train_m": float(np.median(tree.query(g[["cx", "cy"]].values, k=2)[0][:, 1])),
                     "max_dist_to_nearest_train_m": np.nan})
    leak = pd.DataFrame(leak)
    leak.to_csv(out / "spatial_leakage.csv", index=False)

    # ---------- 7. cross-modality consistency ----------
    xm = []
    for a in AREA_DIR:
        p = df[df.area == a].pivot_table(index="id", columns="mod",
                                         values=["sg_of_annotated", "cx", "cy", "annotated_frac"])
        for m1, m2 in combinations(MODS, 2):
            try:
                s1, s2 = p["sg_of_annotated"][m1], p["sg_of_annotated"][m2]
            except KeyError:
                continue
            ok = s1.notna() & s2.notna()
            off = np.hypot(p["cx"][m1] - p["cx"][m2], p["cy"][m1] - p["cy"][m2])
            xm.append({"area": a, "m1": m1, "m2": m2, "ids_both_labelled": int(ok.sum()),
                       "sg_spearman": spearmanr(s1[ok], s2[ok]).correlation if ok.sum() > 2 else np.nan,
                       "sg_mean_abs_diff_pp": 100 * (s1[ok] - s2[ok]).abs().mean() if ok.any() else np.nan,
                       "centre_offset_m_median": float(np.nanmedian(off)),
                       "centre_offset_m_max": float(np.nanmax(off))})
    xm = pd.DataFrame(xm)
    xm.to_csv(out / "cross_modality.csv", index=False)

    # ---------- 8. duplicates ----------
    dup = []
    for (a, m), g in df.groupby(["area", "mod"], sort=False):
        h = defaultdict(list)
        for cid in g.id:
            fp = root / AREA_DIR[a] / "img" / m / f"img_{cid}.tif"
            with rasterio.open(fp) as s:
                h[hashlib.md5(s.read().tobytes()).hexdigest()].append(int(cid))
        groups = [v for v in h.values() if len(v) > 1]
        nz = g[g.img_nodata_frac < 1]
        dup.append({"area": a, "mod": m, "dup_groups": len(groups), "chips_in_dup_groups": sum(map(len, groups)),
                    "largest_group": max(map(len, groups)) if groups else 0,
                    "all_zero_images": int((g.img_nodata_frac == 1).sum()),
                    "example": str(groups[0][:6]) if groups else ""})
    pd.DataFrame(dup).to_csv(out / "duplicates.csv", index=False)

    # ---------- 9. plots ----------
    plot_histograms(pix, out)
    plot_montages(df, root, out)
    plot_split_maps(df, out)

    res = {"inventory": inv.to_dict("records"), "class_distribution": cls.to_dict("records"),
           "spatial_leakage": leak.to_dict("records"), "cross_modality": xm.to_dict("records"),
           "duplicates": dup}
    json.dump(res, open(out / "summary.json", "w"), indent=2, default=str)

    # human-readable KS matrices (chip level, AN/PL x mod x split)
    with open(out / "ks_matrices.txt", "w") as f:
        df["grp"] = df.area + "_" + df["mod"] + "_" + df.split_pc
        groups = [g for g in sorted(df.grp.unique()) if not g.endswith("_none")]
        for v in ["sg_of_annotated", "bright", "depth_mean", "gx_sharp"]:
            M = pd.DataFrame(index=groups, columns=groups, dtype=float)
            for g1 in groups:
                for g2 in groups:
                    M.loc[g1, g2] = ks(df[df.grp == g1][v], df[df.grp == g2][v])[0]
            f.write(f"== KS D (chip level): {v}\n{M.round(3).to_string()}\n\n")
    print("done")


def plot_histograms(pix, out):
    fig, axes = plt.subplots(3, 4, figsize=(18, 11))
    for i, m in enumerate(MODS):
        for j, v in enumerate(["R", "G", "B", "depth"]):
            ax = axes[i, j]
            for a, col in [("AN", "tab:blue"), ("PL", "tab:orange")]:
                g = f"{a}_{m}"
                if g in pix and v in pix[g]:
                    x = pix[g][v]
                    ax.hist(x, bins=100, density=True, histtype="step", color=col, label=f"{a} all")
                if f"{g}|seagrass" in pix and v in pix[f"{g}|seagrass"]:
                    ax.hist(pix[f"{g}|seagrass"][v], bins=100, density=True, histtype="step", ls="--",
                            color=col, label=f"{a} seagrass")
            ax.set_title(f"{m} {v}")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "histograms_area_mod.png", dpi=90)
    plt.close(fig)


def stretch(img):
    img = img[:3].astype(float)
    out = np.zeros_like(img)
    for b in range(3):
        v = img[b][img[b] > 0]
        if v.size:
            lo, hi = np.percentile(v, [2, 98])
            out[b] = np.clip((img[b] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out.transpose(1, 2, 0)


def plot_montages(df, root, out, n=8):
    rng = np.random.default_rng(1)
    for a in AREA_DIR:
        for m in MODS:
            for s in ["train", "test"]:
                g = df[(df.area == a) & (df["mod"] == m) & (df.split_pc == s) & df.labelled]
                if not len(g):
                    continue
                g = g.sort_values("sg_of_annotated")
                pick = g.iloc[np.linspace(0, len(g) - 1, min(n, len(g))).astype(int)]
                fig, axes = plt.subplots(3, len(pick), figsize=(2.3 * len(pick), 7.2), squeeze=False)
                for k, (_, r) in enumerate(pick.iterrows()):
                    d = root / AREA_DIR[a]
                    with rasterio.open(d / "img" / m / f"img_{r.id}.tif") as f:
                        im = f.read()
                    with rasterio.open(d / "gts" / m / f"gts_{r.id}.tif") as f:
                        gt = f.read()[:3].transpose(1, 2, 0)
                    axes[0, k].imshow(stretch(im), interpolation="nearest")
                    axes[0, k].set_title(f"{r.id}\nsg {100 * r.sg_of_annotated:.0f}%", fontsize=8)
                    axes[1, k].imshow(gt, interpolation="nearest")
                    dp = d / "depth" / m / f"depth_{r.id}.tif"
                    if dp.exists():
                        with rasterio.open(dp) as f:
                            dd = f.read(1).astype(float)
                        dd[dd == 0] = np.nan
                        axes[2, k].imshow(dd, cmap="viridis_r", interpolation="nearest")
                        axes[2, k].set_title(f"{np.nanmin(dd) if np.isfinite(dd).any() else np.nan:.1f}"
                                             f"..{np.nanmax(dd) if np.isfinite(dd).any() else np.nan:.1f} m",
                                             fontsize=7)
                    for ax in axes[:, k]:
                        ax.axis("off")
                fig.suptitle(f"{a} {m} {s}: image / label (green seagrass, orange sand, blue rock, "
                             f"red macroalgae, black undefined) / depth", fontsize=9)
                fig.tight_layout()
                fig.savefig(out / f"chips_{a}_{m}_{s}.png", dpi=80)
                plt.close(fig)


def plot_split_maps(df, out):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for i, a in enumerate(AREA_DIR):
        for j, (col, tag) in enumerate([("split_pc", "pixel classification"), ("split_ba", "bathymetry")]):
            ax = axes[i, j]
            g = df[(df.area == a) & (df["mod"] == "s2")]
            for s, c, z in [("none", "lightgrey", 1), ("train", "tab:blue", 2), ("test", "tab:red", 3)]:
                h = g[g[col] == s]
                ax.scatter(h.cx, h.cy, s=6 if s == "none" else 12, c=c, label=f"{s} ({len(h)})", zorder=z,
                           marker="s")
            ax.set_aspect("equal")
            ax.set_title(f"{a} {tag} split (S2 chip centres)")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "split_maps.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
