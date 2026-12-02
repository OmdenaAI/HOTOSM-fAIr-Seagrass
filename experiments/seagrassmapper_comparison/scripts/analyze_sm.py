"""Per-group distribution analysis of CoastalEcology/SeagrassMapper.

Groups: source train / val / test (+ source sub-groups by filename prefix), target horsens / skive_fjord / lovns_b / all_sites.
Outputs: per-chip CSV, per-group summary JSON, KS tables, sample chip grids.
"""
import json, re, sys, os, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from scipy.stats import ks_2samp

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
PIX_SAMPLE = 4096  # pixels sampled per chip for pixel-level KS

groups = {
    "src_train": ROOT/"source_data/images/train",
    "src_val": ROOT/"source_data/images/val",
    "src_test": ROOT/"source_data/images/test",
    "tgt_horsens": ROOT/"target_data/horsens/images",
    "tgt_skive": ROOT/"target_data/skive_fjord/images",
    "tgt_lovns": ROOT/"target_data/lovns_b/images",
    "tgt_all_sites": ROOT/"target_data/all_sites/images",
}

def mask_path(img):
    return Path(str(img).replace(os.sep+"images"+os.sep, os.sep+"masks"+os.sep).replace("/images/", "/masks/"))

def fam(stem):
    if stem.startswith("htr"): return "S1_horsens_htr"
    if re.fullmatch(r"\d+_\d+", stem): return "S1_horsens_num"
    if stem.startswith("m_reproj"): return "S3_nissum"
    if re.fullmatch(r"\d+m_Clip\d+", stem): return "S4_nykobing_mors"
    if stem.startswith("_south_"): return "SX_south"
    if stem.startswith("ns_south"): return "SX_ns_south"
    if re.fullmatch(r"\d+", stem): return "S2_lovns_or_test"
    return "other"
rows = []
pix = defaultdict(lambda: {"all": [], "pos": [], "neg": []})  # group -> rgb pixel samples
hashes = defaultdict(list)
for g, d in groups.items():
    files = sorted(d.glob("*"))
    for f in files:
        im = Image.open(f); mode = im.mode; size = im.size
        a = np.asarray(im.convert("RGB")) if mode not in ("RGB",) else np.asarray(im)
        mp = mask_path(f)
        m_im = Image.open(mp) if mp.exists() else None
        m = np.asarray(m_im) if m_im is not None else None
        if m is not None and m.ndim == 3: m = m[..., 0]
        mvals = np.unique(m) if m is not None else []
        pos = (m > 0) if m is not None else np.zeros(a.shape[:2], bool)
        black = (a.sum(-1) == 0)
        stem = f.stem
        prefix = fam(stem) if g.startswith("src") else g
        h = hashlib.md5(a.tobytes()).hexdigest()
        hashes[h].append(f"{g}/{f.name}")
        r = dict(group=g, file=f.name, prefix=prefix, mode=mode, w=size[0], h=size[1],
                 mask_mode=m_im.mode if m_im is not None else None,
                 mask_vals=",".join(map(str, mvals[:6])), has_mask=m is not None,
                 pos_frac=float(pos.mean()), black_frac=float(black.mean()))
        for ci, c in enumerate("RGB"):
            ch = a[..., ci].astype(np.float64)
            r[f"{c}_mean"] = ch.mean(); r[f"{c}_std"] = ch.std()
            mx, mn = ch.max(), ch.min()
            r[f"{c}_contrast"] = (mx - mn) / (mx + mn) if mx + mn > 0 else 0.0
            r[f"{c}_mean_pos"] = ch[pos].mean() if pos.any() else np.nan
            r[f"{c}_mean_neg"] = ch[~pos].mean() if (~pos).any() else np.nan
        gray = a.astype(np.float64).mean(-1)
        r["bright"] = gray.mean()
        r["gx_sharp"] = float(np.abs(np.diff(gray, axis=1)).mean())  # texture/sharpness proxy
        rows.append(r)
        flat = a.reshape(-1, 3); pf = pos.reshape(-1)
        keys = [g] + ([ "fam:"+prefix ] if g in ("src_train","src_val") else [])
        idx = rng.choice(flat.shape[0], PIX_SAMPLE, replace=False)
        for k in keys:
            pix[k]["all"].append(flat[idx])
            if pf.any():
                pi = np.flatnonzero(pf); pix[k]["pos"].append(flat[rng.choice(pi, min(1024, len(pi)), replace=False)])
            if (~pf).any():
                ni = np.flatnonzero(~pf); pix[k]["neg"].append(flat[rng.choice(ni, min(1024, len(ni)), replace=False)])
    print(g, len(files), flush=True)

import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(OUT/"per_chip.csv", index=False)
fdf = df[df.group.isin(["src_train","src_val"])].copy(); fdf["group"] = "fam:" + fdf.prefix
FAMS = sorted(fdf.group.unique())
df = pd.concat([df, fdf], ignore_index=True)
P = {g: {k: (np.concatenate(v) if v else np.zeros((0, 3))) for k, v in d.items()} for g, d in pix.items()}

# ---------- summary per group
summ = {}
for g, sub in df.groupby("group", sort=False):
    pf = sub.pos_frac
    s = dict(n=len(sub), sizes=dict(Counter(zip(sub.w, sub.h)).most_common(3)).__repr__(),
             modes=dict(Counter(sub["mode"])), mask_modes=dict(Counter(sub.mask_mode.astype(str))),
             mask_vals=dict(Counter(sub.mask_vals)), missing_masks=int((~sub.has_mask).sum()),
             pixel_pos_pct=float(pf.mean() * 100),
             chip_pos_frac=dict(mean=pf.mean(), std=pf.std(), min=pf.min(), p25=pf.quantile(.25), median=pf.median(),
                                p75=pf.quantile(.75), max=pf.max()),
             bins={"0 (empty)": int((pf == 0).sum()), "(0,1%]": int(((pf > 0) & (pf <= .01)).sum()),
                   "(1,10%]": int(((pf > .01) & (pf <= .1)).sum()), "(10,50%]": int(((pf > .1) & (pf <= .5)).sum()),
                   "(50,90%]": int(((pf > .5) & (pf <= .9)).sum()), "(90,<100%)": int(((pf > .9) & (pf < 1)).sum()),
                   "100% full": int((pf == 1).sum())},
             black_chips=int((sub.black_frac > 0).sum()), black_pix_pct=float(sub.black_frac.mean() * 100),
             prefixes=dict(Counter(sub.prefix).most_common(40)), n_prefixes=sub.prefix.nunique())
    for c in "RGB":
        s[f"{c}"] = dict(mean=sub[f"{c}_mean"].mean(), std_within=sub[f"{c}_std"].mean(),
                         mean_seagrass=np.nanmean(sub[f"{c}_mean_pos"]), mean_bg=np.nanmean(sub[f"{c}_mean_neg"]),
                         contrast_med=sub[f"{c}_contrast"].median())
        allp = P[g]["all"][:, "RGB".index(c)]
        s[f"{c}_pixel"] = dict(p1=float(np.percentile(allp, 1)), p50=float(np.median(allp)), p99=float(np.percentile(allp, 99)))
    s["bright_mean"] = sub.bright.mean(); s["sharp_mean"] = sub.gx_sharp.mean()
    # pixel class separability within group: KS between seagrass & bg pixels per channel
    s["ks_pos_vs_neg"] = {c: (float(ks_2samp(P[g]["pos"][:, i], P[g]["neg"][:, i]).statistic) if len(P[g]["pos"]) and len(P[g]["neg"]) else None) for i, c in enumerate("RGB")}
    summ[g] = s

# ---------- KS between groups
G = list(groups) + FAMS
def ks_tab(fn):
    t = pd.DataFrame(index=G, columns=G, dtype=float)
    for a in G:
        for b in G:
            t.loc[a, b] = fn(a, b)
    return t
ks = {}
ks["chip_pos_frac"] = ks_tab(lambda a, b: ks_2samp(df[df.group == a].pos_frac, df[df.group == b].pos_frac).statistic)
for feat in ["bright", "gx_sharp", "R_contrast", "G_contrast", "B_contrast"]:
    ks[f"chip_{feat}"] = ks_tab(lambda a, b, f=feat: ks_2samp(df[df.group == a][f], df[df.group == b][f]).statistic)
for i, c in enumerate("RGB"):
    ks[f"pixel_{c}"] = ks_tab(lambda a, b, i=i: ks_2samp(P[a]["all"][:, i], P[b]["all"][:, i]).statistic)
    ks[f"pixel_{c}_seagrass"] = ks_tab(lambda a, b, i=i: ks_2samp(P[a]["pos"][:, i], P[b]["pos"][:, i]).statistic)
# p-values for key pairs
pairs = [("src_train", "src_val"), ("src_train", "src_test"), ("src_val", "src_test"),
         ("src_train", "tgt_horsens"), ("src_train", "tgt_skive"), ("src_train", "tgt_lovns"), ("src_train", "tgt_all_sites"),
         ("tgt_horsens", "tgt_skive"), ("tgt_horsens", "tgt_lovns"), ("tgt_skive", "tgt_lovns"), ("src_test", "tgt_horsens")]
pv = []
for a, b in pairs:
    row = dict(a=a, b=b)
    for feat in ["pos_frac", "bright", "R_contrast"]:
        r = ks_2samp(df[df.group == a][feat], df[df.group == b][feat]); row[f"{feat}_D"] = r.statistic; row[f"{feat}_p"] = r.pvalue
    for i, c in enumerate("RGB"):
        r = ks_2samp(P[a]["all"][:, i], P[b]["all"][:, i]); row[f"pix{c}_D"] = r.statistic
    pv.append(row)
for f in FAMS:
    pairs.append((f, "tgt_all_sites"))
for i, a in enumerate(FAMS):
    for b in FAMS[i+1:]: pairs.append((a, b))
pv = []
for a, b in pairs:
    row = dict(a=a, b=b)
    for feat in ["pos_frac", "bright", "R_contrast"]:
        r = ks_2samp(df[df.group == a][feat], df[df.group == b][feat]); row[f"{feat}_D"] = r.statistic; row[f"{feat}_p"] = r.pvalue
    for i, c in enumerate("RGB"):
        r = ks_2samp(P[a]["all"][:, i], P[b]["all"][:, i]); row[f"pix{c}_D"] = r.statistic
    pv.append(row)
pv = pd.DataFrame(pv); pv.to_csv(OUT/"ks_pairs.csv", index=False)
with open(OUT/"ks_matrices.txt", "w") as fh:
    for k, t in ks.items():
        fh.write(f"\n== KS D: {k}\n{t.round(3).to_string()}\n")

# ---------- duplicates / overlaps
dups = {h: v for h, v in hashes.items() if len(v) > 1}
cross = Counter()
for v in dups.values():
    gs = tuple(sorted(set(x.split("/")[0] for x in v)))
    cross[gs] += 1
summ["_duplicates"] = {"dup_groups": len(dups), "by_group_combo": {"|".join(k): n for k, n in cross.items()},
                      "examples": list(dups.values())[:8]}
def parent(fn):
    st = Path(fn).stem; m = re.fullmatch(r"(htr)?(\d+)_(\d)", st)
    return (m.group(1) or "") + m.group(2) if m else None
tp = set(filter(None, map(parent, df[df.group=="src_train"].file))); vp = set(filter(None, map(parent, df[df.group=="src_val"].file)))
summ["_parent_leak"] = {"train_parents": len(tp), "val_parents": len(vp), "shared": len(tp & vp)}
json.dump(summ, open(OUT/"summary.json", "w"), indent=1, default=float)

# ---------- chip grids
fam_dirs = {}
for f in FAMS: fam_dirs[f] = None
for g, d in list(groups.items()) + list(fam_dirs.items()):
    sub = df[df.group == g].sort_values("pos_frac")
    if d is None:
        sub = sub.assign(_d=[groups["src_train"] if (groups["src_train"]/x).exists() else groups["src_val"] for x in sub.file])
    picks = sub.iloc[np.linspace(0, len(sub) - 1, min(8, len(sub))).astype(int)]
    tiles = []
    for _, r in picks.iterrows():
        dd = r._d if d is None else d
        img = Image.open(dd/r.file).convert("RGB").resize((192, 192))
        m = np.asarray(Image.open(mask_path(dd/r.file)))
        if m.ndim == 3: m = m[..., 0]
        mm = Image.fromarray(((m > 0) * 255).astype(np.uint8)).resize((192, 192), Image.NEAREST).convert("RGB")
        ov = np.asarray(img).copy(); mk = np.asarray(mm)[..., 0] > 0
        ov[mk] = (0.5 * ov[mk] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        col = np.concatenate([np.asarray(img), np.asarray(mm), ov], 0)
        tiles.append(np.pad(col, ((0, 0), (2, 2), (0, 0)), constant_values=255))
    Image.fromarray(np.concatenate(tiles, 1)).save(OUT/f"chips_{g.replace(':','_')}.png")
print("done")
