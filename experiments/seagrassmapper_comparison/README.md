# SeagrassMapper vs fAIr z23: data distribution and comparison

This folder holds the distribution analysis of **SeagrassMapper** ([CoastalEcology/SeagrassMapper](https://huggingface.co/datasets/CoastalEcology/SeagrassMapper); Pawar et al. 2025, *Remote Sensing* 17:2518) and its comparison with **fAIr z23**, the Timor-Leste seagrass dataset.

The plan is to train on SeagrassMapper (drone data) first, then fine-tune on fAIr z23. The two datasets are not mixed in one training run.

**Decision: don't combine the datasets. Use the cleaned SeagrassMapper drone chips for pretraining, then fine-tune on fAIr z23, and keep the result only if it beats the fAIr-only baseline.** The aerial SeagrassMapper sites are not used.

**Result (section 5): SeagrassMapper pretraining is not adopted.** Fine-tuned on 100 fAIr z23 chips, it lowered test F1 on both subsets tried (−0.003 and −0.014; mean −0.009) and precision (mean −0.023) compared with the same model trained from ImageNet only.

Reasons:
- **The datasets differ too much to mix in one training set.** Pixel KS D is 0.54 / 0.28 / 0.76 (R/G/B), and 0.70–0.85 for seagrass pixels alone. The scale, habitat and class balance also differ (26% vs 60% seagrass).
- **The aerial sites don't overlap with fAIr at all** (D ≈ 1.0).
- **The drone chips are close enough to help as pretraining** once they're cleaned, rescaled to the z23 ground width and colour-augmented. Fine-tuning on fAIr then adapts the model to its domain.

**Main finding:** SeagrassMapper is mostly background (25.8% seagrass pixels, 51% empty chips), while fAIr z23 is mostly seagrass (60%, almost no empty chips). The two also differ strongly in colour, scale and habitat. Only the drone part of SeagrassMapper overlaps with fAIr at all; the aerial sites do not overlap (pixel KS D ≈ 1.0).

---

## 1. Datasets at a glance

| | SeagrassMapper drone | SeagrassMapper aerial | fAIr z23 |
| --- | --- | --- | --- |
| Location | Denmark (Limfjord, Horsens Fjord) | Denmark | Timor-Leste (around 125.69°E, 8.53°S) |
| Habitat | temperate eelgrass, turbid green water | temperate eelgrass | tropical seagrass, clear water |
| Chip size | 512×512 PNG | 512×512 PNG | 256×256 GeoTIFF (`OAM-x-y-23.tif`) |
| Ground resolution | about 3 cm/px | about 12.5 cm/px | 1.85 cm/px |
| Ground width of one chip | about 15 m | about 64 m | about 4.7 m |
| Labels | PNG masks (mixed 8-bit and 16-bit) | PNG masks | GeoJSON polygons (`seamark:type=seagrass`) |
| Chips | 2,813 train / 554 val / 45 test | Horsens 45 / Skive 169 / Lovns 20 | 2,217 train / 363 val / 409 test |

### 1.1 Resolution and ground area per chip (computed)

The script `compare_fair_sm.py` writes this table to `compare_fair_z23/resolution.csv`.
- **fAIr:** ground resolution is computed per chip from its Web-Mercator tile row (centre latitude), as 156543.03 × cos(lat) / 2^23 m/px.
- **SeagrassMapper:** the PNGs carry no georeference, so the script uses the resolutions stated in the paper (UAV about 3 cm, orthophotos 12.5 cm).

| Group | Chips | Chip size (px) | Ground resolution (cm/px) | Chip width (m) | Chip area (m²) | Total area (m²) |
| --- | --- | --- | --- | --- | --- | --- |
| fAIr train | 2,217 | 256 | 1.845 | 4.72 | 22.3 | 49,484 |
| fAIr val | 363 | 256 | 1.845 | 4.72 | 22.3 | 8,102 |
| fAIr test | 409 | 256 | 1.845 | 4.72 | 22.3 | 9,129 |
| SeagrassMapper drone train | 2,813 | 512 | 3.0 (paper) | 15.36 | 235.9 | 663,670 |
| SeagrassMapper drone val | 554 | 512 | 3.0 (paper) | 15.36 | 235.9 | 130,705 |
| SeagrassMapper aerial Horsens | 45 | 512 | 12.5 (paper) | 64.0 | 4,096 | 184,320 |
| SeagrassMapper aerial Skive | 169 | 512 | 12.5 (paper) | 64.0 | 4,096 | 692,224 |
| SeagrassMapper aerial Lovns | 20 | 512 | 12.5 (paper) | 64.0 | 4,096 | 81,920 |

One SeagrassMapper drone chip covers about 10.6× the ground area of one fAIr z23 chip. Overall, the drone training set covers about 13× more ground than fAIr train.

**Equivalent zoom levels:**
- **Drone (3 cm/px):** about z21.5 in Denmark, the same detail as fAIr **z22**.
- **Aerial (12.5 cm/px):** about z19.4 in Denmark, the same detail as fAIr **z20**.
- **Matching fAIr z23 (4.7 m per chip):** crop about 157 px from a drone chip and resize it to 256, a 1.6× upsample.

---

## 2. SeagrassMapper distribution

### 2.1 By split

Coverage bins count chips by the fraction of seagrass pixels in each chip.

| Split | Chips | Seagrass pixels | Empty chips | Median chip coverage | 0–1% | 1–10% | 10–50% | 50–90% | 90–<100% | 100% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Drone train | 2,813 | 25.8% | 1,423 (51%) | 0.0% | 58 | 230 | 416 | 262 | 150 | 274 |
| Drone val | 554 | 29.5% | 261 (47%) | 1.8% | 6 | 47 | 84 | 60 | 37 | 59 |
| Aerial Horsens (= drone test) | 45 | 20.6% | 12 (27%) | 3.3% | 2 | 11 | 15 | 2 | 2 | 1 |
| Aerial Skive Fjord | 169 | 25.3% | 68 (40%) | 13.3% | 2 | 12 | 50 | 30 | 6 | 1 |
| Aerial Lovns | 20 | 63.3% | 0 | 64.3% | 1 | 1 | 5 | 6 | 5 | 2 |

### 2.2 By site (drone train + val)

The site is inferred from filename patterns; the counts match the paper's Table 3. Mean chip coverage is the average of the per-chip seagrass fractions.

| Site | Filename pattern | Train | Val | Total | Empty chips | Mean chip coverage |
| --- | --- | --- | --- | --- | --- | --- |
| Horsens (htr) | `htr` | 808 | 0 | 808 | 587 (73%) | 14.7% |
| Horsens (numbered) | `<n>_<n>` | 716 | 232 | 948 | 748 (79%) | 10.2% |
| Nissum | `m_reproj` | 529 | 132 | 661 | 181 (27%) | 17.1% |
| Lovns | `<n>` | 204 | 52 | 256 | 16 (6%) | 65.8% |
| Mors | `<n>m_Clip<n>` | 118 | 30 | 148 | 9 (6%) | 58.4% |
| South (undocumented) | `_south_` | 222 | 62 | 284 | 88 (31%) | 51.6% |
| NS south (undocumented) | `ns_south` | 216 | 46 | 262 | 55 (21%) | 60.8% |

What stands out:
- **Horsens dominates and is mostly empty.** It supplies 1,756 chips, 76% of which are empty.
- **The `south` validation chips look wrong.** All 62 of them are empty, while the 222 `south` training chips average 66% coverage.

### 2.3 Colour and texture per group

Values are on a 0–255 scale.
- **Mean:** the pixel mean per band.
- **Spread:** the within-chip standard deviation per band, averaged over chips.
- **Contrast:** the paper's Eq. 1, (max − min)/(max + min), taken as the per-chip median.
- **Sharpness:** the mean absolute horizontal gradient.

| Group | R / G / B mean (all pixels) | R / G / B mean (seagrass pixels) | R / G / B spread (std) | Brightness | Red contrast | Sharpness |
| --- | --- | --- | --- | --- | --- | --- |
| Drone train | 114 / 138 / 113 | 93 / 110 / 104 | 16.0 / 16.1 / 11.5 | 122 | 0.64 | 3.80 |
| Drone val | 114 / 137 / 113 | 97 / 114 / 107 | 15.7 / 15.7 / 11.1 | 121 | 0.60 | 3.71 |
| Aerial Horsens | 54 / 74 / 85 | 44 / 65 / 81 | 4.8 / 4.3 / 3.0 | 71 | 0.56 | 0.36 |
| Aerial Skive | 59 / 80 / 95 | 45 / 69 / 89 | 10.8 / 7.6 / 5.5 | 78 | 0.74 | 0.56 |
| Aerial Lovns | 49 / 62 / 66 | 41 / 55 / 63 | 6.1 / 6.2 / 2.5 | 59 | 0.42 | 0.31 |

### 2.4 Drone-to-aerial domain gap (pixel KS D, drone train vs each target)

D is the largest gap between the two pixel-value distributions: 0 means identical, 1 means no overlap.

| Target | R | G | B |
| --- | --- | --- | --- |
| Horsens | 0.86 | 0.92 | 0.84 |
| Skive Fjord | 0.59 | 0.76 | 0.43 |
| Lovns | 0.84 | 0.95 | 0.97 |

### 2.5 Data problems to fix before training

1. **The test set is a duplicate.** `source_data/test` is byte-identical to `target_data/horsens`.
2. **Validation overlaps training.** 40 of the 58 val parent images (`_1..4` quarters) also have quarters in train. Re-split by parent image.
3. **`all_sites` is redundant.** It is exactly horsens + skive_fjord + lovns_b.
4. **546 chips are undocumented.** The `south` and `ns_south` chips are not in the paper.
5. **Mask formats are mixed.** 1,040 masks are 16-bit (`I;16`); always binarise with `mask > 0`.
6. **Labels are coarse.** Patches under about 1 m were dropped.
7. **Classes are imbalanced.** 51% of training chips are empty.

**How they are fixed before use.** `data_prep/prepare_seagrassmapper.py` (data_prep README, section 7) builds the cleaned set that was used for pretraining:

| Problem | Fix in the prepare script | Check in its `manifest.json` |
| --- | --- | --- |
| 1. Duplicated test set | `source_data/test` is not used; only drone train/val are read | source: `source_data/images/{train,val}` |
| 2. Val overlaps train | Chips are grouped by parent image (quarters together) and by site block; the split is redrawn per site by group | 603 groups, **0 in both splits** |
| 3. `all_sites` redundant | Not used (aerial target data is not used at all) | – |
| 4. Undocumented chips | Kept but labelled as their own sites (`south`, `ns_south`); `--drop-sites` removes them | per-site counts |
| 5. Mixed mask formats | Every mask is binarised with `mask > 0` before resampling | mask check 1.0 |
| Exact duplicate images | md5 duplicates are dropped | 0 found |
| 6. Coarse labels, 7. imbalance | Documented; empty tiles kept on purpose (`--empty-keep` 1.0) for background examples | 15,967 of 25,497 train tiles empty |

---

## 3. fAIr z23 distribution

| Split | Chips | Seagrass pixels | Empty chips | Median chip coverage | 0–1% | 1–10% | 10–50% | 50–90% | 90–<100% | 100% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | 2,217 | 60.4% | 4 | 64.6% | 11 | 46 | 637 | 1,345 | 172 | 2 |
| Validation | 363 | 63.3% | 0 | 66.1% | 1 | 2 | 105 | 199 | 54 | 2 |
| Test | 409 | 61.3% | 1 | 65.4% | 0 | 0 | 142 | 228 | 38 | 0 |

| Split | R / G / B mean (all pixels) | R / G / B mean (seagrass pixels) | R / G / B spread (std) | Brightness | Red contrast | Sharpness | Seagrass vs background KS D (R / G / B) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Train | 144 / 144 / 144 | 139 / 140 / 141 | 9.8 / 9.5 / 7.4 | 144 | 0.30 | 1.70 | 0.35 / 0.33 / 0.23 |
| Validation | 141 / 141 / 141 | 137 / 137 / 139 | 11.1 / 10.6 / 8.2 | 141 | 0.32 | 2.00 | 0.35 / 0.34 / 0.25 |
| Test | 143 / 143 / 142 | 137 / 138 / 139 | 11.0 / 10.6 / 8.3 | 142 | 0.32 | 1.82 | 0.42 / 0.41 / 0.31 |

What stands out:
- **The imagery is nearly grey and low-contrast.** All three channels average about 144, and seagrass is only about 10 levels darker than background. Seagrass vs background separability is weak (D 0.23–0.35).
- **The splits are clean.** fAIr uses spatial blocks with a buffer: 0 tiles are shared between splits, and 0 val/test tiles touch a training tile.
- **The splits match each other.** Pixel KS D between train and test is only 0.05–0.06.
- **Some labels are uncertain.** 70 label features carry notes such as "unsure" or "please validate" (41 in train, 24 in val, 5 in test).

### 3.1 Per site: why fAIr has no per-site breakdown here

fAIr's "sites" are its drone flights: fAIr projects 55908, 55910 and 55911. Project 55909 was removed because it was under-mapped (`data_prep/README.md`). A per-site breakdown of the statistics above is **not possible from the released data**, for three reasons:
- **The chip names don't carry the project.** They are only `OAM-<x>-<y>-<z>`.
- **The flights touch each other,** so chips can't be assigned to a project by position (`data_prep/README.md`, section 2).
- **The chip-to-project mapping isn't in the repo or the dataset.** The split was built with a `projects.json` mapping, and neither `splits.json` nor the manifests contain it.

The split manifest (`data_prep/fair_v2/manifest.json`) does record each project's tile counts and seagrass share. These are at zoom 24; each z23 chip is 2×2 z24 tiles:

| Project (flight) | Train tiles (z24) | Val tiles | Test tiles | Seagrass share: train / val / test |
| --- | --- | --- | --- | --- |
| 55908 | 3,112 | 436 | 508 | 46.5% / 48.1% / 45.0% |
| 55910 | 2,880 | 436 | 616 | 62.9% / 62.9% / 67.3% |
| 55911 | 2,876 | 580 | 512 | 71.6% / 73.8% / 68.6% |

What this shows:
- **Every split contains every flight,** in similar proportions, because the split was made per project.
- **Seagrass share differs between flights** (46–72%), but each flight's share is close across its splits (within 0.05).
- **So fAIr's split-level statistics already mix the three sites evenly.** That is why the splits match so closely (D 0.05–0.14).

**To add a per-site breakdown later:** export the chip-to-project mapping used by `data_prep/split_blocks.py --projects`. The scripts can then group fAIr chips by project the same way they group SeagrassMapper chips by site.

---

## 4. SeagrassMapper vs fAIr z23

### 4.1 Pixel KS D vs fAIr train

Pixel KS D is given for all pixels, seagrass pixels and background pixels. These are the `pix{R,G,B}_D`, `_sg_D` and `_bg_D` columns of `compare_fair_z23/ks_pairs_combined.csv`.

| SeagrassMapper group | All pixels R / G / B | Seagrass pixels R / G / B | Background pixels R / G / B | Chip coverage D | Brightness D | Sharpness D |
| --- | --- | --- | --- | --- | --- | --- |
| Drone train | 0.54 / 0.28 / 0.76 | 0.84 / 0.70 / 0.85 | 0.51 / 0.19 / 0.76 | 0.60 | 0.66 | 0.58 |
| Drone val | 0.61 / 0.29 / 0.75 | 0.83 / 0.62 / 0.85 | 0.57 / 0.19 / 0.73 | 0.56 | 0.70 | 0.60 |
| Aerial Horsens | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.66 | 1.00 | 0.98 |
| Aerial Skive | 0.96 / 0.96 / 0.96 | 1.00 / 1.00 / 1.00 | 0.96 / 0.96 / 0.96 | 0.50 | 0.98 | 0.89 |
| Aerial Lovns | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.34 | 1.00 | 1.00 |

For reference, the gaps inside fAIr itself are much smaller:
- **Train vs val:** pixel D is 0.12–0.14 for all pixels and 0.09–0.11 for background.
- **Train vs test:** pixel D is 0.05–0.06 for all pixels and 0.02–0.03 for background.

### 4.1.1 KS after aligning the datasets

The gaps above are on the data as downloaded. To check what is left once the datasets are aligned, the same KS D was measured on the SeagrassMapper drone train set at each alignment step (`scripts/ks_aligned.py`, all 25,497 prepared train tiles vs all 2,217 fAIr z23 train chips):

- **Resolution:** the chips as prepared for training by `data_prep/prepare_seagrassmapper.py`, resampled to the fAIr z23 ground resolution (1.85 cm/px) and cut into 256 px tiles.
- **Colour, histogram match:** each SeagrassMapper channel mapped onto fAIr train's distribution. All-pixel D is then near 0 by construction. What remains for seagrass and background pixels is the gap colour alignment cannot remove.
- **Colour, per-chip standardise:** each chip's channel minus its mean, divided by its spread. This removes brightness and contrast per chip, as colour augmentation and normalisation do in training.

| Alignment | All pixels R / G / B | Seagrass pixels R / G / B | Background pixels R / G / B |
| --- | --- | --- | --- |
| Raw (as downloaded) | 0.54 / 0.28 / 0.76 | 0.84 / 0.70 / 0.85 | 0.51 / 0.19 / 0.76 |
| Resolution | 0.55 / 0.28 / 0.76 | 0.84 / 0.69 / 0.86 | 0.51 / 0.19 / 0.75 |
| Resolution + histogram match | 0.01 / 0.01 / 0.02 | **0.19 / 0.33 / 0.11** | 0.11 / 0.10 / 0.09 |
| Resolution + per-chip standardise | 0.07 / 0.07 / 0.05 | 0.08 / 0.07 / 0.05 | 0.14 / 0.14 / 0.12 |

![Seagrass and background histograms after alignment](compare_fair_z23/histograms_aligned.png)

The spikes in the matched curves come from mapping 256 values onto 256 values; the KS D above is exact.

For scale, fAIr's own train vs val gap is 0.12–0.14 for all pixels and 0.09–0.11 for background (section 4.1).

What this shows:
- **Resolution alignment does not change the colour gap** (D moves by at most 0.02). Rescaling fixes object size and texture scale, not colour.
- **Colour alignment closes most of the gap.** After either colour step, the background gap (0.09–0.14) is about the size of fAIr's own train vs val gap.
- **A seagrass-specific gap remains after histogram matching** (G 0.33, R 0.19). Matched to fAIr's overall colours, SeagrassMapper seagrass still sits differently against its background than fAIr seagrass does. Global colour alignment cannot remove this, and it matches the over-prediction seen when pretraining on SeagrassMapper (section 5).
- **Per site after alignment** (`ks_aligned_vs_fair_train.csv`, each site matched on its own):
  - Mors is closest: seagrass ≤ 0.11 and background ≤ 0.14 with either colour step.
  - Nissum and Horsens are furthest for seagrass after histogram matching: 0.37–0.58 (Nissum) and 0.20–0.48 (Horsens).

### 4.2 Per-band histograms

All histograms are exact full-dataset counts per band (0–255), split into all, seagrass and background pixels.

There are three figures:
- **Overview:** fAIr train vs SeagrassMapper drone train, overlaid.
- **By split:** every split of both datasets.
- **By site:** every SeagrassMapper drone site.

fAIr z23 has no per-site histogram: its chips cannot be mapped to their drone flights (see section 3.1).

**Overview.** Rows are bands and columns are pixel classes. The KS D in each panel compares the two datasets.

![Per-band histograms, fAIr z23 train vs SeagrassMapper drone train](compare_fair_z23/histograms_fair_vs_sm.png)

**By split.** There is one column per split and one row per band.
- In each panel, the orange curve is seagrass pixels and the blue curve is background pixels.
- The dashed grey curve is fAIr train (all pixels), included as a reference.
- D is the KS distance of the split's pixels from fAIr train, using all pixels.
- The KS D for all, seagrass and background pixels is in `compare_fair_z23/ks_by_split_vs_fair_train.csv`.

![Per-band histograms by split](compare_fair_z23/histograms_by_split.png)

**By site** (SeagrassMapper drone train + val pooled per site). The layout is the same as the split figure. The KS D for all, seagrass and background pixels is in `compare_fair_z23/ks_by_site_vs_fair_train.csv`.

![Per-band histograms by site](compare_fair_z23/histograms_by_site.png)

KS D of each drone site vs fAIr train, by pixel class (R / G / B):

| Site | All pixels | Seagrass pixels | Background pixels |
| --- | --- | --- | --- |
| Mors | 0.50 / 0.29 / 0.69 | 0.58 / 0.30 / 0.70 | 0.45 / 0.29 / 0.68 |
| Nissum | 0.54 / 0.17 / 0.72 | 0.88 / 0.81 / 0.85 | 0.58 / 0.10 / 0.74 |
| Horsens (numbered) | 0.42 / 0.35 / 0.73 | 0.92 / 0.57 / 0.96 | 0.42 / 0.26 / 0.74 |
| Horsens (htr) | 0.53 / 0.28 / 0.75 | 0.91 / 0.62 / 0.95 | 0.52 / 0.21 / 0.74 |
| Lovns | 0.70 / 0.61 / 0.91 | 0.89 / 0.82 / 0.89 | 0.45 / 0.28 / 0.95 |
| NS south | 0.78 / 0.73 / 0.79 | 0.81 / 0.76 / 0.78 | 0.76 / 0.70 / 0.81 |
| South | 0.90 / 0.71 / 0.88 | 0.94 / 0.82 / 0.88 | 0.88 / 0.69 / 0.90 |

What the split and site figures add:
- **fAIr is consistent across its splits.** Train, val and test have almost the same curves (D 0.05–0.14).
- **The aerial SeagrassMapper sites sit far from fAIr.** Their curves are dark, narrow spikes around 40–90, with no overlap (D 0.96–1.00).
- **The drone sites differ a lot from each other:**
  - **Mors is closest to fAIr:** its seagrass and background are both close to the fAIr peak, with seagrass D as low as 0.30 in green.
  - **Nissum and Horsens** have background close to fAIr in green (D 0.10–0.26), but much darker seagrass.
  - **South and NS south are the furthest** (D 0.69–0.94 in every band and class), and their seagrass and background overlap heavily.
- **For pretraining,** Mors, Nissum and Horsens are the closest SeagrassMapper sites to fAIr. If chips need to be dropped or down-weighted, start with the `south` and `ns_south` groups, which are also undocumented.

What the histograms show:
- **fAIr is a narrow grey peak.** All three bands peak at about 140–145 with a narrow spread (std about 7–10).
- **SeagrassMapper is wide and green-shifted.** Red and blue sit lower than green, and the spread is about 1.6× wider (std about 11–16).
- **Seagrass looks different in each dataset.** In SeagrassMapper it is clearly darker than background, especially in red (93 vs 122). In fAIr it is only about 6–11 levels darker (red 139 vs 151). So the cue a SeagrassMapper model learns (dark patches) is much weaker in fAIr.
- **Background is closest in green** (KS D 0.19), while red (0.51) and blue (0.76) background still differ strongly.

### 4.3 Label definitions and formats

| Aspect | SeagrassMapper | fAIr z23 |
| --- | --- | --- |
| Class | eelgrass (*Zostera marina*) vs sand/background | seagrass vs background |
| What counts as positive | eelgrass presence, annotated as meadows and patches | areas tagged `seamark:type=seagrass` (`area=yes`) |
| How labels were made | manual vector annotation in QGIS 3.10 following a fixed protocol (paper, Appendix A); in situ points overlaid where available | manually digitised polygons on OpenAerialMap imagery (fAIr) |
| Annotation scale | fixed at 1:125 map scale, 100% zoom, set for the 12.5 cm orthophotos and used for drone images too | not documented |
| Minimum patch size | eelgrass and sand patches under 1 m diameter are excluded | none stated; polygons trace small patches |
| Detail compared with pixel size | coarse for 3 cm drone pixels (about 33 px minimum patch) | fine relative to 1.85 cm pixels |
| Holes (sand inside a meadow) | sand patches of 1 m or more are labelled 0 | no polygon holes in any split (0 of 13,431 features) |
| Geometry | vectors rasterised to masks in UTM | 13,431 features: Polygon (13,355) and MultiPolygon (76), WGS84 |
| File format | one single-channel PNG mask per chip, 512×512 | one GeoJSON per split, `labels/labels.geojson`; masks must be rasterised onto each `OAM-x-y-23` tile |
| Mask encoding | values 0/1 in every file; of the 3,601 unique masks, 2,561 are 8-bit `L` and 1,040 are 16-bit `I;16` (808 drone train, 232 drone val) | rasterised as 0/1 in this analysis |
| Uncertain labels | no uncertainty field exists (binary PNG masks only, none in the paper); measured against its protocol in section 4.3.1 | 70 features with notes: "please validate if seagrass or not" (40), "check if seagrass" (16), "unsure" (14) |
| Image–label pairing | the image and the cropped mask share a filename | tile x/y/z from the filename, located against polygons in Web-Mercator |
| Image derivation | original drone or orthophoto crops | z24 tiles stitched 2×2 and averaged down to 256×256 with `cv2.INTER_AREA` |

#### 4.3.1 Label uncertainty, measured

SeagrassMapper can't flag uncertain labels: its masks are binary PNGs, and neither the dataset nor the paper marks any label as unsure. So `scripts/label_checks.py` checks it in the two ways its labels can be wrong:
- **Mask values:** whether every mask contains only 0 and 1.
- **Protocol compliance:** whether there are patches smaller than its own 1 m minimum mapping unit (MMU), which the annotation protocol forbids. This applies to both seagrass patches and sand holes.

The same patch check is run on fAIr, together with the share of its labels that carry an uncertainty note.
- **Rules for the patch count:** a patch counts as small if its area is below a 1 m diameter circle (0.785 m²). That is 873 px at 3 cm, 50 px at 12.5 cm and 2,306 px at fAIr z23. Patches touching the chip edge are not counted, because the tiling may have cut them.
- **Outputs:** the per-chip results are in `compare_fair_z23/label_checks_per_chip.csv` and the summary in `label_checks_summary.csv`.

| Group | Chips | Non-binary masks | Chips with seagrass patches < 1 m | Seagrass patches < 1 m | Their share of seagrass pixels | Sand holes < 1 m | Chips with noted (uncertain) labels | Noted labels' share of seagrass pixels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SM drone train | 2,813 | 0 | 8 (0.3%) | 10 | < 0.001% | 43 in 36 chips | n/a (no field) | n/a |
| SM drone val | 554 | 0 | 0 | 0 | 0% | 3 in 1 chip | n/a | n/a |
| SM aerial Horsens | 45 | 0 | 0 | 0 | 0% | 1 in 1 chip | n/a | n/a |
| SM aerial Skive | 169 | 0 | 11 (6.5%) | 14 | < 0.001% | 24 in 15 chips | n/a | n/a |
| SM aerial Lovns | 20 | 0 | 2 (10%) | 3 | < 0.001% | 3 in 3 chips | n/a | n/a |
| fAIr train | 2,217 | 0 | 891 (40%) | 2,918 | 2.5% | 2,064 in 380 chips | 42 | 0.22% |
| fAIr val | 363 | 0 | 135 (37%) | 501 | 2.4% | 1,847 in 126 chips | 18 | 0.99% |
| fAIr test | 409 | 0 | 162 (40%) | 721 | 3.6% | 383 in 79 chips | 5 | 0.04% |

What this establishes:
- **SeagrassMapper's masks are internally consistent.** All of them are binary, and they follow the 1 m rule almost everywhere: there are only 10 sub-1 m seagrass patches in 2,813 drone training chips. No label-level uncertainty can be measured beyond this, because the data doesn't record it.
- **SeagrassMapper's uncertainty is systematic, not per label.** By protocol, every seagrass patch under 1 m is labelled as background. So sparse or small seagrass is consistently missing from its masks, and nothing marks where.
- **fAIr is labelled at a much finer level.** About 40% of fAIr chips contain seagrass patches under 1 m, and these patches make up 2.4–3.6% of all seagrass pixels. A SeagrassMapper model will never have been taught to find patches this small.
- **fAIr's explicit uncertainty is small but uneven.** Noted labels cover 0.22% of seagrass pixels in train, 0.99% in val and 0.04% in test. Val is the most affected, so check validation-based threshold choices with and without these labels.

What this means for training on one and fine-tuning on the other:
- **The label granularity differs.** SeagrassMapper labels ignore patches under 1 m, but fAIr outlines small patches. A model pretrained on SeagrassMapper will tend to produce smoother, blob-like masks that fine-tuning must sharpen.
- **fAIr masks need rasterising.** Rasterise them exactly as at fAIr training time, so pretraining and fine-tuning both see 0/1 masks at 256×256.
- **Always binarise with `mask > 0`.** Some SeagrassMapper masks are 16-bit.
- **Consider handling the 70 uncertain fAIr labels separately**, for example by excluding or down-weighting them, or by reporting scores without them.

### 4.4 Side-by-side summary

| Aspect | SeagrassMapper drone | fAIr z23 |
| --- | --- | --- |
| Seagrass pixels | 25.8% | 60.4% |
| Empty chips | 51% | 0.2% (5 of 2,989) |
| Colour | green-dominant (G about 138, R/B about 114) | grey (about 144 on all channels) |
| Red contrast (median) | 0.64 | 0.30 |
| Sharpness | 3.80 | 1.70 |
| Seagrass vs background D | 0.45 / 0.61 / 0.27 | 0.35 / 0.33 / 0.23 |
| Resolution / chip width | about 3 cm/px, about 15 m | 1.85 cm/px, about 4.7 m |
| Habitat | temperate eelgrass | tropical seagrass |

### 4.5 What this means for training on SeagrassMapper and fine-tuning on fAIr z23

- **Use only the drone chips.** The aerial sites do not overlap with fAIr at all (D ≈ 1.0).
- **Clean SeagrassMapper first** (section 2.5).
- **Optionally move SeagrassMapper closer to z23 during pretraining.** This does not use any fAIr images:
  - crop about 157 px and resize to 256, or use scale augmentation;
  - add strong colour augmentation.
- **Fine-tune on fAIr carefully:**
  - use a lower learning rate, and optionally freeze the encoder for the first epochs;
  - choose checkpoints on fAIr validation only.
- **Compare against the fAIr-only baseline** (z23 ConvNeXt V2 UPerNet, ImageNet start, all 2,217 chips: test F1 0.856, IoU 0.748, precision 0.79, recall 0.93):
  - use the same architecture, threshold selection on validation and pooled-pixel metrics;
  - run 2–3 random seeds.
- **The fAIr test set cannot show fewer false positives.** It has only one empty chip, so any gain from SeagrassMapper's empty chips will barely appear in the scores.

---

## 5. Result: pretraining on SeagrassMapper, then fine-tuning on fAIr z23

Run with `experiments/notebooks/pretrain_sm_finetune_z23.ipynb`. Data from `data_prep/prepare_seagrassmapper.py` (drone train/val, cleaned, rescaled to the z23 ground width: 25,497 train tiles, 4,806 val tiles).

**Setup**
- **Model:** UPerNet + ConvNeXt V2-Tiny (`convnextv2`), the best z23 model, with `model_gsd_m` 0.0184, batch 16 and full precision (fp32, the T4 fails in fp16). Image and mask bit depth is unchanged (8-bit RGB, 0/1 masks).
- **Stage 1 (pretrain):** ImageNet → all SeagrassMapper drone train tiles. 15 epochs, each a random quarter of the tiles, early stopping on 1,500 SeagrassMapper val tiles. The best was epoch 9 of 13 (stopped early), SeagrassMapper val IoU **0.945**.
- **Arm A (fAIr only):** ImageNet → 100 fAIr z23 train chips, learning rate 1e-4.
- **Arm B (pretrained):** stage 1 → the same 100 chips, learning rate 5e-5.
- **Both arms:**
  - up to 60 epochs, patience 15, best epoch on the full fAIr val set (363 chips);
  - threshold chosen on val, scored on the full test set (409 chips) with pooled-pixel metrics.
- **Subsets:** the 100 chips are stratified by seagrass share (10 bins). Two subsets were drawn (`SUBSET_SEED` 0 and 1); they share only 4 chips. The training seed is 42 throughout.

**Test set (409 chips), threshold chosen on validation**

| Run | Subset | Threshold | Val F1 | Val IoU | Test precision | Test recall | Test F1 | Test IoU |
|---|---|---|---|---|---|---|---|---|
| A: ImageNet → 100 chips | 0 | 0.4 | 0.824 | 0.701 | 0.741 | 0.944 | **0.830** | 0.709 |
| B: SeagrassMapper → 100 chips | 0 | 0.5 | 0.818 | 0.692 | 0.727 | 0.958 | 0.827 | 0.705 |
| A: ImageNet → 100 chips | 1 | 0.6 | 0.822 | 0.697 | 0.763 | 0.926 | **0.836** | 0.719 |
| B: SeagrassMapper → 100 chips | 1 | 0.3 | 0.816 | 0.689 | 0.731 | 0.940 | 0.823 | 0.699 |
| Full-data baseline (2,217 chips, reference) | – | 0.3 | 0.847 | 0.734 | 0.792 | 0.932 | 0.856 | 0.748 |

**Effect of pretraining (B − A)**

| Subset | Δ test precision | Δ test recall | Δ test F1 | Δ test IoU | Δ val F1 |
|---|---|---|---|---|---|
| 0 | −0.014 | +0.014 | −0.003 | −0.005 | −0.006 |
| 1 | −0.032 | +0.014 | −0.014 | −0.020 | −0.006 |
| **Mean** | **−0.023** | +0.014 | **−0.009** | −0.013 | −0.006 |

As a share of the full-data model's test F1 (0.856): A reaches 97.0% / 97.7%, B 96.6% / 96.1%.

**What the training histories show**
1. **B is worse on validation and on test, on both subsets.** It fails the rule set in the decision (beat A on both).
2. **Precision goes down and recall goes up, both times.** The pretrained model over-predicts seagrass on fAIr, a bias learned from SeagrassMapper's dense, darker drone chips (sections 4.1 and 4.4).
3. **The pretrained start is a poor fit for fAIr.** B's first-epoch training loss is 3.0–3.2 against 1.2 for A, and its val IoU falls to 0.46–0.49 around epochs 4–5 before recovering.
4. **It does not converge faster.** B's best epoch came later: 23 vs 16 (subset 0), 12 vs 8 (subset 1).
5. **There is little room to gain.** With 100 chips, A already reaches 97–98% of the full-data model.

**Limits**
- **Small scale:** only two subsets and one training seed.
- **A third subset can't change the decision.** After two losses in the same direction, it could at most give a mixed result.
- **Fewer chips untested:** the 25-chip setting, where pretraining has the most room to help, was not run.
- **Zero-shot (added later):** stage 1 scored on fAIr with no fine-tuning calls almost every pixel seagrass
  (test precision 0.61, recall 0.98, F1 0.753 = the all-seagrass value): no direct transfer. Scores in
  `../massimal_comparison/pretrain_finetune_z23/README.md` (zero-shot section) and `convnextv2_smpre_zeroshot/`.

**Decision: don't use SeagrassMapper pretraining for fAIr z23.** Keep the ImageNet-start ConvNeXt V2 model. The likely cause is the domain gap measured in sections 2–4 (colour, seagrass density, habitat), which the pretraining carries into fine-tuning.

---

## 6. Method

- **Pixel KS D is computed exactly** from full 256-bin histograms per channel, as D = max |CDF₁ − CDF₂|. Chip-level KS uses `scipy.stats.ks_2samp`.
- **fAIr masks** come from rasterising all GeoJSON polygons onto each OAM tile in Web-Mercator pixel coordinates at z23, with polygon holes filled as background.
- **SeagrassMapper masks** are read as `mask > 0`, which handles the mixed 8-bit and 16-bit files.
- **Ground resolution** follows 156543.03 × cos(latitude) / 2^zoom metres per pixel.

## 7. Files

| Path | Contents |
| --- | --- |
| `scripts/analyze_sm.py` | SeagrassMapper distribution analysis (per chip, per group, KS tests, chip grids) |
| `scripts/compare_fair_sm.py` | fAIr z23 vs SeagrassMapper comparison (rasterises fAIr labels, exact histograms, KS tests, split checks) |
| `scripts/plot_hist.py` | Per-band histogram overview figure (fAIr train vs SeagrassMapper drone train) |
| `scripts/label_checks.py` | Label checks for both datasets: mask values, patches under the 1 m MMU, fAIr noted labels (section 4.3.1) |
| `scripts/site_histograms.py` | Exact per-band histograms for each SeagrassMapper drone site |
| `scripts/plot_hist_groups.py` | Per-split and per-site histogram figures and their KS D vs fAIr train |
| `per_chip.csv` | Per-chip SeagrassMapper statistics |
| `summary.json`, `ks_matrices.txt`, `ks_pairs.csv` | SeagrassMapper group summaries and KS tests |
| `chips_*.png`, `chips_fam_*.png` | Sample chips per split and per site |
| `compare_fair_z23/summary_combined.csv` | Group summaries for both datasets (incl. resolution and ground area) |
| `compare_fair_z23/label_checks_summary.csv`, `label_checks_per_chip.csv` | Label-quality checks per group and per chip (section 4.3.1) |
| `compare_fair_z23/resolution.csv` | Ground resolution, chip width and area, and total area per group (section 1.1) |
| `compare_fair_z23/ks_pairs_combined.csv`, `ks_matrices_combined.txt` | Cross-dataset KS tests (all, seagrass and background pixels) |
| `compare_fair_z23/per_chip_combined.csv` | Per-chip statistics for both datasets |
| `compare_fair_z23/histograms.npz` | Exact pixel histograms (all, seagrass, background) |
| `compare_fair_z23/histograms_fair_vs_sm.png` | Per-band histogram overview (section 4.2) |
| `compare_fair_z23/histograms_by_split.png`, `ks_by_split_vs_fair_train.csv` | Per-band histograms and KS D for every split (section 4.2) |
| `compare_fair_z23/histograms_sites.npz` | Exact per-band histograms per SeagrassMapper drone site |
| `compare_fair_z23/histograms_by_site.png`, `ks_by_site_vs_fair_train.csv` | Per-band histograms and KS D for every drone site (section 4.2) |
| `scripts/ks_aligned.py` | KS D vs fAIr train after aligning SeagrassMapper in resolution and colour, overall and per site (section 4.1.1) |
| `scripts/plot_aligned.py`, `compare_fair_z23/histograms_aligned.png` | Seagrass and background histograms before and after colour alignment (section 4.1.1) |
| `compare_fair_z23/ks_aligned_vs_fair_train.csv`, `histograms_aligned.npz` | Its results and exact histograms (raw values and per-chip standardised) |
| `compare_fair_z23/fair_geo.json`, `fair_split_map.png` | fAIr split geography and overlap check |
| `compare_fair_z23/chips_fair_*.png` | fAIr sample chips with masks |
| `pretrain_finetune_z23/comparison.json` | Scores of every z23 run, including arms A and B (section 5) |
| `pretrain_finetune_z23/<run>/scores.json`, `history.json`, `best_epoch.txt` | Per-run test/val scores with threshold sweeps, per-epoch training history, best epoch (no weights) |
| `pretrain_finetune_z23/fair_train_100_subset{0,1}.json` | The 100 fAIr chips used in each subset |

### Reproducing the results

The datasets are not in git. Download SeagrassMapper from Hugging Face ([CoastalEcology/SeagrassMapper](https://huggingface.co/datasets/CoastalEcology/SeagrassMapper)). Build fAIr z23 with `data_prep/mosaic_zoom.py`. Then run, from this folder:

```bash
python -I scripts/analyze_sm.py <SeagrassMapper_dir> .
python -I scripts/compare_fair_sm.py <fair_v2_z23_dir> <SeagrassMapper_dir> per_chip.csv compare_fair_z23
python -I scripts/plot_hist.py compare_fair_z23/histograms.npz compare_fair_z23/histograms_fair_vs_sm.png
python -I scripts/label_checks.py <fair_v2_z23_dir> <SeagrassMapper_dir> compare_fair_z23
python -I scripts/site_histograms.py <SeagrassMapper_dir> per_chip.csv compare_fair_z23/histograms_sites.npz
python -I scripts/plot_hist_groups.py compare_fair_z23/histograms_by_split.png compare_fair_z23/ks_by_split_vs_fair_train.csv "Per-band histograms by split" compare_fair_z23/histograms.npz fair_train="fAIr train" fair_val="fAIr val" fair_test="fAIr test" sm_drone_train="SM drone train" sm_drone_val="SM drone val" sm_air_horsens="SM aerial Horsens" sm_air_skive="SM aerial Skive" sm_air_lovns="SM aerial Lovns"
python -I scripts/plot_hist_groups.py compare_fair_z23/histograms_by_site.png compare_fair_z23/ks_by_site_vs_fair_train.csv "Per-band histograms by site (SeagrassMapper drone train + val)" compare_fair_z23/histograms.npz,compare_fair_z23/histograms_sites.npz fair_train="fAIr z23 (Timor-Leste)" site_S1_horsens_htr="Horsens (htr)" site_S1_horsens_num="Horsens (numbered)" site_S3_nissum="Nissum" site_S2_lovns_or_test="Lovns" site_S4_nykobing_mors="Mors" site_SX_south="South" site_SX_ns_south="NS south"
python -I scripts/ks_aligned.py <fair_v2_z23_dir> <SeagrassMapper_dir> <SeagrassMapper_prepared_z23_dir> compare_fair_z23/histograms.npz compare_fair_z23
python -I scripts/plot_aligned.py compare_fair_z23/histograms_aligned.npz compare_fair_z23/histograms_aligned.png
```

`<SeagrassMapper_prepared_z23_dir>` is the output of `data_prep/prepare_seagrassmapper.py`.

Requirements: numpy, pandas, scipy, pillow, matplotlib; `ks_aligned.py` also needs opencv-python.

### Sample chips

SeagrassMapper drone train:

![SeagrassMapper drone train](chips_src_train.png)

fAIr z23 train:

![fAIr z23 train](compare_fair_z23/chips_fair_train.png)

fAIr split map (blue = train, orange = val, red = test):

![fAIr split map](compare_fair_z23/fair_split_map.png)
