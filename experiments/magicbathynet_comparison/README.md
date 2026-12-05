# MagicBathyNet: data distribution review

This folder reviews the distribution of **MagicBathyNet** ([pagraf/MagicBathyNet](https://github.com/pagraf/MagicBathyNet); Agrafiotis et al., IGARSS 2024; data from [Zenodo 16753753](https://zenodo.org/records/16753753), `MagicBathyNet.zip`, 5.9 GB). The review covers every chip in the dataset (12,553 image patches).

- **Scripts and outputs:** listed in section 9, with the full run order to reproduce every number.
- **Outputs:** the distribution review is in `out/`; the fAIr z23 comparisons are in the `compare_fair_z23*/` folders.
- **Location:** in this repo the folder is `experiments/magicbathynet_comparison/`. It was built locally as `Downloads/fairr/magicbathynet_analysis/`, and the commands in section 9 use that local layout (see the note there).
- **Groups:** a group is area × modality × split. The split comes from the dataset's own `[modality]_split_pixel_class.txt` and `[modality]_split_bathymetry.txt` files.

**Main finding:** the seabed-class labels are **sparse point labels, not masks.** The whole dataset has about 1,450 labelled pixels: 697 in Agia Napa and 753 in Puck Lagoon. Each point covers exactly one pixel, in every modality. Puck Lagoon has a **median of 1 labelled pixel per chip**. Seagrass is therefore 0.1–1% of all pixels, even though it is 17% (Agia Napa) or 57% (Puck Lagoon) of the labelled points.

**Other problems:**
- **The split is random and the chips share edges.** Every Agia Napa test chip and 88–93 of the 100 Puck Lagoon test chips touch a training chip.
- **The two areas are radiometrically almost disjoint.** Sentinel-2 KS D is 0.94–0.96 on all pixels and 1.00 on seagrass pixels.

---

## 1. Inventory (as shipped)

| Area | Modality | Images | Size | GSD | dtype | CRS | Labelled (gts) | Depth files (with valid px) | All-black images |
|---|---|---|---|---|---|---|---|---|---|
| Agia Napa (Cyprus) | aerial | 41 | 720×720 | 0.25 m | uint8 | EPSG:32636 | 35 | 40 (40) | 0 (18 partly black) |
| Agia Napa | SPOT-6 | 1,285 | 30×30 | 6 m | uint16 | EPSG:32636 | 35 | 82 (82) | 0 |
| Agia Napa | Sentinel-2 | 1,285 | 18×18 | 10 m | uint16 | EPSG:32636 | 35 | 82 (82) | 0 (18 partly black) |
| Puck Lagoon (Poland) | aerial | 3,314 | 720×720 | 0.25 m | uint8 | EPSG:25834 | 498 | 3,314 (3,154) | **1,126** (796 partly) |
| Puck Lagoon | SPOT-6 | 3,314 | 30×30 | 6 m | uint16 | EPSG:25834 | 497 | 3,314 (3,004) | 0 |
| Puck Lagoon | Sentinel-2 | 3,314 | 18×18 | 10 m | uint16 | EPSG:25834 | 498 | 3,314 (2,974) | 0 |

These counts match the paper. The 3,355 triplets are 3,314 Puck Lagoon + 41 Agia Napa. The 1,244 Sentinel-2/SPOT-6 pairs are Agia Napa chips with no aerial image (1,285 − 41). The 533 labelled chips are 35 + 498. Every chip covers 180×180 m.

**Problems with the files themselves:**
- `agia_napa/gts/spot6/gts_531.tif` is corrupt (GDAL can't open it) and `gts_530.tif` is missing. Neither chip is labelled.
- The `gts` files carry no CRS (images and depth do).
- The 1,126 all-black Puck Lagoon aerial images are byte-identical (one md5 group). None is in an aerial split, but 855 of their IDs are in the Sentinel-2 bathymetry split, so fusion pipelines that load all three modalities by ID will hit black aerial inputs.
- No other duplicates were found.

## 2. Splits

| Area | Task | Modality | Train | Test | In both |
|---|---|---|---|---|---|
| Agia Napa | classification and bathymetry | all three | 28 | 7 | 0 |
| Puck Lagoon | classification | aerial / Sentinel-2 | 398 | 100 | 0 |
| Puck Lagoon | classification | SPOT-6 | 397 | 100 | 0 |
| Puck Lagoon | bathymetry | aerial | 1,575 | 396 | 0 |
| Puck Lagoon | bathymetry | Sentinel-2 | 2,256 | 566 | 0 |
| Puck Lagoon | bathymetry | SPOT-6 | 2,280 | 572 | 0 |

- The splits come from `train_test_split(test_size=0.2, random_state=1)` in `tools.py`. It is a **random split over a contiguous 180 m grid**.
- Agia Napa uses one split for both tasks. Its bathymetry split covers only the 35 labelled chips, although 82 Sentinel-2/SPOT-6 chips have depth.

**Spatial leakage** (`out/spatial_leakage.csv`, `out/split_maps.png`):

| Area / task | Test chips touching a train chip (edge or corner) | Median distance to nearest train chip |
|---|---|---|
| Agia Napa, both tasks | 7 / 7 | 180 m (adjacent) |
| Puck Lagoon classification | 93 / 100 (88 for SPOT-6) | 180 m |
| Puck Lagoon bathymetry | 396/396, 566/566, 572/572 | 180 m |

No chips overlap; the grid has no overlap. But all 35 Agia Napa labelled chips sit in a single cluster of about 1.5 km on a coastline of about 18 km (`split_maps.png`). Test scores are therefore within-site interpolation, not generalisation.

## 3. Seabed classes: point-level breakdown

The labels are single pixels. A connected-component check found blob size 1 in every modality. The aerial label has the same number of points as the Sentinel-2 one, so the aerial mask is 99.996% "undefined".

**Labelled points by class** (aerial; the other modalities differ by ±1–2 points from rasterisation):

| Area | Split | Chips | Points | Points per chip (median, min–max) | Seagrass | Rock | Macroalgae | Sand |
|---|---|---|---|---|---|---|---|---|
| Agia Napa | train | 28 | 547 | 22 (1–50) | 81 (14.8%) | 193 (35.3%) | 75 (13.7%) | 198 (36.2%) |
| Agia Napa | test | 7 | 150 | 19 (1–43) | 37 (24.7%) | 58 (38.7%) | 7 (4.7%) | 48 (32.0%) |
| Puck Lagoon | train | 398 | 603 | 1 (1–7) | 350 (58.0%) | – | – | 253 (42.0%) |
| Puck Lagoon | test | 100 | 150 | 1 (1–6) | 78 (52.0%) | – | – | 72 (48.0%) |

**Share of all pixels in a chip that are labelled:**

| Area | Aerial | SPOT-6 | Sentinel-2 |
|---|---|---|---|
| Agia Napa | 0.004% | 2.2% | 6.1% |
| Puck Lagoon | <0.001% | 0.17% | 0.47% |

**Per chip:**
- **Chips with no seagrass point:** Agia Napa 17/35 (test 4/7); Puck Lagoon 184/498.
- **Chips with seagrass as the only labelled class:** Puck Lagoon has 57 (aerial), 266 (Sentinel-2) and 62 (SPOT-6). Most of these chips have exactly one point.
- **Classes per chip in Agia Napa:** 1 class in 5 chips, 2 in 6, 3 in 19 and 4 in 5. Puck Lagoon has 451 single-class and 47 two-class chips.

**Problems with the classes:**
- **Train/test class mix differs in Agia Napa.** Seagrass is 15% of train points vs 25% of test points, and macroalgae 14% vs 5%; the test set has only 7 macroalgae points. Per-class test metrics for Agia Napa rest on 7–58 points.
- **Labels don't line up exactly across modalities.** For the same chip ID, the per-chip seagrass share has Spearman 0.94–1.00 between modalities (`out/cross_modality.csv`), but the counts shift. For example, Puck Lagoon test seagrass is 78 points in aerial and 91 in SPOT-6. Chip footprints line up to within 2 cm.
- **The repo's `convert_from_color` maps any unknown colour to class 0.** In Agia Napa class 0 is seagrass. No off-palette pixels were found (0.0% everywhere), so this has no effect on the current data.
- **The class names don't match the README.** The repo's `LABELS` call Puck Lagoon class 1 "poseidonia"; the README calls it eelgrass/pondweed.

## 4. Imagery and depth statistics per group

Full table: `out/group_stats.csv`. Labelled-point medians come from `out/label_points.csv`.

**Median image value at labelled points (R / G / B):**

| Area | Modality | Seagrass | Sand | Rock | Macroalgae |
|---|---|---|---|---|---|
| Agia Napa | aerial (0–255) | 25 / 95 / 150 | 42 / 188 / 217 | 39 / 143 / 157 | 36 / 94 / 104 |
| Agia Napa | SPOT-6 | 225 / 415 / 611 | 242 / 757 / 938 | 263 / 702 / 764 | 310 / 698 / 709 |
| Agia Napa | Sentinel-2 | 256 / 160 / **24** | 602 / 516 / **33** | 410 / 471 / 49 | 369 / 469 / 84 |
| Puck Lagoon | aerial | 51 / 78 / 85 | 101 / 119 / 94 | – | – |
| Puck Lagoon | SPOT-6 | 229 / 420 / 386 | 419 / 658 / 540 | – | – |
| Puck Lagoon | Sentinel-2 | 1378 / 1474 / 1247 | 1564 / 1763 / 1458 | – | – |

**Radiometry is inconsistent between areas:**
- **Agia Napa Sentinel-2 "blue" is almost zero (24–84).** Its red is 250–600. Water should be brightest in blue, so the band order or processing should be checked.
- **Puck Lagoon Sentinel-2 values are about 1,000 higher**, which looks like the L2A `BOA_ADD_OFFSET`. Its normalisation file starts at a minimum of 1192 / 1213 / 1135.
- **The Agia Napa SPOT-6 normalisation file is probably wrong.** Its maximums equal the Sentinel-2 ones exactly (2311.665 / 2110.53 / 1796.814), which looks like a copy-paste error.

**Depth (m, negative = below water):**

| Group | Chip-mean depth, median (range) | Deepest | Valid pixels per chip |
|---|---|---|---|
| Agia Napa aerial | −5.8 (−19.0 … −1.1) | −23.7 | **2%** (sparse LiDAR points) |
| Agia Napa Sentinel-2/SPOT-6 | −12.0 (−29.5 … −0.9) | −30.4 | 74% |
| Puck Lagoon aerial/Sentinel-2/SPOT-6 | −2.9 (−8.5 … +13.3) | −13.5 | 79% |

- **Agia Napa is deep, clear water; Puck Lagoon is shallow (mostly 1–5 m).** Labelled Puck Lagoon seagrass points sit at a median of −1.8 m and sand at −1.0 m. Agia Napa Sentinel-2 seagrass sits at −12.3 m.
- **Agia Napa aerial depth is almost empty.** Only 22 of its 697 labelled points have a valid aerial depth.
- **Puck Lagoon depth has positive outliers** (land or bad values). 375 aerial chips have depth > 0, 181 have > +2 m, and the maximum is **+64 m**. 14 aerial and 24 Sentinel-2/SPOT-6 chips are entirely positive. 221 (aerial) and 87–90 (satellite) chips with positive values are in the bathymetry splits. The repo's metric masks only `== 0`, so these values enter training and RMSE.

## 5. KS statistics

D is the largest gap between two distributions: 0 means identical, 1 means no overlap. Pixel KS uses up to 1,500 sampled pixels per chip, and all labelled points for per-class tests.

- Chip level: `out/ks_chip_level.csv`, with matrices in `out/ks_matrices.txt`.
- Pixel level: `out/ks_pixel_level.csv`.

### 5.1 Train vs test (classification split): small, as expected from a random split

| Group | Pixel R / G / B / depth | Chip-level brightness / seagrass share |
|---|---|---|
| Agia Napa aerial | 0.15 / 0.06 / 0.12 / 0.11 | 0.21 / 0.25 (n = 28 vs 7, not significant) |
| Agia Napa SPOT-6 | 0.16 / 0.13 / 0.08 / 0.09 | 0.21 / 0.14 |
| Agia Napa Sentinel-2 | 0.07 / 0.11 / 0.16 / 0.09 | 0.21 / 0.14 |
| Puck Lagoon aerial | 0.04 / 0.08 / 0.10 / 0.02 | 0.08 / 0.03 |
| Puck Lagoon SPOT-6 | 0.03 / 0.04 / 0.03 / 0.02 | 0.08 / 0.08 |
| Puck Lagoon Sentinel-2 | 0.03 / 0.04 / 0.03 / 0.02 | 0.08 / 0.02 |

Puck Lagoon bathymetry train vs test is D ≤ 0.08 on every variable. The only significant one is Sentinel-2 depth_std (D = 0.077, p = 0.009).

### 5.2 Labelled chips vs the unlabelled pool: the labelled chips are not representative

| Group | Pixel R / G / B / depth | Chip-level sharpness |
|---|---|---|
| Agia Napa Sentinel-2 | 0.47 / 0.51 / 0.20 / 0.37 | 0.56 |
| Agia Napa SPOT-6 | 0.44 / 0.52 / 0.48 / 0.37 | 0.52 |
| Puck Lagoon Sentinel-2 | 0.30 / 0.35 / 0.36 / **0.91** | 0.42 |
| Puck Lagoon SPOT-6 | 0.39 / 0.38 / 0.36 / **0.91** | 0.42 |
| Puck Lagoon aerial | 0.12 / 0.08 / 0.12 / 0.62 | 0.50 |

All are significant at p < 0.01. The labelled Puck Lagoon chips sit in a very different depth range from the rest of the lagoon (D ≈ 0.91). A classifier trained on them will be extrapolating over most of the area.

### 5.3 Agia Napa vs Puck Lagoon: cross-site transfer gap

| Modality | All pixels R / G / B / depth | Seagrass pixels R / G / B / depth | Sand pixels R / G / B / depth |
|---|---|---|---|
| Aerial | 0.47 / 0.71 / 0.84 / 0.45 | 0.82 / 0.48 / 0.86 / – | 0.59 / 0.80 / 0.98 / 0.89 |
| SPOT-6 | 0.55 / 0.26 / 0.81 / 0.60 | 0.42 / 0.24 / 0.94 / 0.90 | 0.57 / 0.16 / 0.74 / 0.90 |
| Sentinel-2 | 0.96 / 0.94 / 0.94 / 0.60 | **1.00 / 1.00 / 1.00** / 0.93 | 0.96 / 0.96 / 0.99 / 0.90 |

At chip level (classification train sets), Sentinel-2 brightness D is 1.00, aerial 0.87 and SPOT-6 0.50. Depth-mean D is 0.68 for all three.

**SPOT-6 G is the only band where the two sites overlap substantially** (D 0.16–0.26). Sentinel-2 has no overlap at all, so a Sentinel-2 model trained on one site cannot be applied to the other without radiometric harmonisation.

### 5.4 Class separability (pixel KS between classes, same area and modality)

| Pair | Aerial R / G / B | SPOT-6 R / G / B | Sentinel-2 R / G / B | Depth (Sentinel-2) |
|---|---|---|---|---|
| Puck Lagoon seagrass vs sand | 0.76 / 0.72 / 0.29 | 0.53 / 0.50 / 0.51 | 0.50 / 0.48 / 0.53 | 0.41 |
| Agia Napa seagrass vs sand | 0.49 / 0.96 / 0.93 | 0.40 / 0.63 / 0.78 | 0.76 / 0.61 / 0.31 | 0.48 |
| Agia Napa seagrass vs rock | 0.47 / 0.82 / 0.28 | 0.60 / 0.71 / 0.63 | 0.58 / 0.72 / 0.53 | 0.73 |
| Agia Napa seagrass vs macroalgae | 0.48 / 0.24 / 0.56 | 0.69 / 0.86 / 0.62 | 0.54 / 0.86 / 0.57 | 0.81 |
| Agia Napa rock vs macroalgae | 0.12 / 0.66 / 0.59 | 0.22 / 0.18 / 0.28 | 0.22 / 0.21 / 0.23 | 0.32 |
| Agia Napa rock vs sand | 0.09 / 0.51 / 0.81 | 0.23 / 0.18 / 0.46 | 0.44 / 0.21 / 0.27 | 0.31 |

- **Seagrass is the most separable class** in both areas.
- **Rock, macroalgae and sand overlap heavily in the satellite data** (D 0.18–0.46). Expect confusion among them.
- **Depth separates Agia Napa seagrass well** (D 0.73–0.81 against rock and macroalgae). Seagrass sits deeper.

## 6. Chips

The chip figures show 8 labelled chips per area/modality/split, sorted by seagrass share. Rows are image (2–98% stretch), label and depth. Files: `out/chips_{AN,PL}_{aerial,spot6,s2}_{train,test}.png`.

- **Agia Napa aerial:** several chips contain land (houses, fields: 349, 359), and 18/41 have large black no-data wedges (352, 371, 421). Label dots are hard to see at 720 px. Depth is scattered LiDAR points.
- **Puck Lagoon Sentinel-2 / SPOT-6:** 1–7 coloured pixels on an otherwise black mask. The chip images are noisy at 18×18 px.

Pixel histograms by area and modality, all pixels and seagrass only: `out/histograms_area_mod.png`.

## 7. Implications

1. **Train with sparse supervision.** Use a loss only on labelled pixels with "undefined" ignored, as the repo does with `WEIGHTS[undefined] = 0`. With about 600 labelled pixels for training, the class task is tiny. The bathymetry task has far more labels (dense depth).
2. **Use a spatial split for honest metrics.** Block or cluster splits would avoid every test chip having a training neighbour; Agia Napa needs a separate hold-out area.
3. **Clean the depth data.** Mask depth > 0 and the +64 m outliers. Drop black aerial chips when using all three modalities.
4. **Harmonise radiometry per area and sensor** before any cross-site use. Check Agia Napa Sentinel-2 band order and the SPOT-6 normalisation file.
5. **Report class metrics carefully.** Agia Napa per-class test metrics rest on 7 chips, and the test set has 7 macroalgae points.

## 8. Comparison with fAIr z23

See `compare_fair_z23/README.md`. MagicBathyNet aerial is 13.5× coarser than fAIr z23 (one fAIr chip = 19×19 aerial px). Its labels are about 1,450 points in total, and raw aerial seagrass pixels do not overlap fAIr's (KS D = 1.00 in red). It is not recommended for z23 pretraining. Puck Lagoon satellite data aligns only on paper: seagrass D is 0.09–0.14 after histogram matching on the labelled chips, but 0.31–0.47 on the whole lagoon and 0.16–0.87 per depth band. The Puck Lagoon-only comparison is in `compare_fair_z23_puck_lagoon/README.md`.

The Agia Napa-only comparison is in `compare_fair_z23_agia_napa/README.md`. It is the furthest from fAIr of anything compared: after alignment, aerial seagrass D is 0.73–0.91 in green and blue, no depth band is close, and pooled background looks close only through an averaging effect.

## 9. Reproducing this analysis

### 9.1 Setup

- **Python:** 3 with `numpy pandas scipy matplotlib pillow rasterio opencv-python`. `rasterio` was installed with `pip install rasterio`.
- **Dataset:** download [Zenodo 16753753](https://zenodo.org/records/16753753) → `MagicBathyNet.zip` (5,945,227,754 bytes) into `data/` and extract it to `data/extracted/` (35,297 entries). The second file in that record, `MagicBathyNet_extension_for_Swin-BathyUNet.zip`, is **not** used.
- **Repo:** cloned into `src/MagicBathyNet` (`git clone --depth 1 https://github.com/pagraf/MagicBathyNet.git`) for reference only. The analysis reads none of its code; the repo-code findings in sections 2–3 (random `train_test_split`, `convert_from_color` defaulting to class 0, normalisation files) come from reading `tools.py` and the two notebooks.
- **Running:** all scripts are run with `python -I`, since the data is downloaded. Paths below are relative to the local workspace `Downloads/fairr`. There, `magicbathynet_analysis/` is this folder, `fair_v2_no55909/fair_v2_z23` is the fAIr z23 dataset, and `seagrassmapper_analysis/compare_fair_z23/per_chip_combined.csv` is the same file as `experiments/seagrassmapper_comparison/compare_fair_z23/per_chip_combined.csv` in this repo. The scripts locate `out/` relative to their own folder, so they must stay next to it.

### 9.2 Run order

| Step | Command | Writes | Time |
|---|---|---|---|
| 1. Check files | `python -I magicbathynet_analysis/check_tiffs.py magicbathynet_analysis/data/extracted/MagicBathyNet` | console: 1 unreadable file (`agia_napa/gts/spot6/gts_531.tif`), 1 missing gts (`agia_napa/gts/spot6/gts_530.tif`) | ~1 min |
| 2. Per-chip statistics | `python -I magicbathynet_analysis/analyze_magicbathynet.py magicbathynet_analysis/data/extracted/MagicBathyNet magicbathynet_analysis/out` | `out/per_chip.csv`, `out/pixel_samples.npz`, `out/split_files.json` | ~20 min |
| 3. Summaries, KS, plots | `python -I magicbathynet_analysis/summarize_magicbathynet.py magicbathynet_analysis/data/extracted/MagicBathyNet magicbathynet_analysis/out` | all other `out/` tables and figures (9.3) | ~5 min |
| 4. Label points | `python -I magicbathynet_analysis/extract_label_points.py magicbathynet_analysis/data/extracted/MagicBathyNet magicbathynet_analysis/out` | `out/label_points.csv` | ~5 min |
| 5. fAIr comparison, both areas | `python -I magicbathynet_analysis/compare_fair_mbn.py fair_v2_no55909/fair_v2_z23 magicbathynet_analysis/data/extracted/MagicBathyNet magicbathynet_analysis/out/per_chip.csv seagrassmapper_analysis/compare_fair_z23/per_chip_combined.csv magicbathynet_analysis/compare_fair_z23` | `compare_fair_z23/*` | ~30 min |
| 6. Chip figure, both areas | `python -I magicbathynet_analysis/chips_fair_vs_mbn.py fair_v2_no55909/fair_v2_z23 seagrassmapper_analysis/compare_fair_z23/per_chip_combined.csv magicbathynet_analysis/data/extracted/MagicBathyNet magicbathynet_analysis/compare_fair_z23` | `compare_fair_z23/chips_fair_vs_mbn_aerial.png` | <1 min |
| 7. Puck Lagoon only | step 5 with output dir `magicbathynet_analysis/compare_fair_z23_puck_lagoon` and a last argument `PL`; then `python -I magicbathynet_analysis/depth_strata.py magicbathynet_analysis/compare_fair_z23_puck_lagoon PL -1,-2,-3`; then step 6's inputs with `chips_fair_vs_pl.py ... magicbathynet_analysis/compare_fair_z23_puck_lagoon PL` | `compare_fair_z23_puck_lagoon/*` | ~25 min |
| 8. Agia Napa only | step 5 with output dir `magicbathynet_analysis/compare_fair_z23_agia_napa` and a last argument `AN`; then `python -I magicbathynet_analysis/depth_strata.py magicbathynet_analysis/compare_fair_z23_agia_napa AN -5,-10,-15`; then `chips_fair_vs_pl.py ... magicbathynet_analysis/compare_fair_z23_agia_napa AN` | `compare_fair_z23_agia_napa/*` | ~10 min |

**Inputs from elsewhere in the project:**
- **fAIr z23 dataset:** `fair_v2_no55909/fair_v2_z23` (train / validation / test, each with `chips/` and `labels/labels.geojson`).
- **fAIr per-chip statistics:** `seagrassmapper_analysis/compare_fair_z23/per_chip_combined.csv`, produced by the SeagrassMapper comparison (`compare_fair_sm.py`). It is reused so the fAIr chip-level numbers are identical across all comparisons. The fAIr *pixel* histograms are recomputed by `compare_fair_mbn.py`, and they reproduce the SeagrassMapper README values (seagrass R mean 139 vs background 151).

**Notes on how the scripts evolved:**
- **The first run of step 2 crashed** on the corrupt `gts_531.tif`. `analyze_magicbathynet.py` now records unreadable labels in a `gts_error` column and continues.
- **The second run was stopped by Claude Code** because the machine was low on memory. The pixel samples are now stored as float32 and limited to `PIX_SAMPLE = 1500` pixels per chip (previously 4,000, float64). Per-class samples are `PIX_SAMPLE // 4` per chip. All pixel-level KS in section 5 come from this sampled run. The comparison scripts (steps 5–8) use exact full-pixel histograms instead.
- **`pl_depth_strata.py`** produced the Puck Lagoon `ks_by_depth_band.csv`, with seagrass and sand only. It was later generalised into `depth_strata.py`, which also splits background by class. Re-running step 7 with `depth_strata.py` gives the same seagrass and sand numbers plus a "background (all non-seagrass)" row identical to sand, because Puck Lagoon has only sand as background.
- **Area filter:** `compare_fair_mbn.py` takes an optional sixth argument (`PL` or `AN`). Without it, both areas are processed. The area-only runs reproduce the combined run's rows exactly (largest difference 0.000).

### 9.3 Files

**Scripts (this folder):**

| Script | Purpose |
|---|---|
| `check_tiffs.py` | Find unreadable GeoTIFFs and images without a label file |
| `analyze_magicbathynet.py` | Read every chip (image, gts, depth); per-chip statistics; split membership; sampled pixels for KS |
| `summarize_magicbathynet.py` | Inventory, class distribution, group statistics, chip-level and pixel-level KS, spatial leakage, cross-modality consistency, duplicates, figures |
| `extract_label_points.py` | One row per labelled pixel: class, image value, depth |
| `compare_fair_mbn.py` | fAIr z23 vs MagicBathyNet: exact histograms, KS at raw / resolution / histogram-match / per-chip-standardise levels, separability, chip-level KS, resolution table, histogram figures |
| `chips_fair_vs_mbn.py` | Chip figure for both areas: fAIr chips, plus aerial chips with the fAIr footprint |
| `chips_fair_vs_pl.py` | Chip figure for one area (`PL` default, or `AN`): fAIr, aerial plus 19 px crop, SPOT-6, Sentinel-2 |
| `depth_strata.py` | KS of label points vs fAIr by depth band and class, after histogram matching (both mapping sources) |
| `pl_depth_strata.py` | Earlier Puck Lagoon-only version of `depth_strata.py` |

**`out/` (distribution review):**

| File | Content |
|---|---|
| `per_chip.csv` | One row per image chip (12,553): area, modality, id, raster metadata, R/G/B mean/std/p2/p98, brightness, sharpness, no-data fraction, split membership (`split_pc`, `split_ba`), class fractions (`cls_*`), `annotated_frac`, depth min/max/mean/std/valid fraction/positive fraction |
| `pixel_samples.npz` | Sampled pixel values per group (`<area>_<mod>`, `…|train/test/none`, `…|<class>`) and variable (R, G, B, depth). **Not in git** (127 MB, over GitHub's file limit); step 2 regenerates it |
| `split_files.json` | Counts parsed from each split file, plus train/test overlap and duplicate IDs |
| `inventory.csv` | Section 1 table |
| `class_distribution.csv` | Section 3: class shares per area, modality and split (% of pixels and % of labelled points), coverage bins, classes per chip |
| `group_stats.csv` | Section 4: image and depth statistics per area × modality × split, for both tasks |
| `label_points.csv` | Every labelled pixel with class, image value and depth (sections 3–5, and the comparisons) |
| `ks_chip_level.csv` | Chip-level KS: train vs test, labelled vs unlabelled, Agia Napa vs Puck Lagoon |
| `ks_pixel_level.csv` | Pixel-level KS: train vs test, labelled vs unlabelled, Agia Napa vs Puck Lagoon (all, seagrass, sand), class vs class |
| `ks_matrices.txt` | Chip-level KS D matrices across all area × modality × split groups (seagrass share, brightness, mean depth, sharpness) |
| `spatial_leakage.csv` | Section 2: test chips overlapping or touching a training chip; nearest-train distance |
| `cross_modality.csv` | Per-chip seagrass share agreement between modalities; footprint offsets |
| `duplicates.csv` | md5 duplicate groups of image content (the 1,126 black Puck Lagoon aerial images) |
| `summary.json` | Inventory, class distribution, leakage, cross-modality and duplicates in one file |
| `split_maps.png` | Train/test/unlabelled chip positions per area and task |
| `histograms_area_mod.png` | Pixel histograms per area and modality (all and seagrass) |
| `chips_{AN,PL}_{aerial,spot6,s2}_{train,test}.png` | 8 labelled chips per group: image (2–98% stretch), label, depth |

**Comparison folders:** each `compare_fair_z23*/README.md` lists its own files. All three also contain `histograms.npz`: exact per-band histograms used for the KS. The keys are `<group>__<all|pos|neg>` (65,536 value bins) and `<group>__z_<all|pos|neg>` (400 bins over −5…5 standard deviations); groups are `fair_train`, `fair_train@25cm` and `<area>_<mod>:<all|labelled|train|test>`. The two area-only folders also have `run.log`, the console output of `compare_fair_mbn.py`. In `compare_fair_z23/histograms.npz` the value histograms were truncated to the first 4,096 bins when saved; this affects only the saved file, not the KS, which was computed on the full histograms.

**Not in git:** `data/` (the 5.9 GB zip and its extraction; re-download from Zenodo), `src/` (the upstream repo clone) and `out/pixel_samples.npz`.
