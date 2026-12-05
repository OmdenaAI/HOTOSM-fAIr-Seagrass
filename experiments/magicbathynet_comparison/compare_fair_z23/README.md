# MagicBathyNet vs fAIr z23: data distribution and comparison

This folder compares **MagicBathyNet** ([pagraf/MagicBathyNet](https://github.com/pagraf/MagicBathyNet); Agrafiotis et al., IGARSS 2024; distribution review in `../README.md`) with **fAIr z23**, the Timor-Leste seagrass dataset (`fair_v2_no55909/fair_v2_z23`). The method is the same as the SeagrassMapper comparison (`seagrassmapper_analysis/compare_fair_z23`), so the numbers can be read side by side.

- **Scripts:** `../compare_fair_mbn.py` (KS, histograms, resolution) and `../chips_fair_vs_mbn.py` (chip figure).
- **fAIr side:** all 2,217 fAIr train chips, with labels rasterised from `train/labels/labels.geojson`, exactly as in `ks_aligned.py`. fAIr's own statistics reproduce the SeagrassMapper README: seagrass R 139 vs background 151.
- **MagicBathyNet side:** every chip of every area and modality. Seagrass and background pixels are its **labelled points only**, because MagicBathyNet has no masks.

**Main finding: MagicBathyNet is not a good pretraining source for fAIr z23.** It is further from fAIr than SeagrassMapper was on almost every axis, and SeagrassMapper drone pretraining already failed to help (−0.009 F1, see `seagrassmapper_analysis/README.md` section 5).
- **Resolution:** the finest MagicBathyNet modality (aerial, 25 cm/px) is **13.5× coarser** than fAIr z23 (1.85 cm/px). One fAIr chip is only **19×19 aerial pixels**, and less than one Sentinel-2 or SPOT-6 pixel. SeagrassMapper drone needed a 1.6× upsample; MagicBathyNet would need 13.5×.
- **Labels:** about 1,450 single-pixel points in the whole dataset, against dense polygons covering 60% of fAIr pixels. There is nothing to train a segmentation decoder on.
- **Colour, raw:** aerial pixels don't overlap fAIr at all (seagrass pixel KS D = **1.00** in red at both sites).
- **Colour, aligned:** after alignment, the seagrass gap that remains is as large as or larger than SeagrassMapper's (Agia Napa aerial G 0.73–0.91; Puck Lagoon aerial 0.23–0.32).
- **Habitat:** Mediterranean *Posidonia oceanica* at 2–30 m depth, and Baltic eelgrass/pondweed at 1–3 m, vs tropical seagrass in clear shallow water.

The only part that is reasonably close after colour alignment is **Puck Lagoon** (aerial, and Sentinel-2/SPOT-6 after per-chip standardisation). Even there, the resolution and label gaps rule it out for z23 segmentation pretraining.

---

## 1. Datasets at a glance

| | fAIr z23 | MagicBathyNet Agia Napa | MagicBathyNet Puck Lagoon |
|---|---|---|---|
| Location | Timor-Leste (about 125.69°E, 8.53°S) | Cyprus (Mediterranean) | Poland (Baltic lagoon) |
| Habitat | tropical seagrass, clear shallow water | *Posidonia* meadows plus rock, macroalgae, sand; clear, deep | eelgrass/pondweed plus sand; turbid, very shallow |
| Depth at labelled seagrass | not given | median −12.3 m (Sentinel-2 depth) | median −1.8 m |
| Sensor | drone (OAM) | aerial orthophoto, SPOT-6, Sentinel-2 | same |
| Chip | 256×256 GeoTIFF RGB uint8 | 720 px (aerial, uint8), 30 px (SPOT-6, uint16), 18 px (Sentinel-2, uint16) | same |
| Labels | GeoJSON polygons, dense: 60% seagrass pixels | RGB raster with **single-pixel points**: 697 points, 4 classes | single-pixel points: 753 points, 2 classes |
| Chips (labelled) | 2,217 train / 363 val / 409 test (all labelled) | 41 aerial and 1,285 Sentinel-2/SPOT-6 (35 labelled: 28 train / 7 test) | 3,314 per modality (498 labelled: 398 / 100) |
| Split | spatial blocks with buffer; no test chip touches train | random; every test chip touches a train chip | random; 88–93 of 100 test chips touch a train chip |

## 2. Resolution and ground area per chip (computed)

Source: `resolution.csv`. fAIr resolution comes from the tile row; MagicBathyNet's from the GeoTIFF transforms.

| Group | Chips | Chip size (px) | Ground resolution | × fAIr pixel size | Chip width | Chip area vs one fAIr chip | Equivalent zoom (fAIr latitude) | One fAIr chip at this resolution |
|---|---|---|---|---|---|---|---|---|
| fAIr z23 train / val / test | 2,217 / 363 / 409 | 256 | 1.85 cm | 1× | 4.72 m | 1× | z23 | 256 px |
| MagicBathyNet aerial (both areas) | 41 + 3,314 | 720 | 25 cm | **13.5×** | 180 m | **1,452×** | **z19.2** | **19 px** |
| MagicBathyNet SPOT-6 | 1,285 + 3,314 | 30 | 6 m | 325× | 180 m | 1,452× | z14.7 | 0.8 px |
| MagicBathyNet Sentinel-2 | 1,285 + 3,314 | 18 | 10 m | 542× | 180 m | 1,452× | z13.9 | 0.5 px |

- At their own latitude, MagicBathyNet aerial is z19.0 in Cyprus and z18.5 in Poland.
- **Matching the two by resolution:** to bring MagicBathyNet aerial to z23, a 19 px crop would have to be upsampled to 256 px (13.5×). The reverse is to downsample fAIr to 25 cm, which turns each fAIr chip into 19×19 px. The "resolution" KS level below uses that downsampled fAIr.
- **Comparison with SeagrassMapper:** drone chips were z22-equivalent (1.6× from z23), and aerial chips z20 (6.8×).

## 3. Class distribution

| | fAIr z23 train | Agia Napa (all labelled, train) | Puck Lagoon (all labelled, train) |
|---|---|---|---|
| What is counted | rasterised polygon pixels | labelled points | labelled points |
| Seagrass share | **60.4% of pixels**, median 64.6% per chip | 14.8% of points (81/547); 0.004% of aerial pixels | 58.0% of points (350/603); <0.001% of aerial pixels |
| Other classes | background (sand or bare) | rock 35%, sand 36%, macroalgae 14% | sand 42% |
| Labels per chip | dense (65,536 px) | median 22 points | median **1** point |
| Chips with no seagrass | 4 of 2,217 | 13 of 28 | 146 of 398 |

A chip-level KS on "seagrass share" (`ks_chip_vs_fair_train.csv`) gives D = 0.66 for Agia Napa and 0.54 for Puck Lagoon. The two measure different things, though: the share of points vs the share of pixels. Puck Lagoon's median of 100% just reflects one point per chip.

## 4. MagicBathyNet vs fAIr z23

### 4.1 Pixel KS D vs fAIr train: raw

This is valid only for the aerial modality, since Sentinel-2 and SPOT-6 are 16-bit reflectance on a different scale. Source: `ks_pixel_vs_fair_train.csv`, rows "raw" and "resolution".

| MagicBathyNet group | All pixels R / G / B | Seagrass pixels R / G / B | Background pixels R / G / B |
|---|---|---|---|
| Agia Napa aerial (all) | 0.87 / 0.31 / 0.58 | **1.00** / 0.95 / 0.35 | 0.98 / 0.30 / 0.53 |
| Agia Napa aerial (train) | 0.89 / 0.32 / 0.61 | 1.00 / 0.95 / 0.26 | 0.98 / 0.30 / 0.53 |
| Puck Lagoon aerial (all) | 0.91 / 0.85 / 0.95 | **1.00 / 0.99 / 1.00** | 0.82 / 0.64 / 0.94 |
| Puck Lagoon aerial (train) | 0.90 / 0.81 / 0.96 | 1.00 / 0.99 / 1.00 | 0.81 / 0.62 / 0.93 |
| *For reference: SeagrassMapper drone train* | *0.54 / 0.28 / 0.76* | *0.84 / 0.70 / 0.85* | *0.51 / 0.19 / 0.76* |

- **Downsampling fAIr to 25 cm changes almost nothing.** D moves by at most 0.04, and fAIr vs its own downsampled version has D of only 0.03–0.04. As with SeagrassMapper, **resolution is not what drives the colour gap.**
- **The colour levels are far apart:**
  - fAIr is a narrow grey peak at about 140 in all three bands.
  - Agia Napa aerial is saturated cyan: red mostly 20–60, blue 150–230.
  - Puck Lagoon aerial is dark olive: red about 60, green about 100, blue about 95.
- **Seagrass is very dark in MagicBathyNet but not in fAIr.** Seagrass red averages 26 in Agia Napa and 51 in Puck Lagoon, against 139 in fAIr.

### 4.2 KS after aligning the datasets

The alignment steps are the same as in `ks_aligned.py`:
- **Histogram match:** each MagicBathyNet group's channel CDF is mapped onto fAIr train's. This is the only way to compare the 16-bit satellite modalities at all.
- **Per-chip standardise:** each chip's channel minus its mean, divided by its spread, using valid pixels only.

| MagicBathyNet group (train) | Histogram match: seagrass R / G / B | Histogram match: background R / G / B | Per-chip: seagrass R / G / B | Per-chip: background R / G / B |
|---|---|---|---|---|
| Agia Napa aerial | 0.27 / **0.75** / 0.37 | 0.23 / 0.20 / 0.15 | 0.18 / **0.91 / 0.89** | 0.24 / 0.19 / 0.15 |
| Agia Napa SPOT-6 | 0.17 / 0.35 / 0.46 | 0.25 / 0.19 / 0.10 | 0.19 / 0.40 / 0.53 | 0.31 / 0.23 / 0.18 |
| Agia Napa Sentinel-2 | 0.36 / 0.32 / 0.22 | 0.18 / 0.21 / 0.20 | 0.37 / 0.19 / 0.15 | 0.22 / 0.23 / 0.33 |
| Puck Lagoon aerial | 0.23 / 0.23 / **0.05** | 0.20 / 0.19 / 0.09 | 0.28 / 0.29 / **0.03** | 0.23 / 0.26 / 0.04 |
| Puck Lagoon SPOT-6 | **0.09 / 0.10** / 0.14 | 0.12 / 0.08 / 0.14 | 0.16 / 0.23 / 0.21 | 0.11 / 0.14 / 0.14 |
| Puck Lagoon Sentinel-2 | **0.09 / 0.09** / 0.11 | 0.10 / 0.10 / 0.19 | 0.16 / 0.21 / 0.15 | 0.16 / 0.18 / 0.15 |
| *SeagrassMapper drone, resolution-aligned* | *0.19 / 0.33 / 0.11* | *0.11 / 0.10 / 0.09* | *0.08 / 0.07 / 0.05* | *0.14 / 0.14 / 0.12* |

All-pixel D after alignment is 0.00–0.12 (0.00–0.03 for histogram match, apart from Agia Napa SPOT-6 R at 0.10). That is near zero by construction, so it isn't shown.

**How to read the numbers:**
- **The point samples are small.** MagicBathyNet seagrass and background are 37–466 points per group. At α = 0.05, D is significant only above about 0.13 (n = 118), 0.07 (n = 428) or 0.22 (n = 37). So D below about 0.1 for Puck Lagoon means "no detectable difference", not "identical".
- **Puck Lagoon after histogram matching is closest.** Sentinel-2/SPOT-6 seagrass D is 0.09–0.14, about the size of fAIr's own train vs val gap (0.09–0.14). Aerial blue, and aerial per-chip blue, are similarly close. It is still at 6–10 m (satellite) or 25 cm (aerial) resolution. **Caveat (found in the Puck Lagoon-only comparison):** this holds only when the colour mapping is built from the labelled train chips. Built from all lagoon chips, seagrass D is 0.31–0.47, and within any single depth band it is 0.16–0.87. The pooled match is an averaging effect; see `../compare_fair_z23_puck_lagoon/README.md` sections 3.1–3.2.
- **Agia Napa aerial is the furthest of anything measured, after alignment too.** Seagrass G/B D is 0.75–0.91, against 0.33 for SeagrassMapper. In its standardised chips, *Posidonia* sits on average 2.5 standard deviations below the chip mean in green and blue (−2.54 / −2.42), while fAIr seagrass sits only 0.24–0.29 below.
- **Agia Napa "background" is mixed.** It includes rock and macroalgae as well as sand, while fAIr background is mostly sand. The background gap therefore partly reflects a different class mix.

### 4.3 Seagrass vs background inside each dataset

Source: `seagrass_vs_background.csv`. Effect is the mean difference between seagrass and background divided by the background spread.

| Dataset | KS D raw R / G / B | KS D per-chip R / G / B | Seagrass mean vs background mean (R / G / B) | Effect R / G / B |
|---|---|---|---|---|
| fAIr z23 train | 0.35 / 0.33 / 0.23 | 0.33 / 0.33 / 0.27 | 139 / 140 / 141 vs 151 / 151 / 147 | −0.74 / −0.71 / −0.53 |
| fAIr @25 cm | 0.39 / 0.37 / 0.27 | 0.40 / 0.40 / 0.35 | same | −0.80 / −0.78 / −0.60 |
| Agia Napa aerial | 0.47 / 0.78 / 0.47 | 0.12 / 0.84 / 0.83 | 26 / 94 / 143 vs 47 / 155 / 173 | −0.74 / **−1.51** / −0.64 |
| Agia Napa SPOT-6 | 0.53 / 0.68 / 0.67 | 0.17 / 0.43 / 0.51 | (reflectance) | −0.40 / −1.15 / −1.09 |
| Agia Napa Sentinel-2 | 0.63 / 0.68 / 0.43 | 0.45 / 0.28 / 0.23 | (reflectance) | −1.02 / −1.15 / −0.38 |
| Puck Lagoon aerial | 0.76 / 0.72 / 0.29 | 0.70 / 0.73 / 0.33 | 51 / 79 / 84 vs 99 / 119 / 94 | **−1.61 / −1.67** / −0.54 |
| Puck Lagoon SPOT-6 | 0.53 / 0.50 / 0.51 | 0.43 / 0.52 / 0.49 | (reflectance) | −0.89 / −1.05 / −0.98 |
| Puck Lagoon Sentinel-2 | 0.50 / 0.48 / 0.53 | 0.47 / 0.49 / 0.44 | (reflectance) | −0.96 / −1.02 / −0.86 |

**Seagrass is darker than background in every dataset, but the contrast is 2–3× stronger in MagicBathyNet.** The same pattern held for SeagrassMapper. A model pretrained on MagicBathyNet learns "very dark patch = seagrass", a cue that is much weaker in fAIr. This is the same mechanism behind the over-prediction seen with SeagrassMapper pretraining.

### 4.4 Chip level (aerial)

Source: `ks_chip_vs_fair_train.csv`.

| MagicBathyNet group | Brightness D (median, MBN vs fAIr) | Sharpness D vs fAIr native (median) | Sharpness D vs fAIr @25 cm (median) |
|---|---|---|---|
| Agia Napa aerial | 0.85 (123 vs 144) | 0.53 (4.99 vs 1.65) | 0.41 (4.99 vs 4.22) |
| Puck Lagoon aerial | 0.96 (84 vs 144) | 0.39 (1.09 vs 1.65) | 0.60 (1.09 vs 4.22) |

Once fAIr is downsampled to 25 cm, its sharpness (4.2) is close to Agia Napa's but about 4× Puck Lagoon's. Puck Lagoon is blurry, turbid water.

### 4.5 Per-band histograms

- `histograms_raw_aerial.png`: raw 0–255 histograms of fAIr train (native and @25 cm) vs MagicBathyNet aerial for Agia Napa and Puck Lagoon. Columns are all, seagrass and background pixels; rows are R, G, B.
- `histograms_standardised_all_modalities.png`: per-chip standardised histograms for fAIr train and all six MagicBathyNet groups.

The MagicBathyNet seagrass and background curves are spiky because they come from 37–466 points.

### 4.6 Chips

`chips_fair_vs_mbn_aerial.png`:
- **Top row:** fAIr chips across the coverage range, in raw colours.
- **Rows 2–3:** Agia Napa and Puck Lagoon aerial chips. The yellow box marks one fAIr chip's footprint, and circles mark the label points. Next to each chip is the 19×19 px crop at that footprint.

At fAIr's chip size, a MagicBathyNet aerial chip is a 19×19 block of near-uniform colour.

### 4.7 Label definitions and formats

| Aspect | fAIr z23 | MagicBathyNet |
|---|---|---|
| Classes | seagrass vs background | Agia Napa: seagrass (*Posidonia*), rock, macroalgae, sand, undefined. Puck Lagoon: sand, eelgrass/pondweed, undefined |
| Format | GeoJSON polygons (`seamark:type=seagrass`) | 3-band RGB GeoTIFF colour codes, no CRS on `gts` |
| Density | dense masks | single-pixel points; everything else is "undefined" (ignored in the loss) |
| Total labelled pixels | about 145 million in train (2,217 × 65,536) | about 1,450 in the whole dataset |
| Extra targets | none | dense bathymetry rasters (depth) for most chips |
| Split | spatial blocks with buffer | random; test chips touch train chips |

## 5. Conclusion

| Use of MagicBathyNet for fAIr z23 | Verdict | Why |
|---|---|---|
| Mix into fAIr training | **No** | 13.5× (aerial) to 542× (Sentinel-2) resolution gap, raw KS D up to 1.00, and point labels that can't supervise masks |
| Supervised pretraining for segmentation | **No** | About 1,450 labelled pixels in total. Aligned seagrass gap ≥ SeagrassMapper's for Agia Napa, and SeagrassMapper pretraining already lowered F1 |
| Self-supervised pretraining on the imagery | Weak | 3,355 aerial chips at 25 cm (2,229 not black). It would need a 13.5× upsample to reach z23 texture scale; better candidates exist at drone resolution |
| A fAIr model at z19 or coarser, or satellite seagrass mapping | Possible | Puck Lagoon Sentinel-2/SPOT-6 seagrass D is 0.09–0.14 after histogram match on the labelled chips, but 0.31–0.47 when matched on the whole lagoon and 0.16–0.87 per depth band; depth is a useful extra input |

**If it is used at all, use Puck Lagoon only and colour-align it.** Agia Napa deep *Posidonia* on rock and macroalgae is a different habitat from fAIr's shallow tropical seagrass. Also handle the dataset issues from `../README.md`: black aerial chips, positive depth outliers, and random splits.
