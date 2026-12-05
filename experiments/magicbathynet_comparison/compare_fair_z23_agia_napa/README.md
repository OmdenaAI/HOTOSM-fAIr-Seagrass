# MagicBathyNet Agia Napa vs fAIr z23

This is the comparison in `../compare_fair_z23/README.md`, restricted to **Agia Napa** (Cyprus, Mediterranean). It is the companion of `../compare_fair_z23_puck_lagoon/README.md`.

- **Scripts:**
  - `../compare_fair_mbn.py ... AN`: KS, histograms, resolution.
  - `../depth_strata.py compare_fair_z23_agia_napa AN -5,-10,-15`: KS by depth band and class.
  - `../chips_fair_vs_pl.py ... AN`: chip figure.
- **Data and method:** the same fAIr side (all 2,217 fAIr train chips, polygon masks) and method as the SeagrassMapper and Puck Lagoon comparisons. The Agia Napa numbers are identical to the Agia Napa rows of the combined run (largest difference 0.000).
- **Seagrass and background:** in Agia Napa these are its labelled points. Seagrass (*Posidonia*) has 118 points; background has 579 (rock 251, sand 246, macroalgae 82; counts are for aerial).

**Main finding: Agia Napa is the furthest part of MagicBathyNet from fAIr, and is not usable for z23 training in any form.**
- **Seagrass gap after colour alignment** (green and blue, D):
  - aerial histogram match: 0.73 / 0.37
  - aerial per-chip standardisation: 0.91 / 0.89
  - Sentinel-2/SPOT-6: 0.26–0.59
  - **For comparison:** Puck Lagoon 0.04–0.24, SeagrassMapper 0.11–0.33.
- **No depth band and no background class is close to fAIr.**
- **Agia Napa *Posidonia* is a different target.** It is deep (median −12.3 m), and green-dark against bright cyan sand, while fAIr seagrass is shallow, grey and low-contrast. It is also as dark as macroalgae, so "dark" doesn't even single out seagrass within Agia Napa.
- **The labelled set is tiny:** 35 chips (28 train / 7 test) in one cluster of about 1.5 km.

---

## 1. At a glance

| | fAIr z23 | MagicBathyNet Agia Napa |
|---|---|---|
| Location and habitat | Timor-Leste; tropical seagrass in clear, shallow water | Agia Napa, Cyprus; *Posidonia oceanica* meadows among rock, macroalgae and sand; very clear water |
| Depth at labelled points (Sentinel-2 depth) | not given | seagrass median **−12.3 m** (IQR −13.6 to −11.3); sand −6.0 m; rock −4.3 m; macroalgae −2.4 m |
| Imagery | drone RGB, uint8, 1.85 cm | aerial RGB uint8, 25 cm (41 chips, 18 with black no-data wedges, some with land); SPOT-6 uint16, 6 m; Sentinel-2 uint16, 10 m (1,285 chips each) |
| Labels | dense polygons, 60.4% seagrass pixels | 697 single-pixel points: seagrass 118 (17%), rock 251, sand 246, macroalgae 82. Median 22 points per chip (1–50) |
| Labelled chips | 2,217 / 363 / 409 | **35: 28 train / 7 test**, the same chips for every modality |
| Chips with no seagrass | 4 / 2,217 | 13 / 28 train, 4 / 7 test |
| Split | spatial blocks with buffer | random within one cluster of about 1.5 km; all 7 test chips touch a training chip |
| Depth raster | none | Sentinel-2/SPOT-6: 82 chips, 74% valid pixels. Aerial: 40 chips but only **2%** valid pixels (22 of 697 points have aerial depth) |

## 2. Resolution

Source: `resolution.csv`.

| Group | Ground resolution | × fAIr pixel size | Chip | Chip area vs one fAIr chip | Zoom (fAIr latitude / own latitude) | One fAIr chip at this resolution |
|---|---|---|---|---|---|---|
| fAIr z23 | 1.85 cm | 1× | 256 px, 4.72 m | 1× | z23 | 256 px |
| Agia Napa aerial | 25 cm | **13.5×** | 720 px, 180 m | 1,452× | z19.2 / z19.0 | **19 px** |
| Agia Napa SPOT-6 | 6 m | 325× | 30 px, 180 m | 1,452× | z14.7 / z14.4 | 0.8 px |
| Agia Napa Sentinel-2 | 10 m | 542× | 18 px, 180 m | 1,452× | z13.9 / z13.7 | 0.5 px |

## 3. Pixel KS D vs fAIr train

Source: `ks_pixel_vs_fair_train.csv`. Background here is rock, macroalgae and sand pooled.

| Agia Napa group | Alignment | All pixels R / G / B | Seagrass R / G / B | Background R / G / B |
|---|---|---|---|---|
| aerial (labelled chips) | raw | 0.88 / 0.31 / 0.59 | **1.00 / 0.95** / 0.35 | 0.98 / 0.30 / 0.53 |
| aerial | fAIr downsampled to 25 cm | 0.88 / 0.33 / 0.61 | 1.00 / 0.97 / 0.39 | 0.98 / 0.32 / 0.56 |
| aerial | histogram match | 0.02 / 0.01 / 0.01 | 0.27 / **0.73** / 0.38 | 0.24 / 0.18 / 0.13 |
| aerial | per-chip standardise | 0.04 / 0.08 / 0.08 | 0.19 / **0.91 / 0.89** | 0.24 / 0.17 / 0.14 |
| SPOT-6 | histogram match | 0.12 / 0.01 / 0.02 | 0.21 / 0.41 / 0.48 | 0.28 / 0.21 / 0.12 |
| SPOT-6 | per-chip standardise | 0.05 / 0.03 / 0.04 | 0.20 / 0.40 / 0.52 | 0.31 / 0.23 / 0.18 |
| Sentinel-2 | histogram match | 0.00 / 0.00 / 0.02 | 0.44 / 0.39 / 0.26 | 0.20 / 0.23 / 0.22 |
| Sentinel-2 | per-chip standardise | 0.04 / 0.04 / 0.04 | 0.44 / 0.24 / 0.22 | 0.22 / 0.23 / 0.31 |

**Train and test subsets** (histogram match, seagrass R / G / B):

| Modality | Train (81 points) | Test (37–39 points) |
|---|---|---|
| aerial | 0.26 / 0.75 / 0.37 | 0.37 / 0.72 / 0.38 |
| SPOT-6 | 0.17 / 0.35 / 0.46 | 0.38 / 0.62 / 0.60 |
| Sentinel-2 | 0.36 / 0.32 / 0.22 | 0.63 / 0.61 / 0.39 |

The test set (7 chips) is further from fAIr than train in every modality.

**References:**
- **Puck Lagoon (histogram match), seagrass:** aerial 0.24 / 0.23 / 0.04; satellite 0.08–0.14.
- **SeagrassMapper drone:** 0.19 / 0.33 / 0.11.
- **fAIr's own train vs val gap:** 0.12–0.14.
- **Significance threshold at α = 0.05:** with 118 seagrass points, D > 0.13; for the 37-point test set, D > 0.22.

What this shows:
- **Raw: red does not overlap fAIr at all** (D 1.00; Agia Napa seagrass red averages 26 against 139 in fAIr). Green and blue overlap partly. Downsampling fAIr to 25 cm changes D by at most 0.04, so **the gap is colour and habitat, not resolution.**
- **Aerial seagrass green stays far from fAIr after both alignments** (0.73 and 0.91). It is the largest aligned gap measured across SeagrassMapper, Puck Lagoon and Agia Napa. In the standardised chips, *Posidonia* sits on average 2.5 standard deviations below the chip mean in green and blue (−2.54 / −2.42); fAIr seagrass sits 0.24–0.29 below.
- **Satellite seagrass is somewhat closer** (0.21–0.48 for SPOT-6, 0.22–0.44 for Sentinel-2) but still well above significance and above Puck Lagoon.
- **Background aligns better than seagrass** (0.12–0.31), but see section 3.2: that is again a mixing effect.

### 3.1 The histogram-match result depends on which pixels the mapping is built from

Seagrass D, R / G / B (source: `ks_by_depth_band.csv`, "all depths" rows):

| Modality | Mapping from all chips (41 aerial / 1,285 satellite) | Mapping from the 35 labelled chips |
|---|---|---|
| aerial | 0.29 / 0.73 / 0.37 | 0.27 / 0.73 / 0.38 |
| SPOT-6 | 0.63 / 0.59 / 0.37 | 0.21 / 0.41 / 0.48 |
| Sentinel-2 | 0.34 / 0.59 / 0.07 | 0.44 / 0.39 / 0.26 |

- **Aerial doesn't depend on this choice,** because 35 of the 41 aerial chips are labelled.
- **Satellite does.** The 35 labelled chips are a small cluster of a long coastline of 1,285 chips: in the distribution review (`../README.md` section 5.2), labelled vs unlabelled is D 0.44–0.58 for colour and 0.44 for depth.
- **No choice of mapping brings seagrass below about 0.3** in more than one band.

### 3.2 By depth band and by class

Source: `ks_by_depth_band.csv`. Histogram match, Sentinel-2 / SPOT-6 depth; aerial has too few depth values. D is R / G / B, given as (mapping from all chips | from labelled chips).

**Seagrass by depth.** Only 5 seagrass points lie between −5 and −10 m, too few for a band.

| Depth band | Points | Significance threshold | Sentinel-2 | SPOT-6 |
|---|---|---|---|---|
| shallower than −5 m | 17–18 | 0.32 | 0.51 / 0.84 / 0.63 \| 0.23 / 0.40 / 0.40 | 0.85 / 0.82 / 0.45 \| 0.60 / 0.40 / 0.21 |
| −10 to −15 m | 83 | 0.15 | 0.32 / 0.62 / 0.20 \| 0.53 / 0.57 / 0.39 | 0.63 / 0.59 / 0.36 \| 0.37 / 0.59 / 0.59 |
| deeper than −15 m | 13 | 0.38 | 0.42 / 0.46 / 0.41 \| 0.45 / 0.65 / 0.50 | 0.58 / 0.59 / 0.51 \| 0.43 / 0.65 / 0.54 |
| **all** | 118–120 | 0.13 | 0.34 / 0.59 / 0.07 \| 0.44 / 0.39 / 0.26 | 0.63 / 0.59 / 0.37 \| 0.21 / 0.41 / 0.48 |

**Background classes vs fAIr background, all depths:**

| Class | Points | aerial | Sentinel-2 | SPOT-6 |
|---|---|---|---|---|
| sand | 240–246 | 0.22 / 0.27 / 0.42 \| 0.22 / 0.27 / 0.41 | 0.39 / 0.40 / 0.15 \| **0.09 / 0.18** / 0.29 | 0.36 / 0.39 / 0.44 \| 0.34 / 0.16 / 0.18 |
| rock | 250–251 | 0.26 / 0.29 / 0.40 \| 0.25 / 0.30 / 0.41 | 0.31 / 0.42 / 0.27 \| 0.37 / 0.28 / 0.23 | 0.38 / 0.41 / 0.38 \| 0.28 / 0.27 / 0.28 |
| macroalgae | 80–82 | 0.35 / 0.81 / 0.71 \| 0.34 / 0.81 / 0.71 | 0.29 / 0.57 / 0.34 \| 0.48 / 0.35 / 0.23 | 0.45 / 0.56 / 0.40 \| 0.28 / 0.35 / 0.44 |
| **pooled background** | 570–579 | **0.25 / 0.17 / 0.12** \| 0.24 / 0.18 / 0.13 | 0.31 / 0.41 / 0.17 \| 0.20 / 0.23 / 0.22 | 0.36 / 0.40 / 0.40 \| 0.28 / 0.21 / 0.12 |

What this shows:
- **No seagrass depth band is close to fAIr** (0.20–0.85, above significance wherever the band has enough points). Agia Napa seagrass is concentrated at −10 to −15 m (83 of 118 points), and that band is also far (0.32–0.63).
- **Pooled background looks closer than any single background class** on aerial imagery (0.25 / 0.17 / 0.12, against 0.22–0.81 per class). This is the same averaging effect found in Puck Lagoon: dark macroalgae, medium rock and bright sand straddle fAIr's background peak. **No real Agia Napa class looks like fAIr's background either,** except Sentinel-2 sand with the labelled-chip mapping (R 0.09).
- **Macroalgae is the furthest background class** (aerial G 0.81): dark, as dark as seagrass.

## 4. Seagrass vs background inside Agia Napa

Source: `seagrass_vs_background.csv`.

| Dataset | KS D raw R / G / B | KS D per-chip R / G / B | Effect R / G / B |
|---|---|---|---|
| fAIr z23 train | 0.35 / 0.33 / 0.23 | 0.33 / 0.33 / 0.27 | −0.74 / −0.71 / −0.53 |
| fAIr @25 cm | 0.39 / 0.37 / 0.27 | 0.40 / 0.40 / 0.35 | −0.80 / −0.78 / −0.60 |
| Agia Napa aerial | 0.47 / 0.78 / 0.47 | 0.12 / **0.84 / 0.83** | −0.74 / **−1.51** / −0.64 |
| Agia Napa SPOT-6 | 0.53 / 0.68 / 0.67 | 0.17 / 0.43 / 0.51 | −0.40 / −1.15 / −1.09 |
| Agia Napa Sentinel-2 | 0.63 / 0.68 / 0.43 | 0.45 / 0.28 / 0.23 | −1.02 / −1.15 / −0.38 |

**Mean aerial value at label points (R / G / B):**

| Class | Mean |
|---|---|
| seagrass | 26 / 94 / 143 |
| macroalgae | 41 / 96 / 105 |
| rock | 46 / 145 / 156 |
| sand | 50 / 185 / 213 |

- **Seagrass is very separable from sand and rock in green** (KS D up to 0.96 against sand; `../README.md` section 5.4). It is twice as dark relative to background as in fAIr (−1.51 vs −0.71).
- **Seagrass is not separable from macroalgae in green** (94 vs 96). It differs mainly in blue (143 vs 105).
- **Depth is mixed into the contrast.** Seagrass is the deepest class (median −12.3 m vs sand −6.0, rock −4.3, macroalgae −2.4). In clear water, deeper means darker green and red, so part of "seagrass = dark" here is "seagrass = deep".
- **None of these cues exist in fAIr:** there, seagrass and background are all shallow, grey and within about 10 grey levels of each other.

## 5. Chip level (aerial)

Source: `ks_chip_vs_fair_train.csv`.

| Variable | Agia Napa aerial median | fAIr median | D |
|---|---|---|---|
| Brightness | 123 | 144 | 0.85 |
| Sharpness vs fAIr native | 4.99 | 1.65 | 0.53 |
| Sharpness vs fAIr @25 cm | 4.99 | 4.22 | 0.41 |
| Seagrass share (points vs pixels) | 8.1% | 64.6% | 0.66 (different measures) |

- **Agia Napa is the sharpest of all groups,** slightly sharper than fAIr at the same 25 cm (4.99 vs 4.22), because the water is very clear. Puck Lagoon is about 4× blurrier.
- **Agia Napa chips are sand- and rock-dominated,** and about half have no seagrass point at all.

## 6. Figures

- `histograms_raw_aerial.png`: raw 0–255 histograms of fAIr train (native and @25 cm) vs Agia Napa aerial, for all, seagrass and background points.
- `histograms_matched_all_modalities.png`: aerial, SPOT-6 and Sentinel-2 after histogram matching to fAIr train, with the mapping from the labelled chips.
- `histograms_standardised_all_modalities.png`: per-chip standardised histograms.
- `chips_fair_vs_an.png`, five rows:
  1. fAIr chips across the coverage range.
  2. and 3. Six Agia Napa aerial training chips with a seagrass point, each with the fAIr footprint (yellow) and label points (green seagrass, orange sand, blue rock, red macroalgae), next to the 19×19 px crop at that footprint.
  4. and 5. The same six chips in SPOT-6 and Sentinel-2.

*Posidonia* is visible as dark-blue patches on bright cyan sand at 180 m scale. At fAIr's 4.7 m footprint the crop is mostly a uniform blue block.

## 7. Conclusion

| Use of Agia Napa for fAIr z23 | Verdict | Why |
|---|---|---|
| Mix into fAIr z23 training | **No** | 13.5–542× resolution gap; 118 seagrass points in total; raw seagrass red D 1.00 |
| Supervised segmentation pretraining | **No** | Point labels in 35 chips. Aligned seagrass gap 0.73–0.91 (aerial G/B), the largest of any dataset compared |
| Self-supervised pretraining on aerial imagery | **No** | 41 aerial chips, 18 with black wedges and some with land; too few to matter |
| A fAIr model at about z19, or satellite seagrass mapping | Not recommended | Deep *Posidonia* among rock and macroalgae is a different habitat; seagrass D stays 0.21–0.63 per band after alignment |

**Agia Napa vs Puck Lagoon:** Puck Lagoon is the less-bad half of MagicBathyNet for fAIr. Its seagrass gap after alignment is 0.04–0.24 in aerial, against Agia Napa's 0.27–0.91. Puck Lagoon's habitat (shallow, sand plus vegetation) is also closer, though still turbid and temperate. **Neither is a usable z23 training source,** and both are weaker matches than SeagrassMapper drone data, which itself did not improve fAIr z23.
