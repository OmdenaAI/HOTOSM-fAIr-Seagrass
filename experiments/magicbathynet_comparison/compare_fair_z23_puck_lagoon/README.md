# MagicBathyNet Puck Lagoon vs fAIr z23

This is the comparison in `../compare_fair_z23/README.md`, restricted to **Puck Lagoon** (Poland, Baltic). Agia Napa is left out because its deep *Posidonia* on rock and macroalgae was the furthest from fAIr of anything measured.

- **Scripts:**
  - `../compare_fair_mbn.py ... PL`: KS, histograms, resolution.
  - `../pl_depth_strata.py`: KS by depth band.
  - `../chips_fair_vs_pl.py`: chip figure.
- **Data and method:** the same fAIr side (all 2,217 fAIr train chips, polygon masks) and the same method as the SeagrassMapper comparison. The Puck Lagoon numbers are identical to the Puck Lagoon rows of the combined run (largest difference 0.000).
- **Seagrass and background:** in Puck Lagoon these are its labelled **seagrass** and **sand** points. There are 428 and 325 points (aerial); every other pixel is "undefined".

**Main finding: Puck Lagoon is the closest part of MagicBathyNet to fAIr, but still not a usable source for z23 training.**
- **Colour:** after histogram matching, the satellite seagrass gap can look as small as fAIr's own train vs val gap (D 0.08–0.11). That holds only when the colour mapping is built from the 498 labelled chips and all depths are pooled.
  - Built from the whole lagoon, the gap is 0.31–0.47.
  - **Within any single depth band it is 0.16–0.87.** The pooled match is an averaging effect, not real similarity.
- **Aerial:** more stable, about 0.04–0.32 depending on band and method. It is still 13.5× too coarse (one fAIr chip = 19×19 px), with 1 label point per chip.

---

## 1. At a glance

| | fAIr z23 | MagicBathyNet Puck Lagoon |
|---|---|---|
| Location and habitat | Timor-Leste; tropical seagrass in clear, shallow water | Puck Lagoon, Poland; eelgrass and pondweed on sand, turbid Baltic water |
| Water depth | not given | seagrass points: median −1.8 m (IQR −2.6 to −1.3); sand points: median −1.0 m (IQR −1.8 to −0.6) |
| Imagery | drone RGB, uint8, 1.85 cm | aerial RGB uint8, 25 cm; SPOT-6 uint16, 6 m; Sentinel-2 uint16, 10 m (L2A with about +1000 offset) |
| Chips | 2,217 / 363 / 409, all labelled | 3,314 per modality; 498 labelled (398 train / 100 test; SPOT-6 397 / 100). 1,126 aerial images are all black |
| Labels | dense polygons, 60.4% seagrass pixels | 753 single-pixel points: 428 seagrass (57%), 325 sand. Median 1 point per chip (max 7) |
| Chips with no seagrass | 4 / 2,217 | 146 / 398 train |
| Split | spatial blocks with buffer | random; 93 of 100 test chips (88 for SPOT-6) touch a training chip |

## 2. Resolution

Source: `resolution.csv`.

| Group | Ground resolution | × fAIr pixel size | Chip | Chip area vs one fAIr chip | Zoom (fAIr latitude / own latitude) | One fAIr chip at this resolution |
|---|---|---|---|---|---|---|
| fAIr z23 | 1.85 cm | 1× | 256 px, 4.72 m | 1× | z23 | 256 px |
| Puck Lagoon aerial | 25 cm | **13.5×** | 720 px, 180 m | 1,452× | z19.2 / z18.5 | **19 px** |
| Puck Lagoon SPOT-6 | 6 m | 325× | 30 px, 180 m | 1,452× | z14.7 / z13.9 | 0.8 px |
| Puck Lagoon Sentinel-2 | 10 m | 542× | 18 px, 180 m | 1,452× | z13.9 / z13.1 | 0.5 px |

## 3. Pixel KS D vs fAIr train

Source: `ks_pixel_vs_fair_train.csv`.

| Puck Lagoon group | Alignment | All pixels R / G / B | Seagrass R / G / B | Sand (background) R / G / B |
|---|---|---|---|---|
| aerial (labelled chips) | raw | 0.91 / 0.82 / 0.96 | **1.00 / 0.99 / 1.00** | 0.82 / 0.64 / 0.94 |
| aerial | fAIr downsampled to 25 cm | 0.92 / 0.84 / 0.96 | 1.00 / 0.99 / 1.00 | 0.84 / 0.67 / 0.95 |
| aerial | histogram match | 0.02 / 0.02 / 0.03 | 0.24 / 0.23 / **0.04** | 0.21 / 0.21 / 0.06 |
| aerial | per-chip standardise | 0.04 / 0.04 / 0.04 | 0.28 / 0.28 / **0.03** | 0.25 / 0.28 / 0.06 |
| SPOT-6 | histogram match | 0.02 / 0.01 / 0.03 | **0.09 / 0.09** / 0.14 | 0.13 / 0.08 / 0.15 |
| SPOT-6 | per-chip standardise | 0.03 / 0.05 / 0.03 | 0.16 / 0.23 / 0.23 | 0.14 / 0.16 / 0.16 |
| Sentinel-2 | histogram match | 0.01 / 0.00 / 0.01 | **0.08 / 0.08 / 0.11** | 0.09 / 0.09 / 0.19 |
| Sentinel-2 | per-chip standardise | 0.04 / 0.05 / 0.03 | 0.17 / 0.21 / 0.15 | 0.18 / 0.20 / 0.17 |

**Train and test subsets** (histogram match, seagrass R / G / B):

| Modality | Train | Test |
|---|---|---|
| aerial | 0.23 / 0.23 / 0.05 | 0.27 / 0.23 / 0.10 |
| SPOT-6 | 0.09 / 0.10 / 0.14 | 0.15 / 0.08 / 0.12 |
| Sentinel-2 | 0.09 / 0.09 / 0.11 | 0.08 / 0.10 / 0.12 |

**References:**
- **SeagrassMapper drone (resolution-aligned, histogram match), seagrass:** 0.19 / 0.33 / 0.11.
- **fAIr's own train vs val gap:** 0.12–0.14 (all pixels).
- **Significance threshold at α = 0.05:** with about 428 points, D > 0.066 is significant; for the 78–100 point test subsets, D > 0.14–0.15.

What this shows:
- **Raw, there is no overlap.** Puck Lagoon seagrass is dark: red 51, green 79, blue 84 on average, against 139–141 for fAIr seagrass. Downsampling fAIr to Puck Lagoon's 25 cm changes D by at most 0.03; fAIr vs its own downsampled version has D of only 0.03–0.04. **The gap is colour and habitat, not resolution.**
- **After histogram matching, the satellite modalities look close,** about the size of fAIr's own train vs val gap. Aerial is close in blue but not in red or green (0.23–0.24).

### 3.1 The histogram-match result depends on which pixels the mapping is built from

The colour mapping can be built from all Puck Lagoon chips (the whole lagoon) or from the labelled chips only. Seagrass D, R / G / B:

| Modality | Mapping from all 3,314 chips | Mapping from the 498 labelled chips |
|---|---|---|
| aerial | 0.26 / 0.32 / 0.16 | 0.24 / 0.23 / 0.04 |
| SPOT-6 | 0.47 / 0.45 / 0.40 | 0.09 / 0.09 / 0.14 |
| Sentinel-2 | 0.31 / 0.41 / 0.39 | 0.08 / 0.08 / 0.11 |

The labelled chips are not representative of the lagoon. In the distribution review (`../README.md` section 5.2), labelled vs unlabelled chip KS D is 0.91 for depth and 0.30–0.44 for colour. So a satellite model colour-aligned on the whole lagoon sees seagrass that differs from fAIr's (D 0.31–0.47). Aerial is much less sensitive to this choice.

### 3.2 By depth band

Source: `ks_by_depth_band.csv`. This is histogram match only; the depth comes from the same modality's depth raster.

**Seagrass points**, D R / G / B (mapping built from all chips | from labelled chips):

| Depth band | Points | Significance threshold | aerial | SPOT-6 | Sentinel-2 |
|---|---|---|---|---|---|
| deeper than −3 m | 63–65 | 0.17 | 0.66 / 0.49 / 0.23 \| 0.61 / 0.40 / 0.28 | 0.26 / 0.30 / 0.28 \| 0.64 / 0.56 / 0.53 | 0.18 / 0.25 / 0.30 \| 0.47 / 0.51 / 0.64 |
| −3 to −2 m | 109–110 | 0.13 | 0.38 / 0.26 / 0.10 \| 0.34 / 0.21 / 0.13 | 0.55 / 0.42 / 0.38 \| 0.38 / 0.33 / 0.34 | 0.28 / 0.35 / 0.31 \| 0.29 / 0.31 / 0.41 |
| −2 to −1 m | 197–201 | 0.10 | **0.18 / 0.29 / 0.22 \| 0.20 / 0.21 / 0.13** | 0.74 / 0.58 / 0.51 \| 0.38 / 0.27 / 0.20 | 0.44 / 0.55 / 0.62 \| 0.16 / 0.22 / 0.32 |
| shallower than −1 m | 43–46 | 0.20 | 0.09 / 0.40 / 0.38 \| 0.14 / 0.33 / 0.25 | 0.87 / 0.57 / 0.49 \| 0.57 / 0.30 / 0.24 | 0.55 / 0.62 / 0.70 \| 0.35 / 0.40 / 0.49 |
| **all depths pooled** | 427–428 | 0.07 | 0.26 / 0.32 / 0.16 \| 0.24 / 0.23 / 0.04 | 0.47 / 0.45 / 0.40 \| **0.09 / 0.09 / 0.14** | 0.31 / 0.41 / 0.39 \| **0.08 / 0.08 / 0.11** |

**Sand points, pooled:**

| Mapping built from | aerial | SPOT-6 | Sentinel-2 |
|---|---|---|---|
| all chips | 0.29 / 0.24 / 0.15 | 0.37 / 0.33 / 0.36 | 0.30 / 0.32 / 0.43 |
| labelled chips | 0.21 / 0.21 / 0.06 | 0.13 / 0.08 / 0.15 | 0.09 / 0.09 / 0.19 |

Sand gets further from fAIr's background in shallower water (Sentinel-2, shallower than −1 m: 0.30–0.70).

What this shows:
- **No single depth band of Puck Lagoon seagrass looks like fAIr seagrass in the satellite data.** Every band has D 0.16–0.87, clearly above its significance threshold. The pooled 0.08–0.11 comes from mixing bands whose colours straddle fAIr's peak: deeper is darker, shallower is brighter. It does not mean any real patch of the lagoon looks like fAIr.
- **Aerial is the most consistent.** Its closest part is seagrass at −1 to −2 m (0.20 / 0.21 / 0.13 with the labelled-chip mapping). Shallow and deep seagrass differ in opposite directions (red vs green/blue).
- **Depth strongly controls colour in Puck Lagoon,** as expected in turbid water. fAIr has no depth information, so a depth-matched selection cannot be built on the fAIr side.

## 4. Seagrass vs sand inside each dataset

Source: `seagrass_vs_background.csv`. Effect is the seagrass mean minus the background mean, divided by the background spread.

| Dataset | KS D raw R / G / B | KS D per-chip R / G / B | Effect R / G / B |
|---|---|---|---|
| fAIr z23 train | 0.35 / 0.33 / 0.23 | 0.33 / 0.33 / 0.27 | −0.74 / −0.71 / −0.53 |
| fAIr @25 cm | 0.39 / 0.37 / 0.27 | 0.40 / 0.40 / 0.35 | −0.80 / −0.78 / −0.60 |
| Puck Lagoon aerial | 0.76 / 0.72 / 0.29 | 0.70 / 0.73 / 0.33 | **−1.61 / −1.67** / −0.54 |
| Puck Lagoon SPOT-6 | 0.53 / 0.50 / 0.51 | 0.43 / 0.52 / 0.49 | −0.89 / −1.05 / −0.98 |
| Puck Lagoon Sentinel-2 | 0.50 / 0.48 / 0.53 | 0.47 / 0.49 / 0.44 | −0.96 / −1.02 / −0.86 |

- **Puck Lagoon aerial seagrass is about twice as dark relative to sand as fAIr seagrass is relative to its background** (effect −1.6 vs −0.7 in red and green). This is the "dark blob = seagrass" cue again, and it led to over-prediction with SeagrassMapper pretraining.
- **Blue separates the classes weakly in both datasets,** and the satellite modalities are in between.
- **Part of the contrast comes from depth.** Seagrass points are about 0.8 m deeper than sand points (medians −1.8 vs −1.0 m), and deeper water is darker.

## 5. Chip level (aerial)

Source: `ks_chip_vs_fair_train.csv`.

| Variable | Puck Lagoon aerial median | fAIr median | D |
|---|---|---|---|
| Brightness | 84 | 144 | 0.96 |
| Sharpness vs fAIr native | 1.09 | 1.65 | 0.39 |
| Sharpness vs fAIr @25 cm | 1.09 | 4.22 | 0.60 |
| Seagrass share (points vs pixels) | 100% (1-point chips) | 64.6% | 0.54 (different measures) |

At the same 25 cm resolution, Puck Lagoon is about 4× less sharp than fAIr: turbid water and a soft bottom.

## 6. Figures

- `histograms_raw_aerial.png`: raw 0–255 histograms of fAIr train (native and @25 cm) vs Puck Lagoon aerial, for all, seagrass and sand pixels.
- `histograms_matched_all_modalities.png`: aerial, SPOT-6 and Sentinel-2 after histogram matching to fAIr train, with the mapping from the labelled chips. These are the favourable numbers; see section 3.1.
- `histograms_standardised_all_modalities.png`: per-chip standardised histograms.
- `chips_fair_vs_pl.png`, five rows:
  1. fAIr chips across the coverage range.
  2. and 3. Six Puck Lagoon aerial training chips (spread over depth, all non-black), each with the fAIr footprint (yellow) and label points, next to the 19×19 px crop at that footprint.
  4. and 5. The same six chips in SPOT-6 and Sentinel-2.

At fAIr's chip size, a Puck Lagoon aerial chip is a near-uniform block. In the satellite chips, a fAIr chip is under one pixel.

## 7. Conclusion

| Use of Puck Lagoon for fAIr z23 | Verdict | Why |
|---|---|---|
| Mix into fAIr z23 training | **No** | 13.5–542× resolution gap; 753 point labels; raw seagrass D 1.00 |
| Supervised segmentation pretraining (aerial) | **No** | 1 point per chip can't train a decoder. After alignment seagrass D is still 0.23 in R and G, and the dark-seagrass cue is 2× stronger than in fAIr |
| Self-supervised pretraining on aerial imagery | Weak | 2,188 usable aerial chips (3,314 minus 1,126 black). Turbid, blurry Baltic water at 25 cm would need a 13.5× upsample to reach z23 scale |
| A fAIr model at about z19, or satellite seagrass mapping | Possible, with care | Colour-align per modality on the labelled chips. The pooled seagrass gap is then about fAIr's own split gap, but it does not hold per depth band (section 3.2); validate on held-out areas with a spatial split |

**Compared with all of MagicBathyNet, Puck Lagoon is the better half.** After alignment its seagrass gap is 0.04–0.24 against Agia Napa's 0.27–0.91. It is still a weaker match than SeagrassMapper drone data (3 cm, dense masks), which itself did not improve fAIr z23.
