# MASSIMAL: data distribution review (seagrass, RGB)

This folder reviews the distribution of the **MASSIMAL** hyperspectral annotation dataset (Skjelvareid et al., NIRD [10.11582/2025.00041](https://doi.org/10.11582/2025.00041), CC-BY 4.0; docs [mh-skjelvareid/massimal-dataset](https://github.com/mh-skjelvareid/massimal-dataset)).

- **Location:** in the repo this folder is `experiments/massimal_comparison/`, with `build_massimal_seagrass_masks.py` and `check_massimal_hsi_vs_masks.py` next to the other scripts. It was built locally as `Downloads/fairr/massimal_analysis/` with those two scripts one level up; the commands in section 10 use that local layout.
- **Data used:** the distribution review (sections 1–8) uses only the `rgb_images` from the seven `*_hsi_annotation.zip` files (221 annotated images), their COCO JSON, and the seagrass masks from `build_massimal_seagrass_masks.py`; no hyperspectral cubes. The A vs B comparison (section 9) also uses the Olbergholmen radiance cubes (`larvik_olbergholmen_hsi.zip`, 27 annotated images, 37 GB), to build RGB from fixed bands.
- **Masks:** 1 = seagrass (COCO "Zostera marina" or "Seagrass"), 0 = any other annotated class, 255 = not annotated. The masks were built from COCO, not from the colour PNGs, because the PNGs give "Algae", "Seagrass" and "Zostera marina" the same colour.
- **Groups:** site × date (7 surveys), plus the proposed split. **train** = Olbergholmen 2021 + 2023 + Kongsbakkebukta; **test** = Bodø (Juvika + Sandsund). Smøla and Vega are in neither.

**Task 1 decision:**
- **MASSIMAL is usable for fAIr z23 pretraining only,** prepared as option B (RGB from the radiance cubes at fixed bands, one scale) with per-chip normalisation (section 9).
- **It is not enough on its own:** about 6 M seagrass pixels at 3 sites (Olbergholmen, Juvika, Sandsund), and seagrass separates poorly from other vegetation (per-chip standardised KS D 0.12–0.16, against 0.27–0.33 in fAIr).
- **Option A (the annotation RGB images) can't be used:** each image is stretched differently, and its pixels don't follow the radiance (r 0.2–0.6), so normalisation can't make it consistent.

**Task 2 result:** pretraining on MASSIMAL, then fine-tuning on 100 fAIr z23 chips, scored the same as ImageNet alone
on two chip subsets (test F1 −0.002 and −0.001, within noise; precision −0.004 and −0.018), so it is **not adopted**. `pretrain_finetune_z23/README.md`.

**Main findings:**
1. **Seagrass data is small:** 49 images at 3 sites hold all of it. In test, 90.7% of pixels are unannotated, and Sandsund annotates only 6.5% of its valid pixels.
2. **The RGB images are stretched per image and per channel, with a different recipe per survey.** Pixel values are ranks within an image, not radiometry. Seagrass colour follows each image's overall brightness (Spearman 0.69), and the same site changes completely between dates (Olbergholmen 2021 vs 2023, seagrass KS D 0.41–0.68: 0.64 / 0.41 / 0.68 / 0.64 for R / G / B / brightness, section 5.1).
3. **Seagrass is darker than "other" in three surveys but brighter at Juvika.** Within each survey, seagrass vs "other" separates moderately (D 0.31–0.69). Pooled over the test set, it barely separates (D 0.14–0.20).
4. **Train and test "other" pixels contain different classes.** 37% of train "other" is the generic "Algae" class (all from Kongsbakkebukta) and 8% is brown algae; test has neither. Test has "Deep water" (9%) and mussels, which train lacks.
5. **Pooled train vs test statistics look close only because they average out.** Train vs test seagrass D is 0.10–0.24, but Juvika vs Sandsund seagrass is D 0.49–0.71, and Olbergholmen 2021 vs 2023 is D 0.41–0.68.
6. **Option B (RGB from the radiance cubes) makes seagrass consistent across dates once normalised** (Olbergholmen 2021 vs 2023 D, B vs A: per-image 0.12–0.16 vs 0.24–0.40, histogram match 0.06–0.14 vs 0.20–0.38, per-chip 0.08–0.14 vs 0.15–0.23), and is carried forward. Section 9 and `compare_fair_z23/README.md`.

---

## 1. Inventory

Full table: `out/inventory.csv`.

| Survey | Location | Images | Size (px) | GSD | Grid | No-data (% px) | Images > 50% no-data |
|---|---|---|---|---|---|---|---|
| Olbergholmen 2021 | Larvik | 18 | 917–1066 × 1276–1513 | **4.5 cm** (cube header) | georeferenced | 55.3 | 10 |
| Olbergholmen 2023 | Larvik | 9 | 900 × 1697–2000 | **3.5 × 3.6 cm** (cube header) | raw sensor | 17.6 | 1 |
| Kongsbakkebukta 2023 | Larvik | 13 | 900 × 2000 | 3.5–4.0 cm (nominal) | raw sensor | 12.5 | 0 |
| Juvika 2022 | Bodø | 3 | 900 × 2000 | 3.5–4.0 cm (nominal) | raw sensor | 0.2 | 0 |
| Sandsund 2021 | Bodø | 19 | 1142–1644 × 970–1150 (RGBA) | unknown | georeferenced | 46.6 | 2 |
| Smøla Maholmen 2023 | Smøla | 45 | 900 × 971–2000 (RGBA) | 3.5–4.0 cm (nominal) | raw sensor | 1.7 | 0 |
| Vega Sola 2022 | Vega | 114 | 900 × 434–2000 | 3.5–4.0 cm (nominal) | raw sensor | 15.6 | 15 |
| **train** | Larvik | 40 | | | | 30.5 | 11 |
| **test** | Bodø | 22 | | | | 40.1 | 2 |

**Ground sampling distance (GSD):**
- **Measured values:** the annotation PNGs carry no georeferencing. The two measured GSDs come from the `map info` of the Olbergholmen cube headers already on disk; the 2021 grid is rotated, with square 4.5 cm pixels.
- **Nominal values:** "nominal" means the dataset readme's "3.5–4.0 cm for most images".
- **Sandsund** is georeferenced too, but its pixel size could not be read without its cube.

**No-data:**
- **Definition:** a pixel is no-data when it is pure black (0, 0, 0), or when alpha = 0 in the RGBA images (45.8% of Sandsund).
- **Where it comes from:** mostly regions touching the image edge (georeferencing borders, masked land), 0.2–1.5% interior.
- **Black is not always no-data:** the per-channel stretch also clips real dark water to (0, 0, 0). 713,888 annotated pixels (0.66% of all annotated pixels) are black. They are excluded from all RGB statistics. They stay in the pixel counts.

**Image format:** all images are 8-bit. Juvika `hsi_015` is a TIFF and all others are PNG.

## 2. Pixel breakdown

Full tables: `out/pixel_breakdown.csv` (groups) and `out/per_image_pixels.csv` (images).

| Group | Images | Seagrass | Other | Ignore | Seagrass % of annotated | Annotated % of valid | Per image: seagrass % of annotated, median (min–max), images with seagrass | Images with seagrass / seagrass only / no seagrass |
|---|---|---|---|---|---|---|---|---|
| Olbergholmen 2021 | 18 | 1,275,964 (5.1%) | 2,794,585 (11.1%) | 83.9% | 31.3 | 36.0 | 42.2% (4.1–94.9) | 11 / 0 / 7 |
| Olbergholmen 2023 | 9 | 3,827,725 (24.4%) | 2,264,323 (14.5%) | 61.1% | 62.8 | 47.2 | 47.6% (3.6–96.6) | 9 / 0 / 0 |
| Juvika 2022 | 3 | 757,346 (14.0%) | 1,662,070 (30.8%) | 55.2% | 31.3 | 44.9 | 28.4% (6.1–57.6) | 3 / 0 / 0 |
| Sandsund 2021 | 19 | 170,952 (0.5%) | 979,371 (3.0%) | 96.5% | 14.9 | **6.5** | 51.3% (5.1–100) | 7 / **1** (`hsi_009`) / 12 |
| Kongsbakkebukta 2023 | 13 | 0 | 11,734,514 (50.2%) | 49.9% | 0 | 57.3 | – | 0 / 0 / 13 |
| Smøla Maholmen 2023 | 45 | 0 | 19,942,525 (26.3%) | 73.7% | 0 | 26.7 | – | 0 / 0 / 45 |
| Vega Sola 2022 | 114 | 0 | 63,467,431 (32.9%) | 67.1% | 0 | 39.0 | – | 0 / 0 / 114 |
| **train** | 40 | 5,103,689 (7.9%) | 16,793,422 (26.1%) | 66.0% | 23.3 | 49.0 | 47.4% (3.6–96.6) | 20 / 0 / 20 |
| **test** | 22 | 928,298 (2.4%) | 2,641,441 (6.9%) | 90.7% | 26.0 | 15.4 | 47.5% (5.1–100) | 10 / 1 / 12 |

- **Seagrass share varies hugely per image:** from 3.6% to 96.6% of annotated pixels in Olbergholmen. One image from each Olbergholmen date is > 90% seagrass.
- **Sandsund is sparse:** it is annotated as small blobs and transect strips (`out/chips_SAN21.png`). Twelve of its 19 images contain no seagrass. `hsi_009` has seagrass and nothing else annotated (6,025 px).
- **Kongsbakkebukta adds no seagrass:** it puts 11.7 M "other" pixels into train, which pulls the train seagrass share of annotated pixels down from 50% (Olbergholmen alone) to 23%. Test is 26%.
- **No overlapping annotations:** none of the 221 images have overlapping annotations, so each annotated pixel has exactly one class.

## 3. "Other" by original class

Full table: `out/other_classes.csv`. Classes are listed when they are ≥ 1% of a group's "other".

| Group | Composition of "other" (% of other pixels) |
|---|---|
| Olbergholmen 2021 | Sand 52.9, Brown algae 38.3, Rockweed 4.0, Turf 1.7, *Fucus serratus* 1.3 |
| Olbergholmen 2023 | Sand 51.2, Rockweed 20.1, Turf 17.7, Algae 11.0 |
| Juvika 2022 | Sand 54.0, Rockweed 25.2, **Deep water 14.2**, Turf 3.4, Mussels 3.2 |
| Sandsund 2021 | Sand 70.5, Turf 14.2, Rockweed 12.6, Mussels 1.6, Green algae 1.1 |
| Kongsbakkebukta 2023 | **Algae 50.8**, Rockweed 36.1, Sand 9.5, Brown algae 1.9, Turf 1.8 |
| Smøla Maholmen 2023 | Kelp 35.6, Trawl track 32.0, *Laminaria hyperborea* 17.8, Sand 13.7 |
| Vega Sola 2022 | Maerl 24.9, Sand 19.1, Brown algae 15.8, Bedrock 14.1, Rockweed 7.4, Cobble 6.4, *Chorda filum* 6.3, *L. hyperborea* 2.6, *Halidrys siliquosa* 1.0 |
| **train** | **Algae 37.1**, Rockweed 28.6, Sand 22.3, Brown algae 7.7, Turf 3.9 |
| **test** | Sand 60.1, Rockweed 20.6, **Deep water 8.9**, Turf 7.4, Mussels 2.6 |

**The negative class differs between train and test:**
- **Train-only classes:** "Algae" (the generic class that shares the seagrass colour in the PNGs) and brown algae.
- **Test-only classes:** deep water and mussels.
- **Sand:** 22% of train "other" vs 60% of test.

A train → test drop in a binary seagrass model may therefore come from a different negative class, not from seagrass itself.

## 4. RGB statistics per class

Exact statistics from every valid pixel: `out/rgb_class_stats.csv`, plus `out/rgb_original_class_stats.csv` per original class. L is (R + G + B) / 3.

**Mean ± std [p2, p98]:**

| Group | Class | R | G | B | L |
|---|---|---|---|---|---|
| Olbergholmen 2021 | seagrass | 58 ± 44 [0, 179] | 67 ± 44 [0, 179] | 64 ± 36 [0, 145] | 63 ± 37 [5, 158] |
| | other | 146 ± 57 [25, 255] | 146 ± 76 [1, 255] | 147 ± 67 [1, 255] | 146 ± 62 [20, 246] |
| Olbergholmen 2023 | seagrass | 133 ± 46 [34, 239] | 106 ± 48 [0, 186] | 153 ± 62 [0, 238] | 130 ± 39 [39, 198] |
| | other | 158 ± 61 [14, 255] | 170 ± 71 [10, 254] | 190 ± 51 [50, 255] | 172 ± 48 [53, 248] |
| Juvika 2022 | seagrass | 133 ± 51 [46, 255] | 147 ± 44 [63, 253] | 141 ± 46 [47, 255] | 140 ± 44 [61, 248] |
| | other | 103 ± 71 [0, 249] | 113 ± 77 [0, 255] | 112 ± 73 [0, 255] | 109 ± 71 [12, 246] |
| Sandsund 2021 | seagrass | 79 ± 40 [6, 188] | 72 ± 36 [2, 164] | 75 ± 40 [3, 191] | 75 ± 33 [10, 169] |
| | other | 139 ± 57 [11, 255] | 151 ± 53 [13, 255] | 137 ± 58 [7, 249] | 142 ± 53 [12, 239] |
| Kongsbakkebukta 2023 | other | 149 ± 58 [15, 254] | 107 ± 63 [3, 254] | 152 ± 64 [10, 253] | 136 ± 51 [38, 226] |
| Smøla Maholmen 2023 | other | **8 ± 21 [0, 79]** | 138 ± 65 [20, 255] | 121 ± 61 [0, 255] | 88 ± 38 [19, 170] |
| Vega Sola 2022 | other | 87 ± 72 [1, 255] | 95 ± 78 [0, 255] | 98 ± 73 [0, 255] | 93 ± 68 [7, 254] |
| **train** | seagrass | 115 ± 55 [5, 233] | 96 ± 50 [0, 185] | 132 ± 69 [0, 235] | 114 ± 48 [14, 195] |
| | other | 150 ± 58 [17, 254] | 122 ± 71 [3, 254] | 156 ± 64 [10, 254] | 142 ± 54 [35, 239] |
| **test** | seagrass | 123 ± 53 [33, 254] | 133 ± 51 [28, 248] | 128 ± 52 [25, 255] | 128 ± 49 [37, 245] |
| | other | 117 ± 68 [3, 251] | 127 ± 72 [2, 255] | 121 ± 69 [1, 254] | 121 ± 67 [12, 244] |

Every class spans nearly the full 0–255 range in every channel, which is what a per-image 2–98% stretch produces (section 7).

**Per image** (`out/image_stats.csv`): brightness is the mean of R, G and B over valid pixels; sharpness is the mean |horizontal gradient| of grey over pairs of valid pixels.

| Group | Brightness, median (IQR; min–max) | SD between images | Sharpness, median (min–max) |
|---|---|---|---|
| Olbergholmen 2021 | 113 (107–125; 88–145) | 14.4 | 16.7 (13.5–26.3) |
| Olbergholmen 2023 | 152 (145–174; 95–196) | 34.6 | 8.2 (6.6–25.0) |
| Juvika 2022 | 125 (123–134; 122–144) | 11.9 | 11.2 (11.0–11.9) |
| Sandsund 2021 | 116 (101–127; 89–170) | 22.2 | 12.3 (5.3–27.3) |
| Kongsbakkebukta 2023 | 152 (114–160; 100–184) | 30.5 | 13.6 (9.3–36.0) |
| Smøla Maholmen 2023 | 96 (86–105; 61–135) | 17.0 | 20.8 (15.4–35.6) |
| Vega Sola 2022 | 94 (75–110; 40–164) | 23.6 | 9.7 (5.1–29.9) |
| **train** | 124 (109–153; 88–196) | 30.1 | 15.2 (6.6–36.0) |
| **test** | 120 (104–127; 89–170) | 21.4 | 11.9 (5.3–27.3) |

**Sharpness isn't a scene property here:**
- **Olbergholmen 2021 (georeferenced, 4.5 cm) is twice as "sharp" as 2023 (raw grid, 3.5 cm).** Resampling and stretch-amplified noise both raise the gradient. Sandsund's deep-water images are visibly noise-dominated after stretching (`chips_SAN21.png`, `hsi_018`).

## 5. KS tests

D is the largest gap between two cumulative distributions: 0 means identical, 1 means no overlap.

- **Pixel-level tests** (`out/ks_pixel_level.csv`, `out/separability.csv`) use exact histograms of all valid pixels. With 10⁵–10⁷ spatially autocorrelated pixels, every pixel-level p-value is ≈ 0, so read D only.
- **Image-level tests** (`out/ks_image_level.csv`) use one value per image. There the p-values mean something, but Juvika has n = 3.

### 5.1 Between groups (pixel-level D, R / G / B / L)

| Comparison | All valid pixels | Seagrass | Other |
|---|---|---|---|
| Olbergholmen 2021 vs 2023 | 0.32 / 0.23 / 0.40 / 0.32 | **0.64 / 0.41 / 0.68 / 0.64** | 0.14 / 0.18 / 0.30 / 0.23 |
| Olbergholmen vs Bodø | 0.12 / 0.03 / 0.20 / 0.11 | 0.10 / 0.24 / 0.20 / 0.10 | 0.22 / 0.22 / 0.27 / 0.22 |
| train vs test | 0.18 / 0.05 / 0.23 / 0.14 | 0.10 / 0.24 / 0.20 / 0.10 | 0.22 / 0.13 / 0.21 / 0.20 |
| Juvika vs Sandsund (within test) | 0.12 / 0.11 / 0.15 / 0.13 | **0.49 / 0.71 / 0.65 / 0.66** | 0.28 / 0.32 / 0.23 / 0.31 |

**Image level:**
- **Olbergholmen 2021 vs 2023** differ in everything except seagrass share. Seagrass mean L is 68 vs 151 (**D = 1.00**, p < 0.001), brightness D 0.72 (p 0.002), sharpness D 0.78 (p 0.001) and no-data D 0.89.
- **Train vs test** differ significantly only in sharpness (D 0.38, p 0.02) and no-data (D 0.42, p 0.009). Brightness D is 0.28 (p 0.16) and seagrass L D 0.20 (p 0.95).

**The small pooled D is misleading.** Train and test each mix one dark-seagrass survey (Olbergholmen 2021, Sandsund) with one bright-seagrass survey (Olbergholmen 2023, Juvika), so their pooled histograms happen to line up. Sites and dates differ far more than the train/test numbers suggest.

### 5.2 Seagrass vs other within a group (separability)

Pixel D for seagrass vs all "other" and vs each "other" class ≥ 5% (full table: `out/separability.csv`). − means seagrass is darker (lower median), + brighter.

| Group | vs all other R / G / B / L | Easiest class | Hardest class |
|---|---|---|---|
| Olbergholmen 2021 | 0.63− / 0.50− / 0.63− / 0.60− | Sand 0.80–0.91− | Brown algae 0.14–0.52− |
| Olbergholmen 2023 | 0.31− / 0.53− / 0.24− / 0.46− | Sand 0.35–0.85− | Algae 0.11–0.40 (sign flips by channel) |
| Juvika 2022 | **0.31+ / 0.38+ / 0.34+ / 0.39+** | Deep water 0.71–0.97+ | Sand 0.21–0.29− |
| Sandsund 2021 | 0.55− / 0.69− / 0.54− / 0.63− | Sand 0.68–0.80− | Rockweed 0.23–0.37+ |
| Olbergholmen | 0.30− / 0.48− / 0.21− / 0.40− | Sand 0.40–0.84− | Brown algae 0.06–0.34+ |
| **train** | 0.29− / 0.21− / 0.16− / 0.26− | Sand 0.35–0.83− | Rockweed 0.07–0.20, Brown algae 0.06–0.18, Algae 0.06–0.33 |
| **test** | **0.17− / 0.18− / 0.14+ / 0.20−** | Deep water 0.59–0.92+ | Turf 0.04–0.24 |

**Separability findings:**
- **Seagrass separates from sand everywhere.** Sand is always brighter, with D up to 0.91.
- **Seagrass barely separates from the vegetation classes** (brown algae, rockweed, turf, generic algae) by RGB value alone, with D often < 0.25.
- **The direction is not constant.** Juvika seagrass is brighter than its "other" (deep water and rockweed are darker), while in the other three surveys it is darker. Pooling both directions leaves the test set with D 0.14–0.20.
- **A colour-only rule ("seagrass is dark") will fail at Juvika.** Models need texture and context.

## 6. Chips

`out/chips_<survey>.png`: up to 6 images per survey, spread by seagrass share (by "other" share for the three surveys with no seagrass). Rows are the image as shipped, the mask (green seagrass, orange other, grey ignore, black no-data) and the overlay. The split groups are unions of these surveys.

| Survey | What the chips show |
|---|---|
| `chips_OLB21.png` | Rotated georeferenced swaths with large black borders; seagrass dark green-brown against bright sand |
| `chips_OLB23.png` | Raw 900 px strips; land masked black; pink/purple cast (red not stretched to 0) |
| `chips_JUV22.png` | Three images; seagrass is a bright meadow beside dark deep water |
| `chips_SAN21.png` | Small polygons and transect strips on mostly unannotated, noisy images |
| `chips_KON23.png` | Large "Algae" and rockweed areas; no seagrass |
| `chips_SMO23.png` | Kelp and trawl tracks; almost no red channel |
| `chips_VEG22.png` | Maerl, sand, bedrock and brown algae; many partial strips |

**Other figures:**
- `out/histograms_groups.png`: per-channel pixel histograms (valid, seagrass, other) for every seagrass survey, Kongsbakkebukta and both split groups.
- `out/stretch_diagnostics.png`: stretch end points, brightness vs sharpness, and seagrass brightness vs seagrass share, per image.

## 7. The per-image colour stretch and what it does to these statistics

The dataset readme says each RGB image was made from 3 hyperspectral bands, "with each color channel being 'stretched' to yield contrast and color balance that is suitable for annotation". It also says some images were glint corrected, without listing which. The data confirms this (`out/stretch.csv`, `out/stretch_diagnostics.png`):

| Survey | p2 / p98, R | G | B | Saturated at 255 (median %, R/G/B) | Pixels with R = 0 |
|---|---|---|---|---|---|
| Olbergholmen 2021 | 6 / 251 | 4 / 252 | 5 / 251 | 1.8 / 1.8 / 1.8 | 1.4% |
| Olbergholmen 2023 | **43** / 255 | 0 / 254 | 0 / 254 | 2.0 / **0** / **0** | 0.1% |
| Juvika 2022 | 10 / 255 | 9 / 255 | 8 / 255 | 2.0 / 2.0 / 2.0 | 0.9% |
| Sandsund 2021 | 3 / 254 | 2 / 254 | 4 / 254 | 1.9 / 1.9 / 1.9 | 0.6% |
| Kongsbakkebukta 2023 | 9 / 254 | 0 / 255 | 0 / 255 | **0** / 2.0 / 2.0 | 1.6% |
| Smøla Maholmen 2023 | 0 / **47** | 42 / 255 | 49 / 239 | 0 / 3.5 / 1.0 | **83%** |
| Vega Sola 2022 | 0 / 255 | 0 / 255 | 0 / 255 | **5.0** / 5.0 / 5.0 | 2.2% |

### 7.1 What this shows

1. **Every image is stretched separately.** In 150 of 221 images, p98 is ≥ 254 in all three channels, and about 2% of pixels per channel saturate at 255. A pixel value is a rank within its own image and channel, not a radiance or reflectance.
2. **The recipe differs by survey:**
   - **Vega** clips 5% at 255.
   - **Olbergholmen 2023** leaves red off the floor (p2 = 43) and doesn't saturate G and B.
   - **Kongsbakkebukta** doesn't saturate R.
   - **Smøla** has essentially no red: 83% of valid pixels have R = 0, and p98 is 47. Those images are effectively two-channel.
3. **Glint correction** was applied to an unknown subset of images, which changes brightness further.

### 7.2 What it does to the statistics

- **Absolute colour is set by the scene, not the object.** Seagrass mean L follows the image's overall mean L (Spearman ρ = 0.69, p = 2×10⁻⁵, 30 seagrass images). It does not significantly follow the image's seagrass share (ρ = 0.21, p = 0.26; per survey ρ −0.53 to 0.14, all n.s.). The same meadow is mapped to different values depending on what else is in the frame: deep water, land masks, sand.
- **The same site at two dates looks like two datasets.** Olbergholmen seagrass is L 63 in 2021 and 130 in 2023 (image-level D = 1.00). Some of that is real (season, water, sun), but the different stretch recipe and grid (georeferenced 2021 vs raw 2023) make it impossible to separate.
- **Group KS mostly measures the stretch.** Because every image is spread over 0–255, the all-pixel histograms of different groups look alike (train vs test valid G D = 0.05). This is by construction, not because the sites look alike. Conversely, large per-class D between surveys partly reflects stretch recipes.
- **Class contrast is relative.** Seagrass is "dark" only relative to the brightest material in the frame. Where the frame holds deep water (Juvika), the stretch maps seagrass bright.
- **Brightness and sharpness can't be compared with other datasets** on their absolute values. Sharpness also rises with stretch-amplified noise in dark, deep images.
- **Clipping hides dark pixels.** 0.66% of annotated pixels were clipped to pure black and dropped from the RGB statistics. They come mainly from Smøla (183k), Olbergholmen 2023 (154k), Vega (149k) and Kongsbakkebukta (142k).

## 8. Implications for the fAIr comparison and the split

The train/test split (Olbergholmen + Kongsbakkebukta vs Bodø) is a reference for Task 2. No model was trained or evaluated on it in this task; points 2–5 are notes for whoever uses it.

1. **Compare colour only after normalising it.** Raw MASSIMAL RGB isn't on the same scale as fAIr orthophoto RGB, or even across MASSIMAL surveys. The fAIr z23 comparison uses two colour options. **A** is these annotation RGB images, normalised (per-image or per-chip standardisation, or histogram matching to fAIr). **B** is true-colour RGB built from the radiance cubes at fixed bands with one fixed scale (section 9).
2. **Leave Smøla out of RGB training** (its red channel is absent). It isn't in the proposed split anyway.
3. **Rethink Kongsbakkebukta in train.** It adds no seagrass, and its "other" is 51% generic "Algae", a class that test lacks. It roughly triples the train negatives with a class mix unlike test. It is worth training with and without it.
4. **Report test metrics per site, not only pooled.** Juvika (3 images, bright seagrass beside deep water) and Sandsund (sparse dark-seagrass blobs, 6.5% annotated) behave in opposite ways. Pooling hides that.
5. **Expect small, noisy test numbers.** The test set has 928k seagrass pixels in 10 images, 82% of them from Juvika's 3 images. Use the ignore index (255) for the 90.7% unannotated test pixels.
6. **Check resolution before chipping.** The MASSIMAL GSD is 3.5–4.5 cm. fAIr z23 is finer at these latitudes, so match resolution before comparing texture or sharpness.

## 9. Option B (RGB from the radiance cubes) and the fAIr z23 comparison

See `compare_fair_z23/README.md`. On Olbergholmen, true-colour RGB from the radiance cubes (fixed bands 640 / 550 / 460 nm, one fixed scale) was tested against the annotation RGB (option A).

**Findings:**
- **Seagrass consistency across dates:** 2021 vs 2023 seagrass KS D (R / G / B ranges) is lower for B than for A under every normalisation: per-image standardised 0.12–0.16 vs 0.24–0.40, histogram-matched to fAIr 0.06–0.14 vs 0.20–0.38, per-chip standardised 0.08–0.14 vs 0.15–0.23 (range across the three: 0.06–0.16 vs 0.15–0.40).
- **Raw B is not consistent:** 2021 radiance is 1.6× brighter, and 2021 has no irradiance for reflectance.
- **"Other" doesn't improve.**
- **Against fAIr:** B seagrass is closer per date (10 of 12 cells; worst 0.20 vs 0.40) and its texture is closer, but pooled distances are similar.
- **A is not a stretched B:** per-pixel correlation with the radiance bands is only r 0.2–0.6, because A is made from glint-corrected radiance. So the review's stretch findings (section 7) can't be undone by normalising A.

**Decision:** B, normalised per image or per chip, is the colour option to carry forward. Building B for Bodø (Sandsund + Juvika cubes, 34 GB) is part of Task 2 data preparation. Task 2 pretrains on MASSIMAL, then fine-tunes and evaluates on fAIr z23.

## 10. Reproducing this analysis

**Setup:** Python 3 with `numpy pandas scipy matplotlib pillow`. Paths below are relative to `Downloads/fairr`. Scripts are run with `python -I`, since the data is downloaded. They add their own folder and its parent to `sys.path` to import the RLE decoder from `build_massimal_seagrass_masks.py`, so they work in both layouts.

**Inputs:**
- `massimal_hsi_annotations/`: the seven `*_hsi_annotation.zip` files from NIRD, extracted. The zips are deleted, and `massimal_hsi_annotations/table_of_contents_10.11582_2025.00041.csv` has their URLs and MD5s.
- `massimal_seagrass_masks/`: built with `python -I build_massimal_seagrass_masks.py massimal_hsi_annotations massimal_seagrass_masks --check`.

**Run order:**

| Step | Command | Writes |
|---|---|---|
| 1. Per-image pass | `python -I massimal_analysis/analyze_massimal.py massimal_hsi_annotations massimal_seagrass_masks massimal_analysis/out` | `out/per_image.csv`, `out/class_pixels.csv`, `out/histograms.npz`, console log in `out/run_analyze.log` |
| 2. Tables, KS, figures | `python -I massimal_analysis/summarize_massimal.py massimal_hsi_annotations massimal_seagrass_masks massimal_analysis/out` | all other `out/` files |

**Checks built into step 1:** for every image, the classes recovered from COCO must reproduce the seagrass mask exactly (seagrass pixels, and annotated vs not), or the script stops. All 221 images pass.

**Run history:** step 1 was run twice. The second run added the edge-connected vs interior split of black pixels (`edge_nodata_frac`, `interior_black_frac`) after the first run showed that some annotated pixels are black. Nothing else changed.

### Files

| File | Content |
|---|---|
| `build_massimal_seagrass_masks.py` | COCO RLE → seagrass masks (1 / 0 / 255), `stats.json` and previews; `--check` verifies the decode |
| `check_massimal_hsi_vs_masks.py` | Cube size (samples × lines) vs mask size, and a quicklook correlation |
| `build_option_b.py`, `align_smoothed.py`, `compare_fair_massimal.py`, `a_vs_b_relation.py`, `chips_a_vs_b.py` | Option B and the fAIr z23 comparison; run order and outputs in `compare_fair_z23/README.md` section 7 |
| `analyze_massimal.py` | Per-image pass: no-data, pixel counts, original class per pixel (COCO), RGB stats per class, brightness, sharpness, stretch diagnostics, exact histograms |
| `summarize_massimal.py` | Group tables, KS (pixel and image level), separability, stretch table, figures |
| `out/per_image.csv` | One row per image (221): survey, split, size, mode, no-data (black, alpha, edge, interior), pixel counts, seagrass shares, R/G/B/L mean/std/p2/p98 for valid / seagrass / other, saturation and zero fractions, p0.5/p99.5, brightness, sharpness |
| `out/per_image_pixels.csv` | The pixel-count columns of `per_image.csv` only |
| `out/class_pixels.csv` | Pixels per image × original COCO class (all, and valid only) |
| `out/histograms.npz` | Exact 256-bin histograms, key `<survey>|<subset>`, shape (4, 256) for R, G, B, L. Subsets: `valid`, `seagrass`, `other`, `ignore`, `cls:<class>` |
| `out/inventory.csv` | Section 1 |
| `out/pixel_breakdown.csv` | Section 2 |
| `out/other_classes.csv` | Section 3 |
| `out/rgb_class_stats.csv`, `out/rgb_original_class_stats.csv` | Section 4 (mean, std, p2, median, p98, n) |
| `out/image_stats.csv` | Section 4, per-image brightness, sharpness and channel-mean distributions |
| `out/ks_pixel_level.csv`, `out/ks_image_level.csv` | Section 5.1 |
| `out/separability.csv` | Section 5.2 |
| `out/stretch.csv`, `out/summary.json` | Section 7 (`summary.json` also holds inventory and pixel breakdown) |
| `out/histograms_groups.png`, `out/stretch_diagnostics.png`, `out/chips_<survey>.png` | Figures |
| `out/run_analyze.log`, `out/run_summarize.log` | Console output |
