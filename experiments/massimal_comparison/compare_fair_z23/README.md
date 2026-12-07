# MASSIMAL Olbergholmen: option A vs option B, and both vs fAIr z23

This folder tests whether building RGB from the radiance cubes (**option B**) removes the per-image colour stretch problem found in the distribution review (`../README.md` section 7). It then compares A and B with **fAIr z23** using the method of `magicbathynet_analysis/compare_fair_mbn.py`.

**The two options:**
- **A:** the annotation RGB images as shipped: per-image, per-channel stretched, made from glint-corrected radiance. They are normalised here by per-image or per-chip standardisation, or by histogram matching to fAIr.
- **B:** true-colour RGB from the radiance cubes. It uses the single bands nearest 640 / 550 / 460 nm (640.15 / 550.07 / 459.59 nm, the same wavelengths as A), one fixed scale for all images, and no per-image stretch.

**Data:**
- **Images:** Olbergholmen 2021 (18 annotated images, georeferenced, 4.5 cm) and 2023 (9 images, raw sensor grid, 3.5 × 3.6 cm). These use the 37 GB of cubes in `../../massimal_hsi/`. Nothing was downloaded.
- **Pixels:** only pixels valid in both A and B. Seagrass = mask 1, other = mask 0; ignore (255) is excluded.

**Main findings:**
1. **B passes the main check, but only after normalisation.** After histogram matching to fAIr, Olbergholmen seagrass 2021 vs 2023 drops from D 0.20–0.38 (A) to **0.06–0.14 (B)**. After per-chip standardisation it drops from 0.15–0.23 (A) to 0.08–0.14 (B). After per-image standardisation it drops from 0.24–0.40 to 0.12–0.16.
2. **Raw B is not consistent between dates.** 2021 radiance is 1.6× brighter than 2023 (image median 662 vs 410 microflicks), so raw seagrass D is 0.51–0.85, as bad as raw A. 2021 has no irradiance measurement, so radiance cannot be converted to reflectance. B needs per-image or per-chip normalisation, like A.
3. **"Other" does not become more consistent:** B is mixed against A, and worse after per-chip standardisation (0.08–0.10 vs 0.01–0.07).
4. **Against fAIr z23, B is closer per date but not when pooled.** Seagrass after histogram matching: A 0.05–0.40 per date, B 0.02–0.20 per date. Pooled Olbergholmen: A 0.06–0.11, B 0.08–0.25. After per-chip standardisation, A and B are equal (0.07–0.10). Texture is clearly closer for B: scale-free sharpness D vs fAIr is 0.09 for B against 0.26 for A.
5. **A is not a stretched B.** Per pixel, A correlates with the 640 / 460 nm radiance bands only at r 0.2–0.6 (2023 seagrass red: 0.13). A was made from glint-corrected radiance (MassiPipe `radiance_gc`), and in water most red/blue radiance is surface glint. That is why standardising A cannot recover B.

**Is B clearly better?** For the key test, seagrass consistency across the two dates, yes: D falls 2–3× after either normalisation. For closeness to fAIr, it is no better pooled, and "other" gets no better or slightly worse.

**Decision:** carry B forward (normalised). Downloading the Bodø cubes to build B there is part of Task 2 (pretraining) data preparation, not this task (section 6).

---

## 1. Building B and checking alignment

Script: `../build_option_b.py`. Outputs: `option_b_scaling.json`, `option_b_alignment.csv` and `option_b_alignment_smoothed.csv` (from `../align_smoothed.py`).

**How B is built:**
- **Bands:** the 3 radiance bands are cached per image as uint16 microflicks (µW/(cm²·µm·sr)) in `../../massimal_option_b/_radiance3_cache/`. Each 1 GB cube is read once.
- **Statistics:** every statistic in this folder uses these 16-bit values (65,536 bins).
- **PNGs:** `../../massimal_option_b/OLB21|OLB23/*.png` are 8-bit for viewing and training, with one gain per channel for all 27 images. The gain maps the pooled p99.5 of annotated pixels to 255: 1,322 / 1,650 / 1,195 microflicks, and the pooled median is 353 / 508 / 394. Land and glint saturate (median 0.1–0.7% of pixels), but those are mostly ignore pixels. No gamma is applied.
- **First build:** the first build set the gain from all valid pixels. Bright land then put water on only about 15–45 grey levels, so that version was replaced.
- **Saturated spectra:** the cube sets saturated spectra to 0 in all bands. They show as black specks in 2021 B and are excluded everywhere.

**Alignment:**
- **Size:** 27/27 B images have exactly the size of their mask and of the A image, since they come from the same cube.
- **Gradient shift test** (as in `check_massimal_hsi_vs_masks.py`): the best shift is (0, 0) for 25/27 images. The two exceptions are 2023 `_010` at (−1, −1) and `_011`, where the score is too weak to locate a peak.
- **Smoothed-brightness test** (sigma 4 px, ±12 px search): 12/18 (2021) and 6/9 (2023) images peak within ±4 px of zero, with r 0.67–0.98. The others have either tiny comparable areas in 2021 (1.5k–6.7k half-resolution pixels) or almost no brightness correlation between A and B (2023 `_006`, `_009`, `_010`, `_011`: r 0.0–0.5).
- **Visual check** (`check_2023_006_011.jpg`, and `_010` earlier): sand holes, shoreline, boat and pier sit on the same pixels in A, B and the mask. Low correlation there comes from glint correction and land masking in A, not misregistration.
- **Conclusion:** the masks line up with B.

## 2. Main check: Olbergholmen 2021 vs 2023 with A and with B

Source: `ks_2021_vs_2023.csv`. Pixel KS D, R / G / B; histogram matching maps each date onto fAIr train.

| Level | A seagrass | **B seagrass** | A other | B other |
|---|---|---|---|---|
| native, raw | 0.64 / 0.41 / 0.68 | 0.51 / 0.85 / 0.62 | 0.14 / 0.18 / 0.31 | 0.33 / 0.58 / 0.72 |
| native, per-image standardise | 0.40 / 0.24 / 0.39 | **0.16 / 0.12 / 0.16** | 0.20 / 0.14 / 0.14 | 0.17 / 0.20 / 0.05 |
| @1.85 cm, raw | 0.66 / 0.41 / 0.67 | 0.49 / 0.83 / 0.60 | 0.12 / 0.18 / 0.30 | 0.28 / 0.55 / 0.68 |
| @1.85 cm, histogram match | 0.38 / 0.20 / 0.36 | **0.14 / 0.06 / 0.09** | 0.23 / 0.10 / 0.16 | 0.21 / 0.15 / 0.05 |
| @1.85 cm, per-chip standardise | 0.21 / 0.15 / 0.23 | **0.12 / 0.08 / 0.14** | 0.01 / 0.07 / 0.02 | 0.08 / 0.09 / 0.10 |

All-pixel D after histogram matching is 0.005–0.014 for both options, which is 0 by construction.

**Image level** (`ks_2021_vs_2023_image_level.csv`, n = 11 vs 9 images with seagrass):

| | A median 2021 → 2023 | B median 2021 → 2023 (microflicks) | D (both) |
|---|---|---|---|
| Image brightness | 114 → 152 | 662 → 410 | A 0.72, B 1.00 |
| Seagrass brightness | 69 → 151 | 510 → 400 | 0.91 |
| Other brightness | 138 → 189 | 719 → 444 | A 0.67, B 0.94 |

**Reading the result:**
- **Under A, 2023 looks brighter;** in true radiance it is darker. A's stretch reverses the real illumination difference.
- **In B, seagrass relative to its scene is close across dates.** Its share of the image brightness is 510/662 = 0.77 in 2021 and 400/410 = 0.98 in 2023, which is why per-image and per-chip standardisation bring B's seagrass together.
- **The remaining B gap (D 0.06–0.16 across the three normalisations)** plausibly reflects real differences: season, water clarity, the sun-glint state, and resampled (2021) vs raw (2023) grids.

## 3. A and B vs fAIr z23

Source: `ks_pixel_vs_fair_train.csv`. fAIr side: all 2,217 fAIr train chips with labels rasterised as in `compare_fair_mbn.py`. Its median brightness of 143.64 and seagrass share of 0.646 reproduce `seagrassmapper_analysis/compare_fair_z23/per_chip_combined.csv` exactly.

**Resolution** (`resolution.csv`):
- **Upsampling:** MASSIMAL was upsampled to the fAIr GSD of 1.85 cm, 2.44× for 2021 and 1.90 × 1.98× for 2023, using bilinear interpolation for images and nearest neighbour for masks.
- **Chips:** the result was cut into 256 px chips, kept when ≥ 50% valid. That gives 954 (2021) + 646 (2023) = 1,600 chips; 522 contain seagrass.
- **Scale:** one fAIr chip covers 105 × 105 (2021) or 135 × 130 (2023) native MASSIMAL pixels.

**Seagrass pixels, D vs fAIr train (R / G / B):**

| Group | A histogram match | B histogram match | A per-chip standardise | B per-chip standardise |
|---|---|---|---|---|
| Olbergholmen 2021 | 0.32 / 0.21 / 0.40 | **0.10 / 0.02 / 0.20** | 0.06 / 0.03 / 0.08 | **0.02 / 0.05 / 0.04** |
| Olbergholmen 2023 | 0.09 / 0.17 / 0.05 | **0.04 / 0.06 / 0.12** | 0.17 / 0.14 / 0.15 | **0.13 / 0.12 / 0.12** |
| Olbergholmen (both) | **0.06 / 0.11 / 0.09** | 0.08 / 0.17 / 0.25 | 0.10 / 0.10 / 0.08 | 0.09 / 0.10 / 0.07 |

**Other pixels, D vs fAIr background:**

| Group | A histogram match | B histogram match | A per-chip standardise | B per-chip standardise |
|---|---|---|---|---|
| Olbergholmen 2021 | 0.09 / 0.11 / 0.12 | 0.18 / 0.10 / 0.05 | 0.08 / 0.10 / 0.08 | 0.15 / 0.15 / 0.14 |
| Olbergholmen 2023 | 0.14 / 0.14 / 0.06 | 0.05 / 0.14 / 0.04 | 0.08 / 0.07 / 0.06 | 0.10 / 0.09 / 0.13 |
| Olbergholmen (both) | 0.07 / 0.09 / 0.04 | 0.09 / 0.06 / 0.03 | 0.08 / 0.08 / 0.07 | 0.13 / 0.12 / 0.12 |

**Raw values:**
- **A raw vs fAIr:** seagrass D is 0.33–0.95, and 0.87–0.95 for 2021.
- **B raw vs fAIr:** D ≈ 1.00, which is meaningless because B is in microflicks on an arbitrary scale.

**Reading the tables:**
- **Per date, B seagrass is usually closer to fAIr.** It's closer in 10 of 12 date × level × channel cells. The two exceptions are 2023 blue after histogram matching (A 0.05 vs B 0.12) and 2021 green under per-chip standardisation (A 0.03 vs B 0.05). B's worst per-date value is 0.20, against 0.40 for A.
- **Pooled, B is not closer.** Matching one CDF over two dates whose radiance levels differ by 1.6× mixes them; B blue reaches 0.25. Normalising per image or per chip, or matching per date, avoids this.
- **A's pooled numbers benefit from averaging.** Its dark 2021 and bright 2023 seagrass average out, as found in the review.
- **For "other", A is slightly closer** after per-chip standardisation (0.06–0.10 vs 0.09–0.15).

### 3.1 Seagrass vs other inside each dataset

Source: `seagrass_vs_other.csv`. Raw KS D, and D after per-chip standardisation.

| Dataset | Raw D, R / G / B | Per-chip standardised D, R / G / B | Effect (seagrass − other in other-SD units) |
|---|---|---|---|
| fAIr z23 train | 0.35 / 0.33 / 0.23 | 0.33 / 0.33 / 0.27 | −0.74 / −0.71 / −0.53 |
| A Olbergholmen | 0.34 / 0.50 / 0.28 | 0.15 / 0.16 / 0.12 | −0.78 / −0.88 / −0.66 |
| B Olbergholmen | 0.37 / 0.46 / 0.49 | 0.14 / 0.16 / 0.12 | −0.51 / −0.77 / −0.83 |
| A 2021 / 2023 | 0.66 / 0.52 / 0.66 · 0.33 / 0.55 / 0.24 | 0.29 / 0.25 / 0.28 · 0.09 / 0.16 / 0.08 | −1.70 / −1.11 / −1.35 · −0.44 / −0.99 / −0.88 |
| B 2021 / 2023 | 0.12 / 0.32 / 0.35 · 0.39 / 0.46 / 0.32 | 0.21 / 0.21 / 0.22 · 0.11 / 0.13 / 0.04 | −0.24 / −0.55 / −0.85 · −0.69 / −0.78 / −0.71 |

**Seagrass vs other contrast:**
- **B's contrast is steadier across dates** (effect −0.24 to −0.85) than A's (−0.44 to −1.70). A's 2021 stretch exaggerates seagrass darkness, as MagicBathyNet and SeagrassMapper did.
- **After per-chip standardisation, both A and B separate the classes about half as well as fAIr** (0.12–0.16 vs 0.27–0.33). Many MASSIMAL chips are one-class at 1.85 cm.

### 3.2 Chip level

Source: `ks_chip_vs_fair_train.csv`.

| Variable | A (median; D vs fAIr) | B (median; D vs fAIr) | fAIr median |
|---|---|---|---|
| Brightness | 124; 0.51 | n/a (microflicks) | 144 |
| Sharpness, raw | 5.25; 0.89 | n/a | 1.65 |
| Sharpness relative to chip std (scale-free) | 0.224; **0.26** (2023: 0.293; 0.41) | 0.209; **0.09** (2023: 0.186; 0.08) | 0.196 |
| Seagrass share of annotated pixels | 0.00 (2021), 0.78 (2023); D 0.54 | same | 0.646 of all pixels |
| Annotated share of chip | 0.30 | same | 1.00 (dense) |

**Texture:** A's stretch amplifies texture and noise. B's relative texture at 1.85 cm matches fAIr well.

**Labels are the bigger gap:** MASSIMAL chips are 70% unannotated, and most annotated 2021 chips contain no seagrass. fAIr is densely labelled.

### 3.3 Figures

- `histograms_matched.png`: histogram-matched seagrass and other histograms for A and B, both dates vs fAIr. Each panel title gives the 2021 vs 2023 D.
- `histograms_standardised.png`: the same after per-chip standardisation.
- `chips_A_vs_B_images.png`: 2 images per date, showing A | B | B with seagrass outline.
- `chips_A_vs_B_vs_fair.png`: the same 256 px chip at 1.85 cm in A (row 1) and B (row 2), against random fAIr train chips (row 3). B looks like a dark, green-blue Nordic seabed, and 2021 is visibly brighter and greener than 2023. fAIr is a bright, grey, low-contrast tropical seabed. Neither option looks like fAIr without normalisation.

## 4. Why A cannot be fixed by standardisation

Source: `a_vs_b_relation.csv`, from `../a_vs_b_relation.py`. Medians over images, on up to 200k annotated pixels per image.

| | 2021 Pearson R / G / B | 2021 Spearman | 2023 Pearson | 2023 Spearman |
|---|---|---|---|---|
| All annotated pixels | 0.56 / 0.89 / 0.78 | 0.63 / 0.88 / 0.76 | 0.20 / 0.82 / 0.33 | 0.20 / 0.71 / 0.35 |
| Seagrass pixels | 0.56 / 0.72 / 0.63 | 0.55 / 0.76 / 0.64 | 0.13 / 0.32 / 0.17 | 0.18 / 0.36 / 0.21 |

**If A were a per-channel linear stretch of B,** Pearson would be about 1 and standardising would make A equal B. Even rank correlation is low, so A's pixel order differs from the radiance bands. That is consistent with glint correction: both `config.seabee.yaml` files enable `radiance_gc` / `radiance_gc_rgb`. In water, red and blue radiance at 640 / 460 nm is dominated by surface glint, and subtracting it reorders pixels.

**Clipping is minor.** 2–4% of A seagrass pixels sit at 0 in some channel (`../out/histograms.npz`).

**B keeps the glint, so it is noisier per pixel,** but it is radiometrically consistent across images.

## 5. Caveats

- **One site, two dates.** The B advantage for seagrass is shown on Olbergholmen only: 20 seagrass images, 19 M seagrass pixels at 1.85 cm.
- **B is radiance, not reflectance.** Only 2023 has irradiance, so B still carries illumination differences and needs per-image or per-chip normalisation (raw B: D 0.51–0.85).
- **B has no glint correction.** Reimplementing MassiPipe's correction would bring B closer to A's look, but it isn't needed for this test.
- **Pixel-level p-values aren't reported.** At 10⁶–10⁷ autocorrelated pixels they are all ≈ 0; read D. The image-level tests have n = 9–18.
- **Upsampling smooths the data.** Bilinear upsampling 1.9–2.4× smooths MASSIMAL relative to fAIr. The native-level D are within 0.05 of the @1.85 cm ones.

## 6. Decision: download the Bodø cubes?

The agreed rule was to download Sandsund (9.4 GB) and Juvika (24.4 GB) only if B is clearly better.

| Criterion | Result |
|---|---|
| Seagrass 2021 vs 2023 after normalisation (main check) | **B clearly better under each method:** per-image 0.12–0.16 vs 0.24–0.40, histogram match 0.06–0.14 vs 0.20–0.38, per-chip 0.08–0.14 vs 0.15–0.23 |
| Raw consistency | neither (illumination for B; stretch for A) |
| "Other" consistency | no improvement |
| Seagrass vs fAIr, per date | B better in 10/12 cells (worst cell 0.20 vs 0.40) |
| Seagrass vs fAIr, pooled | A equal or better (averaging) |
| Texture vs fAIr | B better (scale-free sharpness D 0.09 vs 0.26) |

B wins the test it was designed for and the texture comparison. It does not make MASSIMAL closer to fAIr overall. Juvika and Sandsund each have one date, so B's advantage (consistency across dates) would show up as consistency across sites in the Olbergholmen → Bodø split. That is exactly what the held-out test needs.

**Decision (2026-12-07):** B is the colour option to carry forward, always with per-image or per-chip normalisation. The Sandsund (9.4 GB) and Juvika (24.4 GB) cubes are **not downloaded in Task 1**. Building B for Bodø belongs to the data preparation for Task 2, a separate ticket: pretraining on MASSIMAL, then fine-tuning and evaluation on fAIr z23. The 37 GB of Olbergholmen cubes are kept.

## 7. Reproducing

Paths are relative to the local workspace `Downloads/fairr`, where this analysis lives in `massimal_analysis/` (in the repo: `experiments/massimal_comparison/`). `massimal_hsi/` (cubes), `massimal_option_b/` and the fAIr dataset are local data, not in git; `seagrassmapper_analysis/compare_fair_z23/per_chip_combined.csv` is `experiments/seagrassmapper_comparison/compare_fair_z23/per_chip_combined.csv` in the repo. Everything is run with `python -I`.

| Step | Command | Writes |
|---|---|---|
| 1. Build B | `python -I massimal_analysis/build_option_b.py massimal_hsi massimal_hsi_annotations/larvik/olbergholmen massimal_seagrass_masks massimal_option_b massimal_analysis/compare_fair_z23` | `massimal_option_b/` (PNGs + 16-bit cache, 290 MB), `option_b_scaling.json`, `option_b_alignment.csv` |
| 2. Smoothed alignment | `python -I massimal_analysis/align_smoothed.py massimal_hsi_annotations/larvik/olbergholmen massimal_option_b massimal_analysis/compare_fair_z23/option_b_alignment_smoothed.csv` | `option_b_alignment_smoothed.csv` |
| 3. Compare | `python -I massimal_analysis/compare_fair_massimal.py fair_v2_no55909/fair_v2_z23 massimal_hsi_annotations/larvik/olbergholmen massimal_seagrass_masks massimal_option_b seagrassmapper_analysis/compare_fair_z23/per_chip_combined.csv massimal_analysis/compare_fair_z23` | all `ks_*.csv`, `seagrass_vs_other.csv`, `resolution.csv`, `massimal_chips_1.85cm.csv`, `massimal_images.csv`, `histograms.npz`, `histograms_*.png`, `run_compare.log` |
| 4. A vs B relation | `python -I massimal_analysis/a_vs_b_relation.py massimal_hsi_annotations/larvik/olbergholmen massimal_seagrass_masks massimal_option_b massimal_analysis/compare_fair_z23/a_vs_b_relation.csv` | `a_vs_b_relation.csv` |
| 5. Chip figures | `python -I massimal_analysis/chips_a_vs_b.py fair_v2_no55909/fair_v2_z23 massimal_hsi_annotations/larvik/olbergholmen massimal_seagrass_masks massimal_option_b massimal_analysis/compare_fair_z23/massimal_chips_1.85cm.csv massimal_analysis/compare_fair_z23` | `chips_A_vs_B_*.png` |

**Run history:**
- **Step 3, first run:** it computed B statistics from the 8-bit PNGs. Water then had only about 15–45 levels, and histogram-matched D for B were about 0.05–0.1 higher (e.g. 2021 vs 2023 seagrass 0.14 / 0.13 / 0.21 instead of 0.14 / 0.06 / 0.09). The script now reads the 16-bit cache. A results are identical between runs.
- **Step 1, run twice:** the second run changed only the PNG gain (annotated pixels instead of all valid pixels). The statistics don't use the PNGs.
- **Step 2:** replaced a slower full-resolution version that was stopped before finishing.
- **`check_2023_006_011.jpg`:** made with a scratch side-by-side script for the visual check. It isn't part of the run order.

`histograms.npz` keys are `<group>__<all|pos|neg|z_all|z_pos|z_neg>`. The groups are `fair_train` and `{A,B}_{OLB21,OLB23,Olbergholmen}:{native,1.85cm}`; B value histograms have 65,536 bins (microflicks) and A/fAIr have 256.
