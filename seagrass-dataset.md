# Seagrass dataset exploration: `hotosm/vhr-seagrass-segmentation`

**Ticket:** SG-1 Seagrass: Dataset exploration of hotosm/vhr-seagrass-segmentation
**Date:** 2026-11-19
**Files:** `scripts/explore_seagrass.py` · `data/seagrass_tile_stats.csv`

## Summary

The dataset is clean and usable for a fAIr semantic-segmentation base model, but it cannot be trained on as delivered:

- The default split puts test in one project and validation mostly in another, half-empty project.
- Labelling style differs between areas.
- The imagery is drone-scale (zoom 22) rather than the zoom 18–19 fAIr usually serves.

Four questions (licence, task category, split design, target zoom) need answers before data preparation (SG-3) starts.

## 1. Dataset contents

| Property | Value |
|---|---|
| Source | [hotosm/vhr-seagrass-segmentation](https://huggingface.co/datasets/hotosm/vhr-seagrass-segmentation), version 1.0.0, generated 2026-10-15 |
| Size | 4,439 tiles: 3,434 train, 507 validation, 498 test; 20,761 seagrass features |
| Buffer | 59 buffer tiles are listed in `splits.json` but excluded from the parquet files (4,498 tiles in total) |
| Coverage | Timor-Leste, four Tasking Manager projects: 55908, 55909, 55910, 55911 |
| Imagery source | One OpenAerialMap drone image (a single `imagery_url`) |
| Imagery | 512 × 512 RGB GeoTIFF, uint8, zoom 22, about 1.85 cm/px (computed from zoom and latitude; not stated on the card) |
| Image versions | `image` (raw) and `image_processed` (contrast 200, saturation 300, sharpness 135) |
| Labels | Per-tile GeoJSON in EPSG:4326, tagged `area=yes`, `seamark:type=seagrass`; one raster mask per tile |
| Columns | `image`, `image_processed`, `mask`, `tile_id`, `tile_x`, `tile_y`, `tile_z`, `project_id`, `project_name`, `num_features`, `label_geojson`, bounding box |
| Original split | Spatial, per photo: the longer-side block is train, then a one-tile buffer; the far block is divided into validation and test (target 80/10/10) |

| Project | Tiles | Features |
|---|---|---|
| 55908 | 1,154 | 7,604 |
| 55909 | 1,127 | 2,907 |
| 55910 | 1,094 | 6,615 |
| 55911 | 1,123 | 3,635 |

A related dataset, [hotosm/fAIr-guru-td-seagrass](https://huggingface.co/datasets/hotosm/fAIr-guru-td-seagrass), holds the same labels as 256 × 256 tiles at zoom 23 with a per-project split. It will be compared in SG-2.

## 2. Licences

| Part | Licence |
|---|---|
| Imagery | CC-BY 4.0 (OpenAerialMap; attribution to the imagery provider) |
| Labels | ODbL 1.0 (OpenStreetMap tags; share-alike) |

The project brief and charter list four model licences: AGPL-3.0-only, MIT, Apache-2.0 and BSD-3-Clause. The `fAIr-models` develop docs also accept `ODbL-1.0`. Whether a model trained on ODbL labels can be declared under one of the four needs HOT's answer.

## 3. Method

`explore_seagrass.py` was run on Google Colab over a random sample of 900 tiles (300 per split, seed 42). For each tile it records:

- image shape, dtype and zoom
- seagrass pixel share (mask value > 0) and whether the tile is empty
- number of features, geometry types, validity and polygon areas in m²
- share of black (no-data) pixels and image contrast (RGB standard deviation)

It then reports these per split and per project, checks for duplicate tiles and mask/label disagreement, and measures the distance from each validation and test tile to the nearest train tile. Per-tile results are saved to `seagrass_tile_stats.csv`.

A first run used the first 300 rows of each split. Because the parquet files are ordered by project and location, that sample covered only two projects. The script was changed to sample randomly, and all figures below come from the random sample.

## 4. Findings

### Distribution per split

| Split | Sampled tiles | Projects in sample | Empty tiles | Mean seagrass pixel share |
|---|---|---|---|---|
| Train | 300 | All four | 3.0% | 58% |
| Validation | 300 | 93% from 55909 | 47.7% | 14% |
| Test | 300 | 100% from 55908 | 0.3% | 47% |

Overall seagrass pixel share is 40%; 153 of 900 tiles are empty.

### Distribution per project

| Project | Sampled tiles | Empty tiles | Seagrass pixel share | Features per tile (mean) | Median polygon area | Image contrast (RGB std) |
|---|---|---|---|---|---|---|
| 55908 | 380 | 0.5% | 47% | 5.5 | 0.93 m² | 6.9 |
| 55909 | 331 | 45.6% | 18% | 2.4 | 0.82 m² | 6.2 |
| 55910 | 93 | 0% | 62% | 7.9 | 1.31 m² | 10.5 |
| 55911 | 96 | 0% | 67% | 4.6 | 1.95 m² | 9.4 |

### Data quality

| Check | Result |
|---|---|
| Image format | All 900 tiles 512 × 512 × 3, uint8, zoom 22 |
| Duplicate tiles | 0 |
| Tiles with >20% no-data | 0 |
| Geometry types | 3,790 Polygon, 285 MultiPolygon; no points |
| Invalid geometries | 0 |
| Mask/label disagreement | 0 tiles with features but an empty mask |
| Mask values | 0/255 (not 0/1); one tile fully 255 |
| Polygon area percentiles (5/25/50/75/95) | 0.00 / 0.16 / 0.64 / 2.09 / 9.13 m² |
| Small polygons | 1,831 of 4,075 (45%) under 0.5 m² |
| Image colour | Mean about 145 on all three channels, std about 11 (low contrast) |
| Validation/test tiles touching a train tile | 0 |
| Distance to nearest train tile | Minimum 2 tiles (about 19 m), median 10–11 tiles |

### Visual check of the split

An overlay of labels and splits on the full drone image shows:

- Validation (top-right corner) has little labelled area.
- Test (bottom-right corner) is almost fully labelled.
- In parts of the train area, seagrass is labelled as whole filled blocks.
- In the validation area, labels are small, fine patches, and some dark patches that look like seagrass are unlabelled.
- Several areas are missing (black), consistent with tasks that were not validated.
- The train area shows many bright specks (likely sun glint) that the validation area lacks.

### Limitations stated on the dataset card

- Imagery and mapping dates can differ.
- Some features may be missing or misdrawn.
- Imagery varies by URL.
- Validation and test come from the same photo as train.

## 5. Fit with the fAIr contract

| fAIr requirement | Status |
|---|---|
| RGB input, uint8 normalised in `preprocess` | ✅ 3-band uint8 |
| Output: GeoJSON polygons | ✅ Polygon labels; masks can be vectorised in `postprocess` |
| Task `semantic-segmentation` (recommended by HOT on 9 Nov 2026) | ✅ Binary seagrass mask |
| Keywords | ✅ `seagrass` + `polygon` |
| Tile naming `OAM-{x}-{y}-{z}` | ✅ |
| Chip size 256 × 256 | ⚠️ Tiles are 512 px; resize in `preprocess` or use the 256 px guru version |
| Imagery around 30 cm GSD (zoom 18–19) | ⚠️ About 1.85 cm/px (zoom 22); declare the working range in `fair:preview.zoom` |
| Spatial split documented in `fair:split_spec` | ⚠️ The default split is spatial but unbalanced; re-split required |
| Model licence from the declarable list | ⚠️ Labels are ODbL; needs HOT's answer |

## 6. Issues and recommendations

| # | Issue | Recommendation | Ticket |
|---|---|---|---|
| 1 | Test is 100% project 55908; validation is 93% project 55909 | Build our own spatial split per project so every split contains all four projects | SG-3 |
| 2 | 48% of validation tiles are empty against 3% in train | The per-project split balances empty tiles; report empty-tile share per split in `split_info` | SG-3 |
| 3 | Some validation/test tiles are only 2 tiles (about 19 m) from train | Use a buffer of at least 3 tiles and report the minimum distance after splitting | SG-3 |
| 4 | Labelling style differs: filled blocks in parts of train, fine patches and likely missing labels in validation | Ask HOT whether the blocks are intended and whether validation is under-labelled; consider down-weighting fully filled tiles; report metrics per project | SG-1 (question), SG-3, SG-4 |
| 5 | Project 55909 has 46% empty tiles and 18% seagrass | Inspect a sample of empty 55909 tiles by eye: true absence or unmapped seagrass? | SG-3 |
| 6 | Masks are 0/255 | Convert to 0/1 (`mask > 0`) in data loading | SG-3 |
| 7 | Two image versions (`image`, `image_processed`) | Pick one; if `image_processed` is used, apply the same enhancement inside `preprocess()` to avoid train/serve skew | SG-3 |
| 8 | Low-contrast imagery that differs by project | Use colour and contrast augmentation during training | SG-4 |
| 9 | Tiles are 512 px; fAIr chips are 256 px | Resize in `preprocess`, crop to zoom-23 tiles, or train on `fAIr-guru-td-seagrass` | SG-2, SG-3 |
| 10 | Drone scale (zoom 22) vs fAIr's usual zoom 18–19 | Confirm the target zoom with HOT; declare it in `fair:preview.zoom` | SG-3, packaging |
| 11 | 45% of polygons are under 0.5 m² | Keep them at drone scale; they will vanish if downsampled towards 30 cm, so factor this into the zoom decision | SG-3 |
| 12 | One country, one drone image | State as a limitation in the README; test on an external dataset (SG-2) | SG-2, packaging |
| 13 | Labels are ODbL | Confirm the model licence with HOT before packaging | Packaging |

## 7. Open questions for the lead and HOT

These must be answered before the data preparation decisions in SG-3.

| Question | Why it matters | Affects |
|---|---|---|
| **Licence:** may the model be declared `ODbL-1.0`, or must it use one of AGPL-3.0, MIT, Apache-2.0, BSD-3-Clause? | Labels are ODbL share-alike; the brief and charter list four licences | SG-2, packaging |
| **Task category:** is Seagrass a new model category or part of LULC? | It is not in the charter; the 9 Nov onboarding call named it the fourth model | Scope, keywords |
| **Original split design:** was putting test in 55908 and validation in 55909 intended? | Validation and test each cover one project, and validation is half empty | SG-3, SG-4 |
| **Target zoom for inference:** drone imagery (zoom 22–23) or standard OAM imagery (zoom 18–19)? | Decides whether tiles are downsampled and which external data helps | SG-3, SG-4, `fair:preview.zoom` |

Related questions:

- Are the filled blocks in the train area intended, and is the validation area under-labelled?
- Should we train on `vhr-seagrass-segmentation` or `fAIr-guru-td-seagrass`?
- Should we use `image` or `image_processed`?

## 8. How to reproduce

```bash
pip install datasets pillow numpy shapely pandas
python scripts/explore_seagrass.py --limit 300      # 300 random tiles per split (seed 42)
python scripts/explore_seagrass.py                  # full dataset
python scripts/explore_seagrass.py --dataset hotosm/fAIr-guru-td-seagrass --limit 300
```

The script prints the report and writes `seagrass_tile_stats.csv` with one row per tile.
