# Data preparation, splitting, preprocessing and postprocessing

This folder covers how the seagrass data becomes something you can train on, and what happens to a chip before and
after the model. It has the scripts that build the datasets and the records of the split the experiments use.

```text
OAM drone imagery + OSM seagrass polygons
  │  (1) fAIr layout: georeferenced 256 px zoom-24 GeoTIFF chips + labels.geojson
  ▼
pooled chips ──(2) split_blocks.py──▶ fair_v2/  (train / validation / test, block-spatial with a buffer ring)
                                        │
                                        ├─(3) mosaic_zoom.py 23──▶ fair_v2_z23/  (1.84 cm per pixel)
                                        └─(3) mosaic_zoom.py 22──▶ fair_v2_z22/  (3.68 cm per pixel)
                                        │
                             (4) check_dataset.py on each
                                        ▼
  training / serving:  (5) preprocess ─▶ model ─▶ (6) postprocess ─▶ GeoJSON polygons
```

## What is in this folder

| File | What it does |
|---|---|
| `split_blocks.py` | Makes the train / validation / test split (or reproduces a saved one) and writes it in the fAIr layout |
| `mosaic_zoom.py` | Builds zoom-23 or zoom-22 datasets from the zoom-24 one |
| `check_dataset.py` | Checks a dataset: names, zoom, size, georeference, split leakage, labels |
| `prepare_seagrassmapper.py` | Turns SeagrassMapper (drone part) into a fAIr-layout pretraining set at the fAIr resolution (section 7) |
| `check_massimal_alignment.py` | Checks that the MASSIMAL masks line up with the radiance-cube bands (option B), per image (section 8) |
| `prepare_massimal.py` | Turns MASSIMAL (radiance cubes + COCO masks) into a fAIr-layout pretraining set: option B, per-chip normalised, 255 = not annotated (section 8) |
| `fair_v2/splits.json` | The split the experiments use: every z24 chip name → `train` / `validation` / `test` / `buffer` |
| `fair_v2/manifest.json` | How that split was made and its counts per split and per project |
| `fair_v2/split_map.png` | Map of the split (made before project 55909 was removed, see below) |
| `fair_v2/manifest_z22.json`, `manifest_z23.json` | Counts of the z22 and z23 datasets |
| `split_map.py`, `fair_v2/split_map_z24.png`, `split_map_z23.png`, `split_map_z22.png` | Map of the split at each zoom (current data, 55909 removed) |
| `../experiments/notebooks/train_z23_{upernet,unet,convnextv2}.ipynb` | Colab notebooks that train on `fair_v2_z23` with `model_gsd_m = 0.0184` |
| `../experiments/notebooks/pretrain_massimal_finetune_z23.ipynb` | Colab notebook: pretrain on the MASSIMAL set, fine-tune on `fair_v2_z23`, score against fAIr-only (Task 2) |

The data itself (about 0.1–1 GB per dataset) is **not in git**. Keep it under `data/` (git-ignored) or share it
outside the repo. Run the scripts with the Python that has `numpy`, `Pillow` and
`opencv-python(-headless)`. `check_dataset.py` only needs Pillow.

---

## Start here: the zoom-23 and zoom-22 splits

**In one sentence:** the z23 and z22 splits are not made again from scratch. Each z23/z22 chip **inherits the split
of the z24 chips it is built from**, and at z22 a buffer ring is redrawn so that no two splits touch.

### How a z23 / z22 chip gets its split

```text
zoom 24 (fair_v2)             zoom 23                         zoom 22
one chip = 2.4 m              one chip = 2 x 2 z24 chips      one chip = 4 x 4 z24 chips
                              = 4.7 m                         = 9.4 m

parent tile:                  (x >> 1, y >> 1)                (x >> 2, y >> 2)
split of the parent:          the split of its children       the split of its children
```

1. **Start from the z24 split** (`fair_v2`, section 2). It is made of whole **16 × 16-tile blocks** (38 m). Because
   16 is divisible by 2 and by 4, every z23 tile (2 × 2) and every z22 tile (4 × 4) falls inside **one** block. So
   all the children of a parent tile are in the **same split**, and the parent takes that split. This was checked:
   0 parents mix splits at either zoom. If one ever did, `mosaic_zoom.py` stops with an error.
2. **Buffer between splits.** At z24, a ring of 2 tiles (4.7 m) between splits was dropped, so no train chip touches
   a validation or test chip.
   - **z23:** 2 z24 tiles = 1 z23 tile, so the ring survives as a full 1-tile gap. Nothing more to do: **0 chips
     dropped, 0 touching pairs.**
   - **z22:** 2 z24 tiles = half a z22 tile, so the gap disappears. Without a fix, **485 pairs** of z22 chips of
     different splits would touch: the model could see one half of a meadow in train and the other half in test. So
     `mosaic_zoom.py` redraws a **1-tile buffer ring at z22**: a z22 tile that touches (8 neighbours) a tile of
     another split is dropped. Validation keeps its tiles first, then test, and train gives way. **212 z22 tiles
     dropped** (198 train, 14 test, 0 validation), **0 touching pairs** after.
3. **Labels** are the same polygons as at z24, copied per split. They are lon/lat, so they fit any zoom; the mask is
   drawn per chip at training time.
4. **Missing children** (tiles in the z24 buffer ring or at project edges) are filled with black. At z23 there are
   none. At z22, 177 of 720 chips are partly black; `--complete-only` keeps only full chips instead.

### Result

| | z24 (`fair_v2`) | z23 (`fair_v2_z23`) | z22 (`fair_v2_z22`) | z22 `--complete-only` |
|---|---|---|---|---|
| ground per chip | 2.4 m | 4.7 m | 9.4 m | 9.4 m |
| pixel size (`model_gsd_m`) | 0.0092 | 0.0184 | 0.0368 | 0.0368 |
| train | 8,868 | 2,217 | 509 | 405 |
| validation | 1,452 | 363 | 109 | 73 |
| test | 1,636 | 409 | 102 | 89 |
| dropped for the buffer | 1,336 (z24 ring) | 0 | 212 | 0 |
| chips partly black | 0 | 0 | 177 | 0 |
| touching pairs between splits | 0 | 0 | 0 | 0 |

At z23 the counts are exactly the z24 counts ÷ 4, so the split shares (74% / 12% / 14% of chips) and the per-project
balance of z24 carry over unchanged. At z22, the buffer takes mostly train tiles, so validation and test
are a larger share (71% / 15% / 14%).

| z24 | z23 | z22 |
|---|---|---|
| ![z24](fair_v2/split_map_z24.png) | ![z23](fair_v2/split_map_z23.png) | ![z22](fair_v2/split_map_z22.png) |

Blue = train, orange = validation, green = test, white = no chip (outside the flights, or dropped as buffer).

### Rebuild and check

```bash
python data_prep/mosaic_zoom.py fair_v2 fair_v2_z23 23
python data_prep/mosaic_zoom.py fair_v2 fair_v2_z22 22          # z22 buffer ring is on by default
python data_prep/check_dataset.py fair_v2_z23                   # must print OK (touching pairs 0)
python data_prep/check_dataset.py fair_v2_z22
python data_prep/split_map.py fair_v2_z22 split_map_z22.png --cell 8
```

**Train and serve with the matching `model_gsd_m`** (0.0184 for z23, 0.0368 for z22, see section 5). With the
default 0.0092 the chips are upscaled back to z24 and the coarser zoom does nothing.

**Compare models only on the same split.** A z23 model is scored on `fair_v2_z23/test` and a z22 model on
`fair_v2_z22/test`. These are the same ground as z24 test (z22 slightly less, after the buffer), so the scores are
comparable across zooms, as long as nobody re-splits.

---

## 1. Source data and the fAIr layout

- **Imagery:** OpenAerialMap drone orthomosaics of shallow water in Timor-Leste, cut into Web-Mercator XYZ tiles at
  **zoom 24**. That is 256 × 256 px RGB, about **0.92 cm per pixel** at 8.5° S.
- **Labels:** seagrass polygons from OSM (`seamark:type=seagrass`), in lon/lat (EPSG:4326).
- **Projects:** four drone flights (fAIr projects 55908, 55909, 55910, 55911).
- **Layout** (what fAIr and `ss_hot` read):

```text
<dataset>/
  train/chips/OAM-<x>-<y>-<z>.tif         georeferenced GeoTIFF, EPSG:3857, deflate, 3 bands uint8
  train/labels/labels.geojson             seagrass polygons touching a train chip
  validation/...   test/...
  splits.json  manifest.json
```

The chip name is the XYZ tile (`x`, `y`, `zoom`). The code reads the ground resolution from it
(`ss_hot.tiles.chip_scale`), so **don't rename chips**.

Masks are **not stored**. At training time `ss_hot.dataset` draws each chip's polygons into a `uint8` mask
(0 = background, 1 = seagrass) at the chip's own size. A mask redrawn this way agrees with the old PNG masks on about
99.6% of pixels; the differences are on polygon edges (`manifest.json → mask_check`).

## 2. Splitting (`split_blocks.py`)

Neighbouring chips show the same meadow cut at the chip border, so a random chip split leaks: the model has seen the
other half of a test meadow. The split is therefore **spatial**:

1. **Per project.** Each flight gets about 10% validation and 10% test of its own tiles, so every project is
   represented in every split.
2. **Square blocks.** The project's tiles are grouped into blocks of **16 × 16 tiles** (about 38 m on the ground).
   Whole blocks are shuffled with a seed and given to validation, then test, then train.
3. **Buffer ring.** A train tile within **2 tiles** (about 4.7 m) of a validation or test tile, and a test tile within
   2 tiles of a validation tile, becomes `buffer` and is **dropped**. Result: **0 touching pairs** between splits.
4. **Seed choice** (original run): 200 seeds were tried and **seed 55** kept, because its held-out seagrass shares
   were closest to each project's own share.
5. **Project 55909 removed.** Its labels were under-mapped (large uniform areas labelled empty that look like the
   meadow next to them), so it was dropped from every split: 4,396 tiles (3,040 train / 392 validation / 620 test /
   344 buffer). `split_map.png` was not redrawn after that.

Result (`fair_v2`, zoom 24):

| Split | Chips | Label features | 55908 | 55910 | 55911 |
|---|---|---|---|---|---|
| train | 8,868 | 9,325 | 3,112 | 2,880 | 2,876 |
| validation | 1,452 | 1,950 | 436 | 436 | 580 |
| test | 1,636 | 2,156 | 508 | 616 | 512 |
| buffer (dropped) | 1,336 | | 368 | 444 | 524 |

Seagrass share of the train tiles: 55908 47%, 55910 63%, 55911 72%. The held-out splits are within 0.05 of each
project's share.

**Note on test:** validation and test are other ground from the **same flights** as train. Test scores measure
unseen ground, not unseen imagery.

### Commands

The pool is every chip (buffer included) and the labels, for example the original `fair/` dataset:

```bash
# reproduce the exact split the experiments use
python data_prep/split_blocks.py --chips <pool>/chips --labels <pool>/labels.geojson \
    --out fair_v2 --apply data_prep/fair_v2/splits.json --link

# make a new split (same method); projects.json maps chip stem -> project id
python data_prep/split_blocks.py --chips <pool>/chips --labels <pool>/labels.geojson \
    --out fair_v3 --projects projects.json --drop-projects 55909 --seed 55 \
    --block-tiles 16 --buffer-tiles 2 --val-share 0.1 --test-share 0.1
```

- `--link` hard-links chips instead of copying them (same disk only).
- The chip names don't contain the project, and the three flights touch, so they can't be told apart by position.
  Without `--projects`, all tiles are treated as one project.
- Labels: every feature whose bounding box overlaps a chip of the split goes to that split's `labels.geojson`.
  Features are not clipped. Reproducing `fair_v2` this way gives exactly the same chips in every split. The label
  counts are the same for validation and test, and train has 1 more feature (9,326 vs 9,325): its bounding box only
  grazes a train chip. That feature has no effect on the masks.
- A new split will not match `splits.json` tile for tile (different shuffle). Use `--apply` when results must be
  comparable with the experiments.

## 3. Zoom 23 and zoom 22 datasets (`mosaic_zoom.py`)

fAIr can serve a coarser zoom than 24, and a coarser tile shows more seabed context (2.4 m wide at z24, 4.7 m at z23,
9.4 m at z22). To train at those zooms, the z24 chips are mosaicked:

1. Each **parent tile** at the target zoom collects its z24 children: **2 × 2 for z23**, **4 × 4 for z22**
   (`parent = (x >> k, y >> k)` with `k = 24 − zoom`).
2. The children are pasted into one 512 or 1024 px image. **Missing children are filled with black**; these are
   tiles at project edges or in the dropped buffer ring.
3. The image is resized to **256 × 256 with `cv2.INTER_AREA`** (pixel averaging, no aliasing). The output is a true
   z23 or z22 tile.
4. The output is written as a GeoTIFF with the georeference of the parent tile (EPSG:3857, same GeoKeys and
   compression as the source). It is named `OAM-<px>-<py>-<zoom>.tif`.
5. **Splits:** z24 splits are whole 16-tile blocks, so a parent never mixes splits and takes its children's split.
6. **Buffer ring again (on by default).** The z24 buffer is 2 tiles, which is only half a z22 tile. Without a new
   ring, 485 pairs of z22 chips from different splits would touch. So a parent next to a parent of another split is
   dropped, in the order validation > test > train (train gives way first). At z23 nothing needs dropping.
7. **Labels:** each split's `labels.geojson` is copied unchanged. The polygons are in lon/lat, so they fit any zoom.

```bash
python data_prep/mosaic_zoom.py fair_v2 fair_v2_z23 23
python data_prep/mosaic_zoom.py fair_v2 fair_v2_z22 22            # buffer ring on (default)
python data_prep/mosaic_zoom.py fair_v2 fair_v2_z22 22 --complete-only   # no black-filled chips
```

| Dataset | Pixel size | Train | Validation | Test | Notes |
|---|---|---|---|---|---|
| `fair_v2` (z24) | 0.92 cm | 8,868 | 1,452 | 1,636 | |
| `fair_v2_z23` | 1.84 cm | 2,217 | 363 | 409 | every chip complete, 0 dropped |
| `fair_v2_z22` | 3.68 cm | 509 | 109 | 102 | 212 dropped by the buffer ring; 177 of the 720 chips partly black |
| `fair_v2_z22 --complete-only` | 3.68 cm | 405 | 73 | 89 | no black fill; no buffer drop needed |

Black-filled areas have an all-zero mask, so they count as easy background: they slightly raise background
accuracy. Use `--complete-only` if that matters more than the extra chips.

## 4. Checking a dataset (`check_dataset.py`)

```bash
python data_prep/check_dataset.py fair_v2_z22
```

It checks that all chips share one zoom, and that chips are 256 × 256 RGB. On a sample of chips, it checks that the
GeoTIFF origin and pixel size match the tile in the name. It also checks that no chip is in two splits, that no chip
touches a chip of another split, and that every split has labels. It prints `OK` or each problem, and exits with
code 1 on failure. All three datasets above pass.

## 5. Preprocessing (chip → model input), `src/ss_hot/preprocess.py`

The same steps run at training, evaluation and serving:

1. **Read** bands 1–3 as uint8 RGB, plus the chip's affine transform and CRS (`read_chip`).
2. **Scale** (`tiles.chip_scale`): the ground pixel size is computed from the zoom and the tile row (the latitude),
   then compared with **`model_gsd_m`**, the pixel size the model was trained at.
   - within 2% → used as it is (scale 1, no resampling)
   - coarser → upscaled once, bilinear (`scale_rgb`)
   - more than ×5 → refused (`MAX_SCALE`)
3. **To [0, 1] float32**, channels first.
4. **Windows** (`to_windows`): mirror-padded to whole 256 px windows. A 256 px chip at the model resolution is exactly
   one window.
5. **Normalisation** (ImageNet mean/std) is **inside the ONNX graph**, not in Python.

**`model_gsd_m` must match the training data, in training and in serving:**

| Trained on | `model_gsd_m` | A z24 chip at serving | A z22 chip at serving |
|---|---|---|---|
| z24 (`fair_v2`) | `0.0092` (default) | as it is | upscaled ×4 |
| z23 (`fair_v2_z23`) | `0.0184` | **downscaled ×2** | upscaled ×2 |
| z22 (`fair_v2_z22`) | `0.0368` | **downscaled ×4** | as it is |

If you train on z23/z22 but leave the default `0.0092`, every chip is upscaled back to z24 resolution and the coarser
data does nothing. The z23 notebooks (`train_z23_*.ipynb`) set `MODEL_GSD_M = 0.0184` and assert that every chip has
scale 1.0. Do the same with `0.0368` for z22.

**Training-only augmentation** (`src/ss_hot/augment.py`, `TrainParams`): random quarter turns and mirrors;
brightness/contrast/gamma ±0.2; zoom-in jitter up to 1.25; histogram matching to another chip (p = 0.3); CutMix
(p = 0.5); down-and-up resample up to ×5 (p = 0.3); blur or JPEG round trip (p = 0.3). No hue/saturation changes.
Validation and test chips are never augmented.

**Labels at training and scoring** (`dataset.py`, `train.py`, `evaluate.py`): masks are 0 = background and 1 = seagrass.
A labels GeoJSON may also hold `"label": "ignore"` polygons, drawn as **255 = not annotated**. They are left out of the
loss (cross-entropy and Dice) and of the precision / recall / IoU counts. fAIr labels have none, so fAIr training and
scoring are unchanged; the sparsely annotated MASSIMAL pretraining set needs them (section 8).

**Pretraining data goes through the same steps.** The MASSIMAL set is normalised when it is prepared (section 8), so
nothing here changes for pretraining, fine-tuning or serving.

## 6. Postprocessing (probability → polygons), `src/ss_hot/decode.py`, `postprocess.py`

The ONNX graph returns a seagrass probability per pixel (sigmoid already applied). Windows are stitched back into one
map per chip (`stitch_windows`), and then the following runs:

| Step | Parameter (ground units) | Default | z24 px | z23 px | z22 px |
|---|---|---|---|---|---|
| threshold | `threshold` | 0.5 (use the validation best-F1 value, 0.4 so far) | | | |
| opening: removes specks and thin bridges | `open_m` | 0.03 m | 3 | 2 | 1 |
| closing: fills small gaps | `close_m` | 0.06 m | 7 | 3 | 2 |
| trace pixel edges into polygons (4-connectivity) | | | | | |
| drop small polygons | `min_area_m2` | 0.25 m² | 2,954 | 738 | 185 |
| fill small holes | `fill_holes_m2` | 0.25 m² | 2,954 | 738 | 185 |
| Douglas-Peucker simplify | `simplify_m` | 0.06 m | 6.5 | 3.3 | 1.6 |

Sizes are in metres and converted to model pixels with `model_gsd_m`, so they adapt to the zoom automatically. At
z22, opening and simplify become 1–2 px, so re-tune them on z22 validation results if small patches look noisy.

Then `georef.py` maps the polygons from model pixels → chip pixels (undoes the resize) → EPSG:4326 using the chip's
transform. `postprocess.py` orients the rings the GeoJSON way and writes one `FeatureCollection` with, per feature:
`confidence` (mean probability inside the polygon), `class_id`, `class_name` = `seagrass`, geodesic `area_m2` and
`source` (the chip). Polygons are traced per chip, so a meadow crossing a chip border comes back as two polygons.

Pick the threshold on **validation** (`scripts/evaluate.py` sweeps 0.1–0.9), then apply the same value to test.
Don't tune on test.

**Pretraining changes only the weights.** A model pretrained on MASSIMAL or SeagrassMapper and fine-tuned on fAIr is
exported, served and postprocessed exactly like a fAIr-only model, with the same `model_gsd_m` (`0.0184` at z23). Pick
its threshold on fAIr validation as above.

## 7. SeagrassMapper pretraining set (`prepare_seagrassmapper.py`)

The plan is to pretrain on [SeagrassMapper](https://huggingface.co/datasets/CoastalEcology/SeagrassMapper) and then fine-tune on `fair_v2_z23`. The datasets are not mixed; the reasons are in `experiments/seagrassmapper_comparison/README.md`. This script writes SeagrassMapper in the **fAIr layout, already at the fAIr resolution**, so `ss_hot` trains on it with no code change and `chip_scale` is 1.0.

What it does:
1. **Keeps the drone chips only.** These are `source_data/images/{train,val}`, 3,367 chips at about 3 cm/px. It drops `source_data/test` (a byte copy of the aerial Horsens set) and the aerial sites, which don't overlap with fAIr at all.
2. **Binarises masks** with `mask > 0` (1,040 of them are 16-bit) and drops byte-identical images (none were found).
3. **Re-splits train and validation by parent group, per site**, holding out 15% of each site:
   - The `<name>_<1-4>` quarters of one image stay together. The original split had 40 of its 58 val parents leaking into train.
   - Other files are grouped in blocks of 10 consecutive numbers, as a precaution.
   - Result: 603 groups, 0 of them in both splits.
4. **Resamples to the fAIr resolution and tiles.** At z23, each chip goes from 3 cm to 1.8455 cm (×1.63, 512 → 832 px) and is cut into 3 × 3 tiles of 256 px. Each tile covers 4.7 m, like a fAIr z23 chip. Images use linear resampling and masks nearest neighbour.
5. **Writes** GeoTIFF chips, `labels.geojson` polygons (`seamark:type=seagrass`), `tiles.csv` (tile → source file, site, group, window) and `manifest.json`.

**The georeference is synthetic.** SeagrassMapper has none, so each tile gets a made-up `OAM-x-y-z` address:
- **Same tile row (latitude) as the fAIr data,** so the resolution read from the name is the fAIr one.
- **Far from the fAIr area,** at 135° W.
- **One empty tile between source chips,** to keep them apart.

It is not a real location; `tiles.csv` maps every tile back to its source.

**Colour is not changed.** Harmonise it at training time with the `photometric` and `histogram_prob` augmentations, so the stored data stays the real imagery and no fAIr image is used in pretraining.

Result (z23, default options; `manifest.json` has the per-site counts):

| Split | Source chips | Tiles | Empty tiles | Seagrass share | Label features |
|---|---|---|---|---|---|
| train | 2,833 | 25,497 | 15,967 (63%) | 25.9% | 11,176 |
| validation | 534 | 4,806 | 2,961 (62%) | 29.6% | 2,051 |

Checks:
- **Masks:** the labels redrawn on 200 random tiles match the mask exactly (`mask_check` 1.0).
- **Loading:** `ss_hot.dataset.scale_pair` loads the tiles at `model_gsd_m = 0.0184` with `chip_scale` 1.0, and the mask share equals `tiles.csv`.

The output is about 3.5 GB, and the run takes about 5 minutes.

```bash
python data_prep/prepare_seagrassmapper.py <SeagrassMapper_dir> SeagrassMapper_prepared_z23
# options: --zoom 22|23|24   --drop-sites south ns_south   --empty-keep 0.3   --val-share 0.15   --seed 55
```

- **`--drop-sites south ns_south`:** removes the two undocumented groups, which are the furthest from fAIr in colour.
- **`--empty-keep 0.3`:** keeps 30% of the empty train tiles, if 63% empty is too much background.

Then pretrain with `model_gsd_m = 0.0184` and fine-tune on `fair_v2_z23` with the same value.

## 8. MASSIMAL pretraining set (`prepare_massimal.py`)

Task 2 pretrains on [MASSIMAL](https://doi.org/10.11582/2025.00041) and fine-tunes and evaluates on `fair_v2_z23`.
Task 1 (`experiments/massimal_comparison/README.md`) decided how MASSIMAL can be used: for z23 pretraining only, as
**option B** (true colour from the radiance cubes at fixed bands), **normalised per chip**. Option A (the annotation
RGB images) is not used: each image has its own colour stretch.

What it does, per annotated image of the seagrass surveys (Olbergholmen 2021 and 2023, Sandsund 2021, Juvika 2022):
1. **Colour:** the cube bands nearest 640 / 550 / 460 nm, as 16-bit radiance.
2. **Labels:** 1 = seagrass (`Zostera marina` / `Seagrass`), 0 = another annotated class, **255 = not annotated** or
   no data. Annotators drew only part of each image (about half of each kept tile is annotated), so the rest must
   not count as background (section 5). The generic **`Algae` class is also 255**: in the MASSIMAL colour masks it
   shares the seagrass colour and it is vaguer than the named algae classes (brown, green, red, rockweed), so it is
   not trusted as a "not seagrass" example. All other classes (sand, rockweed, turf, mussels, deep water, ...) stay 0:
   they are the negatives the model needs, and rockweed and algae are the ones that are hard to tell from seagrass.
3. **Resolution:** each image goes from its own pixel size (3.4–5 cm, from the cube `map info`; x and y apart, Juvika's are not square) to 1.8455 cm, then
   is cut into 256 px tiles (4.7 m, like a fAIr z23 chip). A tile is kept if ≥ 50% of it has data and ≥ 5% is
   annotated.
4. **Per-chip normalisation:** each channel is standardised over the chip's valid pixels, then given the mean and
   standard deviation of a random fAIr train chip. This is done once, here; fine-tuning, ONNX export, serving and
   postprocessing are unchanged. Side effect: a chip that is all seagrass gets the same average brightness as any
   fAIr chip, so the model has to learn seagrass from texture and local contrast, not from absolute colour. That is
   the intent, because the absolute colours of MASSIMAL and fAIr don't match (Task 1).
5. **Split by source image** within each survey, about 15% of each survey's annotated pixels to validation; no image
   has tiles in both splits.
6. **Writes** the fAIr layout: chips, `labels.geojson` (seagrass polygons plus `"label": "ignore"` polygons),
   `tiles.csv` (tile → survey, image, window, shares) and `manifest.json`. The georeference is **synthetic**, as in
   section 7: tile addresses on the fAIr z23 row so `chip_scale` is 1.0, not real locations.

Result (z23, default options, all four surveys, `Algae` ignored):

| Split | Images | Tiles | Tiles with seagrass | Seagrass px | Annotated px |
|---|---|---|---|---|---|
| train | 33 | 1,193 | 509 | 18.9 M | 42.8 M |
| validation | 16 | 376 | 105 | 3.0 M | 9.2 M |

Per survey (train / validation seagrass px): OLB21 4.4 M / 1.5 M, OLB23 11.4 M / 1.1 M, JUV22 2.4 M / 0.11 M,
SAN21 0.76 M / 0.29 M. Juvika has only 3 images, so its validation share is one image with little seagrass.
This is small next to SeagrassMapper (section 7), which is why it is pretraining only. Ignoring `Algae` changes only
Olbergholmen (its "other" share falls from 14.5% to 12.9% in 2023, 11.1% to 11.0% in 2021) and no seagrass pixel.

Checks:
- **Alignment:** `check_massimal_alignment.py` compares each mask's source RGB with the cube bands (size, gradient
  and smoothed-brightness shift). All 49 images match in size and pass. The gradient shift is 0 for 46 images and
  1 px for 2. For one glint-covered image (OLB23 `hsi_011`) the gradient test is unreliable (score < 0), but its
  smoothed-brightness shift is within 4 px.
- **Masks:** labels redrawn through `ss_hot.dataset.LabelSource` on 142 random tiles equal the tile masks (1.0).
- **By eye:** chips have fAIr-like brightness and contrast, and the seagrass polygons fall on the meadows. Dotted
  lines of no-data pixels from the georeferencing grid are 255, so they are ignored.

The output is about 270 MB (180 MB zipped).

```bash
# 1. masks (1 / 0 / 255) from the COCO annotations
python -I experiments/massimal_comparison/build_massimal_seagrass_masks.py <massimal_hsi_annotations> <massimal_seagrass_masks> --ignore-class Algae
# 2. masks line up with the cube bands?
python -I data_prep/check_massimal_alignment.py <massimal_hsi> <massimal_hsi_annotations> <massimal_seagrass_masks> align.csv
# 3. the pretraining set (needs fair_v2_z23 for the per-chip target statistics)
python -I data_prep/prepare_massimal.py <massimal_hsi> <massimal_seagrass_masks> fair_v2_z23 MASSIMAL_prepared_z23
# options: --surveys OLB21 OLB23 JUV22 SAN21   --target sample|median   --val-share 0.15   --seed 55   --band-cache DIR
# 4. for Colab: zip with the top folder MASSIMAL_prepared_z23/ and put it in MyDrive/fairr
```

`<massimal_hsi>` holds the cubes as downloaded (`<region>/<site>/aerial/hsi/<date>/<flight>/processed/1a_radiance/`).
`--band-cache` keeps the three bands of each cube as `.npy`, so a rerun takes minutes instead of reading the cubes again (tens of GB).

Then run `experiments/notebooks/pretrain_massimal_finetune_z23.ipynb`: pretrain on this set, fine-tune on
`fair_v2_z23` (`model_gsd_m = 0.0184` in both stages), pick the threshold on fAIr validation, score on fAIr test, and
compare with the ImageNet-only arm.

## Quick recipe

```bash
python data_prep/check_dataset.py fair_v2                    # z24 split as used by the experiments
python data_prep/mosaic_zoom.py fair_v2 fair_v2_z23 23 && python data_prep/check_dataset.py fair_v2_z23
python data_prep/mosaic_zoom.py fair_v2 fair_v2_z22 22 && python data_prep/check_dataset.py fair_v2_z22
# train with model_gsd_m = 0.0092 / 0.0184 / 0.0368 to match, evaluate on validation, set threshold, then test
```
