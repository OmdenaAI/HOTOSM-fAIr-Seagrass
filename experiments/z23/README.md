# Seagrass architecture comparison at zoom 23

The same comparison as `experiments/README.md`, but trained at **zoom 23** (about 1.84 cm per pixel) instead of
zoom 24, because zoom-24 imagery will not be available for new areas.

**Result: UPerNet + ConvNeXt V2-Tiny is best on both validation and test, but by a small margin** (within run-to-run
variation for a single seed). Zoom 23 scores the same as or slightly better than the earlier zoom-24 runs.

## What is in this folder

| Path | Contents |
|---|---|
| `fair_v2_z23/` | The zoom-23 dataset itself: `train/`, `validation/`, `test/` (each `chips/OAM-x-y-23.tif` + `labels/labels.geojson`) and `manifest.json` |
| `mosaic_zoom.py` | Builds the zoom-23 dataset from the zoom-24 `fair_v2` chips (2 x 2 children stitched, area-averaged to 256 px) |
| `notebooks/train_z23_upernet.ipynb` | Trains UPerNet + ConvNeXt-Tiny, exports ONNX, scores it |
| `notebooks/train_z23_unet.ipynb` | Trains U-Net + ConvNeXt-Tiny, exports ONNX, scores it |
| `notebooks/train_z23_convnextv2.ipynb` | Trains UPerNet + ConvNeXt V2-Tiny, exports ONNX, scores it |
| `<model>/history.json` | Loss, validation IoU and F1 per epoch, and the best epoch |
| `<model>/scores.json` | Chosen threshold, and precision, recall, F1 and IoU for every threshold from 0.1 to 0.9 on validation and test |
| `comparison.json` | The chosen-threshold scores of all three models |

The trained weights (`.pt`, `.onnx`, about 130–150 MB each) are not in git; they are in the team Google Drive
(`fairr/z23_run/<model>/`).

## Data: zoom 23

`fair_v2` without project 55909, with the same spatial split as the zoom-24 runs. Each zoom-23 chip is built from its
2 x 2 zoom-24 children, so split membership is unchanged and no chip mixes splits. Missing children (edge and buffer
tiles) are filled with black.

| Split | Chips |
|---|---|
| train | 2,217 |
| validation | 363 |
| test | 409 |

The model runs at `model_gsd_m = 0.0184` (40,075,017 m x cos(8.5°) / 2^23 / 256 ≈ 0.01845 m), so every chip gets
scale 1.0 and is used as it is. **Serving must use the same `model_gsd_m = 0.0184`.**

## The three models

| Model | Decoder | Encoder weights |
|---|---|---|
| UPerNet | UPerNet | `convnext_tiny.fb_in22k_ft_in1k` |
| U-Net | U-Net (smp-style decoder) | `convnext_tiny.fb_in22k_ft_in1k` |
| ConvNeXt V2 | UPerNet | `convnextv2_tiny.fcmae_ft_in22k_in1k` |

Same for all runs: the `ss_hot` training loop, augmentation, BCE + Dice loss, whole network trained
(`freeze_encoder=False`), batch 16, 140 warmup steps (about one epoch), up to 40 epochs, early stop after 8 epochs
without a better validation IoU. Colab, Tesla T4.

## Results

The threshold is chosen on validation, then applied to test. Pixel-level scores, all chips together.

| Model | Threshold | Val F1 | Val IoU | Test Precision | Test Recall | Test F1 | Test IoU |
|---|---|---|---|---|---|---|---|
| **ConvNeXt V2** | 0.3 | **0.847** | **0.734** | 0.792 | 0.932 | **0.856** | **0.748** |
| U-Net | 0.4 | 0.842 | 0.728 | 0.790 | 0.929 | 0.854 | 0.746 |
| UPerNet | 0.4 | 0.836 | 0.719 | 0.771 | 0.949 | 0.851 | 0.740 |

Zoom-24 runs for reference (`experiments/README.md`): UPerNet test IoU 0.732, U-Net 0.722.

| Model | Best epoch | Epochs run |
|---|---|---|
| ConvNeXt V2 | 18 | 26 |
| U-Net | 22 | 30 |
| UPerNet | 21 | 29 |

ONNX export matches torch for all three (largest difference 1.4e-06 or less).

## Findings

- **Zoom 23 loses nothing** compared with zoom 24 (test IoU 0.740–0.748 vs 0.722–0.732), with 4x fewer, larger-context
  chips and faster epochs.
- **The three models are within 0.008 test IoU.** Validation IoU moves 0.01–0.02 between epochs, so a single seed
  cannot separate them firmly. ConvNeXt V2 leads on both validation and test.
- **False positives remain the main error:** recall 0.93–0.95, precision 0.77–0.79.
- **ConvNeXt V2's threshold is 0.3**, not 0.4; serving it with 0.4 would lower recall.

## Not done yet

- A second seed for ConvNeXt V2 and U-Net to confirm the ranking.
- Per-project IoU / F1 table.
- Post-processing (for example removing small blobs) to cut false positives.
