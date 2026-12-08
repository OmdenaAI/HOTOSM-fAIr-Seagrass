# Seagrass architecture comparison

Which architecture gives the best seagrass IoU on the new spatial split, so fine-tuning starts from the right model.

**Decision: UPerNet + ConvNeXt-Tiny (ImageNet weights) goes to fine-tuning.** It has the best test IoU and F1, ties
U-Net on validation, uses openly licensed weights and already exports to ONNX for fAIr.

## What is in this folder

| Path | Contents |
|---|---|
| `notebooks/train_unet_colab.ipynb` | Trains U-Net + ConvNeXt-Tiny, exports it to ONNX, scores it against the UPerNet |
| `notebooks/train_dinov3_colab.ipynb` | Trains UPerNet with a DINOv3 ConvNeXt-Tiny encoder, exports it to ONNX, scores it against the UPerNet (with the full training log) |
| `notebooks/pretrain_sm_finetune_z23.ipynb` | Zoom 23, small data: picks 100 `fair_v2_z23` train chips (stratified by seagrass share), then trains UPerNet + ConvNeXt V2-Tiny on them twice, from ImageNet (arm A) and after pretraining on SeagrassMapper (`data_prep/prepare_seagrassmapper.py`, arm B); both scored on the full validation and test sets like the z23 baselines, B minus A = the effect of pretraining. Result: not adopted (see Findings) |
| `notebooks/pretrain_massimal_finetune_z23.ipynb` | Zoom 23, small data: the same protocol as `pretrain_sm_finetune_z23.ipynb` with MASSIMAL as the pretraining set (`data_prep/prepare_massimal.py`); arm A is shared with it. Result: not adopted (see Findings) |
| `magicbathynet_comparison/` | Distribution review of MagicBathyNet (Agrafiotis et al. 2024; Agia Napa and Puck Lagoon; aerial, SPOT-6, Sentinel-2) and its comparison with fAIr z23: overall, Puck Lagoon only, Agia Napa only. Result: not a usable z23 source (see Findings) |
| `notebooks/evaluate_seagrass_colab.ipynb` | Scores all three models in one workflow: the ONNX export of each (UPerNet ImageNet, U-Net, UPerNet DINOv3) on the same validation and test chips, threshold chosen on validation, one comparison table |
| `comparison_all_models.json` | The output of `evaluate_seagrass_colab.ipynb`: the summary table and full threshold sweeps for all three models |
| `unet_run/history.json`, `dinov3_run/history.json` | Loss, validation IoU and F1 per epoch, and the best epoch |
| `unet_run/comparison.json`, `dinov3_run/comparison.json` | Precision, recall, F1 and IoU for every threshold from 0.1 to 0.9, on validation and test |

The trained weights (`.pt`, `.onnx`, about 130–150 MB each) are not in git; they are in the team Google Drive
(`fairr/unet_run`, `fairr/dinov3_run`).

**Running the notebooks:** each notebook clones the `ss-hot` library from this repo (branch
`feature/seagrass-detection-dev`; the library is also on the `ss-hot` branch). It reads a GitHub token from a Colab
secret named `GITHUB_TOKEN`: make a token with read access to `OmdenaAI/HOTOSM-fAIr-Seagrass`, then in Colab click the
key icon, add the secret and turn on *Notebook access*. The token is removed from the clone's remote after cloning.

## Data: zoom 24

All training, validation and test chips are **zoom-24 tiles**: 256 x 256 px RGB GeoTIFFs at about **0.92 cm per
pixel**. Every chip in every split is named `OAM-<x>-<y>-24.tif`:

| Split | Chips | Zoom of every chip |
|---|---|---|
| train | 8,868 | 24 |
| validation | 1,452 | 24 |
| test | 1,636 | 24 |

How this shows in the code and the logs:

- Zoom 24 is the model's training resolution in `ss_hot`: `MODEL_GSD_M = 0.0092` in `src/ss_hot/params.py` ("256 px
  zoom-24 tiles"). `chip_scale()` in `src/ss_hot/tiles.py` reads the zoom from the chip name; a zoom-24 chip gets
  scale 1.0, so it is used as it is, as one 256 px window, with no resampling (`src/ss_hot/preprocess.py`).
- The training log in `notebooks/train_dinov3_colab.ipynb` prints `model_gsd_m=0.0092` and `train_chips=8868
  val_chips=1452`.
- At a latitude of about 8.5° S (Timor-Leste), one zoom-24 pixel is 40,075,017 m x cos(8.5°) / 2^24 / 256
  = 0.0092 m.

**Dataset:** `fair_v2` with project 55909 removed (its validation part was under-mapped). Three projects remain: 55908,
55910 and 55911. **Split:** per-project square blocks of 16 x 16 tiles (about 38 m), whole blocks held out for
validation (10%) and test (10%), with a 2-tile buffer ring dropped between splits so no train chip touches a
validation or test chip.

| Project | Train tiles | Val tiles | Test tiles | Seagrass share (train) |
|---|---|---|---|---|
| 55908 | 3,112 | 436 | 508 | 47% |
| 55910 | 2,880 | 436 | 616 | 63% |
| 55911 | 2,876 | 580 | 512 | 72% |

## The three models

All three use a **ConvNeXt-Tiny** encoder, so each comparison changes one thing:

| Model | Decoder | Encoder weights | What it tests | Parameters |
|---|---|---|---|---|
| UPerNet ImageNet (current model) | UPerNet | `convnext_tiny.fb_in22k_ft_in1k` | baseline | — |
| U-Net | U-Net (smp-style decoder) | `convnext_tiny.fb_in22k_ft_in1k` | the decoder | 31.9 M |
| UPerNet DINOv3 | UPerNet | `convnext_tiny.dinov3_lvd1689m` | the pretraining | 37.0 M |

Same for all runs: the `ss_hot` training loop, augmentation, BCE + Dice loss, ImageNet normalisation, whole network
trained (`freeze_encoder=False`), lr 1e-4, weight decay 0.05, 400 warmup steps, layer decay 0.9, up to 40 epochs,
early stop after 8 epochs without a better validation IoU. Code: `src/ss_hot` on this branch.

## Results

The threshold is chosen on validation (best F1), then applied to test. Pixel-level scores, all chips together.
All three rows come from one workflow, `notebooks/evaluate_seagrass_colab.ipynb`, which scores each model's ONNX
export on the same chips (`comparison_all_models.json`). The scores each training notebook printed for its own model
and the UPerNet are the same to three decimals.

| Model | Threshold | Val F1 | Val IoU | Test Precision | Test Recall | Test F1 | Test IoU |
|---|---|---|---|---|---|---|---|
| **UPerNet ImageNet** | 0.4 | 0.833 | 0.714 | 0.769 | 0.938 | **0.845** | **0.732** |
| U-Net | 0.3 | **0.834** | **0.715** | 0.748 | 0.957 | 0.840 | 0.724 |
| UPerNet DINOv3 | 0.4 | 0.821 | 0.696 | 0.759 | 0.932 | 0.837 | 0.719 |

Training (Colab, Tesla T4):

| Model | Best epoch | Epochs run | Batch | Precision | Time |
|---|---|---|---|---|---|
| U-Net | 7 | 15 | 16 | full (fp16 failed on the T4) | 1 h 22 min (about 5 min 30 s per epoch, 3.8 GB GPU memory) |
| UPerNet DINOv3 | 7 | 15 | 16 | full (fp16 failed on the T4) | 1 h 44 min (6 min 50 s per epoch, 5.0 GB GPU memory) |

Note: the U-Net numbers come from the run saved in `notebooks/train_unet_colab.ipynb` (29 Nov 2026), whose per-epoch
log and scores are in `unet_run/history.json` and `unet_run/comparison.json`. An earlier attempt at batch 8 crashed
on the T4; the notebook now runs the 4b GPU check first and trains at batch 16 like the other runs. The UPerNet ImageNet scores come from the existing `seagrass_upernet.pt` checkpoint,
scored with the same evaluation.

## Findings

- **U-Net vs UPerNet:** tied on validation (IoU 0.715 vs 0.714). UPerNet is 0.8 points better on test IoU. With a
  single seed this is within run-to-run variation, so it is a tie or a slight UPerNet edge.
- **DINOv3 vs ImageNet pretraining:** DINOv3 did not help: 1.8 points lower validation IoU and 1.3 points lower test
  IoU. Its weights are also under Meta's DINOv3 licence, which would need HOT's review before deployment on fAIr.
- **False positives:** all models have high recall (0.93–0.96) and lower precision (0.75–0.77): they mark seagrass
  where there is none more often than they miss it. This matches the risk that training tiles are mostly positive.
- **SeagrassMapper pretraining (zoom 23) did not help:** UPerNet + ConvNeXt V2-Tiny pretrained on SeagrassMapper
  drone data, then fine-tuned on 100 `fair_v2_z23` chips, scored below the same model from ImageNet on both subsets
  tried (test F1 −0.003 and −0.014, precision −0.014 and −0.032). Not adopted. Details and scores:
  `seagrassmapper_comparison/README.md` section 5 and `seagrassmapper_comparison/pretrain_finetune_z23/`.
- **MagicBathyNet is not a usable source for fAIr z23:** its seabed labels are single-pixel points (about 1,450 in
  total, median 1 per Puck Lagoon chip). Its finest imagery (aerial, 25 cm) is 13.5x coarser than z23: one fAIr chip
  is 19x19 aerial pixels. Raw seagrass pixels do not overlap fAIr (KS D 1.00 in red). After colour alignment, the
  seagrass gap is 0.27-0.91 for Agia Napa and 0.04-0.24 for Puck Lagoon (aerial); Puck Lagoon satellite data matches
  only when depths are pooled (0.16-0.87 per depth band). Not tried as pretraining. Details:
  `magicbathynet_comparison/README.md` and its `compare_fair_z23*/README.md`.
- **MASSIMAL (Norway, hyperspectral drone) needs colour from the radiance cubes:** its annotation RGB images are
  stretched per image and per channel, so the same site differs between dates (Olbergholmen 2021 vs 2023 seagrass
  KS D 0.41-0.68). True-colour RGB built from the cubes at fixed bands (640/550/460 nm, one scale for all images),
  then normalised, cuts that under every normalisation: per-image 0.12-0.16 (annotation RGB 0.24-0.40), histogram
  match 0.06-0.14 (0.20-0.38), per-chip 0.08-0.14 (0.15-0.23). Against fAIr z23 it is
  closer per date (10 of 12 cells) and in texture, similar when pooled. Details: `massimal_comparison/README.md` and
  `massimal_comparison/compare_fair_z23/README.md`.
- **MASSIMAL pretraining (zoom 23) did not help:** UPerNet + ConvNeXt V2-Tiny pretrained on MASSIMAL (option B,
  per-chip normalised, `data_prep/README.md` section 8; MASSIMAL val IoU 0.70), then fine-tuned on 100 `fair_v2_z23`
  chips, scored the same as the model from ImageNet on both subsets tried (test F1 −0.002 and −0.001, IoU −0.002 and
  −0.002) and was less precise (precision −0.004 and −0.018, recall +0.002 and +0.025). It also started fine-tuning
  lower (fAIr val IoU 0.37 / 0.43 vs 0.56 / 0.63 after epoch 1). Zero-shot (no fAIr training) it is right more often
  than chance when it says seagrass (test precision 0.73 at 0.5 vs a 0.603 base rate) but misses most of it (recall
  0.23); SeagrassMapper zero-shot just calls everything seagrass. Not adopted; the full-data run was not needed. Details and scores: `massimal_comparison/pretrain_finetune_z23/README.md`.
- **ONNX export works** for the new models (largest ONNX vs torch difference: U-Net 1.0e-06, DINOv3 2.4e-07).

## Practical fixes made during the runs

- **Colab T4 crash** ("unable to find an engine"): a notebook cell tries one training step and falls back from mixed
  precision to full precision (and, if needed, to cuDNN off).
- **Colab disconnects:** both training notebooks (U-Net and DINOv3) copy the weights to Google Drive after every
  epoch (`best_epoch.pt`, `last_epoch.pt`, in `unet_run` and `dinov3_run`).

## Not done yet

- Per-project IoU / F1 table (the notebooks score all chips together).
- Leave-one-project-out fold for the chosen model.
