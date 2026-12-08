# Task 2 result: pretraining on MASSIMAL, then fine-tuning on fAIr z23

Notebook: `experiments/notebooks/pretrain_massimal_finetune_z23.ipynb`, run on a Colab T4 (full precision; mixed
precision failed on the T4). Data: `MASSIMAL_prepared_z23` (`data_prep/README.md` section 8): Olbergholmen 2021 +
2023, Juvika 2022 and Sandsund 2021, option B, per-chip normalised, 1,193 train / 376 validation tiles.

**Decision: MASSIMAL pretraining is not adopted.** With 100 fAIr chips it gives the same scores as ImageNet alone on
both chip subsets tried (test F1 −0.002 and −0.001), within the noise of the setup, and it trades precision for
recall (test precision −0.004 and −0.018). It also does not speed up fine-tuning: it starts lower. With no fAIr
training at all (zero-shot), it carries over only a weak, miscalibrated signal: right more often than chance when it
says seagrass, but it misses most seagrass.
The deployed model stays ImageNet → fAIr (`convnextv2`, test F1 0.856 / IoU 0.748).

## Summary: outcome, transferability and generalization

**1. Pretraining on MASSIMAL.** The model learned MASSIMAL itself reasonably well: validation IoU 0.701 (F1 0.824),
best at epoch 12 of 20.

**2. Fine-tuning on 100 fAIr chips (the main result).** fAIr test, threshold chosen on fAIr validation:

| | F1 | IoU | Precision | Recall |
|---|---|---|---|---|
| ImageNet → fAIr, subset 0 | 0.830 | 0.709 | 0.741 | 0.944 |
| MASSIMAL → fAIr, subset 0 | 0.828 | 0.707 | 0.737 | 0.946 |
| ImageNet → fAIr, subset 1 | 0.836 | 0.719 | 0.763 | 0.926 |
| MASSIMAL → fAIr, subset 1 | 0.835 | 0.717 | 0.744 | 0.952 |

- **No gain:** F1 −0.002 and −0.001, smaller than the 0.006 that comes just from picking a different 100 chips.
- **Slightly lower precision** (−0.004 and −0.018): more false alarms.
- **Slower start:** after the first epoch the MASSIMAL-pretrained model is behind ImageNet (fAIr validation IoU
  0.37 / 0.43 vs 0.56 / 0.63) and needs more epochs to catch up.
- For scale: the deployed model, trained on all 2,217 fAIr chips, reaches test F1 0.856.

**3. Transferability: does what MASSIMAL taught carry over to fAIr?** Little, measured two ways:
- **After fine-tuning:** no benefit (above).
- **Zero-shot** (stage-1 model on fAIr test, no fAIr training, threshold 0.5; fAIr test is 60.3% seagrass, so
  calling every pixel seagrass gives precision 0.603, recall 1, F1 0.753):
  - **MASSIMAL** transfers a weak but real signal: precision 0.734 (vs 0.603 by chance), but recall only 0.232
    (0.678 at its best threshold, 0.1); F1 0.352. It recognises some seagrass, but it is tuned to Norwegian
    hyperspectral-derived imagery and far too cautious on fAIr.
  - **SeagrassMapper** transfers nothing directly: precision 0.612, recall 0.979, F1 0.753, i.e. it calls almost
    everything seagrass.
- **Why:** as found in Task 1, MASSIMAL is small (3 sites), its seagrass separates poorly from other vegetation, and
  its imagery differs from fAIr's.

**4. Generalization to new places: not measured.** fAIr validation and test come from the same Timor-Leste area as
fAIr training, so every score here shows how well a model does *within* that area. Nothing here shows how any model,
pretrained or not, holds up on a new coastline, different water or a different camera; that needs a test set from a
site no model trained on. The MASSIMAL cross-site split proposed in Task 1 (Olbergholmen + Kongsbakkebukta → Bodø)
was not run either.

**Bottom line:** MASSIMAL pretraining does not improve fAIr seagrass detection, its transfer to fAIr is weak, and
generalization to new sites was not tested. The deployed model stays ImageNet → fAIr.

## Protocol

Same as the SeagrassMapper experiment (`../../seagrassmapper_comparison/README.md` section 5), so the two compare:
1. **Stage 1:** UPerNet + ConvNeXt V2-Tiny from ImageNet, trained on MASSIMAL; best epoch on MASSIMAL validation.
2. **Arm A:** ImageNet → 100 stratified `fair_v2_z23` train chips. **Arm B:** stage 1 → the same 100 chips at half
   the learning rate (5e-5). Two chip subsets (`SUBSET_SEED` 0 and 1), seed 42. Arm A and the chip lists are the
   SeagrassMapper experiment's, reused unchanged (same chips, byte-identical scores); stage 1 is shared by both
   subsets.
3. Both scored on the full fAIr validation (363) and test (409) chips: threshold swept on validation, applied once to
   test, pooled pixels.

## Stage 1

MASSIMAL validation IoU 0.701 (F1 0.824) at epoch 12 of 20 (early stop, patience 8). The validation curve is jumpy
(0.05–0.70 over the first 12 epochs), as expected from 376 tiles out of 16 images. For comparison, SeagrassMapper
stage 1 reached 0.945 on its own validation set.

## Result (100 fAIr chips, seed 42)

| Run | Threshold | Val F1 | Val IoU | Test precision | Test recall | Test F1 | Test IoU |
|---|---|---|---|---|---|---|---|
| A, subset 0 (`convnextv2_fair100`) | 0.4 | 0.824 | 0.701 | 0.741 | 0.944 | 0.830 | 0.709 |
| B, subset 0 (`convnextv2_maspre_fair100`) | 0.4 | 0.819 | 0.694 | 0.737 | 0.946 | 0.828 | 0.707 |
| **B − A, subset 0** | | **−0.005** | **−0.007** | **−0.004** | **+0.002** | **−0.002** | **−0.002** |
| A, subset 1 (`convnextv2_fair100_subset1`) | 0.6 | 0.822 | 0.697 | 0.763 | 0.926 | 0.836 | 0.719 |
| B, subset 1 (`convnextv2_maspre_fair100_subset1`) | 0.3 | 0.822 | 0.697 | 0.744 | 0.952 | 0.835 | 0.717 |
| **B − A, subset 1** | | **0.000** | **0.000** | **−0.018** | **+0.025** | **−0.001** | **−0.002** |
| **Mean B − A** | | **−0.002** | **−0.003** | **−0.011** | **+0.014** | **−0.001** | **−0.002** |

- **F1 and IoU:** no change on either subset (−0.002 / −0.001 test F1). Arm A alone moves by 0.006 test F1 between
  the subsets, so these differences are noise.
- **Precision vs recall:** B is less precise and more sensitive (mean precision −0.011, recall +0.014), the same
  direction as SeagrassMapper (precision −0.014 / −0.032). False positives are already the main weakness of every
  model, so this is the wrong direction.
- **For reference:** SeagrassMapper pretraining, same protocol, B − A test F1 −0.003 and −0.014. Full-data
  `convnextv2` (2,217 chips): test F1 0.856; A reaches 97.0% / 97.7% of it and B 96.8% / 97.6%. ONNX vs torch for
  B: 5.8e-07 / 2.0e-06.

**Fine-tuning curves (fAIr validation IoU):**

| | Epoch 1 | Epoch 10 | Best |
|---|---|---|---|
| A (ImageNet), subset 0 | 0.56 | 0.70 | 0.700 at epoch 16 |
| B (MASSIMAL), subset 0 | 0.37 | 0.67 | 0.693 at epoch 23 |
| A (ImageNet), subset 1 | 0.63 | 0.68 | 0.696 at epoch 8 |
| B (MASSIMAL), subset 1 | 0.43 | 0.67 | 0.688 at epoch 28 |

B starts lower than ImageNet and needs more epochs to reach the same level: the MASSIMAL features are not a better
starting point for fAIr, and fine-tuning first has to move away from them. This fits Task 1: MASSIMAL is small
(3 sites), and its seagrass separates poorly from other vegetation.

## Zero-shot: the stage-1 models on fAIr with no fine-tuning

Notebook cell 7b scores each stage-1 model on fAIr validation and test like arms A and B, with no fAIr training. It
measures direct transfer, which the fine-tuning comparison cannot show. SeagrassMapper's stage 1 is scored too.

**The bar is not arm A.** fAIr test is 60.3% seagrass, so a "model" that calls every pixel seagrass gets precision
0.603, recall 1, F1 0.753 (IoU 0.603). Zero-shot F1 must be read against that, not as a share of arm A.

| Test (409 chips) | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Everything is seagrass (reference) | 0.603 | 1.000 | 0.753 | 0.603 |
| SeagrassMapper zero-shot, threshold 0.5 | 0.612 | 0.979 | 0.753 | 0.604 |
| SeagrassMapper zero-shot, validation threshold 0.9 | 0.617 | 0.973 | 0.755 | 0.606 |
| MASSIMAL zero-shot, threshold 0.5 | 0.734 | 0.232 | 0.352 | 0.214 |
| MASSIMAL zero-shot, validation threshold 0.1 | 0.629 | 0.678 | 0.652 | 0.484 |
| Arm A, subset 0 (100 fAIr chips, for scale) | 0.741 | 0.944 | 0.830 | 0.709 |

- **SeagrassMapper transfers nothing directly.** It calls almost every fAIr pixel seagrass at every threshold from
  0.1 to 0.9 (precision 0.61–0.62, recall 0.97–0.98), so its F1 is the all-seagrass value. (The notebook's first
  version printed this as "91% of A", which overstates it; the printout now shows the all-seagrass reference.)
- **MASSIMAL transfers a weak signal.** Its precision is above the 0.603 base rate at every threshold (0.63 at 0.1,
  0.73 at 0.5, 0.86–0.95 at 0.7–0.9), so the pixels it calls seagrass are more often seagrass than chance. But it is
  far too cautious on fAIr imagery: recall 0.23 at 0.5 and only 0.68 at 0.1, so its best F1 (0.652) is below the
  all-seagrass value.
- **This fits the fine-tuning result.** What MASSIMAL taught partly carries over but is weak and miscalibrated; 100
  fAIr chips bring ImageNet to the same level anyway, and the cautious start explains why arm B begins fine-tuning
  lower than arm A.

## fAIr training and scoring are unchanged by the ignore-label support

Task 2 added `"label": "ignore"` support to the library (commit `93911eb`: `dataset.py`, `train.py`,
`evaluate.py`). fAIr labels have no ignore polygons, so fAIr results must not change, and the fAIr baselines above
(e.g. full-data `convnextv2`, test F1 0.856 / IoU 0.748), trained and scored before the change, stay valid without
retraining. Evidence:

- **Before / after on the real data:** `check_fair_unchanged.py` runs the library from before the change
  (`93911eb^` = `eb9c114`) and after it on every `fair_v2_z23` chip (all three splits) and compares masks, scoring
  counts and loss. Result in `fair_unchanged_check.json`:

| Split | Chips | Masks byte-identical | TP / FP / FN identical (9 thresholds) |
|---|---|---|---|
| train | 2,217 | 2,217 | 2,217 |
| validation | 363 | 363 | 363 |
| test | 409 | 409 | 409 |

  Masks drawn by the new library hold only 0 and 1 (no 255). Loss (BCE and Dice) for fixed logits: largest
  difference 0.0. The fAIr test seagrass pixels it counts (16,171,890) equal TP + FN in the recorded arm A scores.
- **Unit tests:** `tests/test_model.py::test_loss_on_0_1_masks_equals_the_loss_before_ignore_labels` (loss on a
  0/1 mask equals the pre-change formula), `tests/test_dataset.py::test_labels_without_ignore_polygons_stay_0_1`,
  `tests/test_evaluate.py::test_pixel_counts_without_ignore_match_the_plain_rule`.

Rerun: `python experiments/massimal_comparison/pretrain_finetune_z23/check_fair_unchanged.py <fair_v2_z23>` from the
repo root (about 2 min on CPU; exits with an error if anything differs).

## Not run yet

- **Fewer fAIr chips** (`N_FAIR_TRAIN = 25` or 10): with 100 chips arm A already reaches 97-98% of the full-data
  model, so there is little room for pretraining to help. A smaller set is the more sensitive test of transfer.
- **Frozen encoder** (`freeze_encoder: True` in arms A and B): tells apart "the features do not transfer" from
  "full fine-tuning overwrites them".
- **All 2,217 fAIr chips** (`N_FAIR_TRAIN = None`): not run. With no gain at 100 chips, a gain with 20x more fAIr
  data is not expected (the benefit of pretraining shrinks as target data grows).

## Files

| Path | Contents |
|---|---|
| `comparison.json` | Scores of every z23 run (the SeagrassMapper experiment's `comparison.json` plus the runs here) |
| `convnextv2_maspre_pretrain/history.json`, `best_epoch.txt` | Stage 1 per-epoch history and best epoch (no weights) |
| `convnextv2_maspre_fair100{,_subset1}/scores.json`, `history.json`, `best_epoch.txt` | Arm B per subset: val/test scores with threshold sweeps, history, best epoch |
| `check_fair_unchanged.py`, `fair_unchanged_check.json` | Before / after check that the ignore-label change leaves fAIr masks, scoring counts and loss unchanged |
| `convnextv2_{maspre,smpre}_zeroshot/scores.json` | Zero-shot scores of the MASSIMAL and SeagrassMapper stage-1 models, with threshold sweeps |
| Arm A and the 100 chip names | `../../seagrassmapper_comparison/pretrain_finetune_z23/convnextv2_fair100{,_subset1}/` and `fair_train_100_subset{0,1}.json` |
