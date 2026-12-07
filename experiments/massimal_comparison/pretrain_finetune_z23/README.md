# Task 2 result: pretraining on MASSIMAL, then fine-tuning on fAIr z23

Notebook: `experiments/notebooks/pretrain_massimal_finetune_z23.ipynb`, run on a Colab T4 (full precision; mixed
precision failed on the T4). Data: `MASSIMAL_prepared_z23` (`data_prep/README.md` section 8): Olbergholmen 2021 +
2023, Juvika 2022 and Sandsund 2021, option B, per-chip normalised, 1,193 train / 376 validation tiles.

**Decision: MASSIMAL pretraining is not adopted.** With 100 fAIr chips it gives the same scores as ImageNet alone
(test F1 −0.002), which is within the noise of the setup. It also does not speed up fine-tuning: it starts lower.
The deployed model stays ImageNet → fAIr (`convnextv2`, test F1 0.856 / IoU 0.748).

## Protocol

Same as the SeagrassMapper experiment (`../../seagrassmapper_comparison/README.md` section 5), so the two compare:
1. **Stage 1:** UPerNet + ConvNeXt V2-Tiny from ImageNet, trained on MASSIMAL; best epoch on MASSIMAL validation.
2. **Arm A:** ImageNet → 100 stratified `fair_v2_z23` train chips (subset 0). **Arm B:** stage 1 → the same 100
   chips at half the learning rate (5e-5). Arm A is the SeagrassMapper experiment's arm A, reused unchanged (same
   chips, byte-identical scores).
3. Both scored on the full fAIr validation (363) and test (409) chips: threshold swept on validation, applied once to
   test, pooled pixels.

## Stage 1

MASSIMAL validation IoU 0.701 (F1 0.824) at epoch 12 of 20 (early stop, patience 8). The validation curve is jumpy
(0.05–0.70 over the first 12 epochs), as expected from 376 tiles out of 16 images. For comparison, SeagrassMapper
stage 1 reached 0.945 on its own validation set.

## Result (100 fAIr chips, subset 0, seed 42)

| Run | Threshold | Val F1 | Val IoU | Test precision | Test recall | Test F1 | Test IoU |
|---|---|---|---|---|---|---|---|
| A: ImageNet → 100 chips (`convnextv2_fair100`) | 0.4 | 0.824 | 0.701 | 0.741 | 0.944 | 0.830 | 0.709 |
| B: MASSIMAL → 100 chips (`convnextv2_maspre_fair100`) | 0.4 | 0.819 | 0.694 | 0.737 | 0.946 | 0.828 | 0.707 |
| **B − A** | | **−0.005** | **−0.007** | **−0.004** | **+0.002** | **−0.002** | **−0.002** |

For reference: SeagrassMapper pretraining, same protocol, B − A test F1 −0.003 (subset 0) and −0.014 (subset 1).
Arm A alone moves by 0.006 test F1 between subsets 0 and 1, so a 0.002 difference is noise. Full-data `convnextv2`
(2,217 chips): test F1 0.856, so A reaches 97.0% of it and B 96.8%. ONNX vs torch for B: 5.8e-07.

**Fine-tuning curves (fAIr validation IoU):**

| | Epoch 1 | Epoch 10 | Best |
|---|---|---|---|
| A (ImageNet) | 0.56 | 0.70 | 0.700 at epoch 16 |
| B (MASSIMAL) | 0.37 | 0.67 | 0.693 at epoch 23 |

B starts lower than ImageNet and needs more epochs to reach the same level: the MASSIMAL features are not a better
starting point for fAIr, and fine-tuning first has to move away from them. This fits Task 1: MASSIMAL is small
(3 sites), and its seagrass separates poorly from other vegetation.

## Not run

- **All 2,217 fAIr chips** (`N_FAIR_TRAIN = None`): not run. With no gain at 100 chips, a gain with 20x more fAIr
  data is not expected (the benefit of pretraining shrinks as target data grows).
- **A second subset** (`SUBSET_SEED = 1`): not run. Arm A for it exists, so it costs one arm B (about 25 min) if
  the conclusion needs the same two-subset support as SeagrassMapper.

## Files

| Path | Contents |
|---|---|
| `comparison.json` | Scores of every z23 run (the SeagrassMapper experiment's `comparison.json` plus arm B here) |
| `convnextv2_maspre_pretrain/history.json`, `best_epoch.txt` | Stage 1 per-epoch history and best epoch (no weights) |
| `convnextv2_maspre_fair100/scores.json`, `history.json`, `best_epoch.txt` | Arm B: val/test scores with threshold sweeps, history, best epoch |
| Arm A and the 100 chip names | `../../seagrassmapper_comparison/pretrain_finetune_z23/convnextv2_fair100/` and `fair_train_100_subset0.json` |
