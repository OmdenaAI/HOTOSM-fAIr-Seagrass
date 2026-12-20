# The seagrass pipeline in fAIr-models

`models/seagrass_convnextv2_upernet/pipeline.py` connects the seagrass model to fAIr. fAIr uses it to split a dataset, fine-tune the model, score it, export it to ONNX and predict seagrass polygons. It follows the contract in `docs/contributing/model.md` of [hotosm/fAIr-models](https://github.com/hotosm/fAIr-models) (see [fair_models_requirements.md](fair_models_requirements.md)).

The code is in commit [`57e4721`](https://github.com/Maryemehab/fAIr-models/commit/57e47216e68ce430b9976204c9993cd9d134597e) and [`6212c4c`](https://github.com/Maryemehab/fAIr-models/commit/6212c4c34c3f334b167469a2045dfab8e2cac809) on the branch [`model/seagrass-convnextv2-upernet`](https://github.com/Maryemehab/fAIr-models/tree/model/seagrass-convnextv2-upernet) of the fork `Maryemehab/fAIr-models`, because pull requests to hotosm/fAIr-models come from a fork. The branch was rebased onto hotosm's latest `develop` on 20 December 2026, so the commit IDs changed; [`6212c4c`](https://github.com/Maryemehab/fAIr-models/commit/6212c4c34c3f334b167469a2045dfab8e2cac809) then updated the model to the new rules in `develop`.

## Steps

The steps are ZenML `@step` functions.

- **`split_dataset`** splits the dataset by area: whole blocks of 4 × 4 OAM tiles go to train or to validation, so neighbouring chips are never on both sides. Users can change `val_ratio` (default 0.2); the seed (42) and the block size (4) are fixed. It returns the chip names of each split and logs the split as `fair/split`.
- **`train_model`** trains UPerNet + ConvNeXt V2-Tiny from the base model weights on the train chips only. The validation chips are used only to keep the best epoch, as the `dinov3_convnext_buildings` and `dinov3_damage` models in fAIr-models do. Users can change `epochs`, `batch_size`, `learning_rate` and `freeze_encoder`; the pipeline fixes the other settings (50 warm-up steps, cosine schedule, gradient clipping at 1.0, early stopping after 5 epochs, `unfreeze_from` none). It logs each epoch's metrics to MLflow, logs the train and validation loss of every epoch with `log_loss_history` for fAIr's loss chart, and raises an error unless the dataset has exactly two classes (background and seagrass).
- **`evaluate_model`** scores the trained model on the test chips when the dataset has a test split, otherwise on the validation chips, at `confidence_threshold` (default 0.1), and returns `seagrass_precision`, `seagrass_recall`, `seagrass_f1` and `seagrass_iou`. It also scores the base model on the same chips and logs those as the baseline metrics, so users can see what fine-tuning changed.
- **`export_onnx`** exports the trained weights to ONNX for a 256 × 256 window. The ImageNet normalisation and the sigmoid are inside the graph, so the graph takes RGB in [0, 1] and returns one seagrass probability per pixel.
- **`run_inference`** loads an ONNX model and runs `predict`.

## Pipelines

The pipelines are ZenML `@pipeline` functions.

- **`training_pipeline`**: `split_dataset` → `train_model` → `evaluate_model` → `export_onnx`
- **`inference_pipeline`**: `run_inference`

## Serving functions (`predict.py`)

These live in `predict.py`, which imports nothing from ZenML or MLflow because fAIr's serving imports it. `pipeline.py` re-exports them.

- **`preprocess`** turns one chip into 256 × 256 windows in [0, 1] at zoom 23 (0.0184 m per pixel). Tiles at zoom 22 or 21, the zooms fAIr serves at most, are upscaled ×2 or ×4 first. A coarser tile raises an error.
- **`postprocess`** turns the probabilities into seagrass polygons in EPSG:4326, each with `class`, `confidence` and `area_m2` (geodesic, in m²).
- **`predict`** runs both on every chip of `input_images["image"]`. Users can change three settings in fAIr: `confidence_threshold`, `min_area_m2` and `simplify_m`, the ones declared in `stac-item.json`. `predict` also reads `fill_holes_m2`, `open_m` and `close_m`, but they are not declared, so fAIr rejects them as unknown and they keep their defaults (0.25 m², 0.03 m and 0.06 m).

## Edge case: a dataset too small to split

When the dataset is too small for a spatial split, `split_dataset` raises a clear error instead of returning an empty split:

> The spatial split needs chips in at least two blocks of 4 x 4 tiles; got … train and … validation chips

The test `test_split_needs_two_blocks` checks this.

## Checks

- `scripts/validate_model.py` reports "OK: 5 model(s) validated".
- The step tests pass (9 of 9), among them `test_split_dataset`, `test_train_model`, `test_evaluate_model`, `test_export_onnx` and `test_split_needs_two_blocks`. They were run in WSL Ubuntu, because Windows Application Control blocks rasterio on this computer.
- ruff and ty (with CI's options) report no errors and no warnings in the model folder.
- After the rebase onto the latest `develop` (fair-py-ops 0.6.0), `validate_model.py` also checks that `predict.py` imports without ZenML or MLflow, and passes.
