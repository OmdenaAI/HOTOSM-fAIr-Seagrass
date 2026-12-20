# The seagrass pipeline in fAIr-models

`models/seagrass_convnextv2_upernet/pipeline.py` connects the seagrass model to fAIr. fAIr uses it to split a dataset, fine-tune the model, score it, export it to ONNX and predict seagrass polygons. It follows the contract in `docs/contributing/model.md` of [hotosm/fAIr-models](https://github.com/hotosm/fAIr-models) (see [fair_models_requirements.md](fair_models_requirements.md)).

The code is in commit [`8885eff`](https://github.com/Maryemehab/fAIr-models/commit/8885eff9fb0ace4fc27cd3e5f35a9c4facb9002c) on the branch [`model/seagrass-convnextv2-upernet`](https://github.com/Maryemehab/fAIr-models/tree/model/seagrass-convnextv2-upernet) of the fork `Maryemehab/fAIr-models`, because pull requests to hotosm/fAIr-models come from a fork.

## Steps

The steps are ZenML `@step` functions.

- **`split_dataset`** splits the dataset by area: whole blocks of 4 × 4 OAM tiles go to train or to validation, so neighbouring chips are never on both sides. It reads `val_ratio` (default 0.2), `split_seed` (default 42) and `block_size` (default 4), returns the chip names of each split and logs the split as `fair/split`.
- **`train_model`** trains UPerNet + ConvNeXt V2-Tiny from the base model weights on the train chips only. The validation chips are used only to keep the best epoch, as the `lundai_convnext_buildings` and `dinov3_damage` models in fAIr-models do. It logs each epoch's metrics to MLflow and raises an error unless the dataset has exactly two classes (background and seagrass).
- **`evaluate_model`** scores the trained model on the validation chips only, at `confidence_threshold` (default 0.1), and returns `seagrass_precision`, `seagrass_recall`, `seagrass_f1` and `seagrass_iou`. It also scores the base model on the same chips and logs those as the baseline metrics, so users can see what fine-tuning changed.
- **`export_onnx`** exports the trained weights to ONNX for a 256 × 256 window. The ImageNet normalisation and the sigmoid are inside the graph, so the graph takes RGB in [0, 1] and returns one seagrass probability per pixel.
- **`run_inference`** loads an ONNX model and runs `predict`.

## Pipelines

The pipelines are ZenML `@pipeline` functions.

- **`training_pipeline`**: `split_dataset` → `train_model` → `evaluate_model` → `export_onnx`
- **`inference_pipeline`**: `run_inference`

## Serving functions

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
- ruff and ty (with CI's options) report no errors.
