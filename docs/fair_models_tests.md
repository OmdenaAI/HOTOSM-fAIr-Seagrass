# Tests of the seagrass model in fAIr-models

The tests in `models/seagrass_convnextv2_upernet/tests/` check every step of the seagrass pipeline on small generated data, so CI can run them without the real dataset, without a GPU and without downloading weights. fAIr-models requires `tests/conftest.py` with `create_toy_data` and the `generate_toy_dataset` fixture, and `tests/test_steps.py` with `test_split_dataset`, `test_train_model`, `test_evaluate_model` and `test_export_onnx` (see [fair_models_requirements.md](fair_models_requirements.md)).

The tests are in commit [`57e4721`](https://github.com/Maryemehab/fAIr-models/commit/57e47216e68ce430b9976204c9993cd9d134597e), and [`6ed6222`](https://github.com/Maryemehab/fAIr-models/commit/6ed62224e1fa3770bd12c3bd19f21a2a8db7b86c) updated `test_run_inference` for the 0.1 threshold. Both are on the branch [`model/seagrass-convnextv2-upernet`](https://github.com/Maryemehab/fAIr-models/tree/model/seagrass-convnextv2-upernet) of the fork `Maryemehab/fAIr-models`, because pull requests to hotosm/fAIr-models come from a fork. The branch was rebased onto hotosm's latest `develop` on 20 December 2026, so the commit IDs changed; [`6212c4c`](https://github.com/Maryemehab/fAIr-models/commit/6212c4c34c3f334b167469a2045dfab8e2cac809) then updated the model to the new rules in `develop`.

## Toy data (`tests/conftest.py`)

`create_toy_data(root)` writes a small dataset in fAIr's layout:

- **Chips:** four 256 × 256 RGB GeoTIFFs (EPSG:3857) at zoom 23 near Hera, Timor-Leste, so they are used at the model resolution without resampling. Their names follow fAIr's `OAM-<x>-<y>-<z>.tif`. The left half of each chip is dark (seagrass) and the right half bright (sand), with a little noise.
- **Spatial blocks:** the chips sit in two blocks of 4 × 4 tiles (two chips in each), so the spatial split has one block for train and one for validation.
- **Labels:** `labels.geojson` with the dark half of each chip as a seagrass polygon (`seamark:type=seagrass`, EPSG:4326).
- **Dataset STAC item:** a label item with the `chips-image` and `labels` assets, as fAIr makes for a dataset.

The `generate_toy_dataset` fixture runs it once per test session and returns `{"chips", "labels", "dataset_stac_item"}`.

## Tests (`tests/test_steps.py`)

The model starts from randomly initialised weights saved in the checkpoint format, so nothing is downloaded. MLflow and ZenML logging are replaced by stand-ins.

| Test | What it checks |
|---|---|
| `test_split_dataset` | The split gives 2 train and 2 validation chips, with no chip on both sides and whole blocks kept together. |
| `test_split_needs_two_blocks` | A dataset inside one block raises the error "at least two blocks", not an empty split. |
| `test_train_model` | One epoch with batch 2 runs. The returned weights load strictly into the model. The loss history for fAIr's loss chart has one train and one validation loss per epoch. |
| `test_evaluate_model` | The metrics are exactly the keys of `fair:metrics_spec` (`seagrass_precision`, `seagrass_recall`, `seagrass_f1`, `seagrass_iou`), each between 0 and 1, and the base model's baseline metrics are logged with the same keys. |
| `test_export_onnx` | The exported ONNX has the input and output names of the STAC item and, for batches of 1 and 3, returns a `(batch, 256, 256)` probability between 0 and 1. |
| `test_run_inference` | `predict`, with a stand-in ONNX session that calls dark pixels seagrass, returns one polygon per chip, each with exactly `class` (1), `confidence` (above 0.5) and `area_m2` (about 11.2 m², half of a zoom-23 tile at Timor-Leste), in EPSG:4326 near Hera. At threshold 1.0 it returns no polygons. The test sets threshold 0.5, because the stand-in gives the bright half about 0.2, above the 0.1 default. |
| `test_coarser_zoom_is_upscaled` | A zoom-23 chip is used as it is, a zoom-22 chip is upscaled ×2, and a zoom-20 chip raises the error "too coarse". |
| `test_example_dataset_is_compatible` | The toy dataset STAC item is compatible with the model's STAC item, by fAIr's own `validate_compatibility`. |
| `test_stac_defaults_match_code` | The `confidence_threshold` default in `stac-item.json` equals the code's (0.1), and its `gsd` equals `model_gsd_m` (0.0184 m). |

## Edge case: CI has no GPU

The tests run on CPU in seconds: four small chips, one training epoch with batch 2 and no weight download.

## Result

```
pytest models/seagrass_convnextv2_upernet/tests
9 passed in 19.5 s (CPU only)
```

After the rebase onto the latest `develop` and the update to the new rules, the tests pass again: 9 passed in 23.6 s (CPU only).

The slowest parts are the training setup (3.7 s) and the ONNX export (3.7 s). The tests were run in WSL Ubuntu with no GPU visible, because Windows Application Control blocks rasterio on this computer. In CI they also run inside the model's `test` Docker image (`build-model-images.yml`).
