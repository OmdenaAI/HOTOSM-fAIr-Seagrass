# Porting the seagrass model code into fAIr-models

fAIr builds and runs each base model from its own folder in [hotosm/fAIr-models](https://github.com/hotosm/fAIr-models). The seagrass training and serving code lives in our `ss_hot` library (`src/ss_hot/`) in this repo, which is private, so fAIr can't install it. The code was therefore copied into `models/seagrass_convnextv2_upernet/`, and the model folder has no dependency on this repo.

The code is in these commits on the branch [`model/seagrass-convnextv2-upernet`](https://github.com/Maryemehab/fAIr-models/tree/model/seagrass-convnextv2-upernet) of the fork `Maryemehab/fAIr-models`. Pull requests to hotosm/fAIr-models come from a fork.

- [`57e4721`](https://github.com/Maryemehab/fAIr-models/commit/57e47216e68ce430b9976204c9993cd9d134597e) adds the model folder with the copied code.
- [`6ed6222`](https://github.com/Maryemehab/fAIr-models/commit/6ed62224e1fa3770bd12c3bd19f21a2a8db7b86c) switches the model to the MASSIMAL-only weights, with threshold 0.1.
- [`6212c4c`](https://github.com/Maryemehab/fAIr-models/commit/6212c4c34c3f334b167469a2045dfab8e2cac809) moves the serving functions into `predict.py` and updates the model to hotosm's new rules.

The branch was rebased onto hotosm's latest `develop` on 20 December 2026, so the commit IDs changed.

## Copied modules

| File | What it does |
|---|---|
| `params.py` | Constants, defaults and parameter parsing |
| `tiles.py` | An OAM chip name → its ground resolution → the scale to the model's input |
| `preprocess.py` | A tile → the model input: a resize to the model resolution when needed, then 256 × 256 windows |
| `serve.py` | A folder of OAM tiles → windows → ONNX → one seagrass probability per pixel |
| `decode.py` | The probability map → polygons in model pixels |
| `georef.py` | Model pixels → chip pixels → EPSG:4326 polygons |
| `postprocess.py` | Polygons → a GeoJSON FeatureCollection with `class`, `confidence` and `area_m2` |
| `predict.py` | `preprocess`, `postprocess` and `predict`, the functions fAIr's serving imports (added in `6212c4c`) |
| `dataset.py` | Chips and labels: listing, the spatial split, drawing label masks (unannotated `"label": "ignore"` polygons are left out) |
| `augment.py` | Training-time changes to a tile and its mask |
| `segmentation_dataset.py` | Tiles and labels as torch datasets |
| `model.py` | UPerNet on a ConvNeXt V2-Tiny encoder (timm `convnextv2_tiny.fcmae_ft_in22k_in1k`) |
| `export.py` | Building the model and exporting it to ONNX |
| `train.py` | Fine-tuning |
| `evaluate.py` | Pixel precision, recall, F1 and IoU of the seagrass class |

`pipeline.py` connects these modules to fAIr (see [fair_models_pipeline.md](fair_models_pipeline.md)).

What changed in the copy:

- Imports are relative (`from .params import ...`), so the folder works as a Python package inside fAIr-models.
- Some docstrings were rewrapped, type annotations added and a few `ty: ignore` comments placed, so the code passes fAIr-models' ruff and ty checks.
- The serving modules (`params`, `tiles`, `preprocess`, `serve`, `decode`, `georef`, `postprocess`, `dataset`) need no torch, so the small ONNX serving image doesn't install it.

## Settings

- **Resolution:** `model_gsd_m` is 0.0184 m per pixel, zoom 23 at Timor-Leste. fAIr serves at most zoom 22, so zoom-22 and zoom-21 tiles are upscaled ×2 and ×4 before prediction. Coarser tiles raise an error. The manager accepted zoom 23.
- **Weights:** the MASSIMAL-only model (`convnextv2_maspre_pretrain`). The encoder started from ImageNet weights, then the whole model was trained on MASSIMAL (Norway). It has never been trained on fAIr data.
- **Threshold:** 0.1, the best F1 when those weights were scored on the fAIr validation chips (thresholds 0.1 to 0.9 tried). It is set in `params.py`, `decode.py` and `stac-item.json`. After fine-tuning on fAIr data, about 0.3 works better.
- **Polygon cleaning:** `min_area_m2` 0.25, `fill_holes_m2` 0.25, `simplify_m` 0.06, `open_m` 0.03 and `close_m` 0.06. Users can change `min_area_m2` and `simplify_m` in fAIr, together with `confidence_threshold`, because `stac-item.json` declares them. The other three are not declared, so fAIr keeps their defaults.

## Output

Each predicted polygon is a GeoJSON feature in EPSG:4326 with three properties:

- `class`: 1, seagrass
- `confidence`: the mean seagrass probability inside the polygon
- `area_m2`: the geodesic area in square metres

## Edge case: the copy gives the same results

The ONNX exported by the copied code (`export.py`) from the MASSIMAL-only weights reproduces the zero-shot scores recorded in the experiment:

| Data | Threshold | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| fAIr validation (363 chips) | 0.1 | 0.662 | 0.770 | 0.712 | 0.552 |
| fAIr test (409 chips) | 0.1 | 0.629 | 0.678 | 0.652 | 0.484 |
| fAIr test (409 chips) | 0.5 | 0.734 | 0.232 | 0.352 | 0.214 |
| MASSIMAL validation (376 tiles) | 0.5 | 0.857 | 0.794 | 0.824 | 0.701 |

The 0.701 on MASSIMAL validation is also the IoU recorded for the best training epoch (epoch 12). On the same random input, the ONNX and the torch model differ by at most 8.3e-7 in probability.

## Checks

- Running the model on the 25-chip sample gives 31 polygons with `class`, `confidence` and `area_m2`, and they pass fAIr's format check.
- The model tests pass (9 of 9), in WSL Ubuntu, because Windows Application Control blocks rasterio on this computer.
- ruff and ty (with CI's options) report no errors.
- After the rebase onto the latest `develop`, the copy still passes: the model tests (9 of 9), `validate_model.py` and `validate_stac_items.py`.
