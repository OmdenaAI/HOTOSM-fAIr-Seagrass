# The seagrass model's STAC item in fAIr-models

`models/seagrass_convnextv2_upernet/stac-item.json` describes the seagrass model to fAIr. It is a STAC item with the Machine Learning Model (MLM) extension and fAIr's own fields. fAIr reads it to register the model, fine-tune it, check a dataset against it and serve it. Its rules are in `docs/contributing/model.md` of [hotosm/fAIr-models](https://github.com/hotosm/fAIr-models) (see [fair_models_requirements.md](fair_models_requirements.md)).

The item is in commit [`57e4721`](https://github.com/Maryemehab/fAIr-models/commit/57e47216e68ce430b9976204c9993cd9d134597e), and [`6ed6222`](https://github.com/Maryemehab/fAIr-models/commit/6ed62224e1fa3770bd12c3bd19f21a2a8db7b86c) updated it for the MASSIMAL-only weights, [`25843a7`](https://github.com/Maryemehab/fAIr-models/commit/25843a740eb4c2dcab4bf38bb70dbedc991fa81d) set the Hugging Face links and [`6212c4c`](https://github.com/Maryemehab/fAIr-models/commit/6212c4c34c3f334b167469a2045dfab8e2cac809) updated it to the new rules. All are on the branch [`model/seagrass-convnextv2-upernet`](https://github.com/Maryemehab/fAIr-models/tree/model/seagrass-convnextv2-upernet) of the fork `Maryemehab/fAIr-models`, because pull requests to hotosm/fAIr-models come from a fork. The branch was rebased onto hotosm's latest `develop` on 20 December 2026, so the commit IDs changed.

## MLM fields

| Field | Value |
|---|---|
| `mlm:tasks` | `semantic-segmentation` |
| `mlm:framework` | PyTorch |
| `mlm:architecture` | UPerNet with ConvNeXt V2-Tiny encoder |
| `mlm:input` | `image`: bands red, green, blue; shape `[-1, 3, 256, 256]` (batch, bands, height, width) |
| `mlm:output` | "seagrass probability", shape `[-1, 256, 256]`, one value per pixel; and "seagrass polygons", the post-processed features with 3 variables |
| `gsd` | 0.0184 m, zoom 23 at Timor-Leste |

## Metadata

- **Keywords:** `seagrass` (the feature), `semantic-segmentation` (the task) and `polygon` (the geometry type).
- **Licence:** `CC-BY-NC-4.0`, because the ConvNeXt V2 ImageNet weights the model starts from are CC-BY-NC-4.0.
- **Providers:** the Omdena HOTOSM fAIr Seagrass team (producer) and the Humanitarian OpenStreetMap Team (licensor and host).
- **Links:** `cite-as` the ConvNeXt V2 paper (doi:10.48550/arXiv.2301.00808), `derived_from` the MASSIMAL dataset (doi:10.11582/2025.00041, CC BY 4.0), the training data, and `fair:finetune-example` Tasking Manager project 55910 from the Guru dataset `hotosm/fAIr-guru-td-seagrass`, pinned to a commit. 55910 is a Hera flight outside the base model's training data (874 train, 110 validation and 109 test tiles); 55909 was not used because it is under-mapped.

## fAIr fields

- **`fair:metrics_spec`:** the metrics `evaluate_model` returns: `seagrass_iou`, `seagrass_f1`, `seagrass_precision` and `seagrass_recall`, on the held-out split: the test split when there is one, otherwise validation.
- **`fair:metrics`:** the base model's scores, zero-shot on the 409 fAIr test chips at threshold 0.1: IoU 0.484, F1 0.652, precision 0.629, recall 0.678. fAIr shows them next to a fine-tuned model's scores.
- **`fair:split`:** the base model's split: 1,193 train and 376 validation MASSIMAL tiles, and 409 fAIr test chips.
- **`fair:split_spec`:** a spatial split. Chips are grouped into blocks of 4 × 4 OAM tiles and whole blocks go to train or validation, with a validation ratio of 0.2 and seed 42.
- **`fair:hyperparameters_spec` and `mlm:hyperparameters`:** the 8 settings a user can change in fAIr, with their defaults (the new rules allow at most 10).
  - Inference: `confidence_threshold` 0.1, `min_area_m2` 0.25 and `simplify_m` 0.06.
  - Training: `freeze_encoder` true, `epochs` 10, `batch_size` 8, `learning_rate` 1e-4.
  - Split: `val_ratio` 0.2.
  - The pipeline fixes the rest at the same values as before: 50 warm-up steps, cosine schedule, `max_grad_norm` 1.0, early stopping after 5 epochs, seed 42 and blocks of 4 tiles.
- **`cube:variables`:** each predicted polygon carries `class` (1, seagrass), `confidence` (between 0 and 1) and `area_m2`.
- **`fair:preview`:** the try-now page. It is centred on Hera, Timor-Leste, uses the OpenAerialMap image "Avenida Hera" (Konservasaun Flora no Fauna, CC BY 4.0) and recommends zoom 22, with zoom 21 to 22 allowed.

## Assets

| Asset | What it is |
|---|---|
| `checkpoint` | the PyTorch weights (`.pt`), on Hugging Face |
| `model` | the ONNX model that fAIr serves, on Hugging Face |
| `splits` | `splits.geojson` in the model folder: the MASSIMAL train and validation images (Larvik and Bodø, Norway) and the fAIr test chips (Hera), one feature per split and site |
| `source-code` | the model folder in fAIr-models, with `mlm:entrypoint` `pipeline:run_inference` |
| `mlm:training` | the training Docker image, `ghcr.io/hotosm/fair-models/seagrass_convnextv2_upernet:latest` |
| `mlm:inference` | the serving Docker image, `...:latest-inference` |
| `readme` | the model's README |

## Measured size

CI measures the ONNX model in `build-model-images.yml` and fails when the item's values differ. They were measured with CI's own report step (`scripts/benchmark_inference.py report`, with onnx-opcounter 0.1.0, onnx 1.23.2, onnxruntime 1.32.0 and onnxsim 0.8.1):

| Field | Value |
|---|---|
| `mlm:total_parameters` | **37,084,289** |
| `fair:flops` | **38,620,710,948** (38.6 G, for the first `predict` run on the sample: one 256 × 256 window) |

Both equal the values in the item. On the 25 sample chips, `predict` took 2.13 s (median of 3 runs, 25 forward passes).

## Edge cases

- **The size must match CI exactly.** The values above come from CI's own report step and versions, so the check passes.
- **The weight links are pinned.** The `checkpoint` and `model` links point to Hugging Face (`mariiamehab62/fair-seagrass-convnextv2-upernet`) at a fixed commit, as the new rules ask.
- **Zoom.** The model works at zoom 23, but fAIr serves at most zoom 22, so `fair:preview` recommends zoom 22 and the model upscales those tiles ×2. The manager accepted zoom 23.

## Checks

- `test_stac_defaults_match_code` passes: the threshold (0.1) and the resolution (0.0184 m) in the item match the code.
- `scripts/validate_model.py` reports "OK: 5 model(s) validated".
- `scripts/validate_stac_items.py` from the latest `develop` reports "OK" for the item, with the real Hugging Face links and the new rules (at most 10 settings, base scores, splits asset, fine-tune example).
