# The seagrass model's STAC item in fAIr-models

`models/seagrass_convnextv2_upernet/stac-item.json` describes the seagrass model to fAIr. It is a STAC item with the Machine Learning Model (MLM) extension and fAIr's own fields. fAIr reads it to register the model, fine-tune it, check a dataset against it and serve it. Its rules are in `docs/contributing/model.md` of [hotosm/fAIr-models](https://github.com/hotosm/fAIr-models) (see [fair_models_requirements.md](fair_models_requirements.md)).

The item is in commit [`8885eff`](https://github.com/Maryemehab/fAIr-models/commit/8885eff9fb0ace4fc27cd3e5f35a9c4facb9002c), and [`c7b78f7`](https://github.com/Maryemehab/fAIr-models/commit/c7b78f7d0667fda6b2863e0cba7a9ab59f6f8502) updated it for the MASSIMAL-only weights. Both are on the branch [`model/seagrass-convnextv2-upernet`](https://github.com/Maryemehab/fAIr-models/tree/model/seagrass-convnextv2-upernet) of the fork `Maryemehab/fAIr-models`, because pull requests to hotosm/fAIr-models come from a fork.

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
- **Links:** `cite-as` the ConvNeXt V2 paper (doi:10.48550/arXiv.2301.00808), and `derived_from` the MASSIMAL dataset (doi:10.11582/2025.00041, CC BY 4.0), the training data.

## fAIr fields

- **`fair:metrics_spec`:** the metrics `evaluate_model` returns: `seagrass_iou`, `seagrass_f1`, `seagrass_precision` and `seagrass_recall`, all on the validation split.
- **`fair:split_spec`:** a spatial split. Chips are grouped into blocks of 4 × 4 OAM tiles and whole blocks go to train or validation, with a validation ratio of 0.2 and seed 42.
- **`fair:hyperparameters_spec` and `mlm:hyperparameters`:** every setting a user can change in fAIr, with its default.
  - Inference: `confidence_threshold` 0.1, `min_area_m2` 0.25 and `simplify_m` 0.06.
  - Training: `freeze_encoder` true, `epochs` 10, `batch_size` 8, `learning_rate` 1e-4, `warmup_steps` 50, cosine schedule, `max_grad_norm` 1.0, `early_stop_patience` 5.
  - Split: `val_ratio` 0.2, `split_seed` 42, `block_size` 4.
- **`cube:variables`:** each predicted polygon carries `class` (1, seagrass), `confidence` (between 0 and 1) and `area_m2`.
- **`fair:preview`:** the try-now page. It is centred on Hera, Timor-Leste, uses the OpenAerialMap image "Avenida Hera" (Konservasaun Flora no Fauna, CC BY 4.0) and recommends zoom 22, with zoom 21 to 22 allowed.

## Assets

| Asset | What it is |
|---|---|
| `checkpoint` | the PyTorch weights (`.pt`), on Hugging Face |
| `model` | the ONNX model that fAIr serves, on Hugging Face |
| `source-code` | the model folder in fAIr-models |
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
- **The weight links only work after the upload.** The `checkpoint` and `model` links point to Hugging Face (`HF_USER/fair-seagrass-convnextv2-upernet`), a placeholder until the weights are published.
- **Zoom.** The model works at zoom 23, but fAIr serves at most zoom 22, so `fair:preview` recommends zoom 22 and the model upscales those tiles ×2. The manager accepted zoom 23.

## Checks

- `test_stac_defaults_match_code` passes: the threshold (0.1) and the resolution (0.0184 m) in the item match the code.
- `scripts/validate_model.py` reports "OK: 5 model(s) validated".
- `scripts/validate_stac_items.py` passes everything except the two Hugging Face weight links. After the upload, the placeholder is replaced and the check is run again.
