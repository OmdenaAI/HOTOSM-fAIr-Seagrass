# fAIr-models requirements for a base model

This list covers what [hotosm/fAIr-models](https://github.com/hotosm/fAIr-models) needs from a base model before its pull request can be merged. It was collected from `docs/contributing/index.md`, `docs/contributing/model.md`, `models/Readme.md` and the CI workflows `style.yml`, `validate-stac.yml`, `build-model-images.yml` and `test-model.yml` on the `develop` branch. It is the checklist for the seagrass model pull request (`models/seagrass_convnextv2_upernet/`).

## Scope, input and output

- The input is 3-band RGB GeoTIFF chips (uint8, 0–255) from OpenAerialMap. The model normalises them in its `preprocess` function.
- The output is vector only: `Polygon`, `LineString` or `Point` GeoJSON. Masks are allowed as an intermediate step, but the postprocess must turn them into geometries.
- `mlm:tasks` takes one of `semantic-segmentation`, `instance-segmentation`, `object-detection` or `classification`. Seagrass uses `semantic-segmentation`.
- Each prediction feature carries the variables that the STAC item declares in `cube:variables`, at least `class` and `confidence` (extent `[0, 1]`).
- The licence is an accepted SPDX identifier, such as `AGPL-3.0-only`, `MIT`, `Apache-2.0`, `CC-BY-4.0` or `CC-BY-NC-4.0`, or `other` with a `license` link. The seagrass weights are `CC-BY-NC-4.0`, because the ConvNeXt V2 ImageNet weights they start from are.
- The training data doesn't have to come from OpenAerialMap. It must be openly licensed and credited. The sample, the comparison area and fAIr's own predictions use OpenAerialMap imagery.

## Files

The model folder `models/<name>/` holds:

- `pipeline.py`: the ZenML training and inference pipelines
- `Dockerfile`: a self-contained image with five stages
- `stac-item.json`: the STAC MLM item with the model's metadata
- `README.md`: an overview, limitations and citation, in prose only
- `sample/`: a small dataset that CI trains and predicts on
- `tests/conftest.py` and `tests/test_steps.py`

The model also gets a row in `models/Readme.md`.

## Functions

The validator parses the code and fails when one of these names is missing.

- `pipeline.py` exports `training_pipeline` and `inference_pipeline` as `@pipeline`, `split_dataset` as `@step`, and `preprocess`, `postprocess` and `predict`. `train_model` reads only the train split, and `evaluate_model` reads only the validation split and returns every key of `fair:metrics_spec`. `export_onnx` writes the ONNX model that fAIr serves.
- `tests/test_steps.py` defines `test_split_dataset`, `test_train_model`, `test_evaluate_model` and `test_export_onnx`.
- `tests/conftest.py` defines a `create_toy_data(root)` helper and a `generate_toy_dataset` fixture that returns `{"chips", "labels", "dataset_stac_item"}`.

## Sample

- It is built with `fair dataset build --from-preview models/<name>/stac-item.json --out models/<name>/sample`. Labels other than OSM labels are passed with `--labels` and `--labels-license`, and each feature names its class in a `class` property.
- It holds `image.tif` (a Cloud Optimized GeoTIFF), `labels.parquet` and `stac-item.json`, with `description` and `label:description` filled in.
- It has at least 25 chips per input and is under 5 MiB.

## Dockerfile

- It has five named stages: `builder`, `runtime`, `test`, `inference-builder` and `inference` (distroless).
- The builder uses `uv pip install`, and the `runtime` stage has no test dependencies.
- `runtime` and `test` set `ENTRYPOINT ["/usr/local/bin/python"]`.
- The `inference` stage installs only `fair-py-ops[serve]` and the model's serving libraries. It runs `fair.serve.base:create_app` with uvicorn on port 8080.

## STAC item

- It has the MLM fields, plus `fair:metrics_spec`, `fair:split_spec` and `fair:hyperparameters_spec`.
- `keywords` holds one feature tag, one task value and exactly one geometry type.
- `mlm:total_parameters` and `fair:flops` must equal what CI measures on the ONNX model.
- The weights (`checkpoint` and `model` assets) are publicly downloadable. The seagrass weights go on Hugging Face.
- `fair:preview` sets the map centre, the zoom and the imagery of the try-now page.

## Pull request

- It is opened against `develop` from a fork, with Conventional Commits.
- The description gives one area, not used in training, to compare a fine-tuned model with the base model. It includes a labels GeoJSON whose features have a `class` property, a TMS URL with `{z}/{x}/{y}` and the zoom to train and predict at. Every object in the area is labelled.
- The checklist in `model.md` is ticked.

## CI checks

- `style.yml`: ruff, ty (`uv sync --group ci`, then `ty check --ignore unresolved-import`) and pytest.
- `validate-stac.yml` runs `just validate`, which runs:
  - `scripts/validate_stac_items.py`: the STAC schema, the fAIr fields, the licence, the keywords, the sample, and whether the asset links can be downloaded.
  - `scripts/validate_model.py`: checks that the required functions exist.
- `build-model-images.yml`:
  - builds the `test` image and runs the model tests and the integration test;
  - builds the `runtime` and `inference` images and smoke-tests the inference image;
  - times `predict` on 25 sample chips with 2 CPU and 3 Gi, and checks the parameter and FLOP counts.
- `test-model.yml` deploys the model on a test stack and runs `just example <model>`.

## Update: the new rules in `develop` (20 December 2026)

hotosm changed the model contract in `develop` (`docs/contributing/model.md` and `model-item.md`). The seagrass model was updated to follow it in [`6212c4c`](https://github.com/Maryemehab/fAIr-models/commit/6212c4c34c3f334b167469a2045dfab8e2cac809):

- **`predict.py`** holds `predict`, `preprocess` and `postprocess` and imports nothing from ZenML or MLflow, because serving imports it; `pipeline.py` re-exports them. `validate_model.py` fails without it.
- **`train_model`** calls `log_loss_history(train_losses, val_losses)`, which feeds fAIr's loss chart; the integration test fails without it.
- **`evaluate_model`** scores the test split when the dataset has one, otherwise validation, and logs the base model's scores with `log_baseline_metrics`.
- **`fair:hyperparameters_spec`** declares at most 10 settings, one per `mlm:hyperparameters` key. `epochs`, `batch_size`, `learning_rate` and `confidence_threshold` are required, and `val_ratio` is recommended.
- **`fair:metrics`** gives the base model's held-out score for every metric, and `fair:split` its train, validation and test counts.
- **A `splits` asset** maps the base model's train, validate and test areas (GeoJSON with `ml-aoi:split`).
- **One `fair:finetune-example` link** points to a Guru-format dataset item outside the train split, which users can fine-tune on.
- **`mlm:entrypoint`** on the `source-code` asset names the inference function.
- **Weights and external links** are pinned to a commit.
- **The Dockerfile** declares `ARG FAIR_PY_OPS_VERSION=0.6.0` once at the top, installs with `uv pip install --no-sources`, and the inference stage copies `models/__init__.py` and `predict.py`.
- **The pull request** follows `.github/pull_request_template.md` and changes one model directory.

## Zoom

fAIr serves and previews at zoom 14–22, and the seagrass model is trained at zoom 23 (1.84 cm per pixel). The manager accepted zoom 23. The model keeps zoom 23 and upscales zoom-22 tiles ×2 (and zoom-21 tiles ×4) when fAIr serves them.
