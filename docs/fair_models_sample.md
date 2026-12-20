# The seagrass model's sample in fAIr-models

Every trainable model in [hotosm/fAIr-models](https://github.com/hotosm/fAIr-models) ships a small sample dataset in `models/<model>/sample/`. CI fine-tunes and predicts on it, and times `predict` on 25 of its chips to check the model's speed. The rules are in `docs/contributing/model.md`, section "Sample Dataset" (see [fair_models_requirements.md](fair_models_requirements.md)): at least 25 chips per input, under 5 MiB, valid STAC, and labels that match the model's classes.

The sample is in commit [`57e4721`](https://github.com/Maryemehab/fAIr-models/commit/57e47216e68ce430b9976204c9993cd9d134597e), and [`859df2d`](https://github.com/Maryemehab/fAIr-models/commit/859df2d83cf3822e41a52e49046d92557a60ad67) corrected the description of its labels after the switch to the MASSIMAL-only weights. Both are on the branch [`model/seagrass-convnextv2-upernet`](https://github.com/Maryemehab/fAIr-models/tree/model/seagrass-convnextv2-upernet) of the fork `Maryemehab/fAIr-models`, because pull requests to hotosm/fAIr-models come from a fork. The branch was rebased onto hotosm's latest `develop` on 20 December 2026, so the commit IDs changed; the sample itself did not change.

## What is in `sample/`

| File | Content | Size |
|---|---|---|
| `image.tif` | One Cloud Optimized GeoTIFF of OpenAerialMap drone imagery: 1280 × 1280 px, RGB, uint8, EPSG:3857, a 5 × 5 block of zoom-23 chips (25 chips of 256 px) | 161 KB |
| `labels.parquet` | 64 seagrass polygons (`seamark:type=seagrass`, EPSG:4326, GeoParquet) | 49 KB |
| `stac-item.json` | The sample's STAC label item, with its `description` and `label:description` | 3 KB |
| **Total** | | **212 KB** |

- **Place:** near Hera, Timor-Leste, inside the area the fAIr labels cover.
- **Imagery:** the same OAM image the model's `fair:preview` uses ("Avenida Hera", Konservasaun Flora no Fauna, CC BY 4.0).
- **Labels:** the fAIr labels of the Hera flights from [hotosm/vhr-seagrass-segmentation](https://huggingface.co/datasets/hotosm/vhr-seagrass-segmentation), licence ODbL-1.0. About 74% of the block is seagrass.
- **Resolution:** zoom 23, 1.84 cm per pixel on the ground (0.0187 m in EPSG:3857 units at this latitude), the model's resolution, so the chips are used without resampling.

## How it was built

1. The labels were passed to `fair dataset build` with `--labels`, because OpenStreetMap has no seagrass polygons in Timor-Leste, so the default OSM labels would be empty.
2. The block was chosen inside the labelled area, so every meadow in it is labelled.
3. The tool packed the chips into `image.tif` and the labels into `labels.parquet`, and wrote `stac-item.json`. Its `description` and `label:description` were then filled in, as the guide asks.

`fair.sample.unpack_sample` turns the folder back into the layout pipelines read: `chips-image/` with `OAM-<x>-<y>-<z>.tif` chips and `labels/labels.geojson`.

## Check: the sample lines up with the training chips

The sample imagery comes from OpenAerialMap, and the fAIr training chips were made from the same flights. To check that both line up, the 1280 × 1280 px sample was compared pixel by pixel with the 100 fAIr chips over the same area:

- correlation **0.947** with no shift, and no other shift scored higher;
- the 64 label polygons cover about 74% of the block.

So the sample shows the same imagery, in the same place, as the fAIr data.

## Edge cases

- **OpenStreetMap has no seagrass labels in Timor-Leste**, so the sample uses our own labels (`--labels`, ODbL-1.0).
- **Unlabelled seagrass would count as background** and teach the model that seagrass is sand. The block lies fully inside the labelled area.
- **Zoom.** The sample is at zoom 23, the model's resolution, although `fair:preview` recommends zoom 22 for live serving (the model upscales zoom-22 tiles ×2).
- **The released weights never trained on it.** They were trained on MASSIMAL (Norway) only, so the sample is new data for them.

## Checks

- `scripts/validate_stac_items.py`: the sample passes (25 chips, 212 KB, valid STAC, its input and classes match the model).
- Predicting on the sample with the released model gives 31 seagrass polygons, which pass fAIr's format check.
- CI's benchmark step timed `predict` on its 25 chips: 2.13 s (median of 3 runs, 25 forward passes).
