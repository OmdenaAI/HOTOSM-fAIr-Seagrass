# HOTOSM-fAIr-Seagrass

Seagrass semantic-segmentation base model for [fAIr](https://github.com/hotosm/fAIr), developed by Omdena with the [Humanitarian OpenStreetMap Team (HOT)](https://www.hotosm.org/).

The model takes RGB drone or aerial imagery and returns seagrass areas as GeoJSON polygons. It is being built to the [`fAIr-models`](https://github.com/hotosm/fAIr-models) base-model contract. This repository currently holds the dataset exploration (SG-1).

## Quick Start

The exploration is one script, [`explore_seagrass.py`](explore_seagrass.py); the notebook just runs it on Colab.

**Colab:** open [`exploration_of_samples.ipynb`](exploration_of_samples.ipynb), upload `explore_seagrass.py` to the
Colab working folder (or clone this branch), and run all cells. The notebook installs `datasets` and `shapely` and
runs `python explore_seagrass.py --limit 300`.

**Locally:**

```bash
pip install datasets pillow numpy shapely pandas
python explore_seagrass.py --limit 300   # 300 random tiles per split (seed 42), as in the report
python explore_seagrass.py               # the whole dataset (downloads every parquet shard)
```

The script loads `hotosm/vhr-seagrass-segmentation` from Hugging Face, prints the report (image format, split sizes,
split x project, class balance, features per tile, geometry checks, data issues, spatial leakage between splits,
per-project and per-split summaries), and writes `seagrass_tile_stats.csv` with one row per tile.

## Results file: `seagrass_tile_stats.csv`

[`seagrass_tile_stats.csv`](seagrass_tile_stats.csv) is the per-tile output of the run behind the SG-1 report: 900
tiles, 300 per split, zoom 22. It covers only projects 55908 and 55909, because the split sends all of test and
almost all of validation to them (train 300 from 55908; validation 51 from 55908 and 249 from 55909; test 300 from
55908).

| Column | Meaning |
| --- | --- |
| `split` | `train`, `validation` or `test` |
| `tile_id`, `project_id` | Tile name `OAM-<x>-<y>-<z>` and Tasking Manager project |
| `tile_x`, `tile_y`, `tile_z` | Web-Mercator tile coordinates and zoom |
| `num_features` | Seagrass polygons on the tile |
| `seagrass_pixel_frac` | Share of mask pixels that are seagrass (0 = empty tile) |
| `mask_values` | Values present in the mask (`0,255`, `0` or `255`) |
| `invalid_geoms` | Invalid polygons on the tile |
| `black_frac` | Share of black (no-data) pixels |

In this sample: 179 empty tiles, 0 invalid geometries, 0 black pixels. The CSV was written by an earlier version of
the script. The current `explore_seagrass.py` also writes `median_poly_area_m2` (median polygon area) and `rgb_std`
(image contrast), so a re-run gives two more columns. The rows can also differ, because the sample is random.

## Documentation

- **[Dataset exploration (SG-1)](Docs/seagrass-dataset.md)** : Contents, licences, distributions, quality checks, issues and open questions for `hotosm/vhr-seagrass-segmentation`

## Datasets

| Dataset | Tiles | Imagery | Labels | Licence |
| --- | --- | --- | --- | --- |
| [`hotosm/vhr-seagrass-segmentation`](https://huggingface.co/datasets/hotosm/vhr-seagrass-segmentation) | 4,439 | Drone RGB, 512 × 512, zoom 22 | Binary masks + GeoJSON | CC-BY 4.0 imagery, ODbL 1.0 labels |
| [`hotosm/fAIr-guru-td-seagrass`](https://huggingface.co/datasets/hotosm/fAIr-guru-td-seagrass) | 4,497 | Drone RGB, 256 × 256, zoom 23 | Binary masks + GeoJSON | CC-BY 4.0 imagery, ODbL 1.0 labels |

Both cover four Tasking Manager projects in Timor-Leste. Data is loaded from Hugging Face at run time and is not stored in this repository.

## Key Findings

| Finding | Detail |
| --- | --- |
| **Clean data** | No duplicates, invalid geometries or no-data tiles; masks match labels |
| **Unbalanced default split** | Test is 100% project 55908, validation 93% project 55909; validation has 48% empty tiles vs 3% in train |
| **Labelling differs by area** | Filled blocks in parts of train; fine patches and likely missing labels in validation |
| **Format** | Masks stored as 0/255; tiles 512 px vs fAIr's 256 px; drone scale (zoom 22) vs fAIr's usual zoom 18–19 |

## Roadmap

| Ticket | Description | Status |
| --- | --- | --- |
| SG-1 | Dataset exploration | Done |
| SG-2 | Dataset comparison | Next |
| SG-3 | Data preparation and per-project spatial split | Planned |
| SG-4 | Baseline models (U-Net vs DINOv3 + UperNet) | Planned |

## Repository Structure

```
.
├── Docs/
│   └── seagrass-dataset.md        # SG-1 report
├── explore_seagrass.py            # Exploration script (SG-1): report + per-tile CSV
├── exploration_of_samples.ipynb   # Runs explore_seagrass.py on Colab
├── seagrass_tile_stats.csv        # Per-tile results of the SG-1 run (900 tiles)
└── README.md
```

## About

This work is part of the **Omdena × HOT fAIr Base Models** project, which builds reusable, production-ready geospatial AI base models for HOT's fAIr platform. Each model is delivered as a pull request to [`hotosm/fAIr-models`](https://github.com/hotosm/fAIr-models).

## Contributors

- Maryem Ehab

## License

Dataset imagery is CC-BY 4.0 (OpenAerialMap) and labels are ODbL 1.0 (OpenStreetMap); see the dataset cards for attribution.
