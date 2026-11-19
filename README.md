# HOTOSM-fAIr-Seagrass

Seagrass semantic-segmentation base model for [fAIr](https://github.com/hotosm/fAIr), developed by Omdena with the [Humanitarian OpenStreetMap Team (HOT)](https://www.hotosm.org/).

The model takes RGB drone or aerial imagery and returns seagrass areas as GeoJSON polygons. It is being built to the [`fAIr-models`](https://github.com/hotosm/fAIr-models) base-model contract. This repository currently holds the dataset exploration (SG-1).

## Quick Start

Open [`exploration_of_samples.ipynb`](exploration_of_samples.ipynb) in Google Colab and run all cells. The notebook installs its dependencies (`datasets`, `pillow`, `numpy`, `shapely`, `pandas`), loads the dataset from Hugging Face, analyses 300 random tiles per split (seed 42), and writes `seagrass_tile_stats.csv` with one row per tile.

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
├── exploration_of_samples.ipynb   # Exploration notebook (SG-1)
└── README.md
```

## About

This work is part of the **Omdena × HOT fAIr Base Models** project, which builds reusable, production-ready geospatial AI base models for HOT's fAIr platform. Each model is delivered as a pull request to [`hotosm/fAIr-models`](https://github.com/hotosm/fAIr-models).

## Contributors

- Maryem Ehab

## License

Dataset imagery is CC-BY 4.0 (OpenAerialMap) and labels are ODbL 1.0 (OpenStreetMap); see the dataset cards for attribution.
