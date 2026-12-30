"""Pixel precision / recall / F1 / IoU of the seagrass class, and the mean IoU of seagrass and background (numpy; torch
only for `score_model`).

Scoring follows the serving path: each chip is scaled as at serving time, cut into windows, predicted, stitched back
and compared with its labels at the model resolution (`dataset.py`, `preprocess.py`). One prediction per chip gives the
counts at every threshold at once, so a threshold sweep costs one pass; run it on validation chips and serve with the
best threshold (`best_threshold`).
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.features import rasterize

from .dataset import IGNORE, SEAGRASS, LabelSource, list_chip_paths, load_label_source, scale_pair
from .decode import decode_polygons
from .params import WINDOW_PX, PostprocessParams, PreprocessParams, parse_postprocess_params, parse_preprocess_params
from .postprocess import decode_params
from .preprocess import stitch_grid, to_windows
from .serve import run_windows

log = logging.getLogger(__name__)

DEFAULT_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def pixel_counts(probability: np.ndarray, truth: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """`(len(thresholds), 4)` counts of true positive, false positive, false negative and true negative pixels at each
    threshold.

    `IGNORE` pixels (not annotated) count nowhere.
    """
    return np.array([mask_counts(probability >= threshold, truth) for threshold in thresholds], dtype=np.int64)


def mask_counts(predicted: np.ndarray, truth: np.ndarray) -> tuple[int, int, int, int]:
    """True positive, false positive, false negative and true negative pixels of a predicted seagrass mask.

    `IGNORE` pixels (not annotated) count nowhere.
    """
    is_seagrass = truth == SEAGRASS
    is_background = (truth != SEAGRASS) & (truth != IGNORE)
    return (
        int((predicted & is_seagrass).sum()),
        int((predicted & is_background).sum()),
        int((~predicted & is_seagrass).sum()),
        int((~predicted & is_background).sum()),
    )


def cleaned_mask(probability: np.ndarray, threshold: float, post: PostprocessParams, model_gsd_m: float) -> np.ndarray:
    """The seagrass pixels of the polygons a user gets at `threshold`: the postprocess's clean-up (opening, closing,
    minimum area, hole filling, simplification) on the probability, rasterised back to model pixels."""
    polygons = decode_polygons(probability, decode_params(replace(post, threshold=threshold), model_gsd_m))
    if not polygons:
        return np.zeros(probability.shape, dtype=bool)
    geometries = [
        ({"type": "Polygon", "coordinates": [ring.tolist() for ring in polygon["rings"]]}, 1) for polygon in polygons
    ]
    return rasterize(geometries, out_shape=probability.shape, fill=0, dtype="uint8").astype(bool)


def cleaned_counts(
    probability: np.ndarray, truth: np.ndarray, thresholds: Sequence[float], post: PostprocessParams, model_gsd_m: float
) -> np.ndarray:
    """`pixel_counts`, scored on the cleaned polygons (`cleaned_mask`) instead of the thresholded pixels."""
    rows = [mask_counts(cleaned_mask(probability, t, post, model_gsd_m), truth) for t in thresholds]
    return np.array(rows, dtype=np.int64)


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int = 0) -> dict[str, float]:
    """Seagrass precision, recall, F1 and IoU; with `tn`, also background IoU and their mean.

    `mean_iou` is the one to choose a threshold on: seagrass IoU alone rewards marking every pixel as seagrass where
    most of the area is seagrass, while marking every pixel gives a background IoU of 0.
    """
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    background_iou = tn / (tn + fp + fn) if (tn + fp + fn) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "background_iou": background_iou,
        "mean_iou": (iou + background_iou) / 2,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def predict_chip_probability(
    image: np.ndarray, predict: Callable[[np.ndarray], np.ndarray], window: int = WINDOW_PX
) -> np.ndarray:
    """A scaled `(3, H, W)` chip -> its `(H, W)` probability, window by window and stitched, as at serving."""
    windows, _, _ = to_windows(image, window)
    return stitch_grid(predict(windows), *image.shape[1:])


def score_chips(
    images_dir: str | Path,
    labels: str | Path | LabelSource,
    predict: Callable[[np.ndarray], np.ndarray],
    *,
    pre: PreprocessParams,
    names: Sequence[str] | None = None,
    thresholds: Sequence[float] = (0.5,),
    post: PostprocessParams | None = None,
) -> dict[float, dict[str, float]]:
    """Metrics at each threshold; `predict` maps `(K, 3, w, w)` windows to `(K, w, w)` probabilities.

    With `post`, each threshold is scored on the polygons the postprocess makes (`cleaned_mask`), what a user gets;
    without it, on the thresholded pixels.
    """
    source = load_label_source(labels)
    paths = list_chip_paths(images_dir, names)
    totals = np.zeros((len(thresholds), 4), dtype=np.int64)
    started = time.time()
    for path in paths:
        image, mask = scale_pair(path, source, pre)
        probability = predict_chip_probability(image, predict)
        if post is None:
            totals += pixel_counts(probability, mask, thresholds)
        else:
            totals += cleaned_counts(probability, mask, thresholds, post, pre.model_gsd_m)
    results = {float(t): metrics_from_counts(*row.tolist()) for t, row in zip(thresholds, totals, strict=True)}
    for threshold, metrics in results.items():
        log.info(
            "evaluation on %d chips, threshold %.2f: precision=%.3f recall=%.3f f1=%.3f iou=%.3f mean_iou=%.3f in %.0fs",
            len(paths), threshold, metrics["precision"], metrics["recall"], metrics["f1"], metrics["iou"], metrics["mean_iou"],
            time.time() - started,
        )  # fmt: skip
    return results


def score_session(
    session: Any,
    *,
    images_dir: str | Path,
    labels: str | Path | LabelSource,
    params: dict[str, Any] | None = None,
    names: Sequence[str] | None = None,
    thresholds: Sequence[float] = (0.5,),
    after_cleanup: bool = False,
) -> dict[float, dict[str, float]]:
    """Metrics through an ONNX session: the deployed path (windows batched as in `serve.run_windows`), no torch.

    `after_cleanup` scores the cleaned polygons (`params` sets the postprocess) instead of the thresholded pixels.
    """
    return score_chips(
        images_dir, labels, lambda windows: run_windows(session, windows),
        pre=parse_preprocess_params(params), names=names, thresholds=thresholds,
        post=parse_postprocess_params(params) if after_cleanup else None,
    )  # fmt: skip


def score_model(
    model: Any,
    *,
    images_dir: str | Path,
    labels: str | Path | LabelSource,
    params: dict[str, Any] | None = None,
    names: Sequence[str] | None = None,
    thresholds: Sequence[float] = (0.5,),
    batch_size: int = 8,
    after_cleanup: bool = False,
) -> dict[float, dict[str, float]]:
    """Metrics of a torch `SeagrassUPerNet` (needs the `train` extra), wherever the model lives (CPU or GPU).

    `after_cleanup` scores the cleaned polygons (`params` sets the postprocess) instead of the thresholded pixels.
    """
    import torch

    model.eval()
    device = next(model.parameters()).device

    def predict(windows: np.ndarray) -> np.ndarray:
        outputs = []
        with torch.no_grad():
            for start in range(0, len(windows), batch_size):
                batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
                outputs.append(torch.sigmoid(model(batch))[:, 0].float().cpu().numpy())
        return np.concatenate(outputs)

    return score_chips(
        images_dir, labels, predict, pre=parse_preprocess_params(params), names=names, thresholds=thresholds,
        post=parse_postprocess_params(params) if after_cleanup else None,
    )  # fmt: skip


def best_threshold(results: dict[float, dict[str, float]], metric: str = "f1") -> tuple[float, dict[str, float]]:
    """The threshold with the highest `metric` in a sweep, and its metrics."""
    threshold = max(results, key=lambda key: results[key][metric])
    return threshold, results[threshold]
