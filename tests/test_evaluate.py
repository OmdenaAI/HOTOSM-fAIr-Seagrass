import numpy as np

from ss_hot.dataset import BACKGROUND, IGNORE, SEAGRASS
from ss_hot.evaluate import cleaned_counts, cleaned_mask, metrics_from_counts, pixel_counts
from ss_hot.params import MODEL_GSD_M, PostprocessParams


def test_pixel_counts_leave_out_ignore_pixels():
    truth = np.array([[SEAGRASS, SEAGRASS, BACKGROUND, IGNORE]], dtype=np.uint8)
    probability = np.array([[0.9, 0.1, 0.9, 0.9]], dtype=np.float32)
    ((tp, fp, fn, tn),) = pixel_counts(probability, truth, [0.5])
    assert (tp, fp, fn, tn) == (1, 1, 1, 0)  # the confident prediction on the ignore pixel is not a false positive


def test_pixel_counts_without_ignore_match_the_plain_rule():
    rng = np.random.default_rng(0)
    truth = (rng.random((32, 32)) > 0.5).astype(np.uint8)
    probability = rng.random((32, 32)).astype(np.float32)
    ((tp, fp, fn, tn),) = pixel_counts(probability, truth, [0.5])
    predicted, is_seagrass = probability >= 0.5, truth == SEAGRASS
    assert (tp, fp, fn, tn) == (
        (predicted & is_seagrass).sum(),
        (predicted & ~is_seagrass).sum(),
        (~predicted & is_seagrass).sum(),
        (~predicted & ~is_seagrass).sum(),
    )
    metrics = metrics_from_counts(tp, fp, fn, tn)
    assert metrics["iou"] == tp / (tp + fp + fn)
    assert metrics["background_iou"] == tn / (tn + fp + fn)
    assert metrics["mean_iou"] == (metrics["iou"] + metrics["background_iou"]) / 2


def test_mean_iou_does_not_reward_marking_every_pixel():
    truth = np.array([[SEAGRASS] * 3 + [BACKGROUND] * 2], dtype=np.uint8)  # 60% seagrass
    everything = metrics_from_counts(*pixel_counts(np.ones((1, 5), dtype=np.float32), truth, [0.5])[0].tolist())
    assert everything["iou"] == 0.6  # seagrass IoU alone scores marking every pixel at the seagrass share
    assert everything["background_iou"] == 0.0
    assert everything["mean_iou"] == 0.3


def test_a_clean_square_survives_the_cleanup_pixel_for_pixel():
    probability = np.zeros((128, 128), dtype=np.float32)
    probability[20:100, 30:90] = 0.9
    mask = cleaned_mask(probability, 0.5, PostprocessParams(simplify_m=0.0), MODEL_GSD_M)
    assert (mask == (probability >= 0.5)).all()  # rasterising the traced polygon gives back the same pixels


def test_scoring_after_cleanup_drops_specks_the_user_never_gets():
    truth = np.full((128, 128), BACKGROUND, dtype=np.uint8)
    truth[20:100, 30:90] = SEAGRASS
    probability = np.zeros((128, 128), dtype=np.float32)
    probability[20:100, 30:90] = 0.9
    probability[5:8, 5:8] = 0.9  # a 3 x 3 px speck, far under min_area_m2 (0.25 m2 is about 740 model pixels)
    ((_, raw_fp, _, _),) = pixel_counts(probability, truth, [0.5])
    ((tp, fp, fn, _),) = cleaned_counts(probability, truth, [0.5], PostprocessParams(simplify_m=0.0), MODEL_GSD_M)
    assert raw_fp == 9  # the thresholded pixels count the speck as false positives
    assert (tp, fp, fn) == (80 * 60, 0, 0)  # the cleaned polygons do not
