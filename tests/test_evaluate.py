import numpy as np

from ss_hot.dataset import BACKGROUND, IGNORE, SEAGRASS
from ss_hot.evaluate import metrics_from_counts, pixel_counts


def test_pixel_counts_leave_out_ignore_pixels():
    truth = np.array([[SEAGRASS, SEAGRASS, BACKGROUND, IGNORE]], dtype=np.uint8)
    probability = np.array([[0.9, 0.1, 0.9, 0.9]], dtype=np.float32)
    ((tp, fp, fn),) = pixel_counts(probability, truth, [0.5])
    assert (tp, fp, fn) == (1, 1, 1)  # the confident prediction on the ignore pixel is not a false positive


def test_pixel_counts_without_ignore_match_the_plain_rule():
    rng = np.random.default_rng(0)
    truth = (rng.random((32, 32)) > 0.5).astype(np.uint8)
    probability = rng.random((32, 32)).astype(np.float32)
    ((tp, fp, fn),) = pixel_counts(probability, truth, [0.5])
    predicted, is_seagrass = probability >= 0.5, truth == SEAGRASS
    assert (tp, fp, fn) == (
        (predicted & is_seagrass).sum(),
        (predicted & ~is_seagrass).sum(),
        (~predicted & is_seagrass).sum(),
    )
    assert metrics_from_counts(tp, fp, fn)["iou"] == tp / (tp + fp + fn)
