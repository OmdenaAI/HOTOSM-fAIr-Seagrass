"""Inference with a fake ONNX session: `predict_session` gives probabilities; `postprocess_outputs` gives GeoJSON."""

import subprocess
import sys

import numpy as np
import pytest

from conftest import CHIP_NAME, COARSE_NAME, FakeSession
from ss_hot import postprocess_outputs, predict_session
from ss_hot.params import WINDOW_PX
from ss_hot.serve import WINDOW_BATCH, list_images, run_windows


def test_a_training_tile_is_one_window_and_a_coarse_one_is_upscaled(write_chip, tmp_path):
    folder = tmp_path / "chips"
    write_chip(name=CHIP_NAME, folder=folder)
    write_chip(name=COARSE_NAME, folder=folder)
    session = FakeSession(0.9)
    outputs = predict_session(session, folder, {})
    assert [path.name for path, _, _ in outputs] == sorted(p.name for p in folder.iterdir())
    for _, probability, meta in outputs:
        assert probability.shape == (meta.resized_height, meta.resized_width)
    assert {shape[1:] for shape in session.shapes} == {(3, WINDOW_PX, WINDOW_PX)}
    # the training tile: 256 px, 1 window; the coarse tile: x 4.057 rounded to 4, so 1024 px and 4 x 4 = 16 windows
    # (1039 px and 25 windows unrounded), sent WINDOW_BATCH (4) at a time
    assert sorted(shape[0] for shape in session.shapes) == sorted([1] + [4] * 4)


class EchoSession(FakeSession):
    """Returns each window's first channel, so the output shows which window went where."""

    def run(self, _outputs, feeds):
        self.shapes.append(feeds["image"].shape)
        return [feeds["image"][:, 0].copy()]


@pytest.mark.parametrize("count", [1, 3, 4, 5, 25])
def test_windows_in_batches_give_the_same_probabilities_as_one_call(count):
    windows = np.random.default_rng(count).random((count, 3, 8, 8), dtype=np.float32)
    session = EchoSession()
    out = run_windows(session, windows)
    assert np.array_equal(out, run_windows(EchoSession(), windows, batch=count))
    assert np.array_equal(out, windows[:, 0])
    assert max(shape[0] for shape in session.shapes) <= WINDOW_BATCH
    assert len(session.shapes) == -(-count // WINDOW_BATCH)


def test_window_batch_must_be_positive():
    with pytest.raises(ValueError):
        run_windows(EchoSession(), np.zeros((2, 3, 8, 8), np.float32), batch=0)


def test_predict_then_postprocess_is_one_feature_collection(write_chip, tmp_path):
    folder = tmp_path / "chips"
    write_chip(name=CHIP_NAME, folder=folder)
    collection = postprocess_outputs(predict_session(FakeSession(0.9), folder, None), None)
    assert collection["type"] == "FeatureCollection" and len(collection["features"]) == 1
    feature = collection["features"][0]
    assert feature["properties"]["class"] == 1 and feature["properties"]["confidence"] == 0.9
    empty = postprocess_outputs(predict_session(FakeSession(), folder, None), None)
    assert empty == {"type": "FeatureCollection", "features": []}


def test_no_polygons_where_the_chip_has_no_imagery(write_chip, tmp_path):
    import rasterio

    folder = tmp_path / "chips"
    path = write_chip(name=CHIP_NAME, folder=folder)
    with rasterio.open(path, "r+") as chip:  # the left part outside the OAM image: black
        data = chip.read()
        data[:, :, :150] = 0
        chip.write(data)
    ((_, probability, _),) = predict_session(FakeSession(0.9), folder, None)
    # FakeSession plants 0.9 in rows and columns 100-199; the black part and a 3 px margin are cut out of it
    assert (probability[:, :153] == 0).all() and (probability[100:200, 153:200] == np.float32(0.9)).all()


def test_an_empty_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_images(tmp_path)


def test_the_serving_path_does_not_import_torch():
    code = (
        "import sys, ss_hot, ss_hot.evaluate; "
        "assert not any(m.split('.')[0] in ('torch', 'timm') for m in sys.modules), 'heavy import'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_scores_through_a_session(fair_dataset):
    from ss_hot.evaluate import best_threshold, score_session

    chips, labels, _ = fair_dataset
    results = score_session(FakeSession(), images_dir=chips, labels=labels, params={}, thresholds=(0.3, 0.5))
    assert set(results) == {0.3, 0.5}
    metrics = results[0.5]
    assert metrics["tp"] == 0 and metrics["fn"] == 2 * 256 * 256 and metrics["iou"] == 0.0
    assert best_threshold(results)[0] in (0.3, 0.5)
    assert np.isfinite(metrics["precision"])
