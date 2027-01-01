import numpy as np
import pytest

from conftest import CHIP_NAME, COARSE_NAME
from ss_hot.params import MODEL_GSD_M, WINDOW_PX, PreprocessParams
from ss_hot.preprocess import (
    EMPTY_MARGIN_PX,
    empty_mask,
    preprocess_chip,
    preprocess_rgb,
    read_chip,
    scale_rgb,
    stitch_windows,
    to_windows,
)
from ss_hot.tiles import chip_scale, tile_gsd_m


def test_a_training_tile_is_used_as_it_is_and_a_coarser_one_is_upscaled():
    assert tile_gsd_m(CHIP_NAME, 256) == pytest.approx(0.01845, abs=1e-5)
    assert chip_scale(CHIP_NAME, 256, MODEL_GSD_M) == 1.0
    assert chip_scale(COARSE_NAME, 256, MODEL_GSD_M) == 4.0  # x 4.057, rounded to a whole number


def test_a_scale_near_a_whole_number_is_rounded_so_the_windows_tile_exactly():
    zoom22_timor = "OAM-3561598-2196920-22.tif"  # x 2.006: 514 px and 9 windows unrounded
    assert chip_scale(zoom22_timor, 256, MODEL_GSD_M) == 2.0
    assert scale_rgb(np.zeros((256, 256, 3), dtype=np.uint8), 2.0).shape == (3, 512, 512)  # 4 windows
    zoom22_norway = "OAM-2215175-1240981-22.tif"  # x 1.04 at 59 degrees north: no whole number within 2%
    assert chip_scale(zoom22_norway, 256, MODEL_GSD_M) == pytest.approx(tile_gsd_m(zoom22_norway, 256) / MODEL_GSD_M)


def test_too_coarse_a_zoom_is_refused():
    with pytest.raises(ValueError, match="too coarse"):
        chip_scale("OAM-524288-524288-20.tif", 256, MODEL_GSD_M)  # zoom 20 needs x 8.1


def test_scaling_keeps_range_layout_and_rounds_the_size():
    rgb = np.random.default_rng(0).integers(0, 256, size=(100, 80, 3), dtype=np.uint8)
    image = scale_rgb(rgb, 0.5)
    assert image.shape == (3, 50, 40) and image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert np.array_equal(scale_rgb(rgb, 1.0), rgb.transpose(2, 0, 1) / np.float32(255))
    with pytest.raises(ValueError):
        scale_rgb(rgb[..., :2], 1.0)


def test_windows_cover_the_tile_and_stitching_returns_the_original_pixels():
    image = np.random.default_rng(1).random((3, 300, 530), dtype=np.float32)
    windows, rows, cols = to_windows(image, WINDOW_PX)
    assert windows.shape == (6, 3, WINDOW_PX, WINDOW_PX) and (rows, cols) == (2, 3)
    assert np.array_equal(windows[1, :, :256, :256], image[:, :256, 256:512])  # second window of the first row
    rgb = (image.transpose(1, 2, 0) * 255).astype(np.uint8)
    windows, meta = preprocess_rgb(rgb, 1.0)
    assert (meta.rows, meta.cols, meta.resized_height, meta.resized_width) == (2, 3, 300, 530)
    assert np.array_equal(stitch_windows(windows[:, 0], meta), scale_rgb(rgb, 1.0)[0])


def test_a_training_tile_is_one_window_and_keeps_its_georeferencing(write_chip):
    windows, meta = preprocess_chip(write_chip(), PreprocessParams())
    assert windows.shape == (1, 3, WINDOW_PX, WINDOW_PX) and meta.scale_x == 1.0
    assert str(meta.crs) == "EPSG:3857" and meta.transform.a == 1.0  # the file's own transform


def test_a_chip_without_georeferencing_has_no_crs(write_chip, tmp_path):
    _, transform, crs = read_chip(write_chip(folder=tmp_path / "plain", crs=None))
    assert crs is None and transform.a == 1.0


def test_black_pixels_are_marked_empty_and_the_mask_grows_by_the_margin():
    rgb = np.full((256, 256, 3), 120, dtype=np.uint8)
    assert empty_mask(rgb, 256, 256) is None  # all image
    rgb[:, :100] = 3  # the black corner a tile server returns outside the image (JPEG noise kept under EMPTY_MAX)
    rgb[50, 200] = (0, 0, 200)  # dark in two bands only: still image
    rgb[150:152, 180:182] = 0  # a black speck (a shadow): still image
    empty = empty_mask(rgb, 256, 256)
    assert empty[:, : 100 + EMPTY_MARGIN_PX].all() and not empty[:, 100 + EMPTY_MARGIN_PX :].any()
    assert empty_mask(rgb, 128, 128, margin_px=0)[:, :50].all()  # scaled with the chip
    _, meta = preprocess_rgb(rgb, 1.0)
    assert np.array_equal(meta.empty, empty)
