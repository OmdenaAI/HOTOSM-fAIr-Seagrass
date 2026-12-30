import json
import math

import numpy as np
import pytest

from conftest import COARSE_NAME, write_labels
from ss_hot.dataset import (
    BACKGROUND,
    IGNORE,
    SEAGRASS,
    LabelSource,
    fit_tile,
    label_object_tiles,
    scale_pair,
    spatial_split,
)
from ss_hot.params import MODEL_GSD_M, PreprocessParams
from ss_hot.tiles import chip_scale


def test_labels_are_drawn_on_each_chip_from_one_geojson(fair_dataset):
    chips, labels, names = fair_dataset
    source = LabelSource.from_path(labels.parent)  # a folder holding one GeoJSON works too
    assert len(source.polygons) == 1
    left, right = chips / names[0], chips / names[-1]
    assert (source.mask(left, 256, 256) == SEAGRASS).all() and (source.mask(right, 256, 256) == BACKGROUND).all()


def test_masks_are_drawn_at_the_scaled_size(write_chip, tmp_path):
    chip = write_chip(folder=tmp_path / "chips")
    labels = tmp_path / "labels.geojson"
    write_labels(labels, [(0, 0, 128, 128)])
    source = LabelSource.from_path(labels)
    mask = source.mask(chip, 256, 256)
    assert mask[:128, :128].min() == SEAGRASS and mask[130:, :].max() == 0 and mask[:, 130:].max() == 0
    half = source.mask(chip, 64, 64)  # drawn at the scaled size, so edges stay sharp
    assert half[:32, :32].min() == SEAGRASS and half[33:, 33:].max() == 0


def test_ignore_polygons_are_drawn_as_255_on_top_of_seagrass(write_chip, tmp_path):
    chip = write_chip(folder=tmp_path / "chips")
    labels = tmp_path / "labels.geojson"
    write_labels(labels, [(0, 0, 128, 128)], ignore=[(64, 0, 256, 64)])
    mask = LabelSource.from_path(labels).mask(chip, 256, 256)
    assert set(np.unique(mask)) == {BACKGROUND, SEAGRASS, IGNORE}
    assert (mask[:64, 64:] == IGNORE).all()  # ignore wins where it overlaps seagrass
    assert (mask[64:128, :128] == SEAGRASS).all() and (mask[:64, :64] == SEAGRASS).all()
    assert (mask[130:, 130:] == BACKGROUND).all()


def test_labels_without_ignore_polygons_stay_0_1(fair_dataset):
    chips, labels, names = fair_dataset
    source = LabelSource.from_path(labels)
    assert source.values is None
    assert set(np.unique(source.mask(chips / names[0], 256, 256))) <= {BACKGROUND, SEAGRASS}


def test_a_chip_without_georeferencing_is_refused(write_chip, tmp_path):
    labels = tmp_path / "labels.geojson"
    write_labels(labels, [(0, 0, 10, 10)])
    with pytest.raises(ValueError, match="no CRS"):
        LabelSource.from_path(labels).mask(write_chip(folder=tmp_path / "plain", crs=None), 8, 8)


def test_scale_pair_keeps_a_training_chip_and_upscales_a_coarse_one(fair_dataset, write_chip, tmp_path):
    chips, labels, names = fair_dataset
    source = LabelSource.from_path(labels)
    image, mask = scale_pair(chips / names[0], source, PreprocessParams())
    assert image.shape == (3, 256, 256) and (mask == SEAGRASS).all()
    coarse = write_chip(name=COARSE_NAME, folder=tmp_path / "coarse")  # over the labelled left column
    image, mask = scale_pair(coarse, source, PreprocessParams())
    side = round(256 * chip_scale(COARSE_NAME, 256, MODEL_GSD_M))
    assert image.shape == (3, side, side) and mask.shape == (side, side) and (mask == SEAGRASS).all()


def test_fit_tile_crops_a_larger_chip_and_reflects_a_smaller_one_with_its_labels():
    image = np.random.default_rng(0).random((3, 300, 700), dtype=np.float32)
    mask = (np.arange(700)[None, :] < 350).repeat(300, axis=0).astype(np.uint8)
    cropped_image, cropped_mask = fit_tile(image, mask, 256, np.random.default_rng(0))
    assert cropped_image.shape == (3, 256, 256) and cropped_mask.shape == (256, 256)
    small_image, small_mask = image[:, :200, :200], mask[:200, :200].copy()
    small_mask[:, 150:] = BACKGROUND
    padded_image, padded_mask = fit_tile(small_image, small_mask, 256)
    assert np.array_equal(padded_mask[:200, 200:], small_mask[:, :143:-1])  # mirrored with the image
    assert np.array_equal(padded_image[0, :200, 200:], small_image[0, :, :143:-1])
    assert np.array_equal(fit_tile(image[:, :256, :256], mask[:256, :256], 256)[1], mask[:256, :256])


def test_spatial_split_keeps_blocks_together():
    names = [f"OAM-{x}-{y}-22.tif" for x in range(8) for y in range(8)]
    train, val = spatial_split(names, 0.25, seed=1, block_size=4)
    assert len(val) == 16 and not set(train) & set(val)
    blocks = {(int(n.split("-")[1]) // 4, int(n.split("-")[2]) // 4) for n in val}
    assert len(blocks) == 1


def _tile_box(x, y, z):
    """The lon/lat ring of tile (x, y, z), shrunk a little so it touches only that tile."""
    n = 2**z
    lon = lambda col: col / n * 360 - 180
    lat = lambda row: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * row / n))))
    w, e, north, south = lon(x + 0.1), lon(x + 0.9), lat(y + 0.1), lat(y + 0.9)
    return [[w, south], [e, south], [e, north], [w, north], [w, south]]


def _labels(tmp_path, pieces):
    features = [
        {"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [_tile_box(*tile)]}}
        for tile, props in pieces
    ]
    path = tmp_path / "labels.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


X, Y = 3561584, 2196912  # zoom-22 tiles near Hera, Timor-Leste, at a block corner
GRID = [f"OAM-{x}-{y}-22.tif" for x in range(X, X + 16) for y in range(Y, Y + 16)]  # 16 blocks of 4 x 4


def test_an_object_cut_across_blocks_stays_on_one_side(tmp_path):
    # one meadow (OSM way 7) cut into a piece on each side of a block border, as fAIr's per-tile labels are
    labels = _labels(tmp_path, [((X + 3, Y + 4, 22), {"osm_type": "ways_poly", "osm_id": 7}),
                                ((X + 4, Y + 4, 22), {"osm_type": "ways_poly", "osm_id": 7})])  # fmt: skip
    assert label_object_tiles(labels, 22) == [{(X + 3, Y + 4), (X + 4, Y + 4)}]
    for seed in range(20):
        train, val = spatial_split(GRID, 0.25, seed, labels=labels)
        sides = {f"OAM-{X + 3}-{Y + 4}-22.tif" in val, f"OAM-{X + 4}-{Y + 4}-22.tif" in val}
        assert len(sides) == 1, seed  # both pieces in train or both in validation
        assert not set(train) & set(val)


def test_a_polygon_without_an_osm_id_is_its_own_object(tmp_path):
    labels = _labels(tmp_path, [((X + 3, Y + 4, 22), {}), ((X + 4, Y + 4, 22), {})])
    assert sorted(map(sorted, label_object_tiles(labels, 22))) == [[(X + 3, Y + 4)], [(X + 4, Y + 4)]]


def test_the_gap_leaves_no_train_chip_next_to_validation():
    train, val = spatial_split(GRID, 0.25, 3, gap=1)
    xy = lambda name: tuple(int(v) for v in name.split("-")[1:3])
    val_xy = {xy(name) for name in val}
    assert val and train
    assert all(max(abs(x - a), abs(y - b)) > 1 for x, y in map(xy, train) for a, b in val_xy)
    assert len(train) + len(val) < len(GRID)  # the gap chips are in neither side


def test_a_large_group_does_not_swell_validation(tmp_path):
    # one meadow joins 10 of the 16 blocks: sending it to validation would make validation 62% of the chips
    pieces = [
        ((X + 4 * bx, Y + 4 * by, 22), {"osm_type": "ways_poly", "osm_id": 1})
        for bx in range(4)
        for by in range(3)
        if bx * 3 + by < 10
    ]
    labels = _labels(tmp_path, pieces)
    for seed in range(30):
        train, val = spatial_split(GRID, 0.2, seed, labels=labels)
        assert len(val) <= 1.5 * int(len(GRID) * 0.2) + 1, seed  # within VAL_OVERSHOOT of the share
        assert all(
            f"OAM-{X + 4 * bx}-{Y + 4 * by}-22.tif" in train for bx in range(4) for by in range(3) if bx * 3 + by < 10
        )


def test_plain_blocks_keep_the_old_rule():
    names = [f"OAM-{X + x}-{Y + y}-22.tif" for x in range(8) for y in range(4)]  # two 4 x 4 blocks
    train, val = spatial_split(names, 0.2, 1, block_size=4)
    assert len(train) == len(val) == 16  # one block each, though 16 is twice the 20% share


def test_a_sliver_piece_still_joins_its_tile(tmp_path):
    n = 2**22
    lon = lambda col: col / n * 360 - 180  # a zero-width sliver in tile (X + 3, Y + 4), next to a normal piece
    lat = lambda row: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * row / n))))
    sliver = [
        [lon(X + 3.5), lat(Y + 4.2)],
        [lon(X + 3.5), lat(Y + 4.8)],
        [lon(X + 3.5), lat(Y + 4.5)],
        [lon(X + 3.5), lat(Y + 4.2)],
    ]
    features = [
        {"type": "Feature", "properties": {"osm_type": "ways_poly", "osm_id": 9}, "geometry": {"type": "Polygon", "coordinates": [sliver]}},
        {"type": "Feature", "properties": {"osm_type": "ways_poly", "osm_id": 9},
         "geometry": {"type": "Polygon", "coordinates": [_tile_box(X + 4, Y + 4, 22)]}},
    ]  # fmt: skip
    path = tmp_path / "labels.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    assert label_object_tiles(path, 22) == [{(X + 3, Y + 4), (X + 4, Y + 4)}]
