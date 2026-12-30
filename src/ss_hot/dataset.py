"""Dataset helpers for the seagrass model (numpy, pyproj and rasterio only, no torch; safe to import at serving time).

The fAIr layout: georeferenced RGB GeoTIFF chips `OAM-<x>-<y>-<z>.tif` and one `labels.geojson` of seagrass polygons
(`LabelSource`). Each chip's labels become a `uint8` mask of `BACKGROUND` (0) and `SEAGRASS` (1), drawn at the size of
the chip scaled exactly as at serving time (`scale_pair`); a chip at the training zoom is not resampled. One chip is
one training sample (`fit_tile`).

A feature with the property `"label": "ignore"` is drawn as `IGNORE` (255) on top: pixels that are not annotated, which
the loss and the scores skip. fAIr labels have no such features, so their masks stay 0/1. Sparsely annotated
pretraining sets (MASSIMAL, `data_prep/prepare_massimal.py`) use it.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from affine import Affine
from pyproj import Transformer
from rasterio.features import rasterize

from .params import PreprocessParams
from .preprocess import read_chip, scale_rgb
from .tiles import OAM_TILE_RE, chip_scale

CHIP_PATTERNS = ("*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg")
BACKGROUND, SEAGRASS, IGNORE = 0, 1, 255
IGNORE_LABEL = "ignore"  # feature property `label` that marks a not-annotated polygon
# fAIr sets `label` to the class value of the model class a feature matched; background features are left out.
BACKGROUND_LABELS = (BACKGROUND, str(BACKGROUND), "background")


def list_chip_paths(root: str | Path, names: Sequence[str] | None = None) -> list[Path]:
    """RGB chips in a folder, sorted; with `names`, only those (a missing name raises)."""
    folder = Path(root)
    paths = sorted(path for pattern in CHIP_PATTERNS for path in folder.glob(pattern) if path.is_file())
    if names is not None:
        wanted = set(names)
        paths = [path for path in paths if path.name in wanted]
        missing = wanted - {path.name for path in paths}
        if missing:
            raise ValueError(f"{len(missing)} named chips not found in {folder}, e.g. {sorted(missing)[:3]}")
    return paths


VAL_OVERSHOOT = 1.5  # validation may hold at most this times `val_ratio` of the chips


def _tile_xy(name: str) -> tuple[int, int, int]:
    match = OAM_TILE_RE.match(name)
    if match is None:
        raise ValueError(f"chip name {name!r} does not match OAM-<x>-<y>-<z>.<ext>")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def label_object_tiles(labels_geojson: str | Path, zoom: int) -> list[set[tuple[int, int]]]:
    """The zoom-`zoom` OAM tiles each labelled object touches.

    An object is one OSM feature: pieces sharing `osm_type` and `osm_id` (labels cut per tile keep them) are one
    object; a feature without an OSM id is its own object. Pieces marked `"label": "ignore"` or background are left out.
    """
    collection = json.loads(Path(labels_geojson).read_text(encoding="utf-8"))
    crs = (collection.get("crs") or {}).get("properties", {}).get("name") or "EPSG:4326"
    to_lonlat = (
        None
        if crs in ("EPSG:4326", "urn:ogc:def:crs:OGC:1.3:CRS84")
        else Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    )
    n = 2**zoom
    objects: dict[Any, set[tuple[int, int]]] = {}
    for index, feature in enumerate(collection.get("features") or []):
        geometry = (feature or {}).get("geometry") or {}
        properties = (feature or {}).get("properties") or {}
        if properties.get("label") in (*BACKGROUND_LABELS, IGNORE_LABEL):
            continue
        parts = {"Polygon": [geometry.get("coordinates")], "MultiPolygon": geometry.get("coordinates")}.get(
            geometry.get("type"), []
        )
        key = (properties.get("osm_type"), properties["osm_id"]) if properties.get("osm_id") is not None else index
        tiles = objects.setdefault(key, set())
        for rings in parts or []:
            if not rings:
                continue
            exterior = np.asarray(rings[0], dtype=float)[:, :2]
            lon, lat = to_lonlat.transform(exterior[:, 0], exterior[:, 1]) if to_lonlat else exterior.T
            lat = np.clip(lat, -85.0511287798, 85.0511287798)  # the Web Mercator limit
            fx = (np.asarray(lon) + 180) / 360 * n
            fy = (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * n
            x0, y0 = int(np.floor(fx.min())), int(np.floor(fy.min()))
            width, height = int(np.floor(fx.max())) - x0 + 1, int(np.floor(fy.max())) - y0 + 1
            ring = np.column_stack([fx - x0, fy - y0]).tolist()
            touched = rasterize(
                [({"type": "Polygon", "coordinates": [ring]}, 1)], out_shape=(height, width), all_touched=True
            )
            tiles.update((x0 + int(c), y0 + int(r)) for r, c in zip(*np.nonzero(touched), strict=True))
            tiles.add(
                (int(np.floor(fx.mean())), int(np.floor(fy.mean())))
            )  # a sliver too thin to rasterise still counts
    return [tiles for tiles in objects.values() if tiles]


def spatial_split(
    chip_names: Sequence[str],
    val_ratio: float,
    seed: int,
    *,
    block_size: int = 4,
    labels: str | Path | None = None,
    gap: int = 0,
) -> tuple[list[str], list[str]]:
    """Block-spatial split on OAM tile coordinates: whole `(x // K, y // K)` blocks go to one side.

    Neighbouring chips share meadows cut at chip borders, so a random chip split leaks. With `labels`, the split is
    object-aware: blocks that share a labelled object (`label_object_tiles`) form one group, and whole groups go to one
    side, so no meadow is cut between train and validation. A group goes to validation only while validation stays
    within `VAL_OVERSHOOT` times its share; larger groups stay in train (validation can then come out empty, and the
    caller falls back to the plain blocks).
    With `gap`, train chips within `gap` tiles of a validation chip are left out of both sides. Returns sorted
    `(train, validation)` name lists; every name must be `OAM-x-y-z.ext`.
    """
    blocks: dict[tuple[int, int], list[str]] = {}
    coords: dict[str, tuple[int, int]] = {}
    for name in chip_names:
        x, y, _ = _tile_xy(name)
        coords[name] = (x, y)
        blocks.setdefault((x // block_size, y // block_size), []).append(name)
    parent = {key: key for key in blocks}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    if labels is not None and chip_names:
        zoom = _tile_xy(chip_names[0])[2]
        for tiles in label_object_tiles(labels, zoom):
            touched = sorted({(x // block_size, y // block_size) for x, y in tiles} & blocks.keys())
            for key in touched[1:]:
                parent[find(key)] = find(touched[0])
    groups: dict[tuple[int, int], list[str]] = {}
    for key, names in blocks.items():
        groups.setdefault(find(key), []).extend(names)
    order = sorted(groups)
    np.random.default_rng(seed).shuffle(order)
    target = max(1, int(len(chip_names) * val_ratio)) if chip_names else 0
    train: list[str] = []
    val: list[str] = []
    # a large group of joined blocks must not swell validation far past its share; plain blocks keep the old rule
    cap = max(target, math.ceil(target * VAL_OVERSHOOT)) if labels is not None else len(chip_names)
    for key in order:
        group = groups[key]
        (val if len(val) < target and len(val) + len(group) <= cap else train).extend(group)
    if gap > 0 and val:
        near = {
            (x + dx, y + dy)
            for x, y in (coords[name] for name in val)
            for dx in range(-gap, gap + 1)
            for dy in range(-gap, gap + 1)
        }
        train = [name for name in train if coords[name] not in near]
    return sorted(train), sorted(val)


# --- labels: one GeoJSON of seagrass polygons ---


def _find_labels_geojson(labels: str | Path) -> Path:
    """The labels file: the path itself if it is a `.geojson` / `.json` file, else the one such file under a folder."""
    root = Path(labels)
    if root.is_file() and root.suffix.lower() in (".geojson", ".json"):
        return root
    matches = sorted(root.rglob("*.geojson")) or sorted(root.rglob("*.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one .geojson (or .json) in {root}, found {len(matches)}")
    return matches[0]


def read_label_polygons(labels_geojson: str | Path) -> tuple[list[list[np.ndarray]], str]:
    """The polygons of a GeoJSON (a multipolygon gives one per part) as ring lists, plus the file's CRS name."""
    polygons, _, crs = read_label_features(labels_geojson)
    return polygons, crs


def read_label_features(labels_geojson: str | Path) -> tuple[list[list[np.ndarray]], list[int], str]:
    """Like `read_label_polygons`, plus each polygon's mask value: `IGNORE` for `"label": "ignore"`, else `SEAGRASS`."""
    collection = json.loads(Path(labels_geojson).read_text(encoding="utf-8"))
    if not isinstance(collection, dict) or collection.get("type") != "FeatureCollection":
        raise ValueError("labels file must be a GeoJSON FeatureCollection")
    polygons: list[list[np.ndarray]] = []
    values: list[int] = []
    for feature in collection.get("features") or []:
        geometry = feature.get("geometry") if isinstance(feature, dict) else None
        if not isinstance(geometry, dict):
            continue
        properties = feature.get("properties") or {}
        label = properties.get("label") if isinstance(properties, dict) else None
        if label in BACKGROUND_LABELS:
            continue
        value = IGNORE if label == IGNORE_LABEL else SEAGRASS
        parts = {"Polygon": [geometry.get("coordinates")], "MultiPolygon": geometry.get("coordinates")}.get(
            geometry.get("type"), []
        )
        for rings in parts or []:
            if rings:
                polygons.append([np.asarray(ring, dtype=float)[:, :2] for ring in rings])
                values.append(value)
    crs = (
        collection.get("crs", {}).get("properties", {}).get("name") if isinstance(collection.get("crs"), dict) else None
    )
    return polygons, values, crs or "EPSG:4326"


@dataclass
class LabelSource:
    """The seagrass polygons of one labels GeoJSON (the fAIr layout: `chips/` plus `labels.geojson`).

    The polygons are reprojected once per chip CRS and kept with their bounding boxes, so drawing one chip's mask only
    touches the polygons near it.
    """

    polygons: list[list[np.ndarray]]
    crs: str = "EPSG:4326"
    values: list[int] | None = None  # mask value per polygon (`SEAGRASS` or `IGNORE`); None = all `SEAGRASS`
    _projected: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_path(cls, labels: str | Path) -> "LabelSource":
        """A `.geojson` file, or a folder holding exactly one."""
        polygons, values, crs = read_label_features(_find_labels_geojson(labels))
        return cls(polygons=polygons, crs=crs, values=values if IGNORE in values else None)

    def _in_crs(self, crs: Any) -> tuple[list[list[np.ndarray]], np.ndarray]:
        key = str(crs)
        if key not in self._projected:
            polygons = self.polygons
            if key != str(self.crs):
                to_chip = Transformer.from_crs(self.crs, crs, always_xy=True).transform
                polygons = [[np.column_stack(to_chip(r[:, 0], r[:, 1])) for r in rings] for rings in polygons]
            bounds = np.array([[*rings[0].min(axis=0), *rings[0].max(axis=0)] for rings in polygons])
            self._projected[key] = (polygons, bounds.reshape(-1, 4))
        return self._projected[key]

    def mask(self, chip_path: str | Path, height: int, width: int) -> np.ndarray:
        """The mask of a georeferenced chip, drawn at `(height, width)` (the scaled chip).

        Seagrass polygons are drawn first and ignore polygons last, so a pixel in both is ignored.
        """
        import rasterio

        with rasterio.open(chip_path) as src:
            if src.crs is None:
                raise ValueError(f"{chip_path} has no CRS; fAIr chips are georeferenced GeoTIFFs")
            t, crs, (west, south, east, north) = src.transform, src.crs, src.bounds
            sx, sy = src.width / width, src.height / height
        polygons, bounds = self._in_crs(crs)
        near = (bounds[:, 0] <= east) & (bounds[:, 2] >= west) & (bounds[:, 1] <= north) & (bounds[:, 3] >= south)
        values = self.values or [SEAGRASS] * len(polygons)
        order = sorted(np.flatnonzero(near), key=lambda i: values[i] == IGNORE)  # ignore drawn last, on top
        shapes = [
            ({"type": "Polygon", "coordinates": [ring.tolist() for ring in polygons[i]]}, values[i]) for i in order
        ]
        if not shapes:
            return np.zeros((height, width), dtype=np.uint8)
        transform = Affine(t.a * sx, t.b * sy, t.c, t.d * sx, t.e * sy, t.f)  # the chip's transform, scaled pixels
        return rasterize(shapes, out_shape=(height, width), transform=transform, fill=BACKGROUND, dtype="uint8")


def scale_pair(chip_path: str | Path, labels: LabelSource, pre: PreprocessParams) -> tuple[np.ndarray, np.ndarray]:
    """A chip scaled exactly as at serving time and its mask at that size: `(3, H', W')` float32, `(H', W')` uint8."""
    path = Path(chip_path)
    rgb, _, _ = read_chip(path)
    image = scale_rgb(rgb, chip_scale(path.name, rgb.shape[1], pre.model_gsd_m))
    return image, labels.mask(path, image.shape[1], image.shape[2])


def fit_tile(
    image: np.ndarray, mask: np.ndarray, window: int, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """A pair as exactly `window` x `window`: a crop (at random with `rng`, else the top-left) of a larger chip, or a
    reflection of a smaller one. The mask is reflected with the image, so the padding carries true labels.

    A 256 px chip at the training zoom is returned as it is.
    """
    _, h, w = image.shape
    top = int(rng.integers(0, h - window + 1)) if rng is not None and h > window else 0
    left = int(rng.integers(0, w - window + 1)) if rng is not None and w > window else 0
    image = image[:, top : top + window, left : left + window]
    mask = mask[top : top + window, left : left + window]
    pad_h, pad_w = window - image.shape[1], window - image.shape[2]
    if pad_h or pad_w:
        image = np.pad(image, ((0, 0), (0, pad_h), (0, pad_w)), mode="symmetric")
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="symmetric")
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def load_label_source(labels: str | Path | LabelSource) -> LabelSource:
    return labels if isinstance(labels, LabelSource) else LabelSource.from_path(labels)
