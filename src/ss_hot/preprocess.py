"""Tile -> model input: a resize to the model's ground resolution only when needed, then fixed-size windows.

1. `scale_rgb`: RGB uint8 `(H, W, 3)` -> float32 `(3, H', W')` in [0, 1]; a tile at the model resolution (scale 1, the
   training zoom) is not resampled, a coarser one is upscaled once (`H' = round(H * scale)`).
2. `to_windows`: pad the scaled tile (reflected image) to whole `WINDOW_PX` windows -> `(N, 3, WINDOW_PX, WINDOW_PX)`;
   a 256 px tile at the model resolution is exactly one window.

The ONNX graph normalises (ImageNet statistics) itself, so this module only scales, pads and cuts. `stitch_windows`
puts the per-window probabilities back together and crops the padding, giving one `(H', W')` probability per chip;
`PreprocessMeta` then maps it back to chip pixels and to the map.

Empty imagery: where a tile server has no image (outside an OAM layer's footprint) the chip is black. `empty_mask`
marks those pixels (all three bands at most `EMPTY_MAX`, in areas at least `EMPTY_MIN_PX` wide) in model pixels, grown by `EMPTY_MARGIN_PX`, and serving sets
their probability to 0, so polygons stop at the image edge instead of spilling over the black corners of edge tiles.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .params import WINDOW_PX, PreprocessParams
from .tiles import chip_scale

EMPTY_MAX = 8  # a pixel this dark in all three bands is no imagery (black, with the noise of a JPEG chip)
EMPTY_MIN_PX = 5  # chip pixels: a black area must be at least this wide to be a gap in the imagery
EMPTY_MARGIN_PX = 3  # model pixels (about 5.5 cm) also dropped around it: the image edge and its JPEG ringing


@dataclass(frozen=True)
class PreprocessMeta:
    """Everything needed to map a prediction back to chip pixels and then to the map."""

    width: int  # source chip, pixels
    height: int
    resized_width: int  # scaled chip (model pixels), before padding
    resized_height: int
    rows: int  # windows down and across the padded chip
    cols: int
    transform: Any = None  # the chip's affine transform
    crs: Any = None
    empty: Any = None  # (H', W') bool, True where the chip has no imagery; None when it is all image

    @property
    def scale_x(self) -> float:
        return self.resized_width / self.width

    @property
    def scale_y(self) -> float:
        return self.resized_height / self.height


def read_chip(image_path: str | Path) -> tuple[np.ndarray, Any, Any]:
    """Bands 1-3 as uint8 `(H, W, 3)` RGB plus the chip's affine transform and CRS.

    fAIr chips are GeoTIFFs. A file without georeferencing gets the identity transform and no CRS; its polygons stay in
    chip pixels.
    """
    import rasterio

    with rasterio.open(image_path) as src:
        if src.count < 3:
            raise ValueError(f"{image_path}: expected >= 3 bands (RGB), found {src.count}")
        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
        return np.clip(rgb, 0, 255).astype(np.uint8), src.transform, src.crs


def scale_rgb(rgb_hwc: np.ndarray, scale: float) -> np.ndarray:
    """RGB uint8 `(H, W, 3)` -> float32 `(3, H', W')` in [0, 1], one bilinear resize (antialiased when shrinking)."""
    if rgb_hwc.ndim != 3 or rgb_hwc.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB array, got shape {rgb_hwc.shape}")
    h, w, _ = rgb_hwc.shape
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    chw = rgb_hwc.astype(np.float32).transpose(2, 0, 1) / 255.0
    if (new_h, new_w) == (h, w):
        return chw
    resized = np.empty((3, new_h, new_w), dtype=np.float32)
    for channel in range(3):
        resized[channel] = np.asarray(
            Image.fromarray(chw[channel], mode="F").resize((new_w, new_h), Image.Resampling.BILINEAR)
        )
    return np.clip(resized, 0.0, 1.0)


def _spread(mask: np.ndarray, radius: int, grow: bool) -> np.ndarray:
    """Grow (`grow`) or shrink a bool mask by `radius` pixels with a square window; the chip edge counts as inside, so
    shrinking keeps an empty area that runs off the chip."""
    if radius <= 0:
        return mask
    h, w = mask.shape
    padded = np.pad(mask, radius, constant_values=not grow)
    out = np.zeros_like(mask) if grow else np.ones_like(mask)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            if grow:
                out |= padded[dy : dy + h, dx : dx + w]
            else:
                out &= padded[dy : dy + h, dx : dx + w]
    return out


def empty_mask(rgb_hwc: np.ndarray, height: int, width: int, margin_px: int = EMPTY_MARGIN_PX) -> np.ndarray | None:
    """Pixels without imagery as a `(height, width)` bool mask in model pixels; None when the chip has none.

    A pixel is empty when all its bands are at most `EMPTY_MAX`. Dark specks smaller than `EMPTY_MIN_PX` across (a
    shadow, a dark stone) are image, not a gap, so the mask is opened first; it is then grown by `margin_px`.
    """
    dark = (rgb_hwc <= EMPTY_MAX).all(axis=2)
    empty = _spread(_spread(dark, EMPTY_MIN_PX // 2, grow=False), EMPTY_MIN_PX // 2, grow=True)
    if not empty.any():
        return None
    if empty.shape != (height, width):
        empty = np.asarray(Image.fromarray(empty).resize((width, height), Image.Resampling.NEAREST))
    return _spread(empty, margin_px, grow=True)


def window_grid(height: int, width: int, window: int = WINDOW_PX) -> tuple[int, int]:
    """Rows and columns of `window`-sized windows that cover a `height` x `width` image."""
    return max(1, -(-height // window)), max(1, -(-width // window))


def to_windows(image: np.ndarray, window: int = WINDOW_PX) -> tuple[np.ndarray, int, int]:
    """`(3, H, W)` -> `(rows * cols, 3, window, window)`, padded bottom and right with a reflection of the image."""
    _, h, w = image.shape
    rows, cols = window_grid(h, w, window)
    padded = np.pad(image, ((0, 0), (0, rows * window - h), (0, cols * window - w)), mode="symmetric")
    windows = padded.reshape(3, rows, window, cols, window).transpose(1, 3, 0, 2, 4).reshape(-1, 3, window, window)
    return np.ascontiguousarray(windows, dtype=np.float32), rows, cols


def stitch_grid(probabilities: np.ndarray, height: int, width: int) -> np.ndarray:
    """`(rows * cols, window, window)` window outputs -> the `(height, width)` image they cover (padding cut)."""
    windows = np.asarray(probabilities, dtype=np.float32)
    window = windows.shape[-1]
    rows, cols = window_grid(height, width, window)
    full = windows.reshape(rows, cols, window, window).transpose(0, 2, 1, 3)
    return full.reshape(rows * window, cols * window)[:height, :width]


def stitch_windows(probabilities: np.ndarray, meta: PreprocessMeta) -> np.ndarray:
    """`(rows * cols, window, window)` window outputs -> the `(H', W')` probability of the scaled tile (padding cut)."""
    return stitch_grid(probabilities, meta.resized_height, meta.resized_width)


def preprocess_rgb(
    rgb_hwc: np.ndarray, scale: float, *, transform: Any = None, crs: Any = None, window: int = WINDOW_PX
) -> tuple[np.ndarray, PreprocessMeta]:
    """RGB uint8 chip -> `(N, 3, window, window)` float32 windows in [0, 1] plus `PreprocessMeta`."""
    image = scale_rgb(rgb_hwc, scale)
    windows, rows, cols = to_windows(image, window)
    meta = PreprocessMeta(
        width=rgb_hwc.shape[1], height=rgb_hwc.shape[0], resized_width=image.shape[2],
        resized_height=image.shape[1], rows=rows, cols=cols, transform=transform, crs=crs,
        empty=empty_mask(rgb_hwc, image.shape[1], image.shape[2]),
    )  # fmt: skip
    return windows, meta


def preprocess_chip(image_path: str | Path, cfg: PreprocessParams | None = None) -> tuple[np.ndarray, PreprocessMeta]:
    """Read a tile named `OAM-<x>-<y>-<z>.<ext>`, derive the scale from its zoom, preprocess it."""
    cfg = cfg or PreprocessParams()
    rgb, transform, crs = read_chip(image_path)
    scale = chip_scale(Path(image_path).name, rgb.shape[1], cfg.model_gsd_m)
    return preprocess_rgb(rgb, scale, transform=transform, crs=crs)
