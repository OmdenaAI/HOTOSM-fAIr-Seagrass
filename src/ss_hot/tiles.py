"""OAM chip name -> ground resolution -> model input scale (no CRS, no ONNX layout).

fAIr names every chip `OAM-<x>-<y>-<z>.<ext>` after its Web-Mercator XYZ tile, so the zoom `z` and the tile row `y`
(hence the latitude) give the ground resolution.
"""

import math
import re

from .params import MAX_SCALE, SCALE_TOLERANCE

OAM_TILE_RE = re.compile(r"^OAM-(\d+)-(\d+)-(\d+)\.(tif|tiff|png|jpg|jpeg)$", re.IGNORECASE)
WEB_MERCATOR_WIDTH_M = 40075016.68558  # width of the zoom-0 tile at the equator


def parse_oam_tile(name: str) -> tuple[int, int, int]:
    """`(x, y, z)` from an OAM tile file name; anything else raises `ValueError`."""
    match = OAM_TILE_RE.match(name)
    if match is None:
        raise ValueError(f"tile name {name!r} does not match OAM-<x>-<y>-<z>.<ext>")
    x, y, z = (int(match.group(i)) for i in (1, 2, 3))
    if z > 30 or x >= 2**z or y >= 2**z:
        raise ValueError(f"tile name {name!r}: tile ({x}, {y}) is outside the zoom-{z} grid")
    return x, y, z


def tile_gsd_m(name: str, width_px: int) -> float:
    """Ground size of one tile pixel in metres, at the latitude of the tile centre."""
    _, y, z = parse_oam_tile(name)
    lat = math.atan(math.sinh(math.pi * (1 - 2 * (y + 0.5) / 2**z)))
    return WEB_MERCATOR_WIDTH_M * math.cos(lat) / 2**z / width_px


def chip_scale(name: str, width_px: int, model_gsd_m: float) -> float:
    """Factor that makes one model pixel cover `model_gsd_m` metres of ground.

    A scale within `SCALE_TOLERANCE` (relative) of a whole number is rounded to it, so a 256 px tile becomes exactly 256,
    512 or 1024 px: 1, 4 or 16 windows, where a scale of 2.006 would give 514 px and 9 windows. A tile coarser than the
    model resolution is upscaled; one that would need more than `MAX_SCALE` raises.

    >>> chip_scale("OAM-7123196-4393841-23.tif", 256, 0.0184)  # a training tile: used as it is
    1.0
    >>> chip_scale("OAM-3561598-2196920-22.tif", 256, 0.0184)  # zoom 22, Timor-Leste: x 2.006, rounded
    2.0
    """
    scale = tile_gsd_m(name, width_px) / model_gsd_m
    whole = round(scale)
    if whole >= 1 and abs(scale / whole - 1.0) <= SCALE_TOLERANCE:
        scale = float(whole)
    if scale > MAX_SCALE:
        raise ValueError(
            f"{name}: scale {scale:.1f} exceeds {MAX_SCALE}; the zoom is too coarse for this model "
            f"(tile pixel is {scale * model_gsd_m:.4f} m, model wants {model_gsd_m} m)"
        )
    return scale
