"""Night-light map tiles (256 px PNG, web-mercator z/x/y) from the VIIRS window on disk.

The window (scripts/build_viirs.py -> data/interim/viirs_tur_<year>.tif, EPSG:4326, 15 arc-seconds)
covers Türkiye's bounding box. Every tile pixel takes the nearest raster pixel (no resampling: at
the map's zoom levels a raster pixel is >= 1 tile pixel up to about zoom 9). Colour = a dark
"black marble" ramp on a log scale; outside the window the tile is transparent.
"""
from __future__ import annotations

import io
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

TILE = 256
# log10(radiance) from 0.3 to 300 nW/cm²/sr mapped to the ramp; below LOW = background
LOW, HIGH = 0.3, 300.0
RAMP = np.array([[10, 12, 24], [38, 34, 58], [120, 72, 40], [222, 150, 52], [255, 222, 120], [255, 255, 235]], float)
BACKGROUND = (10, 12, 24)


def colourise(rad: np.ndarray) -> np.ndarray:
    """(h, w) radiance -> (h, w, 3) uint8 colours of the ramp (NaN / <= LOW -> background)."""
    x = np.clip((np.log10(np.clip(np.nan_to_num(rad, nan=0.0), LOW, HIGH)) - math.log10(LOW))
                / (math.log10(HIGH) - math.log10(LOW)), 0, 1) * (len(RAMP) - 1)
    i = np.minimum(x.astype(int), len(RAMP) - 2)
    t = (x - i)[..., None]
    return (RAMP[i] * (1 - t) + RAMP[i + 1] * t).round().astype(np.uint8)


def tile_lonlat(z: int, x: int, y: int) -> tuple[np.ndarray, np.ndarray]:
    """Longitude (256,) and latitude (256,) of the pixel centres of web-mercator tile z/x/y."""
    n = 2 ** z
    px = (np.arange(TILE) + 0.5) / TILE
    lon = (x + px) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + px) / n))))
    return lon, lat


class NightLights:
    """Tiles from a north-up EPSG:4326 raster (loaded once)."""

    def __init__(self, data: np.ndarray, west: float, north: float, res_deg: float):
        self.data, self.west, self.north, self.res = data, west, north, res_deg
        self.h, self.w = data.shape

    @classmethod
    def from_tif(cls, path: Path) -> "NightLights":
        import rasterio
        with rasterio.open(path) as r:
            a = r.read(1).astype(np.float32)
            if r.nodata is not None:
                a[a == r.nodata] = np.nan
            return cls(a, r.bounds.left, r.bounds.top, r.res[0])

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.west, self.north - self.h * self.res, self.west + self.w * self.res, self.north

    def rgba(self, z: int, x: int, y: int) -> np.ndarray | None:
        """(256, 256, 4) uint8 tile, or None when it does not touch the raster."""
        lon, lat = tile_lonlat(z, x, y)
        col = np.floor((lon - self.west) / self.res).astype(int)
        row = np.floor((self.north - lat) / self.res).astype(int)
        cin, rin = (col >= 0) & (col < self.w), (row >= 0) & (row < self.h)
        if not cin.any() or not rin.any():
            return None
        vals = self.data[np.clip(row, 0, self.h - 1)[:, None], np.clip(col, 0, self.w - 1)[None, :]]
        out = np.zeros((TILE, TILE, 4), np.uint8)
        out[..., :3] = colourise(vals)
        out[..., 3] = np.where(rin[:, None] & cin[None, :], 255, 0)
        return out

    @lru_cache(maxsize=2048)
    def png(self, z: int, x: int, y: int) -> bytes | None:
        a = self.rgba(z, x, y)
        if a is None:
            return None
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(a, "RGBA").save(buf, "PNG", optimize=False, compress_level=6)
        return buf.getvalue()


def find_viirs(inter: Path) -> Path | None:
    """Newest viirs_tur_<year>.tif in the interim folder."""
    files = sorted(inter.glob("viirs_tur_[0-9][0-9][0-9][0-9].tif"))
    return files[-1] if files else None
