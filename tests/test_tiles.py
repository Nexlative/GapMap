"""Night-light tiles from a synthetic raster (not VIIRS data)."""
import io

import numpy as np

from gapmap.tiles import BACKGROUND, NightLights, colourise, tile_lonlat


def test_tile_lonlat_corners():
    lon, lat = tile_lonlat(0, 0, 0)
    assert np.isclose(lon[0], -180 + 360 / 512) and np.isclose(lon[-1], 180 - 360 / 512)
    assert lat[0] > 85 - 1 and lat[-1] < -85 + 1 and np.all(np.diff(lat) < 0)


def test_colourise_ramp():
    c = colourise(np.array([[np.nan, 0.0, 0.3, 300.0, 5000.0]]))
    assert tuple(c[0, 0]) == tuple(c[0, 1]) == tuple(c[0, 2]) == BACKGROUND
    assert tuple(c[0, 3]) == tuple(c[0, 4]) == (255, 255, 235)


def test_tiles_inside_and_outside_the_raster():
    data = np.zeros((40, 80), np.float32)
    data[20, 40] = 500.0                                    # one bright pixel near (39.9 N, 35.0 E)
    nl = NightLights(data, west=34.0, north=40.0, res_deg=0.025)
    assert nl.bounds == (34.0, 39.0, 36.0, 40.0)
    assert nl.rgba(6, 0, 0) is None                          # far away
    a = nl.rgba(6, 38, 24)                                   # covers 33.75–39.4 E, 36.6–40.98 N
    assert a is not None and a.shape == (256, 256, 4)
    assert a[..., 3].max() == 255 and a[..., 3].min() == 0   # partly outside the window -> transparent
    assert (a[..., :3].astype(int).sum(-1) > 600).any()      # the bright pixel is there
    from PIL import Image
    assert Image.open(io.BytesIO(nl.png(6, 38, 24))).size == (256, 256)
