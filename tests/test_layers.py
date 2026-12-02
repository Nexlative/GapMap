"""Extra data layers: raster -> H3 stats, Overture SQL / tidy, RWI join.
All rasters and tables here are synthetic, NOT real GHSL / Overture / RWI data."""
import h3
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from gapmap.buildings import overture_buildings_sql, province_spread, tidy_buildings
from gapmap.rasters import combine_stats, raster_stats_to_h3
from gapmap.wealth import rwi_to_cells


def _tif(path, arr, transform, crs, nodata=None):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=nodata) as dst:
        dst.write(arr.astype("float32"), 1)
    return path


def test_raster_stats_geographic_mean_and_zero_handling(tmp_path):
    px = 0.0005
    arr = np.full((20, 20), 4.0)
    arr[0, 0] = 0.0
    arr[1, 1] = -9999.0
    p = _tif(tmp_path / "a.tif", arr, from_origin(32.0, 40.0, px, px), "EPSG:4326", nodata=-9999.0)
    s = raster_stats_to_h3(p, 7, rows_per_strip=7)          # strips must not change the result
    assert s["n"].sum() == 400 - 2                           # zero and nodata skipped
    assert np.allclose(s["sum"] / s["n"], 4.0) and np.allclose(s["max"], 4.0)
    s0 = raster_stats_to_h3(p, 7, keep_zero=True)
    assert s0["n"].sum() == 400 - 1                          # zero kept, nodata still skipped


def test_raster_stats_reprojects_projected_rasters(tmp_path):
    # one 100 m pixel in Web Mercator at a known spot -> must land in the H3 cell of that spot
    lon, lat = 32.85, 39.93
    x = lon * 20037508.34 / 180
    y = np.log(np.tan((90 + lat) * np.pi / 360)) * 20037508.34 / np.pi
    p = _tif(tmp_path / "m.tif", np.array([[7.0]]), from_origin(x - 50, y + 50, 100, 100), "EPSG:3857")
    s = raster_stats_to_h3(p, 8)
    assert list(s["h3"]) == [h3.latlng_to_cell(lat, lon, 8)]
    assert raster_stats_to_h3(p, 8, bbox=(33.0, 39.0, 34.0, 40.0)).empty     # outside bbox
    assert raster_stats_to_h3(p, 8, max_value=5.0)["sum"].iloc[0] == 5.0      # clipped, not dropped


def test_combine_stats_merges_tile_borders():
    a = pd.DataFrame({"h3": ["x", "y"], "sum": [2.0, 1.0], "n": [1, 1], "max": [2.0, 1.0]})
    b = pd.DataFrame({"h3": ["x"], "sum": [6.0], "n": [2], "max": [5.0]})
    c = combine_stats([a, b, pd.DataFrame()]).set_index("h3")
    assert c.loc["x", "sum"] == 8.0 and c.loc["x", "n"] == 3 and c.loc["x", "max"] == 5.0


def test_overture_sql_has_bbox_pruning_and_osm_split():
    q = overture_buildings_sql("2026-11-18.0", [25.5, 35.7, 45.0, 42.2], 8)
    assert "release/2026-11-18.0/theme=buildings" in q
    assert "bbox.xmin >= 25.5" in q and "bbox.ymax <= 42.2" in q
    assert "ST_Area_Spheroid(geometry)" in q and "'OpenStreetMap'" in q and ", 8))" in q


def test_tidy_buildings_filters_to_grid_and_province_spread():
    raw = pd.DataFrame({"h3": ["b", "a", "z"], "n_buildings": [3, 1, 9], "building_m2": [300.04, 99.96, 1.0],
                        "n_buildings_osm": [1, 0, 9]})
    t = tidy_buildings(raw, valid_cells={"a", "b"})
    assert list(t["h3"]) == ["a", "b"] and t["building_m2"].tolist() == [100.0, 300.0]
    tab = pd.DataFrame({"province": ["P", "P", "Q"], "population": [1000, 1000, 500],
                        "n_buildings": [100, 300, 50]})
    s = province_spread(tab, "n_buildings")
    assert s.loc["P", "per_1000"] == 200 and s.loc["Q", "per_1000"] == 100


def test_rwi_idw_fallback_and_missing():
    rwi = pd.DataFrame({"latitude": [39.0, 39.0], "longitude": [32.0, 32.02], "rwi": [1.0, -1.0],
                        "error": [0.2, 0.4]})
    cells = pd.DataFrame({"h3": ["mid", "near_a", "coast", "far"],
                          "lat": [39.0, 39.0, 39.0, 39.0],
                          "lon": [32.01, 32.0, 32.0 - 0.12, 32.0 - 0.6]})    # ~0, 0.86, ~10 km, ~52 km
    out = rwi_to_cells(rwi, cells, k=2, max_km=6.0, fallback_km=30.0).set_index("h3")
    assert abs(out.loc["mid", "rwi"]) < 1e-9                  # equidistant -> mean of +1 and -1
    assert out.loc["near_a", "rwi"] > 0.5                     # nearer tile dominates
    assert out.loc["coast", "rwi"] == 1.0 and out.loc["coast", "rwi_error"] == 0.2   # nearest-tile fallback
    assert np.isnan(out.loc["far", "rwi"]) and out.loc["far", "rwi_dist_km"] > 30
