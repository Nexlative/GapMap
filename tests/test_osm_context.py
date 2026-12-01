import h3
import numpy as np
import pandas as pd
import pytest

from gapmap.osm_context import POI_CATS, context_features, poi_category


def test_poi_category_from_tags():
    assert poi_category({"amenity": "school"}) == "school"
    assert poi_category({"amenity": "college"}) == "university"
    assert poi_category({"healthcare": "hospital"}) == "hospital"
    assert poi_category({"amenity": "doctors"}) == "clinic"           # e.g. aile sağlığı merkezi
    assert poi_category({"healthcare": "pharmacy"}) == "pharmacy"
    assert poi_category({"amenity": "cafe"}) is None


def test_context_features_counts_distances_and_names():
    # two hexes ~30 km apart; synthetic points only
    a = h3.latlng_to_cell(39.90, 32.85, 8)
    b = h3.latlng_to_cell(40.17, 32.85, 8)
    grid = pd.DataFrame({"h3": [a, b]})
    grid["lat"] = [h3.cell_to_latlng(c)[0] for c in grid.h3]
    grid["lon"] = [h3.cell_to_latlng(c)[1] for c in grid.h3]
    la, lo = grid.loc[0, ["lat", "lon"]]
    points = pd.DataFrame([
        ("school", "Atatürk İlkokulu", la, lo, np.nan),
        ("school", "", la + 0.0005, lo, np.nan),
        ("village", "Karaköy", la + 0.27, lo, np.nan),
        ("peak", "Elmadağ", la + 0.01, lo + 0.01, 1855.0),
        ("bridge", "", la, lo + 0.001, np.nan),
    ], columns=["cat", "name", "lat", "lon", "ele"])
    empty = pd.DataFrame({"lat": [], "lon": [], "name": []})
    river = pd.DataFrame({"lat": [la + 0.27], "lon": [lo], "name": ["Kızılırmak"]})
    ctx = {"points": points, "river": river, "stream": empty, "lake_shore": empty}
    f = context_features(grid, ctx, 8).set_index("h3")
    assert f.loc[a, "n_school"] == 2 and f.loc[b, "n_school"] == 0
    assert f.loc[a, "dist_school_km"] < 0.5 and f.loc[b, "dist_school_km"] > 25
    assert f.loc[b, "village_name"] == "Karaköy" and f.loc[b, "dist_village_km"] < 1
    assert f.loc[a, "peak_name"] == "Elmadağ" and f.loc[a, "peak_ele_m"] == 1855
    assert f.loc[a, "n_bridge_k1"] == 1
    assert f.loc[b, "river_name"] == "Kızılırmak" and f.loc[b, "dist_river_km"] < 1
    assert np.isnan(f.loc[a, "dist_stream_km"])                         # no streams at all
    assert np.isnan(f.loc[a, "dist_hospital_km"]) and f.loc[a, "hospital_name"] == ""
    assert all(f"n_{c}" in f.columns for c in POI_CATS)
