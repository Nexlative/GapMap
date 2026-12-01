"""Web-map data layer. All data here is synthetic (a few hexes near Ankara), NOT real results."""
import h3
import numpy as np
import pandas as pd
import pytest

from gapmap import webdata

CENTRE = h3.latlng_to_cell(39.93, 32.85, 8)


def _toy():
    cells = sorted(h3.grid_disk(CENTRE, 1))                        # 7 res-8 hexes
    status = ["served", "underserved", "unmeasured", "unmeasured", "unmeasured", "uninhabited", "served"]
    pred = pd.DataFrame({
        "h3": cells, "population": [100, 50, 200, 10, 40, 0, 300], "status": status,
        "risk_band": ["", "", "high", "low", "medium", "", ""],
        "p_underserved": [0.1, 0.9, 0.8, 0.1, 0.5, 0.0, 0.05],
        "fixed_tests": [20, 8, 0, 1, 2, 0, 50],
        "fixed_download_kbps": [50000, 6000, np.nan, np.nan, np.nan, np.nan, 90000],
        "pred_download_kbps": [48000, 30000, 40000, 60000, 50000, 70000, 85000],
    })
    ll = [h3.cell_to_latlng(c) for c in cells]
    feats = pd.DataFrame({"h3": cells, "lat": [p[0] for p in ll], "lon": [p[1] for p in ll], "province": "Ankara"})
    return pred, feats


def test_build_fine_drops_uninhabited_and_sets_risk():
    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    assert len(fine) == 6 and (fine.status != "uninhabited").all()
    r = fine.set_index("status")["risk"]
    assert r["underserved"] == 1.0 and (r["served"] == 0.0).all()
    assert sorted(fine[fine.status == "unmeasured"].risk) == [0.1, 0.5, 0.8]   # = P(slow)


def test_aggregate_sums_people_and_risk():
    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    g = webdata.aggregate(fine, 6)
    assert g["people"].sum() == fine["population"].sum() == 700
    # risk-weighted people: 50*1 + 200*0.8 + 10*0.1 + 40*0.5 = 231
    assert np.isclose(g["risk_people"].sum(), 231)
    assert np.isclose(g["risk_people"].sum() / g["people"].sum(), (g.risk_share * g.people).sum() / g.people.sum())
    assert g["underserved_hexes"].sum() == 1 and g["high_risk_people"].sum() == 200


def test_in_bbox():
    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    assert len(webdata.in_bbox(fine, (32.0, 39.5, 33.5, 40.5))) == 6
    assert len(webdata.in_bbox(fine, (26.0, 36.0, 27.0, 37.0))) == 0


def test_hex_detail_hides_predicted_speed_and_finds_zone():
    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    unm = fine[fine.risk_band == "high"].h3.iloc[0]
    reasons = pd.DataFrame({"h3": [unm], "reason1": ["Distance to nearest city: 48 km"],
                            "reason2": [None], "reason3": [None]}).set_index("h3")
    sites = pd.DataFrame({"h3_r6": [h3.cell_to_parent(CENTRE, 6)], "rank": [1], "province": ["Ankara"],
                          "lat": [39.93], "lon": [32.85], "people_in_zone": [700.0],
                          "unmeasured_people_in_zone": [250.0], "underserved_hexes_in_zone": [1],
                          "risk_weighted_people": [231.0]})
    data = webdata.MapData(fine=fine, reasons=reasons, sites=sites)
    d = webdata.hex_detail(data, unm)
    assert "pred_download_kbps" not in d
    assert d["reasons"] == ["Distance to nearest city: 48 km"]
    assert d["zone_rank"] == 1 and d["fixed_download_kbps"] is None
    assert webdata.hex_detail(data, "8800000000fffff") is None

    fc = webdata.site_geojson(sites, k=1)
    assert fc["features"][0]["properties"]["rank"] == 1
    assert fc["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_validation_bands_reach_the_panel(tmp_path):
    # hand-made band table, NOT real validation results
    pd.DataFrame({"hexes": [10, 20, 70], "slow_later": [0.3, 0.2, 0.1]},
                 index=pd.Index(["high", "medium", "low"], name="risk_band")
                 ).to_csv(tmp_path / "validation_forward_2026_bands.csv")
    (tmp_path / "validation_forward_2026_bands_r7.csv").write_text("ignored")   # suffixed experiment file
    v = webdata.load_validation(tmp_path)
    assert v == {"year": 2026, "bands": {"high": 0.3, "medium": 0.2, "low": 0.1}}
    (tmp_path / "empty").mkdir()
    assert webdata.load_validation(tmp_path / "empty") is None

    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    data = webdata.MapData(fine=fine, validation=v)
    high = fine[fine.risk_band == "high"].h3.iloc[0]
    assert webdata.hex_detail(data, high)["band_check"] == {"year": 2026, "slow_share": 0.3}
    served = fine[fine.status == "served"].h3.iloc[0]
    assert webdata.hex_detail(data, served)["band_check"] is None            # measured: no band check


def test_records_rounds_and_nulls():
    df = pd.DataFrame({"h3": ["a", "b"], "x": [0.123456, np.nan]})
    assert webdata.records(df, ["h3", "x"], decimals=2) == [{"h3": "a", "x": 0.12}, {"h3": "b", "x": None}]


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from app.backend import main

    pred, feats = _toy()
    fine = webdata.build_fine(pred, feats)
    data = webdata.MapData(fine=fine, coarse={6: webdata.aggregate(fine, 6), 7: webdata.aggregate(fine, 7)})
    monkeypatch.setattr(main, "get_data", lambda: data)
    return TestClient(main.app)


def test_api_hexes(client):
    j = client.get("/api/hexes?res=6").json()
    assert j["count"] == 1 and j["items"][0]["people"] == 700
    assert client.get("/api/hexes?res=8").status_code == 400                     # bbox required
    assert client.get("/api/hexes?res=8&bbox=33,40,32,39").status_code == 400    # min > max
    assert client.get("/api/hexes?res=5").status_code == 400
    j = client.get("/api/hexes?res=8&bbox=32,39.5,33.5,40.5").json()
    assert j["count"] == 6 and set(j["items"][0]) == {"h3", "status", "risk_band"}
    assert client.get("/api/hex/8800000000fffff").status_code == 404
    assert client.get("/api/sites").status_code == 503                           # no sites in toy data
