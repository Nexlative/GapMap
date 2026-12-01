import lightgbm as lgb
import numpy as np
import pandas as pd

from gapmap.classify import risk_bands
from gapmap.reasons import contributions, format_value, sentence, top_reasons


def test_format_and_sentence():
    assert format_value("dist_city_km", 48.2) == "48 km"
    assert format_value("dist_town_km", 3.25) == "3.2 km"
    assert format_value("prov_fiber_share", 0.42) == "42%"
    assert sentence("dist_city_km", 48.2) == "Distance to nearest city: 48 km"
    assert format_value("slope_mean_deg", 0.4) == "0.4° (flat)"
    assert format_value("slope_mean_deg", 6.25) == "6.2°"
    assert format_value("slope_mean_deg", 21.0) == "21° (steep)"
    assert format_value("elev_std_m", 108.3) == "108 m"


def test_risk_bands_relative():
    p = pd.Series(np.linspace(0, 1, 100))
    mask = np.ones(100, dtype=bool)
    mask[:10] = False                                   # 90 rows in scope
    b = risk_bands(p, mask)
    assert (b[:10] == "").all()
    assert (b == "high").sum() == 9 and (b == "medium").sum() == 18
    assert b.iloc[-1] == "high" and b.iloc[10] == "low"


def test_top_reasons_point_to_the_driving_feature():
    # Synthetic data only to test the pipeline; NOT real measurements.
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"dist_city_km": rng.uniform(0, 80, 3000), "sites_5km": rng.poisson(5, 3000).astype(float)})
    y = (X.dist_city_km + rng.normal(0, 5, 3000) > 60).astype(int)
    m = lgb.LGBMClassifier(n_estimators=80, num_leaves=15, verbose=-1).fit(X, y)
    far = X[X.dist_city_km > 75].head(20)
    c = contributions(m.booster_, far)
    assert np.allclose(c.sum(axis=1), m.booster_.predict(far, raw_score=True))   # SHAP adds up
    r = top_reasons(far, c, k=2)
    assert (r.reason1_feature == "dist_city_km").all()
    assert r.reason1.str.startswith("Distance to nearest city").all()


def test_population_features_become_one_reason():
    # Hand-made SHAP values, NOT model output: the population group sums to 1.0 + 0.6 - 0.1 = 1.5.
    X = pd.DataFrame({"population": [120.0], "pop_density_km2": [160.0], "population_k1": [354.0],
                      "dist_city_km": [48.2], "dist_vodafone_km": [12.0]})
    c = pd.DataFrame({"population": [0.6], "pop_density_km2": [-0.1], "population_k1": [1.0],
                      "dist_city_km": [0.8], "dist_vodafone_km": [0.3], "bias": [-3.0]})
    r = top_reasons(X, c, k=3).iloc[0]
    assert r.reason1_feature == "settlement_group" and np.isclose(r.reason1_shap, 1.5)
    assert r.reason1 == "Settlement size: 120 people in the hex, 354 with its 6 neighbours"
    assert [r.reason2_feature, r.reason3_feature] == ["dist_city_km", "dist_vodafone_km"]


def test_road_length_joins_the_settlement_reason():
    # Hand-made SHAP values, NOT model output: group = 0.9 (population_k1) + 1.1 (road_km_k1) = 2.0
    X = pd.DataFrame({"population": [80.0], "population_k1": [300.0], "road_km_k1": [9.9], "dist_city_km": [40.0]})
    c = pd.DataFrame({"population": [0.0], "population_k1": [0.9], "road_km_k1": [1.1], "dist_city_km": [0.5],
                      "bias": [-3.0]})
    r = top_reasons(X, c, k=2).iloc[0]
    assert r.reason1_feature == "settlement_group" and np.isclose(r.reason1_shap, 2.0)
    assert r.reason1 == "Settlement size: 80 people in the hex, 300 with its 6 neighbours; 9.9 km of road nearby"
    assert r.reason2_feature == "dist_city_km"
