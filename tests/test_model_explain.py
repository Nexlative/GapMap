import numpy as np
import pandas as pd

from gapmap.explain import shap_values, top_reasons
from gapmap.model import fit, spatial_cv


def test_model_and_shap_on_synthetic_data():
    # Synthetic data only to test the pipeline; NOT real measurements.
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"dist_lte_km": rng.uniform(0, 30, 400), "population": rng.uniform(0, 5000, 400)})
    y = pd.Series(10 - 0.2 * X["dist_lte_km"] + rng.normal(0, 0.1, 400))
    groups = np.repeat(np.arange(20), 20)
    params = {"n_estimators": 50, "learning_rate": 0.1, "num_leaves": 15}
    cv = spatial_cv(X, y, groups, params, n_splits=4)
    assert cv["r2"].mean() > 0.8
    m = fit(X, y, params)
    sv = shap_values(m, X)
    far = int(X["dist_lte_km"].idxmax())
    assert top_reasons(X.iloc[far], sv[far], k=1)[0]["feature"] == "dist_lte_km"


def test_speed_metrics_perfect_and_slow_recall():
    import numpy as np

    from gapmap.model import speed_metrics

    y = np.log1p(np.array([5000.0, 20000.0, 50000.0]))
    m = speed_metrics(y, y, 10_000)
    assert m["r2_log"] == 1.0 and m["slow_recall"] == 1.0 and m["median_abs_err_mbps"] == 0.0
