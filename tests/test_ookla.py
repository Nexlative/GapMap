import pandas as pd
import pytest

from gapmap.ookla import aggregate_to_h3, ookla_url


def test_url_pattern():
    assert ookla_url("fixed", 2025, 4).endswith(
        "type=fixed/year=2025/quarter=4/2025-10-01_performance_fixed_tiles.parquet")
    with pytest.raises(ValueError):
        ookla_url("satellite", 2025, 1)


def test_test_weighted_mean():
    # two tiles in the same hex: 20 Mb/s with 1 test, 5 Mb/s with 3 tests -> 8.75 Mb/s
    df = pd.DataFrame({"lat": [39.776, 39.7761], "lon": [30.520, 30.5201],
                       "avg_d_kbps": [20000, 5000], "avg_u_kbps": [4000, 1000],
                       "avg_lat_ms": [20, 40], "tests": [1, 3], "devices": [1, 2]})
    out = aggregate_to_h3(df, 7)
    assert len(out) == 1
    assert out.loc[0, "download_kbps"] == pytest.approx(8750)
    assert out.loc[0, "tests"] == 4
