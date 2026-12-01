"""Forward validation: did the 2025 risk score anticipate what 2026 measurements show?

Usage:  python scripts/validate_forward.py [--year 2026] [--res 8]
Needs:  data/processed/predictions.parquet (model trained on the config year, e.g. 2025),
        data/interim/ookla_fixed_{year}_r{res}.parquet (later quarters, combine_ookla.py)
Writes: data/processed/validation_forward_{year}.csv  (metrics) and
        data/processed/validation_forward_{year}_bands.csv (slow share per risk band)

Test set = inhabited hexes that were UNMEASURED in the training year (< min_tests tests) but
have >= min_tests fixed tests in the later year. None of them were in the training data, so
this is the model's real use case: predicting blind spots. Label = later-year test-weighted
mean download < 10 Mb/s.
Caveats: speeds may rise between years (fibre roll-out), and hexes that gain tests are not a
random sample of blind spots (e.g. places that just got a new connection).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from gapmap.config import load_config, resolution_args


def evaluate(y: np.ndarray, score: np.ndarray) -> dict:
    return {"roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score)}


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--year",), {"type": int, "default": 2026})])
    proc, inter = cfg["paths"]["processed"], cfg["paths"]["interim"]
    m, thr = cfg["labels"]["min_tests"], cfg["labels"]["underserved_kbps"]

    pred = pd.read_parquet(proc / f"predictions{sfx}.parquet")
    feats = pd.read_parquet(proc / f"features_r{res}.parquet", columns=["h3", "province", "dist_city_km"])
    later = pd.read_parquet(inter / f"ookla_fixed_{a.year}_r{res}.parquet", columns=["h3", "tests", "download_kbps"])
    later = later.rename(columns={"tests": "tests_later", "download_kbps": "kbps_later"})

    d = pred[pred["status"] == "unmeasured"].merge(later, on="h3", how="inner").merge(feats, on="h3", how="left")
    test = d[d["tests_later"] >= m].copy()
    test["slow_later"] = (test["kbps_later"] < thr).astype(int)
    n, pos = len(test), int(test["slow_later"].sum())
    print(f"Unmeasured in the training year: {int((pred.status == 'unmeasured').sum()):,} hexes")
    print(f"... of which >= {m} fixed tests in {a.year}: {n:,} hexes, {test.population.sum():,.0f} people; "
          f"{pos:,} slow (< {thr / 1000:g} Mb/s) = {100 * pos / max(n, 1):.1f}%")
    if n == 0 or pos == 0 or pos == n:
        raise SystemExit("Not enough positives and negatives to evaluate")

    y = test["slow_later"].to_numpy()
    rows = {
        "model risk score P(slow)": evaluate(y, test["p_underserved"].to_numpy()),
        "baseline: distance to city": evaluate(y, test["dist_city_km"].to_numpy()),
        "baseline: fewer people (−population)": evaluate(y, -test["population"].to_numpy()),
        "random (expected)": {"roc_auc": 0.5, "pr_auc": pos / n},
    }
    rural = (test["population"] < test["population"].quantile(0.5)).to_numpy()
    if 0 < y[rural].sum() < rural.sum():
        rows["model, less populated half"] = evaluate(y[rural], test["p_underserved"].to_numpy()[rural])
    report = pd.DataFrame(rows).T
    report.insert(0, "n", n)
    pd.set_option("display.width", 160)
    print("\n", report.round(3).to_string())
    report.to_csv(proc / f"validation_forward_{a.year}{sfx}.csv")

    bands = test.groupby("risk_band").agg(hexes=("h3", "size"), people=("population", "sum"),
                                          slow_later=("slow_later", "mean"), mean_p=("p_underserved", "mean"))
    bands = bands.reindex(["high", "medium", "low"]).dropna(how="all")
    bands["lift_vs_low"] = bands["slow_later"] / bands.loc["low", "slow_later"] if "low" in bands.index else np.nan
    print(f"\nShare slow in {a.year}, by the risk band the {cfg['ookla']['year']} model gave:")
    print(bands.round({"people": 0, "slow_later": 3, "mean_p": 3, "lift_vs_low": 2}).to_string())
    bands.to_csv(proc / f"validation_forward_{a.year}_bands{sfx}.csv")

    top = test.groupby("province").agg(hexes=("h3", "size"), slow=("slow_later", "sum")).sort_values("hexes", ascending=False)
    print("\nProvinces with most newly measured hexes:", top.head(6).to_dict("index"))


if __name__ == "__main__":
    main()
