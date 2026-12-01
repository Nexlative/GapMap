"""Train the first speed model with spatial block cross-validation.

Usage:  python scripts/train_model.py [--res N]   (a resolution other than the config one writes *_rN outputs)
Needs:  data/processed/features_r{res}.parquet (scripts/build_features.py)
Writes: models/lgbm_{target}.txt, data/processed/predictions.parquet, data/processed/cv_report.csv
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.model import fit, oof_predictions, spatial_groups, speed_metrics, training_label


def main() -> None:
    cfg = load_config()
    _, res, sfx = resolution_args(cfg)
    mc = cfg["model"]
    thr = cfg["labels"]["underserved_kbps"]
    t = pd.read_parquet(cfg["paths"]["processed"] / f"features_r{res}.parquet")
    feats, kind = mc["features"], mc["target"]

    train = t[t[f"{kind}_tests"] >= mc["min_tests_train"]].reset_index(drop=True)
    kbps, tests = training_label(train, kind)                 # leave-one-quarter-out label (signals.py)
    X, y = train[feats], np.log1p(kbps)
    w = np.log1p(tests)                                       # more tests -> more trust, but damped
    groups = spatial_groups(train["h3"], cfg["grid"]["cv_block_resolution"])
    params = {**mc["lgbm_params"], "random_state": mc["random_state"]}
    print(f"Training rows: {len(train):,} hexes with >= {mc['min_tests_train']} {kind} tests; "
          f"{len(feats)} features; {len(set(groups)):,} spatial blocks")

    # 1) spatial CV (honest) vs random CV (optimistic, for comparison only)
    oof = oof_predictions(X, y, groups, params, mc["n_splits"], w)
    rnd = np.full(len(y), np.nan)
    for tr, te in KFold(mc["n_splits"], shuffle=True, random_state=mc["random_state"]).split(X):
        rnd[te] = fit(X.iloc[tr], y.iloc[tr], params, w.iloc[tr]).predict(X.iloc[te])
    base = np.full(len(y), y.median())                        # baseline: predict the national median

    rows = {"spatial CV": speed_metrics(y, oof, thr), "random CV": speed_metrics(y, rnd, thr),
            "baseline (median)": speed_metrics(y, base, thr)}
    # how well do we do in sparsely populated hexes (where the blind spots are)?
    rural = (train["pop_density_km2"] < train["pop_density_km2"].quantile(0.25)).to_numpy()
    rows["spatial CV, lowest-density 25%"] = speed_metrics(y[rural], oof[rural], thr)
    report = pd.DataFrame(rows).T
    pd.set_option("display.width", 160)
    print("\n", report.round(3).to_string())
    report.to_csv(cfg["paths"]["processed"] / f"cv_report{sfx}.csv")

    # 2) final model on all training rows -> predictions for every hex
    model = fit(X, y, params, w)
    (REPO_ROOT / "models").mkdir(exist_ok=True)
    # model_to_string + Python write: LightGBM's own writer fails on non-ASCII paths on Windows
    (REPO_ROOT / "models" / f"lgbm_{kind}{sfx}.txt").write_text(model.booster_.model_to_string(), encoding="utf-8")
    imp = pd.Series(model.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("\nFeature importance (gain, %):\n", (100 * imp / imp.sum()).round(1).to_string())

    t["pred_download_kbps"] = np.expm1(model.predict(t[feats]))
    measured = t[f"{kind}_tests"] >= cfg["labels"]["min_tests"]
    speed = np.where(measured, t[f"{kind}_download_kbps"], t["pred_download_kbps"])
    t["measured"] = measured
    t["status"] = np.where(t["population"] < 1, "uninhabited", np.where(speed < thr, "underserved", "served"))
    gap = np.clip(1 - speed / thr, 0, 1)                      # 0 = at/above 10 Mb/s, 1 = no speed at all
    t["priority"] = (gap * np.log1p(t["population_k1"]))
    t["priority"] = (t["priority"] / t["priority"].max()).round(3)
    out = cfg["paths"]["processed"] / f"predictions{sfx}.parquet"
    t[["h3", "population", "measured", f"{kind}_tests", f"{kind}_download_kbps", "pred_download_kbps",
       "status", "priority"]].to_parquet(out, index=False)

    inh = t[t.population >= 1]
    blind = inh[~inh.measured]
    print(f"\nPredicted for {len(blind):,} inhabited unmeasured hexes: "
          f"{(blind.status == 'underserved').sum():,} below 10 Mb/s "
          f"({blind.population[blind.status == 'underserved'].sum():,.0f} people)")
    print("->", out)


if __name__ == "__main__":
    main()