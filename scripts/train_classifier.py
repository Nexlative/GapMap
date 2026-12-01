"""Train the 'below 10 Mb/s?' classifier and update predictions for the map.

Usage:  python scripts/train_classifier.py [--res N]   (run scripts/train_model.py first, same --res)
Reads:  data/processed/features_r{res}.parquet, data/processed/predictions.parquet
Writes: models/lgbm_{target}_slow.txt, data/processed/cv_report_classifier.csv,
        data/processed/predictions.parquet (adds p_underserved and risk_band, updates status/priority)

Status per hex:  served / underserved  – measured (>= min_tests tests), from the real speed
                 unmeasured            – inhabited but too few tests; ranked by p_underserved
                 sparse                – unmeasured with <= 15 people and < 100 with its 6 neighbours
                                         (labels.sparse_*); P(slow) kept, not ranked, no priority
                 uninhabited           – no people
The classifier ranks well but its yes/no flags have low precision, so unmeasured hexes get a
risk score and a relative risk band (high = top 10 %, medium = next 20 %) instead of a label.
"""
import numpy as np
import pandas as pd

from gapmap.classify import (classification_metrics, fit_classifier, oof_probabilities, pick_threshold,
                             risk_bands, sparse_mask)
from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.model import spatial_groups, training_label


def main() -> None:
    cfg = load_config()
    _, res, sfx = resolution_args(cfg)
    mc = cfg["model"]
    thr_kbps, kind = cfg["labels"]["underserved_kbps"], mc["target"]
    beta = mc.get("classifier_beta", 1.0)
    proc = cfg["paths"]["processed"]
    t = pd.read_parquet(proc / f"features_r{res}.parquet")
    feats = mc["features"]

    train = t[t[f"{kind}_tests"] >= mc["min_tests_train"]].reset_index(drop=True)
    kbps, _ = training_label(train, kind)                     # leave-one-quarter-out label (signals.py)
    X, y = train[feats], (kbps < thr_kbps).astype(int)
    groups = spatial_groups(train["h3"], cfg["grid"]["cv_block_resolution"])
    params = {**mc["lgbm_params"], "random_state": mc["random_state"]}
    print(f"Training rows: {len(train):,}; slow (< {thr_kbps / 1000:g} Mb/s): {y.sum():,} ({100 * y.mean():.1f}%)")

    p = oof_probabilities(X, y, groups, params, mc["n_splits"])
    cut = pick_threshold(y, p, beta)
    rural = (train["pop_density_km2"] < train["pop_density_km2"].quantile(0.25)).to_numpy()
    report = pd.DataFrame({
        "spatial CV": classification_metrics(y, p, cut),
        "spatial CV, lowest-density 25%": classification_metrics(y[rural], p[rural], cut),
    }).T
    pd.set_option("display.width", 160)
    print(f"\nThreshold with the best F{beta:g} score: P(slow) >= {cut:.3f}")
    print("PR-AUC baseline (random guess) = share of slow hexes =", round(y.mean(), 3))
    print("\n", report.round(3).to_string())
    report.to_csv(proc / f"cv_report_classifier{sfx}.csv")

    model = fit_classifier(X, y, params)
    (REPO_ROOT / "models").mkdir(exist_ok=True)
    (REPO_ROOT / "models" / f"lgbm_{kind}_slow{sfx}.txt").write_text(model.booster_.model_to_string(), encoding="utf-8")

    pred = pd.read_parquet(proc / f"predictions{sfx}.parquet")
    # drop columns from an earlier classifier run so the script can be re-run safely
    pred = pred.drop(columns=["p_underserved", "risk_band"], errors="ignore")
    pred = pred.merge(pd.DataFrame({"h3": t["h3"], "p_underserved": model.predict_proba(t[feats])[:, 1]}),
                      on="h3", how="left")
    measured = pred["measured"].to_numpy()
    inhabited = (pred["population"] >= 1).to_numpy()
    actual_slow = (pred[f"{kind}_download_kbps"] < thr_kbps).to_numpy()
    pop_k1 = t.set_index("h3").loc[pred["h3"], "population_k1"].to_numpy()
    lab = cfg["labels"]
    sparse = sparse_mask(pred["population"], pop_k1, measured, lab.get("sparse_max_people"),
                         lab.get("sparse_max_people_k1"))
    pred["status"] = np.select(
        [~inhabited, measured & actual_slow, measured, sparse],
        ["uninhabited", "underserved", "served", "sparse"], default="unmeasured")
    pred["risk_band"] = risk_bands(pred["p_underserved"], pred["status"] == "unmeasured")
    # sparse hexes keep their P(slow) (shown in the panel) but get no priority
    risk = np.where(measured, actual_slow.astype(float),
                    np.where(pred["status"] == "unmeasured", pred["p_underserved"], 0.0))
    pred["priority"] = risk * np.log1p(pop_k1)
    pred["priority"] = (pred["priority"] / pred["priority"].max()).round(3)
    pred.to_parquet(proc / f"predictions{sfx}.parquet", index=False)

    print("\nStatus of hexes (population):")
    summary = pred.groupby("status").agg(hexes=("h3", "size"), people=("population", "sum"))
    summary["people"] = summary["people"].round(0).astype(int)
    print(summary.to_string())
    um = pred[pred.status == "unmeasured"]
    bands = um.groupby("risk_band").agg(hexes=("h3", "size"), people=("population", "sum"),
                                        mean_p=("p_underserved", "mean"))
    print("\nUnmeasured hexes by relative risk band:")
    print(bands.round({"people": 0, "mean_p": 3}).to_string())
    print(f"-> predictions{sfx}.parquet updated (p_underserved, risk_band, status, priority)")


if __name__ == "__main__":
    main()
