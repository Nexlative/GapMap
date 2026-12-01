"""Train the 'below 10 Mb/s?' classifier and update predictions for the map.

Usage:  python scripts/train_classifier.py [--res 8]   (run scripts/train_model.py first, same --res)
Reads:  data/processed/features_r7.parquet, data/processed/predictions.parquet
Writes: models/lgbm_{target}_slow.txt, data/processed/cv_report_classifier.csv,
        data/processed/predictions.parquet (adds p_underserved, updates status and priority)
"""
import numpy as np
import pandas as pd

from gapmap.classify import classification_metrics, fit_classifier, oof_probabilities, pick_threshold
from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.model import spatial_groups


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
    X, y = train[feats], (train[f"{kind}_download_kbps"] < thr_kbps).astype(int)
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
    pred = pred.merge(pd.DataFrame({"h3": t["h3"], "p_underserved": model.predict_proba(t[feats])[:, 1]}),
                      on="h3", how="left")
    measured = pred["measured"].to_numpy()
    actual_slow = (pred[f"{kind}_download_kbps"] < thr_kbps).to_numpy()
    slow = np.where(measured, actual_slow, pred["p_underserved"] >= cut)
    pred["status"] = np.where(pred["population"] < 1, "uninhabited", np.where(slow, "underserved", "served"))
    risk = np.where(measured, actual_slow.astype(float), pred["p_underserved"])
    pop_k1 = t.set_index("h3").loc[pred["h3"], "population_k1"].to_numpy()
    pred["priority"] = risk * np.log1p(pop_k1)
    pred["priority"] = (pred["priority"] / pred["priority"].max()).round(3)
    pred.to_parquet(proc / f"predictions{sfx}.parquet", index=False)

    inh = pred[pred.population >= 1]
    blind = inh[~inh.measured]
    flagged = blind[blind.status == "underserved"]
    print(f"\nUnmeasured inhabited hexes flagged as < 10 Mb/s: {len(flagged):,} of {len(blind):,} "
          f"({flagged.population.sum():,.0f} people)")
    print("-> predictions.parquet updated (p_underserved, status, priority)")


if __name__ == "__main__":
    main()
