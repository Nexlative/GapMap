"""Ablation: does a feature group improve the models under spatial block CV?

Usage:  python scripts/compare_features.py [--res 8]
Reads:  data/processed/features_r{res}.parquet
Writes: data/processed/feature_ablation{sfx}.csv

Baseline = the features in config.yaml (minus any candidate below); every variant = baseline +
one candidate set, evaluated on the SAME spatial folds, so differences are paired per fold.
History: OSM roads + share_special were tested here and adopted (Dec 2026, see CLAUDE.md);
buildings_k1 and dist_telecom_km were rejected. Reported per variant:
  regression R² (log speed), all and lowest-density 25%;
  classifier (< 10 Mb/s) ROC-AUC and PR-AUC, all and lowest-density 25%;
  folds_better = in how many of the 5 folds the regression R² beat the baseline.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from gapmap.config import load_config, resolution_args
from gapmap.model import spatial_groups, training_label

# Candidate feature sets (name -> columns). Mean elevation alone can act as a location proxy
# (the east is high), so slope / ruggedness are also tested without it.
CANDIDATES = {
    "terrain (elev+slope+std)": ["elev_mean_m", "slope_mean_deg", "elev_std_m"],
    "slope+std only": ["slope_mean_deg", "elev_std_m"],
    "elevation only": ["elev_mean_m"],
}


def run(train, feats, folds, params, thr):
    """Out-of-fold regression predictions and classifier probabilities + per-fold R²."""
    X = train[feats]
    kbps, tests = training_label(train, "fixed")
    y = np.log1p(kbps).to_numpy()
    slow = (kbps < thr).astype(int).to_numpy()
    w = np.log1p(tests).to_numpy()
    reg, prob, fold_r2 = np.empty(len(y)), np.empty(len(y)), []
    for tr, te in folds:
        m = lgb.LGBMRegressor(**params, verbose=-1).fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        reg[te] = m.predict(X.iloc[te])
        c = lgb.LGBMClassifier(**params, verbose=-1).fit(X.iloc[tr], slow[tr])
        prob[te] = c.predict_proba(X.iloc[te])[:, 1]
        fold_r2.append(r2_score(y[te], reg[te]))
    return y, slow, reg, prob, np.array(fold_r2)


def metrics(y, slow, reg, prob, mask):
    return {"r2": r2_score(y[mask], reg[mask]), "roc_auc": roc_auc_score(slow[mask], prob[mask]),
            "pr_auc": average_precision_score(slow[mask], prob[mask])}


def main() -> None:
    cfg = load_config()
    _, res, sfx = resolution_args(cfg)
    mc = cfg["model"]
    t = pd.read_parquet(cfg["paths"]["processed"] / f"features_r{res}.parquet")
    train = t[t["fixed_tests"] >= mc["min_tests_train"]].reset_index(drop=True)
    groups = spatial_groups(train["h3"], cfg["grid"]["cv_block_resolution"])
    folds = list(GroupKFold(n_splits=mc["n_splits"]).split(train, groups=groups))
    params = {**mc["lgbm_params"], "random_state": mc["random_state"]}
    thr = cfg["labels"]["underserved_kbps"]
    rural = (train["pop_density_km2"] < train["pop_density_km2"].quantile(0.25)).to_numpy()
    cand_cols = {c for cols in CANDIDATES.values() for c in cols}
    base_feats = [f for f in mc["features"] if f not in cand_cols]
    missing = sorted(c for c in cand_cols if c not in train)
    if missing:
        raise SystemExit(f"Missing columns {missing} – build them and re-run build_features.py")

    variants = {"baseline": base_feats}
    variants.update({f"+{name}": base_feats + cols for name, cols in CANDIDATES.items()})

    rows, base_fold = [], None
    for name, feats in variants.items():
        y, slow, reg, prob, fold_r2 = run(train, feats, folds, params, thr)
        allm = metrics(y, slow, reg, prob, np.ones(len(y), bool))
        rur = metrics(y, slow, reg, prob, rural)
        if base_fold is None:
            base_fold = fold_r2
        rows.append({"variant": name, "n_features": len(feats),
                     "r2": allm["r2"], "r2_rural": rur["r2"],
                     "roc_auc": allm["roc_auc"], "roc_auc_rural": rur["roc_auc"],
                     "pr_auc": allm["pr_auc"], "pr_auc_rural": rur["pr_auc"],
                     "folds_better": int((fold_r2 > base_fold + 1e-9).sum()),
                     "fold_r2_delta_min": (fold_r2 - base_fold).min(),
                     "fold_r2_delta_max": (fold_r2 - base_fold).max()})
        print(f"{name:28s} R² {allm['r2']:.3f}  rural {rur['r2']:.3f}  ROC {allm['roc_auc']:.3f}  "
              f"rural ROC {rur['roc_auc']:.3f}  PR {allm['pr_auc']:.3f}", flush=True)
    out = pd.DataFrame(rows).set_index("variant")
    pd.set_option("display.width", 200)
    print("\nPR-AUC baseline (random) = share slow =", round(train.eval(f"fixed_download_kbps < {thr}").mean(), 3))
    print(out.round(3).to_string())
    out.to_csv(cfg["paths"]["processed"] / f"feature_ablation{sfx}.csv")


if __name__ == "__main__":
    main()
