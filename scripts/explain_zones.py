"""Why is a hex at risk? Top SHAP reasons for the most important hexes.

Usage:  python scripts/explain_zones.py        (after train_model.py and train_classifier.py)
Reads:  models/lgbm_{target}_slow.txt, data/processed/features_r{res}.parquet, predictions.parquet
Writes: data/processed/reasons.parquet  (h3 + reason1..3 sentences, features and SHAP values)
Explains every measured-underserved hex and the highest-priority unmeasured hexes
(explain.max_hexes in config.yaml) – SHAP for all ~1 M hexes is not needed for the map.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from gapmap.config import REPO_ROOT, load_config, resolution_args
from gapmap.reasons import YEARS, contributions, top_reasons


def main() -> None:
    cfg = load_config()
    prior = cfg.get("signals", {}).get("prior_years", [])
    YEARS["own"] = str(cfg["ookla"]["year"])
    if prior:
        YEARS["prior"] = str(prior[0]) if len(prior) == 1 else f"{min(prior)}–{str(max(prior))[-2:]}"
    _, res, sfx = resolution_args(cfg)
    mc, ec = cfg["model"], cfg["explain"]
    proc = cfg["paths"]["processed"]
    booster = lgb.Booster(model_str=(REPO_ROOT / "models" / f"lgbm_{mc['target']}_slow{sfx}.txt")
                          .read_text(encoding="utf-8"))
    feats = booster.feature_name()
    pred = pd.read_parquet(proc / f"predictions{sfx}.parquet")
    t = pd.read_parquet(proc / f"features_r{res}.parquet", columns=["h3", *feats])

    under = pred[pred.status == "underserved"]
    unmeasured = pred[pred.status == "unmeasured"].nlargest(ec["max_hexes"], "priority")
    sel = pd.concat([under, unmeasured])[["h3"]].merge(t, on="h3", how="left").set_index("h3")
    print(f"Explaining {len(sel):,} hexes ({len(under):,} measured underserved + "
          f"{len(unmeasured):,} highest-priority unmeasured)")

    X = sel[feats]
    contrib = contributions(booster, X)
    reasons = top_reasons(X, contrib, ec["n_reasons"]).reset_index()
    out = proc / f"reasons{sfx}.parquet"
    reasons.to_parquet(out, index=False)

    imp = contrib[feats].abs().mean().sort_values(ascending=False)
    print("\nMean |SHAP| on these hexes (log-odds):\n", imp.round(3).to_string())
    top1 = reasons["reason1_feature"].value_counts(normalize=True).mul(100).round(1)
    print("\nMost frequent first reason (% of hexes):\n", top1.head(8).to_string())
    ex = reasons.merge(pred[["h3", "status", "p_underserved", "population"]], on="h3")
    ex = ex[ex.status == "unmeasured"].head(3)
    for _, r in ex.iterrows():
        print(f"\n{r.h3}  (P(slow) {r.p_underserved:.2f}, {r.population:,.0f} people)")
        for j in range(1, ec["n_reasons"] + 1):
            if isinstance(r[f"reason{j}"], str):
                print(f"   {j}. {r[f'reason{j}']}")
    print("->", out)


if __name__ == "__main__":
    main()
