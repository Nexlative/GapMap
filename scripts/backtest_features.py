"""Compare candidate feature sets: DECIDE on the backtest, CONFIRM on the forward split.

Usage:  python scripts/backtest_features.py [--res 8] [--n-boot 1000] [--only NAME ...]
Needs:  data/processed/features_r{res}.parquet and the Ookla files of the backtest year
        (signals.calibration_backtest_year, e.g. 2024 + quarters), the config year and the next
        year (e.g. 2026, from combine_ookla.py), plus the earlier years for the prior features.
Writes: data/processed/backtest_features{sfx}.csv     (metrics per variant and split)
        data/processed/backtest_features_ci{sfx}.csv  (paired bootstrap vs "current")

Splits (src/gapmap/backtest.py): train on year Y, test on Y's blind spots (< min_tests) that have
>= min_tests tests in Y + 1. backtest: Y = 2024; forward: Y = 2025. Metrics: regression R² of
log speed (backtest raw; forward calibrated with the line learned on the backtest, as in
train_model.py) and classifier ROC-AUC / PR-AUC for "< 10 Mb/s". Adopt a candidate only if it
helps on the backtest and the forward CI does not contradict it.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score

from gapmap.backtest import calibration_from, fit_lgbm_params, make_split, metrics, paired_bootstrap, predict
from gapmap.config import load_config, resolution_args
from gapmap.forward import apply_calibration

# name -> {"add": [...], "drop": [...], "builders": [...], "params": {...}}; builders add the
# per-year columns the candidate needs (f(table, inter, res, year, cfg) -> table).
CANDIDATES: dict[str, dict] = {}


def main() -> None:
    cfg = load_config()
    a, res, sfx = resolution_args(cfg, extra=[(("--n-boot",), {"type": int, "default": 1000}),
                                              (("--only",), {"nargs": "*", "default": None})])
    inter, proc = cfg["paths"]["interim"], cfg["paths"]["processed"]
    thr, year = cfg["labels"]["underserved_kbps"], cfg["ookla"]["year"]
    bt_year = cfg.get("signals", {}).get("calibration_backtest_year") or year - 1
    base = list(cfg["model"]["features"])
    cands = {k: v for k, v in CANDIDATES.items() if not a.only or k in a.only}
    variants = {"current": {"feats": base, "params": {}}}
    for name, c in cands.items():
        feats = [f for f in base if f not in c.get("drop", [])] + [f for f in c.get("add", []) if f not in base]
        variants[name] = {"feats": feats, "params": c.get("params", {})}
    builders = list({id(b): b for c in cands.values() for b in c.get("builders", [])}.values())

    static = pd.read_parquet(proc / f"features_r{res}.parquet")
    ann = lambda y: pd.read_parquet(inter / f"ookla_fixed_{y}_r{res}.parquet", columns=["h3", "download_kbps", "tests"])
    splits = {"backtest": make_split(static, inter, res, bt_year, ann(bt_year + 1), cfg, builders, f"backtest {bt_year}->{bt_year + 1}")}
    if (inter / f"ookla_fixed_{year + 1}_r{res}.parquet").exists():
        splits["forward"] = make_split(static, inter, res, year, ann(year + 1), cfg, builders, f"forward {year}->{year + 1}")
    for s in splits.values():
        print(f"{s.name}: {len(s.train):,} training rows, {len(s.test):,} blind spots measured later "
              f"({100 * (s.test.later_kbps < thr).mean():.1f}% slow)", flush=True)

    rows, preds = [], {k: {} for k in splits}
    for name, v in variants.items():
        params = fit_lgbm_params(cfg, **v["params"])
        p_bt = predict(splits["backtest"], v["feats"], params, thr)
        cal = calibration_from(splits["backtest"], p_bt)
        preds["backtest"][name] = p_bt
        rows.append({"variant": name, "split": "backtest", "n_feats": len(v["feats"]),
                     **metrics(splits["backtest"], p_bt, thr)})
        if "forward" in splits:
            p_fw = predict(splits["forward"], v["feats"], params, thr)
            p_fw["reg_cal"] = apply_calibration(p_fw["reg_raw"], splits["forward"].level, cal)
            preds["forward"][name] = p_fw
            rows.append({"variant": name, "split": "forward", "n_feats": len(v["feats"]),
                         **metrics(splits["forward"], p_fw, thr, cal)})
        print(f"  {name} done", flush=True)
    report = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n", report.round(3).to_string(index=False))
    report.to_csv(proc / f"backtest_features{sfx}.csv", index=False)

    if len(variants) > 1:
        cis = []
        for split, s in splits.items():
            y = np.log1p(s.test["later_kbps"].to_numpy(float))
            slow = (s.test["later_kbps"].to_numpy(float) < thr).astype(int)
            key = "reg_cal" if split == "forward" else "reg_raw"
            for metric, yy, k, fn in [("r2", y, key, r2_score), ("roc_auc", slow, "p_slow", roc_auc_score)]:
                ci = paired_bootstrap(yy, {n: p[k] for n, p in preds[split].items()}, fn, "current", a.n_boot,
                                      cfg["model"]["random_state"])
                cis.append(ci.assign(split=split, metric=f"{metric} ({k})" if metric == "r2" else metric))
        ci = pd.concat(cis).rename_axis("variant").reset_index()
        print("\nDifference vs current (paired bootstrap, 95% CI):")
        print(ci.round(3).to_string(index=False))
        ci.to_csv(proc / f"backtest_features_ci{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
