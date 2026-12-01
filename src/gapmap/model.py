"""LightGBM model with spatial block cross-validation."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from .grid import to_parent


def spatial_groups(cells, block_resolution: int = 4) -> np.ndarray:
    """Group id = parent H3 cell, so neighbouring hexes never split across train/test."""
    return np.asarray(to_parent(cells, block_resolution))


def training_label(train: pd.DataFrame, kind: str = "fixed") -> tuple[pd.Series, pd.Series]:
    """(kbps, tests) to train on. For fixed broadband these are label_kbps / label_tests from
    build_features (the year WITHOUT the quarter used as the own_* sparse observation, so the
    feature never contains the label's tests); otherwise the annual values."""
    if kind == "fixed" and {"label_kbps", "label_tests"} <= set(train.columns):
        return train["label_kbps"], train["label_tests"]
    return train[f"{kind}_download_kbps"], train[f"{kind}_tests"]


def spatial_cv(X: pd.DataFrame, y: pd.Series, groups, params: dict, n_splits: int = 5,
               sample_weight=None) -> pd.DataFrame:
    """Return per-fold MAE and R² for a LightGBM regressor under spatial block CV."""
    rows = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        m = lgb.LGBMRegressor(**params, verbose=-1)
        sw = None if sample_weight is None else np.asarray(sample_weight)[tr]
        m.fit(X.iloc[tr], y.iloc[tr], sample_weight=sw)
        p = m.predict(X.iloc[te])
        rows.append({"fold": k, "mae": mean_absolute_error(y.iloc[te], p), "r2": r2_score(y.iloc[te], p)})
    return pd.DataFrame(rows)


def fit(X: pd.DataFrame, y: pd.Series, params: dict, sample_weight=None) -> lgb.LGBMRegressor:
    m = lgb.LGBMRegressor(**params, verbose=-1)
    m.fit(X, y, sample_weight=sample_weight)
    return m


def oof_predictions(X: pd.DataFrame, y: pd.Series, groups, params: dict, n_splits: int = 5,
                    sample_weight=None) -> np.ndarray:
    """Out-of-fold predictions: every row is predicted by a model that never saw its block."""
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = lgb.LGBMRegressor(**params, verbose=-1)
        sw = None if sample_weight is None else np.asarray(sample_weight)[tr]
        m.fit(X.iloc[tr], y.iloc[tr], sample_weight=sw)
        oof[te] = m.predict(X.iloc[te])
    return oof


def speed_metrics(y_log: np.ndarray, p_log: np.ndarray, threshold_kbps: float = 10_000) -> dict:
    """Metrics on log1p(kbps) targets, plus Mb/s errors and the < threshold classification."""
    y_log, p_log = np.asarray(y_log), np.asarray(p_log)
    y, p = np.expm1(y_log), np.expm1(p_log)
    slow, pred_slow = y < threshold_kbps, p < threshold_kbps
    tp = int((slow & pred_slow).sum())
    return {
        "n": len(y),
        "r2_log": r2_score(y_log, p_log),
        "mae_log": mean_absolute_error(y_log, p_log),
        "median_abs_err_mbps": float(np.median(np.abs(y - p)) / 1000),
        "median_ratio_err": float(np.median(np.exp(np.abs(y_log - p_log)))),   # 1.5 = typical 50% off
        "slow_actual": int(slow.sum()),
        "slow_recall": tp / slow.sum() if slow.sum() else float("nan"),
        "slow_precision": tp / pred_slow.sum() if pred_slow.sum() else float("nan"),
    }