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
