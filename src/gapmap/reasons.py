"""Plain-language reasons from LightGBM's built-in TreeSHAP (pred_contrib=True).

For the 'below 10 Mb/s?' classifier a positive contribution raises the risk. The top positive
contributions of a hex become sentences such as "Distance to nearest city: 48 km".
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

# feature -> (label, unit/format)
LABELS = {
    "population": ("People in the hex", "people"),
    "log_population": ("People in the hex", "log_people"),
    "pop_density_km2": ("Population density", "per_km2"),
    "population_k1": ("People in the hex and its 6 neighbours", "people"),
    "dist_any_km": ("Distance to nearest mobile cell (any operator)", "km"),
    "dist_lte_km": ("Distance to nearest 4G/LTE cell", "km"),
    "dist_nr_km": ("Distance to nearest 5G cell", "km"),
    "dist_turkcell_km": ("Distance to nearest Turkcell cell", "km"),
    "dist_vodafone_km": ("Distance to nearest Vodafone cell", "km"),
    "dist_turk_telekom_km": ("Distance to nearest Türk Telekom cell", "km"),
    "sites_5km": ("Mobile cells within 5 km", "count"),
    "dist_town_km": ("Distance to nearest town", "km"),
    "dist_city_km": ("Distance to nearest city", "km"),
    "prov_fixed_bb_per100": ("Fixed-broadband subscriptions per 100 people (province)", "per100"),
    "prov_fiber_share": ("Fibre share of fixed broadband (province)", "share"),
    "prov_mobile_bb_per100": ("Mobile-broadband subscriptions per 100 people (province)", "per100"),
    "dist_major_road_km": ("Distance to nearest main road", "km"),
    "dist_minor_road_km": ("Distance to nearest secondary road", "km"),
    "road_km_k1": ("Road length in the hex and its 6 neighbours", "km"),
    "share_special": ("Share of industrial / airport / military land", "share"),
    "slope_mean_deg": ("Mean slope of the terrain", "deg"),
    "elev_std_m": ("Terrain ruggedness (elevation spread in the hex)", "m"),
}


# Features that measure the same thing are merged into one reason: their SHAP values are added
# (SHAP is additive, so the sum is the group's contribution). Without this, rural hexes almost
# always got "few people" as reason 1 (and sometimes 2 and 3), which says little to a planner.
# The sentence is neutral ("settlement size") on purpose: the group can raise the risk because the
# hex itself is small even when its neighbours are not, so "sparsely populated" would be wrong.
# road_km_k1 belongs here too: it correlates 0.90 with population_k1 (log, training hexes), so on
# its own it took reason 1 for 75% of hexes with sentences like "31 km of road" as a risk.
# group name -> member features
#
# Measurement signals (signals.py): speed and test count only make sense together, so each pair is
# one reason. A missing value is itself information ("no test here at all"), and SHAP can give it a
# positive contribution, so the sentence covers that case too.
GROUPS = {
    "settlement_group": ["population", "log_population", "pop_density_km2", "population_k1", "road_km_k1"],
    "own_group": ["own_log_kbps", "own_tests"],
    "prior_group": ["prior_log_kbps", "prior_tests"],
    "neighbour_group": ["nb2_log_kbps", "nb2_slow_share", "nb2_log_tests",
                        "nb5_log_kbps", "nb5_slow_share", "nb5_log_tests"],
}
# measurement group -> its test-count column (see top_reasons)
MEASUREMENT_GROUPS = {"own_group": "own_tests", "prior_group": "prior_tests", "neighbour_group": "nb5_log_tests"}
# Year labels in the measurement sentences; scripts/explain_zones.py sets them from config.yaml.
YEARS = {"own": "2025", "prior": "2023–24"}


def _measured(kbps_log, tests) -> tuple[str, str] | None:
    if tests is None or not np.isfinite(tests) or tests <= 0 or not np.isfinite(kbps_log):
        return None
    n = int(round(tests))
    return f"{np.expm1(kbps_log) / 1000:.1f} Mb/s", f"{n} test{'s' if n != 1 else ''}"


def _own_sentence(row: pd.Series) -> str:
    m = _measured(row.get("own_log_kbps", np.nan), row.get("own_tests", np.nan))
    if m is None:
        return f"No Ookla speed test in this hex in {YEARS['own']}"
    return f"Few speed tests here in {YEARS['own']}: {m[1]}, mean {m[0]}"


def _prior_sentence(row: pd.Series) -> str:
    m = _measured(row.get("prior_log_kbps", np.nan), row.get("prior_tests", np.nan))
    if m is None:
        return f"No Ookla speed test in this hex in {YEARS['prior']}"
    return f"Earlier measurement ({YEARS['prior']}): mean {m[0]} from {m[1]}"


def _neighbour_sentence(row: pd.Series) -> str:
    # res-8 hexes: 2 rings ≈ 1.5 km, 5 rings ≈ 4 km around the hex
    for k, dist in ((2, "1.5"), (5, "4")):
        tests = row.get(f"nb{k}_log_tests", np.nan)
        if tests is not None and np.isfinite(tests) and tests > 0:
            n = int(round(np.expm1(tests)))
            return (f"Measured hexes within ~{dist} km ({YEARS['own']}): mean "
                    f"{np.expm1(row[f'nb{k}_log_kbps']) / 1000:.1f} Mb/s, "
                    f"{100 * row[f'nb{k}_slow_share']:.0f}% of {n} tests below 10 Mb/s")
    return f"No measured hex within ~4 km in {YEARS['own']}"


def _settlement_sentence(row: pd.Series) -> str:
    parts = []
    if "population" in row:
        parts.append(f"{format_value('population', row['population'])} people in the hex")
    if "population_k1" in row:
        parts.append(f"{format_value('population_k1', row['population_k1'])} with its 6 neighbours")
    text = "Settlement size: " + (", ".join(parts) if parts else "unknown")
    if "road_km_k1" in row:
        text += f"; {format_value('road_km_k1', row['road_km_k1'])} of road nearby"
    return text


GROUP_SENTENCES = {"settlement_group": _settlement_sentence, "own_group": _own_sentence,
                   "prior_group": _prior_sentence, "neighbour_group": _neighbour_sentence}


def format_value(feature: str, value: float) -> str:
    _, unit = LABELS.get(feature, (feature, ""))
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    if unit == "km":
        return f"{value:.1f} km" if value < 10 else f"{value:.0f} km"
    if unit == "people":
        return f"{value:,.0f}"
    if unit == "log_people":
        return f"{np.expm1(value):,.0f}"
    if unit == "per_km2":
        return f"{value:,.0f} per km²"
    if unit == "count":
        return f"{value:.0f}"
    if unit == "per100":
        return f"{value:.1f}"
    if unit == "share":
        return f"{100 * value:.0f}%"
    if unit == "deg":
        # qualifier helps the reader: in the data, flat plains (< 1°) AND steep land are slower
        # than gently sloped towns (U-shape, Dec 2026 analysis)
        q = " (flat)" if value < 2 else " (steep)" if value >= 15 else ""
        return (f"{value:.1f}°" if value < 10 else f"{value:.0f}°") + q
    if unit == "m":
        return f"{value:.0f} m"
    return f"{value:.3g}"


def sentence(feature: str, value: float) -> str:
    label = LABELS.get(feature, (feature, ""))[0]
    return f"{label}: {format_value(feature, value)}"


def contributions(booster: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """TreeSHAP contributions (log-odds) per feature; the 'bias' column is the model's base value."""
    c = booster.predict(X, pred_contrib=True)
    return pd.DataFrame(c, columns=[*X.columns, "bias"], index=X.index)


def group_contributions(contrib: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Merge grouped features (GROUPS): their SHAP values are summed into one column named after the group."""
    c = contrib[feats].copy()
    for group, members in GROUPS.items():
        present = [f for f in members if f in c.columns]
        if present:
            c[group] = c[present].sum(axis=1)
            c = c.drop(columns=present)
    return c


def top_reasons(X: pd.DataFrame, contrib: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """For every row: the k features (or feature groups, see GROUPS) that raise the risk most, as
    names, SHAP values and sentences. Fewer than k reasons are returned when fewer push the risk up."""
    cg = group_contributions(contrib, list(X.columns))
    # A missing measurement raises the risk for almost every unmeasured hex (the SHAP baseline is
    # mostly training hexes, nearly all with earlier tests): as reason 1 it took 80% of the top
    # unmeasured hexes and pushed out the informative reasons. So a measurement group is only a
    # reason when the hex HAS such tests; the panel states "no test" separately.
    for group, tests_col in MEASUREMENT_GROUPS.items():
        if group in cg.columns and tests_col in X.columns:
            cg.loc[~(X[tests_col].fillna(0).to_numpy() > 0), group] = -np.inf
    names = list(cg.columns)
    vals = cg.to_numpy()
    order = np.argsort(-vals, axis=1)[:, :k]
    rows = []
    for i, idx in enumerate(order):
        rec = {}
        row = X.iloc[i]
        for j, f_i in enumerate(idx, start=1):
            v = vals[i, f_i]
            name = names[f_i]
            ok = v > 0
            text = None
            if ok:
                text = GROUP_SENTENCES[name](row) if name in GROUP_SENTENCES else sentence(name, float(row[name]))
            rec[f"reason{j}_feature"] = name if ok else None
            rec[f"reason{j}_shap"] = float(v) if ok else None
            rec[f"reason{j}"] = text
        rows.append(rec)
    return pd.DataFrame(rows, index=X.index)
