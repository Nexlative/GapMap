"""Data for the web map: inhabited res-8 hexes, coarse aggregates, reasons and expansion zones.

The full grid has ~1 M hexes, ~370 k of them inhabited – too many to send to a browser at once.
The map therefore asks for coarse parents (res 6 / 7) when zoomed out and for res-8 hexes only
inside the visible bounding box when zoomed in. Uninhabited hexes are never sent.

Risk of a hex (same definition as the expansion-zone demand in scripts/select_sites.py):
1 for measured underserved, 0 for measured served, P(slow) for unmeasured hexes.
"risk_share" of a coarse cell = risk-weighted people / people – a ranking score, not the share of
people below 10 Mb/s.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import h3
import numpy as np
import pandas as pd

FINE_COLUMNS = ["h3", "lat", "lon", "population", "status", "risk_band", "p_underserved",
                "fixed_tests", "fixed_download_kbps", "pred_download_kbps", "province", "risk",
                "share_special", "landuse_class"]


@dataclass
class MapData:
    fine: pd.DataFrame                                   # inhabited analysis-resolution hexes
    coarse: dict[int, pd.DataFrame] = field(default_factory=dict)
    reasons: pd.DataFrame | None = None                  # indexed by h3
    sites: pd.DataFrame | None = None
    resolution: int = 8
    coverage_k: int = 1
    # forward validation (scripts/validate_forward.py): {"year": 2026, "bands": {"high": 0.26, …}}
    validation: dict | None = None


def hex_risk(status: pd.Series, p: pd.Series) -> np.ndarray:
    """1 underserved, 0 served, P(slow) unmeasured (NaN P -> 0), 0 for anything else."""
    return np.select([status == "underserved", status == "unmeasured"],
                     [1.0, p.fillna(0.0).to_numpy()], default=0.0)


def build_fine(pred: pd.DataFrame, feats: pd.DataFrame, landuse: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join predictions with coordinates/province (and OSM special land use) and keep inhabited hexes only."""
    df = pred[pred["status"] != "uninhabited"].merge(feats[["h3", "lat", "lon", "province"]], on="h3", how="left")
    if landuse is not None:
        df = df.merge(landuse[["h3", "share_special", "landuse_class"]], on="h3", how="left")
    df["share_special"] = df.get("share_special", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["landuse_class"] = df.get("landuse_class", pd.Series("", index=df.index)).fillna("")
    df.loc[df["share_special"] <= 0, "landuse_class"] = ""
    df["risk"] = hex_risk(df["status"], df["p_underserved"])
    for c in FINE_COLUMNS:
        if c not in df:
            df[c] = np.nan
    return df[FINE_COLUMNS].reset_index(drop=True)


def aggregate(fine: pd.DataFrame, res: int) -> pd.DataFrame:
    """Sum fine hexes into parent cells at resolution `res`."""
    d = fine.assign(
        parent=[h3.cell_to_parent(c, res) for c in fine["h3"]],
        risk_people=fine["population"] * fine["risk"],
        underserved=(fine["status"] == "underserved").astype(int),
        unmeasured_people=fine["population"].where(fine["status"] == "unmeasured", 0.0),
        high_risk_people=fine["population"].where(fine["risk_band"] == "high", 0.0),
    )
    g = d.groupby("parent").agg(people=("population", "sum"), risk_people=("risk_people", "sum"),
                                underserved_hexes=("underserved", "sum"),
                                unmeasured_people=("unmeasured_people", "sum"),
                                high_risk_people=("high_risk_people", "sum"),
                                hexes=("h3", "size")).reset_index().rename(columns={"parent": "h3"})
    g["risk_share"] = (g["risk_people"] / g["people"].where(g["people"] > 0)).fillna(0.0)
    for c in ("people", "risk_people", "unmeasured_people", "high_risk_people"):
        g[c] = g[c].round(0)
    centres = [h3.cell_to_latlng(c) for c in g["h3"]]
    g["lat"] = [c[0] for c in centres]
    g["lon"] = [c[1] for c in centres]
    return g


def in_bbox(df: pd.DataFrame, bbox: tuple[float, float, float, float], pad: float = 0.0) -> pd.DataFrame:
    """Rows whose centre lies in (min_lon, min_lat, max_lon, max_lat), optionally padded by `pad` degrees."""
    x0, y0, x1, y1 = bbox
    m = df["lon"].between(x0 - pad, x1 + pad) & df["lat"].between(y0 - pad, y1 + pad)
    return df[m]


def site_geojson(sites: pd.DataFrame, k: int) -> dict:
    """Outline of every expansion zone (its res-6 cell + k rings) as a GeoJSON FeatureCollection."""
    feats = []
    for s in sites.sort_values("rank").itertuples(index=False):
        cells = h3.grid_disk(s.h3_r6, k)
        geom = h3.cells_to_geo(cells)
        props = {"rank": int(s.rank), "h3_r6": s.h3_r6, "province": s.province,
                 "lat": float(s.lat), "lon": float(s.lon),
                 "people_in_zone": round(float(s.people_in_zone)),
                 "unmeasured_people_in_zone": round(float(s.unmeasured_people_in_zone)),
                 "underserved_hexes_in_zone": int(s.underserved_hexes_in_zone),
                 "special_landuse_hexes_in_zone": int(getattr(s, "special_landuse_hexes_in_zone", 0)),
                 "risk_weighted_people": round(float(s.risk_weighted_people))}
        feats.append({"type": "Feature", "geometry": geom, "properties": props})
    return {"type": "FeatureCollection", "features": feats}


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def hex_detail(data: MapData, h3_id: str) -> dict | None:
    """Everything the click panel shows for one analysis-resolution hex."""
    row = data.fine[data.fine["h3"] == h3_id]
    if row.empty:
        return None
    out = {k: _clean(v) for k, v in row.iloc[0].to_dict().items()}
    # The regression model pulls predictions towards the mean (it finds ~1% of slow hexes in CV),
    # so a predicted speed would contradict the risk score. Only measured speeds are shown.
    out.pop("pred_download_kbps", None)
    out["reasons"] = []
    if data.reasons is not None and h3_id in data.reasons.index:
        r = data.reasons.loc[h3_id]
        out["reasons"] = [r[f"reason{j}"] for j in (1, 2, 3)
                          if f"reason{j}" in r and isinstance(r[f"reason{j}"], str)]
    out["band_check"] = None
    v = data.validation
    if v and out.get("status") == "unmeasured" and out.get("risk_band") in v["bands"]:
        out["band_check"] = {"year": v["year"], "slow_share": v["bands"][out["risk_band"]]}
    out["zone_rank"] = None
    if data.sites is not None and len(data.sites):
        parent = h3.cell_to_parent(h3_id, 6)
        for s in data.sites.sort_values("rank").itertuples(index=False):
            if h3.grid_distance(parent, s.h3_r6) <= data.coverage_k:
                out["zone_rank"] = int(s.rank)
                break
    return out


def records(df: pd.DataFrame, columns: list[str], decimals: int = 3) -> list[dict]:
    """Compact JSON records (rounded floats, NaN -> None)."""
    sub = df[[c for c in columns if c in df]].copy()
    for c in sub.select_dtypes("number"):
        sub[c] = sub[c].round(decimals)
    sub = sub.astype(object).where(sub.notna(), None)
    return sub.to_dict(orient="records")


def load_validation(proc) -> dict | None:
    """Latest forward-validation band table: share of hexes per risk band that were really slow."""
    files = sorted(proc.glob("validation_forward_[0-9][0-9][0-9][0-9]_bands.csv"))
    if not files:
        return None
    f = files[-1]
    bands = pd.read_csv(f, index_col=0)["slow_later"]
    return {"year": int(f.name.split("_")[2]), "bands": {k: float(v) for k, v in bands.items()}}


def load(cfg: dict) -> MapData:
    """Read the pipeline outputs (paths from config.yaml)."""
    proc = cfg["paths"]["processed"]
    res = cfg["grid"]["analysis_resolution"]
    pred = pd.read_parquet(proc / "predictions.parquet")
    feats = pd.read_parquet(proc / f"features_r{res}.parquet", columns=["h3", "lat", "lon", "province"])
    lu_path = cfg["paths"]["interim"] / f"landuse_r{res}.parquet"
    landuse = pd.read_parquet(lu_path) if lu_path.exists() else None
    fine = build_fine(pred, feats, landuse)
    data = MapData(fine=fine, resolution=res, coverage_k=cfg["siting"]["coverage_k"],
                   validation=load_validation(proc))
    for r in (5, 6, 7):
        if r < res:
            data.coarse[r] = aggregate(fine, r)
    if (proc / "reasons.parquet").exists():
        data.reasons = pd.read_parquet(proc / "reasons.parquet").set_index("h3")
    if (proc / "sites.parquet").exists():
        data.sites = pd.read_parquet(proc / "sites.parquet")
    return data
