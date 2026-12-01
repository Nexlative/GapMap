"""GapMap Türkiye API (FastAPI).

Run:  uvicorn app.backend.main:app --reload     (from the repo root, after the pipeline in README)
Open: http://127.0.0.1:8000

Endpoints
  GET /api/health                         data / PDF availability
  GET /api/hexes?res=6|7|8&bbox=...       map layer; res 8 (and 7) need bbox=min_lon,min_lat,max_lon,max_lat
  GET /api/hex/{h3}                       click panel: status, speeds, risk, reasons, zone
  GET /api/sites                          expansion zones as GeoJSON outlines
  GET /api/zones/{h3}/report.pdf          "Why this zone?" PDF (needs WeasyPrint + Pango)
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from gapmap import webdata
from gapmap.config import REPO_ROOT, load_config

cfg = load_config()
FRONTEND = REPO_ROOT / "app" / "frontend"
MAX_FEATURES = 60_000          # per request; the frontend asks the user to zoom in beyond this
FINE_FIELDS = ["h3", "category", "population"]       # details come from /api/hex/{h3} on click
COARSE_FIELDS = ["h3", "people", "risk_share", "underserved_hexes", "unmeasured_people", "high_risk_people"]

app = FastAPI(title="GapMap Türkiye API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


@lru_cache(maxsize=1)
def get_data() -> webdata.MapData:
    pred = cfg["paths"]["processed"] / "predictions.parquet"
    if not pred.exists():
        raise HTTPException(503, f"No predictions yet: {pred.relative_to(REPO_ROOT)} is missing – run the pipeline")
    return webdata.load(cfg)


@lru_cache(maxsize=1)
def _pdf_available() -> bool:
    try:
        import weasyprint  # noqa: F401
        return True
    except Exception:          # OSError when Pango is missing on Windows
        return False


def _parse_bbox(bbox: str | None):
    if bbox is None:
        return None
    try:
        vals = tuple(float(v) for v in bbox.split(","))
    except ValueError:
        raise HTTPException(400, "bbox must be min_lon,min_lat,max_lon,max_lat")
    if len(vals) != 4 or vals[0] >= vals[2] or vals[1] >= vals[3]:
        raise HTTPException(400, "bbox must be min_lon,min_lat,max_lon,max_lat")
    return vals


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health")
def health():
    pred = cfg["paths"]["processed"] / "predictions.parquet"
    return {"status": "ok", "predictions_available": pred.exists(), "pdf_available": _pdf_available(),
            "analysis_resolution": cfg["grid"]["analysis_resolution"]}


@app.get("/api/hexes")
def hexes(res: int = Query(6), bbox: str | None = None):
    """Map layer. Coarse cells carry people / risk-weighted people; fine hexes carry status and risk band."""
    data = get_data()
    box = _parse_bbox(bbox)
    if res == data.resolution:
        df, fields = data.fine, FINE_FIELDS
    elif res in data.coarse:
        df, fields = data.coarse[res], COARSE_FIELDS
    else:
        raise HTTPException(400, f"res must be one of {sorted([*data.coarse, data.resolution])}")
    if res > min(data.coarse, default=res) and box is None:
        raise HTTPException(400, f"bbox is required for res {res}")
    if box is not None:
        df = webdata.in_bbox(df, box, pad=0.05)
    truncated = len(df) > MAX_FEATURES
    if truncated:
        df = df.nlargest(MAX_FEATURES, "people" if "people" in df else "population")
    decimals = 0 if res == data.resolution else 3            # fine hexes: whole people are enough
    return {"res": res, "count": len(df), "truncated": truncated, "items": webdata.records(df, fields, decimals)}


@app.get("/api/summary")
def summary():
    """Country totals, provinces (with bbox) and the zone list for the overview panel."""
    return webdata.summary(get_data())


@app.get("/api/hex/{h3_id}")
def hex_detail(h3_id: str):
    d = webdata.hex_detail(get_data(), h3_id)
    if d is None:
        raise HTTPException(404, "Unknown or uninhabited hex")
    return d


@app.get("/api/sites")
def sites():
    data = get_data()
    if data.sites is None:
        raise HTTPException(503, "No expansion zones yet – run scripts/select_sites.py")
    return webdata.site_geojson(data.sites, data.coverage_k)


@app.get("/api/zones/{h3_id}/report.pdf")
def zone_report(h3_id: str):
    if not _pdf_available():
        raise HTTPException(501, "PDF reports need WeasyPrint with the Pango library (not installed)")
    from gapmap.report import render_pdf

    zone = hex_detail(h3_id)
    ctx = {"zone": zone, "reasons": zone["reasons"], "project": cfg["project"]["name"]}
    return Response(render_pdf(ctx), media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="gapmap_{h3_id}.pdf"'})
