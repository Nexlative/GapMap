"""GapMap Türkiye API (FastAPI).

Run:  uvicorn app.backend.main:app --reload
Then open app/frontend/index.html (or http://127.0.0.1:8000/ which serves it).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from gapmap.config import REPO_ROOT, load_config

cfg = load_config()
PRED_PATH = cfg["paths"]["processed"] / "predictions.parquet"   # written by the training notebook
FRONTEND = REPO_ROOT / "app" / "frontend"

app = FastAPI(title="GapMap Türkiye API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


def _predictions() -> pd.DataFrame:
    if not PRED_PATH.exists():
        raise HTTPException(503, f"No predictions yet: {PRED_PATH.relative_to(REPO_ROOT)} is missing")
    return pd.read_parquet(PRED_PATH)


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "predictions_available": PRED_PATH.exists()}


@app.get("/api/hexes")
def hexes(status: str | None = None, limit: int = 200_000):
    """List of {h3, pred_download_kbps, status, priority} for the map layer."""
    df = _predictions()
    if status:
        df = df[df["status"] == status]
    cols = [c for c in ["h3", "pred_download_kbps", "status", "priority"] if c in df]
    return df[cols].head(limit).to_dict(orient="records")


@app.get("/api/zones/{h3_id}")
def zone(h3_id: str):
    df = _predictions()
    row = df[df["h3"] == h3_id]
    if row.empty:
        raise HTTPException(404, "Unknown hex")
    return row.iloc[0].to_dict()


@app.get("/api/zones/{h3_id}/report.pdf")
def zone_report(h3_id: str):
    from gapmap.report import render_pdf

    ctx = {"zone": zone(h3_id), "reasons": [], "project": cfg["project"]["name"]}
    return Response(render_pdf(ctx), media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="gapmap_{h3_id}.pdf"'})
