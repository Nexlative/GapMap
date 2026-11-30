"""OpenCelliD cell-site data (licence CC BY-SA 4.0).

The country file for Turkey is MCC 286 and needs a free API token:
https://opencellid.org/ocid/downloads?token=<TOKEN>&type=mcc&file=286.csv.gz
The file has no header row; columns are listed in COLUMNS.
"""
from __future__ import annotations

import pandas as pd

COLUMNS = ["radio", "mcc", "net", "area", "cell", "unit", "lon", "lat", "range",
           "samples", "changeable", "created", "updated", "averageSignal"]


def download_url(token: str, mcc: int = 286) -> str:
    return f"https://opencellid.org/ocid/downloads?token={token}&type=mcc&file={mcc}.csv.gz"


def read_cells(path, mcc: int = 286, operators: dict | None = None, radios=None) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df = df[df["mcc"] == mcc]
    if radios:
        df = df[df["radio"].isin(radios)]
    if operators:
        df = df[df["net"].isin(operators.keys())].copy()
        df["operator"] = df["net"].map(operators)
    return df.reset_index(drop=True)
