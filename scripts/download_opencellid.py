"""Download the OpenCelliD file for Turkey (MCC 286).

Usage:  set OPENCELLID_TOKEN in .env (or the environment), then
        python scripts/download_opencellid.py
"""
import os
import urllib.request

from gapmap.config import load_config
from gapmap.opencellid import download_url, read_cells


def _token() -> str:
    tok = os.getenv("OPENCELLID_TOKEN")
    if not tok and os.path.exists(".env"):
        for line in open(".env", encoding="utf-8"):
            if line.startswith("OPENCELLID_TOKEN="):
                tok = line.split("=", 1)[1].strip()
    if not tok:
        raise SystemExit("OPENCELLID_TOKEN is not set – get a free token at opencellid.org")
    return tok


def main() -> None:
    cfg = load_config()
    c = cfg["opencellid"]
    out = cfg["paths"]["raw"] / f"opencellid_{c['mcc']}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(download_url(_token(), c["mcc"]), out)
    cells = read_cells(out, c["mcc"], c["operators"], c["radios"])
    dst = cfg["paths"]["interim"] / "opencellid_tur.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(dst, index=False)
    print(cells.groupby(["operator", "radio"]).size().unstack(fill_value=0))
    print("->", dst)


if __name__ == "__main__":
    main()
