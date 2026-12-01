"""'Why this zone?' report: HTML via Jinja2 (print to PDF in the browser), PDF via WeasyPrint if installed."""
from __future__ import annotations

import math
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import REPO_ROOT

TEMPLATES = REPO_ROOT / "reports" / "templates"


def _num(v) -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{round(v):,}"


def _big(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if v >= 1e6:
        return f"{v / 1e6:.1f} M"
    if v >= 1e4:
        return f"{v / 1e3:.0f} k"
    return f"{round(v):,}"


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:.0f}%"


def environment() -> Environment:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    env.filters.update(num=_num, big=_big, pct=_pct)
    return env


def render_html(context: dict, template: str = "zone_report.html") -> str:
    return environment().get_template(template).render(**context)


def render_pdf(context: dict, out_path: str | Path | None = None) -> bytes:
    from weasyprint import HTML  # imported lazily: needs system libraries (pango)

    pdf = HTML(string=render_html(context), base_url=str(TEMPLATES)).write_pdf()
    if out_path:
        Path(out_path).write_bytes(pdf)
    return pdf
