"""'Why this zone?' report: HTML via Jinja2, PDF via WeasyPrint."""
from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import REPO_ROOT

TEMPLATES = REPO_ROOT / "reports" / "templates"


def render_html(context: dict, template: str = "zone_report.html") -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    return env.get_template(template).render(**context)


def render_pdf(context: dict, out_path: str | Path | None = None) -> bytes:
    from weasyprint import HTML  # imported lazily: needs system libraries (pango)

    pdf = HTML(string=render_html(context), base_url=str(TEMPLATES)).write_pdf()
    if out_path:
        Path(out_path).write_bytes(pdf)
    return pdf
