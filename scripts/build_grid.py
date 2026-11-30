"""Build the H3 grids for Turkey and save them as Parquet.

Usage:  python scripts/build_grid.py
Needs:  data/external/turkey_adm0.geojson  (see data/README.md)
"""
from gapmap.config import load_config
from gapmap.grid import build_grid, load_boundary_geojson


def main() -> None:
    cfg = load_config()
    geom = load_boundary_geojson(cfg["paths"]["boundary"])
    out_dir = cfg["paths"]["interim"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in ("analysis_resolution", "siting_resolution"):
        res = cfg["grid"][key]
        grid = build_grid(geom, res)
        path = out_dir / f"grid_r{res}.parquet"
        grid.to_parquet(path, index=False)
        print(f"res {res}: {len(grid):,} cells, mean area {grid.area_km2.mean():.2f} km² -> {path}")


if __name__ == "__main__":
    main()
