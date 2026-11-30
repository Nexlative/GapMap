# Notebooks

Suggested order (name files with a number prefix and your initials, e.g. `01_eda_ysm.ipynb`):

1. `01_eda` – Ookla distribution per hex, test-count map, share of population below 10 Mb/s
2. `02_features` – join OpenCelliD, WorldPop, OSM and DEM features to the res-7 grid
3. `03_train` – LightGBM with spatial block CV (`gapmap.model.spatial_cv`), baselines
4. `04_explain` – SHAP summary + per-hex reasons (`gapmap.explain`)
5. `05_siting` – priority score and greedy site selection (`gapmap.siting`); write
   `data/processed/predictions.parquet` for the app

Keep reusable code in `src/gapmap/`; notebooks should mostly call functions.
Clear large outputs before committing.
