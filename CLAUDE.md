# CLAUDE.md – GapMap Türkiye

Read this first. It is the hand-over from earlier work (Nov–Dec 2026) and the source of truth for
decisions, numbers and working rules.

## 1. Project
- **GapMap Türkiye** – explainable AI planner for broadband expansion in Turkey.
  SIC 20 AI Capstone (Samsung Innovation Campus), Group 1. UN SDG 9, Target 9.c.
- Team: **Yağız Sedat Metin** (GitHub `Nexlative`, the user) and **Burak Evren**.
- Deadline: **January 2027** (final report + demo).
- Repos:
  - `Nexlative/GapMap` (private) – working repo, all development happens here.
  - `edasaruhan/SIC_AI_20_Capstone_Group_1` – official team repo; final code will be moved there later.
- Idea: split Turkey into H3 hexagons → predict broadband quality where it is not measured →
  explain each prediction (SHAP) → recommend expansion zones (greedy maximal coverage) →
  web map + one-page "Why this zone?" PDF report.

## 2. How to work with the user
- **Talk to the user in Turkish.** Code, comments, commit messages, docs and README stay in English.
- Be honest and precise. Never invent numbers, sources or results. Verify by running code.
  Say clearly when something is a guess, untested, or a limitation.
- The user wants to diagnose problems independently first; explain *why* something failed.
- **Git (user, 2 Dec 2026): Claude commits, pushes the finished branch and writes the PR
  description** (markdown file, path given to the user). **The user opens and merges the PRs
  himself** – never run `gh pr create`, merge or close PRs.
- Ask before long-running or destructive commands (deleting data, re-downloading, force push).

## 3. Environment (user's machine)
- Windows, PowerShell. Repo: `C:\Users\sedat\Desktop\sic_capstone\GapMap`. Python 3.14 in `.venv`.
- Always activate first: `.venv\Scripts\activate` (prompt shows `(.venv)`).
- Run every command from the repo root (not from `src\gapmap`).
- **Never use paths with non-ASCII characters or spaces.** LightGBM's C library cannot write to
  them on Windows (the folder used to be `sıc capstone`). Models are therefore saved with
  `Path.write_text(booster.model_to_string())`, not `save_model()`. Keep it that way.
- `pytest` must pass before every commit (170 tests as of January 2027).
- Windows PowerShell 5.1 mangles double quotes in arguments to native programs: write
  multi-line commit messages to a file and use `git commit -F <file>`.
- WeasyPrint (PDF reports) needs Pango on Windows: installed with MSYS2 (`C:\msys64`,
  `pacman -S mingw-w64-ucrt-x86_64-pango`, Dec 2026). `report.use_msys2_pango()` sets
  `WEASYPRINT_DLL_DIRECTORIES` to `C:\msys64\ucrt64\bin` (PATH untouched; an existing value wins).
  Check the printed layout with BOTH engines: WeasyPrint (`/report/zone/<rank>.pdf`) and headless
  Edge `--print-to-pdf` (the browser's "Save as PDF").
- httpx2 is a real PyPI package (pydantic/httpx2); Starlette's TestClient prefers it. Do not
  change it back to httpx.

## 4. Git workflow
1. `git checkout main && git pull`
2. `git checkout -b feature/<short-name>` (new, never-used name)
3. change → `pytest` → `git add <files>` → `git commit -m "..."`
4. `git push -u origin <branch>` + PR description → the user opens the PR, merges, deletes the branch.
- Never push new commits to a branch whose PR is already merged (it happened once: the commit
  did not reach main and needed a second PR).
- Never commit data, models, `.env` (all in `.gitignore`). Small reference tables live in
  `data/reference/` and are committed.

## 5. Pipeline (run in this order)
All scripts read `configs/config.yaml`. `--res N` runs any step at another H3 resolution; outputs
then get a `_rN` suffix so they never overwrite the main ones.

| Step | Command | Output |
|---|---|---|
| Grid | `python scripts/build_grid.py` (`--res 8 --simplify 0.001` for speed) | `data/interim/grid_r{res}.parquet` |
| Ookla download (once per quarter/type) | `python scripts/download_ookla.py --type fixed --year 2025 --quarter 1` | `data/raw/ookla_*_tur_bbox.parquet` + interim |
| Ookla re-grid (no download) | `python scripts/regrid_ookla.py` | `ookla_{fixed,mobile}_2025_r{res}.parquet` |
| Combine quarters | `python scripts/combine_ookla.py --type fixed --year 2025` | combined table |
| OpenCelliD | `python scripts/download_opencellid.py` (token in `.env`) | `opencellid_tur.parquet` |
| Population | `python scripts/build_population.py` | `population_r{res}.parquet` |
| Features | `python scripts/build_features.py` (~3 min; needs the quarterly 2023/2024 files for sparse priors) | `data/processed/features_r{res}.parquet` |
| Regression | `python scripts/train_model.py` (~3 min: LightGBM + XGBoost + CatBoost stack, incl. 2024 → 2025 calibration backtest) | `predictions.parquet`, `cv_report.csv`, `models/` (+ `regression_calibration.json`, `regression_stack.json`) |
| Classifier | `python scripts/train_classifier.py` (after train_model; ~1 min incl. the 2024 → 2025 calibration backtest) | updates `predictions.parquet` (+ `models/classifier_calibration.json`) |
| SHAP reasons | `python scripts/explain_zones.py` (~5–7 min, 8 processes) | `reasons.parquet`, `models/reasons_background.json` |
| OSM special land use (needs `data/raw/osm/turkey-latest.osm.pbf`) | `python scripts/build_landuse.py` (~3 min) | `osm_landuse_areas.parquet`, `landuse_r{res}.parquet` |
| OSM infrastructure (after build_landuse) | `python scripts/build_osm_features.py` (~6 min, cached) | `osm_points_*.parquet`, `osm_features_r{res}.parquet` → re-run build_features |
| OSM hex context (panel / report; not a model feature) | `python scripts/build_osm_context.py` (~4 min, cached) | `osm_context_{points,river,stream,lake_shore}.parquet`, `osm_context_r{res}.parquet` |
| DEM download (once) | `python scripts/download_dem.py` | `data/raw/dem/*.tif` (118 tiles) |
| Terrain | `python scripts/build_terrain.py` (~1.5 min) | `terrain_r{res}.parquet` → re-run build_features |
| Forward validation | `download_ookla.py --year 2026 --quarter 1..3` → `combine_ookla.py --year 2026` → `python scripts/validate_forward.py` | `validation_forward_2026*.csv` (read by the web panel) |
| Report figures (ROC / PR of the forward test; stops if the areas differ from the saved validation) | `python scripts/report_figures.py` (~5 s) | `docs/img/report/{roc,pr}_forward_2026.png` |
| Earlier years (once, for `prior_*` features, before build_features) | `download_ookla.py --year 2024 --quarter 1..4`, `--year 2023 --quarter 2..4` → `combine_ookla.py --year 2024` / `2023` | `ookla_fixed_{2023,2024}_r8.parquet` |
| Robustness of the 2026 test (read only, trains nothing for the app) | `python scripts/validate_robustness.py` | `robustness_2026.md` (simple rules, never-tested hexes, row vs block intervals, zones vs a simple choice and an upper bound) |
| Signal ablation (optional) | `python scripts/compare_signals.py` (~5 min) | `signal_ablation.csv` |
| Province check vs BTK / TÜİK | `python scripts/validate_provinces.py` (TÜİK part only if `data/reference/tuik_province_2025.csv` exists) | `validation_provinces.csv`, `validation_provinces_corr.csv` |
| Feature ablation (optional) | `python scripts/compare_features.py` (~10 min) | `feature_ablation.csv` |
| **Feature selection (use this for new features)** | `python scripts/backtest_features.py [--only NAME ...]` (~30 s + ~10 s per candidate) | `backtest_features.csv`, `backtest_features_ci.csv` |
| Overture buildings (layer, not a feature yet) | `python scripts/build_buildings.py` (~8 min, DuckDB on S3) | `buildings_r{res}.parquet` (n_buildings, building_m2, n_buildings_osm) |
| GHSL + Meta RWI (layer, not a feature yet) | `python scripts/download_ghsl_rwi.py` → `python scripts/build_ghsl_rwi.py` (~4 min) | `ghsl_r{res}.parquet`, `rwi_r{res}.parquet` |
| VIIRS night lights (layer, not a feature yet; EOG file by hand in `data/raw/viirs/`) | `python scripts/build_viirs.py` (~1.5 min) | `viirs_tur_<year>.tif`, `viirs_r{res}.parquet` |
| Cell registry (MLS + OpenCelliD; layer) | `python scripts/build_towers.py` (~1.5 min; MLS archive in `data/raw/mls/`) | `mls_tur.parquet`, `cells_registry.parquet`, `lte_sites.parquet`, `cell_groups.parquet` |
| OSM power / rail / motorway / telecom / public (layer) | `python scripts/build_osm_infra.py` (~3 min, cached) | `osm_infra_*.parquet`, `osm_infra_r{res}.parquet` |
| Districts (ADM2) | `python scripts/build_districts.py` (~10 s) | `districts_r{res}.parquet` (h3, district_key, district, district_province) |
| District check vs TÜİK / SEGE-2022 | `python scripts/validate_districts.py` | `validation_districts{,_corr,_tiers}.csv` |
| Method tests (IPW, EB, XGBoost / CatBoost / stack, kriging, 8-quarter panel) | `python scripts/backtest_methods.py [--only NAME ...]` (~15 min; `--only` overwrites the CSVs with fewer rows) | `backtest_methods{,_ci,_labelling}.csv` |
| P10–P90 interval test (CQR, report only) | `python scripts/backtest_intervals.py` (~2 min) | `backtest_intervals{,_groups}.csv` |
| Labelling rules vs bands (report only) | `python scripts/compare_labelling.py` (~1 min) | `labelling_2026{,_matched,_country}.csv` |
| Expansion zones (~10 s since Jan 2027, was minutes; same zones) | `python scripts/select_sites.py [--n 50]` | `sites.parquet`, `sites.csv` |
| Web app | `uvicorn app.backend.main:app --reload` | http://127.0.0.1:8000 |

Data inputs (not in Git; see `data/README.md`): geoBoundaries ADM0/ADM1 in `data/external/`,
Ookla open data (CC BY-NC-SA 4.0, non-commercial), OpenCelliD MCC 286 (CC BY-SA 4.0),
WorldPop 2025 constrained 100 m R2025A (CC BY 4.0), BTK 2025 province table
(`data/reference/btk_province_2025.csv`). Team members get the processed data as
`GapMap_data_2025.zip` from the team Google Drive folder "GapMap data".

## 6. Key decisions (do not change silently)
- **Analysis resolution = H3 res 8** (~0.74 km², 979,081 hexes). Chosen after a measured res-7 vs
  res-8 comparison (table below): better classifier ranking, finer blind spots.
  **Siting resolution = res 6** (~36 km²). Spatial CV blocks = res-4 parents.
- Town/city thresholds (2,000 / 20,000 people) are defined per **res-7 hex**
  (`context.reference_resolution: 7`) and scaled by hex area, so they mean the same density at any
  resolution. (A bug once scaled them to the analysis resolution – fixed.)
- Target: **fixed broadband**, log1p(download kbps). Train on hexes with ≥ 5 tests,
  sample weight log1p(tests). Always report **spatial block CV**, plus random CV and a median baseline.
- Threshold: **10 Mb/s** = ITU / UN Tech Envoy 2030 universal meaningful connectivity target
  (100% of fixed-broadband subscriptions ≥ 10 Mb/s) – not "Broadband Commission".
- Ookla open-data speeds are **test averages per tile, not medians**. Per hex we use the
  test-weighted mean.
- The classifier ranks well but its yes/no flags are unreliable (precision ~15–18%). So
  **unmeasured hexes get a risk score + relative risk band (high = top 10%, medium = next 20%)**,
  not an "underserved" label. Never present "N million people below 10 Mb/s" from classifier flags.
- **Calibrated chance (Dec 2026, branch `feature/score-calibration`):** `p_slow_cal` = Platt scaling
  of the gap score, P = sigmoid(a + b·logit(score)), learned on the backtest (classifier trained on
  2024, outcome = slow among its 5,863 blind spots measured in 2025; a = −1.308, b = 0.375). Platt
  chosen over isotonic on backtest 5-fold CV log loss (0.359 vs 0.362); monotone → ranks, bands
  and zones unchanged. Forward 2026: ECE 0.110 → 0.010, Brier 0.119 → 0.082, mean 0.104 vs 0.102
  really slow; per band high 0.39 vs 0.37, medium 0.24 vs 0.20, low 0.06 vs 0.06, sparse 0.15 vs 0.17.
  Meaning: "chance the hex measures below 10 Mb/s once it gets enough tests a year later" – learned
  on blind spots that DID get measured (not a random sample). The ranking, bands and zone demand
  still use the raw gap score (`p_underserved`).
- Hex status values: `served`, `underserved` (measured), `unmeasured` (inhabited, < 5 tests),
  `sparse`, `uninhabited`. **`sparse` (user decision, Dec 2026, branch `feature/sparse-status`)** =
  unmeasured with ≤ 15 people AND < 100 people together with the 6 neighbours
  (`labels.sparse_max_people` / `sparse_max_people_k1`, `classify.sparse_mask`; the neighbour
  condition keeps hexes where a hex border cuts a village). Named "sparse", not "rural": villages
  (100–2,000 people) are the project's core target. Sparse hexes keep P(slow) (shown "not ranked"
  in the panel) but are out of risk bands, zones, priority and KPIs; still in population totals.
  Measured hexes are never sparse. Why: ≤ 15-people hexes were 56% of inhabited hexes / 1.2% of
  people but filled 75% of the high band.
- Expansion-zone demand = population × risk (1 measured-underserved, 0 measured-served,
  P(slow) unmeasured). "Risk-weighted people" is a ranking score, not a head count.
- **User-facing wording = "gap score", never "risk"** (user decision, Dec 2026: "risk" sounds
  negative). Map, panel, zone report and README say gap score, high / medium / low gap (bands),
  gap-weighted people / share. Code, data columns and API keys keep their names (`p_underserved`,
  `risk_band`, `risk_weighted_people`, `risk_share`, `high_risk_people`) – renaming them would break
  the data contract for no gain. This file still says "risk" in places; it means the gap score.

## 7. Results so far (fixed broadband, Ookla 2025, all 4 quarters)
Data facts:
- WorldPop raster total 87.58 M. On the res-8 grid 86.86 M = 100.9% of TÜİK 2025 (86,092,168);
  on the res-7 grid only 85.29 M (99.1%) because coarser hexes drop more coast/border pixels.
  Not a bug – each pixel centre goes to exactly one hex.
- OpenCelliD: 20,164 cells (Turkcell 7,891, Türk Telekom 7,001, Vodafone 5,272); 5G (NR) almost
  absent (5G launched in Turkey on 1 April 2026). Cell positions are estimates – use distances/densities,
  not "tower counts".
- Mobile Ookla does **not** fill blind spots (covers less population than fixed).
- Res 8 (README "Key findings"): reliable fixed data (≥ 5 tests) in 28,254 hexes = 80.0% of
  population; 17.35 M (20.0%) in hexes with no/few tests; **no test of any kind: 301,540
  inhabited hexes, 9.70 M people (11.2%)**; 629 hexes with ≥ 1,000 people and zero fixed tests
  (≈ 1.05 M people); 424 k people in reliable hexes below 10 Mb/s.
- Old res-7 numbers (87.5% reliable, 10.6 M no/few tests, 497 hexes) are superseded.

Model comparison (spatial CV):

| | Res 7 | Res 8 | Res 8 + OSM | + terrain (rejected) | + own/prior tests | **+ sparse prior, neighbours, calibration (current)** |
|---|---|---|---|---|---|---|
| Training hexes (≥ 5 tests) | 12,952 | 28,254 | 28,254 | 28,254 | 28,254 | 28,254 |
| Regression R² (log speed) spatial / random | 0.307 / 0.374 | 0.292 / 0.412 | 0.319 / 0.422 | 0.331 / 0.428 | 0.635 / 0.647 (inflated) | 0.603 / 0.608 (inflated, see below); **stack 0.619 / 0.622** |
| Regression R², lowest-density 25% | −0.004 | 0.074 | 0.108 | 0.126 | 0.491 | 0.478; **stack 0.502** |
| Classifier ROC-AUC | 0.743 | 0.781 | 0.798 | 0.803 | 0.902 | **0.896** |
| Classifier PR-AUC (baseline = share slow) | 0.169 (0.077) | 0.153 (0.057) | 0.159 (0.057) | 0.165 | 0.385 (0.061) | **0.376** (0.061) |
| Classifier rural ROC-AUC | 0.592 | 0.603 | 0.638 | 0.642 | 0.824 | **0.824** |
| **Forward test 2026** ROC-AUC / PR-AUC | – | 0.679 / 0.198 | 0.693 / 0.209 | 0.686 / 0.204 | 0.760 / 0.277 | **0.776 / 0.290** |
| **Forward test 2026 R²** (log speed, 95% bootstrap CI) | – | – | 0.156 [0.133, 0.180] | – | 0.175 [0.146, 0.204] | 0.283 [0.260, 0.306] (raw 0.226); **stack 0.291 [0.268, 0.313]** (raw 0.241) |

**Measurement signals (Dec 2026, branch `feature/few-test-signal`, user decision: adopt
own + prior, not neighbours).** `src/gapmap/signals.py`, experiment `compare_signals.py` →
`signal_ablation.csv`. Features: `own_log_kbps`/`own_tests` = the hex's own 1–4 fixed tests
(24,450 unmeasured hexes, 5.58 M people = 32% of unmeasured); for training rows one quarter with
1–4 tests is the feature and the **label comes from the other quarters** (`label_kbps`,
`label_tests`, `model.training_label`) – never train on the annual label with own_* (leak).
`prior_log_kbps`/`prior_tests` = own speed in 2023 Q2–2024 Q4 (`signals.prior_years`; 2023 Q1 file
lacks tile_x and is not downloaded); 37,375 unmeasured hexes / 7.63 M people have prior tests.
51% of unmeasured people (8.8 M) have own or prior tests; the other 49% (8.5 M) have neither –
there the gain is small (forward ROC 0.650 → 0.678). Forward test, same label, paired bootstrap:
baseline 0.685 / 0.198 → own+prior 0.760 / 0.277, ROC +0.075 [+0.056, +0.093]; own only 0.739,
prior only 0.729; neighbour speeds (`NeighbourIndex`, nb2/nb5) added only +0.005 on top → not used.
**Spatial-CV numbers of this model are inflated** (training hexes nearly all have dense prior
tests, so prior ≈ label; regression gain is 64% `prior_log_kbps`) – quote the forward test.
The variant was chosen on the 2026 forward set → re-check with 2026 Q4.
SHAP: a *missing* own/prior measurement raised the risk for almost every unmeasured hex and was
reason 1 for 80% → measurement groups (`own_group`, `prior_group`) are a reason only when the hex
has such tests (`reasons.MEASUREMENT_GROUPS`); the panel note says "no test" instead.
Stability vs OSM model: Spearman P 0.74, high band kept 52.5%, 29/50 zones kept, provinces similar.

**Forward R² (Dec 2026, branch `feature/forward-r2`, user decision: adopt all three changes).**
`validate_forward.py` now also scores the regression (`validation_forward_2026_regression.csv`,
same 5,666 hexes, R² of log speed, paired bootstrap 1,000). The own/prior model had only 0.175
[0.146, 0.204] (spatial CV 0.635 was inflated); for hexes with neither own nor prior tests 0.027.
Diagnosis (scratchpad experiments, selection on a **2024 → 2025 backtest**, 2026 only to confirm):
- Label noise is NOT the limit: split-quarter reliability of the 2026 label ≈ 0.75–0.80.
- National level rises fast (median of hexes with ≥ 5 tests: 2023 29.1, 2024 34.6, 2025 47.8,
  2026 75.0 Mb/s) and the blind spots measured a year later are faster than predicted: raw model
  bias −0.22…−0.29 log. Prior-year speed alone is 0.75 log too low (R² −0.47).
- Dense priors in training (prior ≈ label) made the model over-trust a blind spot's 1–2 earlier tests.
Changes (all in the pipeline now): (1) `signals.sparse_prior_training`: training rows take their
prior from ONE random earlier quarter (`signals.sparse_prior`); (2) neighbour speeds nb2/nb5
(`signals.neighbour_rings`, training-year measured hexes, self excluded) – rejected for the
classifier earlier (+0.005 ROC) but they help the regression; (3) linear calibration for blind
spots (`src/gapmap/forward.py`, run inside `train_model.py`): the same model trained on 2024 is
scored on 2025 measurements of its blind spots, `y − level = a + b·(pred − level)` (level =
national median log speed of the training year), a = 0.197, b = 0.877, applied to the 2025 model.
`pred_download_kbps` = calibrated ("speed once measured next year"), `pred_download_kbps_raw` = raw.
Forward 2026 R²: own/prior 0.175 → + sparse prior 0.220 → + calibration 0.268 → + neighbours
**0.283 [0.260, 0.306]** (+0.015 [0.005, 0.025] for neighbours); with own/prior tests 0.311, without
0.139 [0.093, 0.182]. Rejected: importance weighting to blind spots (worse), prior relative to the
year's level (no change), a stage-2 "transition" model on 2024 → 2025 (not better than the line).
Calibration side effect: median abs. error 14.1 → 16.5 Mb/s (predictions move up) while the
squared log error falls; it assumes next year's rise is like last year's (2025 → 26 rose more
than 2024 → 25 and it still helped). Remaining limit = information in the features (corr² of
raw prediction 0.27). Baselines: training median R² −0.076, prior-year speed −0.469.
Classifier with the same features: forward 0.760 / 0.277 → 0.776 / 0.290 (backtest 2024 → 25 flat,
0.749 → 0.749). Stability vs own/prior model: Spearman P 0.66, high band kept 43%, 30/50 zones kept,
provinces similar. Re-check all of this with 2026 Q4.

**Forward validation (`validate_forward.py`, the most honest test):** model trained on 2025;
test = 5,666 hexes unmeasured in 2025 (< 5 tests) with ≥ 5 fixed tests in 2026 Q1–Q3 (1.94 M
people), 10.2% slow (vs 5.7% in training). Current model ROC-AUC 0.776, PR-AUC 0.290 (own/prior model 0.760 / 0.277; random
0.102); baselines: distance to city 0.594 / 0.125, fewer people 0.622 / 0.141. Slow share in 2026
by 2025 risk band (with the sparse rule): high 37.1% (375 hexes), medium 20.4%, low 6.2% (high =
5.95× low), sparse 17.4% (282 hexes – excluded for having few people, not for being fast); before
the sparse rule 40.6 / 23.5 / 6.9%; own/prior model 36.1 / 21.8 / 7.0%, 5.1×; OSM model 26.0 /
19.9 / 8.1%, 3.2×. ROC on all 5,666 blind spots unchanged by the rule (0.776); ranked hexes only 0.780. 61% of the test set had 1–4 tests in 2025 (vs 7% of all unmeasured hexes), so the
set over-represents the group where the new features help most. The raw gap score is not a
probability (high band mean 0.88 vs 37% real); the panel shows it as a relative 0–1 score, the
calibrated chance next to it (see section 6) and the band's real share
(`validation_forward_2026_bands.csv`, which also has `mean_p_cal`; reliability by decile in
`validation_forward_2026_calibration.csv`). Bootstrap (1,000,
paired): OSM vs before ROC +0.014 [−0.000, +0.028]; terrain vs OSM −0.008 [−0.018, +0.004].
Test set is skewed to the west coast (İzmir, Antalya, Muğla, Aydın) and to the low band.
Ookla 2026 Q1–Q3 download: < 2 min (S3); Q4 not published yet (Dec 2026).

- **Bootstrap over spatial blocks (Jan 2027, branch `fix/review-january`):** neighbouring hexes are alike, so
  resampling single rows makes intervals too narrow. `model.resampler(n, groups)` resamples whole res-4
  blocks; `validate_forward.py`, `backtest_features.py` and `backtest_methods.py` now use it. All intervals
  quoted from Dec 2026 in this file are **row** intervals – do not compare them with new ones.
- **Robustness of the 2026 test (2 Jan 2027, user's machine, `validate_robustness.py`, block intervals):**
  (1) Model vs simple rules, ROC / PR / R²: GapMap 0.776 / 0.290 / 0.291; own 1–4 tests else neighbours'
  speed 0.695 / 0.202 / 0.152; LightGBM with nb* only 0.669 / 0.195 / 0.150; neighbours' speed 0.656 /
  0.178 / 0.130 – all differences exclude 0, so the model is not "just the neighbours".
  (2) **Main weakness: hexes never tested** (no own, no prior; 49% of blind-spot people, 1,116 test hexes,
  15.2% slow): ROC 0.638 [0.591, 0.682], PR 0.269 (random 0.152), neighbours' speed 0.621; with own /
  prior tests 0.801. Nothing measured within ~4 km either (10% of people): only 14 slow test hexes, too
  few. The own + prior model of early Dec had 0.678 in this group (not a paired comparison) – open
  question whether nb* / sparse priors cost something there. If this is tried: choose on the 2024 → 2025
  backtest, never on 2026.
  (3) Row vs block intervals differ little: R² [0.268, 0.313] → [0.265, 0.318], ROC [0.758, 0.795] →
  [0.756, 0.796], stack gain [0.002, 0.014] → [0.002, 0.013]. Submitted PDFs need no change.
  (4) 50 zones: 70 of 409 hexes measured in 2026 slow (17.1%, 14,551 people) vs 34 of 510 (6.7%, 10,334)
  for the 50 zones with the most unmeasured people, which cover more unmeasured people (1.93 vs 1.29 M).
  200 zones: 14.4% vs 8.4%. Greedy ≥ 98.3% (50) / 97.9% (200) of the LP upper bound.
- **Backtest harness (Dec 2026, branch `feature/model-backtest`):** `src/gapmap/backtest.py` +
  `scripts/backtest_features.py` (candidates in `CANDIDATES`, optional per-year `builders`). Decide on
  the backtest (train 2024 → its blind spots measured in 2025: 27,411 training rows, 5,863 test
  hexes, 14.2% slow), confirm on the forward split (2025 → 2026). Reproduces the current model:
  backtest R² 0.186 / ROC 0.749, forward calibrated R² 0.283 / ROC 0.776. Cheap candidates from
  data on disk (Dec 2026), all **not adopted**: upload + latency of the hex's own sparse tests
  (`own_log_upload`, `own_latency_ms`, now built by signals.own_sparse) and of 2-ring neighbours
  (backtest R² +0.008 [−0.000, +0.016], forward −0.002); terrain slope + ruggedness again (forward
  R² −0.006 [−0.012, −0.000]); neighbour roll-out momentum (nb change vs the year before: nothing);
  LightGBM settings – 15 leaves / min 100 rows gave backtest R² +0.017 [0.010, 0.024] and ROC +0.011
  but forward +0.001 / −0.004 [−0.010, +0.002] (a simpler model suits 2024's thinner priors, does
  not carry over) → params unchanged. Conclusion: the data on disk is exhausted; new information
  is needed (building footprints, night lights, mobile 2024).
- **OSM context (Dec 2026, `src/gapmap/osm_context.py`, `build_osm_context.py`, 84 s OSM pass):**
  pharmacies 25,473, schools 17,893, hospitals 2,110, clinics 2,898, kindergartens 810,
  universities 962; villages 37,579 / hamlets 7,611 / towns 930 / cities 82 (named); named peaks,
  bridges 41,561, lakes ≥ 0.05 km² 3,578; rivers / streams / lake shores sampled every 0.2 km.
  Per hex: n_<cat>, dist_<cat>_km, <cat>_name, nearest place / village name + type, peak name + ele,
  dist to river / stream / lake shore / bridge. Mapping check (per 1,000 people by province):
  pharmacies ~complete (5× spread, ≈ the real ~27 k), hospitals good (6×), schools only ~1/3 of
  the real number (6×), clinics / ASM uneven (199×) → panel may say "mapped in OSM", never "no
  school". **Backtest: no context distance helps** (all diffs within ±0.006, CIs include 0) –
  settlement hierarchy is already in dist_city_km / roads / population → used only for the panel.
  Health tagging fix (`osm_context.refine_health`, applied when the context table is built and when
  the web app loads the points): 242 OSM "hospitals" named like ASM / sağlık ocağı / sağlık evi /
  ağız-diş / tıp merkezi / poliklinik / dispanser / diyaliz become "clinic"; 38 "clinics" named
  "... Hastanesi" become "hospital"; unnamed points keep their tag.
- **"What is around" (Dec 2026, branch `feature/hex-context`, `src/gapmap/around.py`):** the map
  panel shows "Near <place> (village, 1.9 km)" under the province, and a section with school /
  hospital / health centre / pharmacy (count in the hex or nearest distance + name, "none mapped
  within 50 km" beyond), peak (≤ 15 km, name + elevation), river (≤ 10 km), lake (≤ 10 km), stream
  (≤ 2 km), road bridges within ~1 km, terrain (elevation, slope, flat / steep). The zone report
  page 2 has "In and around the zone": OSM counts inside the zone, named places ordered by the
  people in their hex, rivers / lakes crossing the zone, highest named peak, elevation range of
  inhabited hexes. Texts say "mapped in OSM" / "lower bounds". Web app start-up ~11 s, now ~5.5 s in the background – see "Load speed" (OSM points
  get their res-6 parent at load). Lakes = natural=water areas ≥ 0.05 km² WITHOUT water=river /
  canal / stream / ditch / drain / … (river beds were listed as lakes; 3,578 → 2,798 lakes).
  **Zone report is full:** to keep 2 A4 pages the separate legend block was dropped (the status
  table carries the colour key), the top-hex table shows 5 rows with "gap score band · chance" in
  one cell, the land-use warning moved to page 1, and page 2 uses 8.5 pt boxes / tables. All 50
  reports print as exactly 2 pages (headless Edge --print-to-pdf, Dec 2026); measured content:
  page 1 ≤ 260 mm, page 2 ≤ 264 mm of 267 mm. Any addition must be re-checked on all 50 zones.
- Mobile Ookla 2024 downloaded for the backtest (4 quarters, 1.5 min; 45,955 hexes, 543 k tests):
  the hex's own mobile speed / tests and 2- / 5-ring mobile neighbours **do not help** (backtest
  R² −0.004…+0.004, forward −0.002…−0.006, ROC ±0.004, all CIs include 0). Model phase closed
  (Dec 2026, user decision: keep the current model); building footprints / VIIRS are tested as
  model candidates in the population phase (2b) when they are downloaded anyway.
- Terrain (Dec 2026, Copernicus DEM GLO-90, `download_dem.py` 118 tiles / 464 MB / < 1 min from
  AWS, `build_terrain.py`): slope + ruggedness gave a small spatial-CV gain but the forward test
  leaned negative → **user decision: not in the model** (features still built; re-test with
  2026 Q4). Finding worth keeping: slowness is **U-shaped** in slope – flat (< 1°) 6.2%
  slow, 1–3° 4.4%, 3–6° 4.2%, 6–11° 6.5%, steep (> 11°) 9.7% (`notebooks/01_eda.ipynb`); not a Şanlıurfa artefact. `elev_mean_m` was
  weakest and a likely location proxy.

- OSM features (Dec 2026, `build_osm_features.py`, ablation `compare_features.py` →
  `feature_ablation.csv`, same 5 spatial folds, paired): roads (`dist_major_road_km`,
  `dist_minor_road_km`, `road_km_k1`) + `share_special` improved R² in 5/5 folds (+0.024…+0.031)
  and the classifier most in rural hexes. `buildings_k1` raised regression R² further (0.338 with
  all OSM) but is **excluded**: OSM building mapping varies 55× per person by province (Muş 34,
  Kilis 1,866 per 1,000 people; post-2023-earthquake mapping) and 46% of unmeasured hexes have
  none vs 5.5% of training hexes. `dist_telecom_km` excluded: only 57 exchanges in OSM.
  (Ablation numbers differ slightly from train_classifier.py's – compare within one script only.)
- Most important features (res 8 + OSM): `dist_city_km` (28% gain), `population_k1` (10%),
  `road_km_k1` (8%), province fibre share, sites within 5 km, operator distances, main-road distance.
- **Stability:** switching to the OSM model kept only 52% of the old high-risk band and 30/50
  zones (Spearman of P(slow) 0.74), but the provinces stayed the same. Present zones/regions as
  priorities, not single hexes as certain.
- Noise test: training only on ≥ 20 tests did not improve R² → the limit is missing features, not label noise.
- Weak spot: sparsely populated (rural) hexes – still weakest, though OSM roads helped most there.

## 8. Current state and next steps
**Done (PR #16, merged 1 Dec 2026):** risk bands, SHAP reasons, expansion zones.
- Status (res 8): served 26,385 hexes / 69.09 M; underserved 1,578 / 0.42 M; unmeasured
  203,871 / 16.69 M; sparse 137,235 / 0.59 M; uninhabited (< 1 person) 610,012 / 0.08 M. 291 hexes with ≥ 5 tests have
  < 1 person and count as uninhabited.
- Risk bands (unmeasured, current model + sparse rule): high 20,388 hexes / 0.92 M people (mean P
  0.88); medium 40,774 / 2.07 M (0.58); low 142,709 / 13.70 M (0.13). Of the 34,111 high-band hexes
  before the rule, 19,596 became sparse. (Before the rule: 0.72 / 1.81 / 14.73 M; own/prior model:
  0.70 / 2.00 / 14.58 M; OSM model: 0.66 / 1.83 / 14.78 M.)
- Reasons: the four population features **and `road_km_k1`** (corr 0.90 with population_k1) are
  merged into one `settlement_group` reason: "Settlement size: X people in the hex, Y with its 6
  neighbours; Z km of road nearby" (summed SHAP). It is reason 1 for 99.8% of explained hexes
  (SHAP baseline = mostly urban training hexes); reasons 2–3 carry the information
  (reason 2: dist_city_km 45%, dist_major_road_km 21%, province rates, operator distances).
  Do not call it "sparsely populated": the neighbourhood is often not sparse, the hex itself is small.
  Known oddity: short dist_city_km (e.g. 0.9 km) sometimes appears as a risk reason;
  OpenCelliD gaps can give very large operator distances (e.g. 94 km).
- 50 zones cover 17.6% of risk-weighted people (current model + land-use correction + sparse rule;
  all 50 zones unchanged by the rule; before it 16.6%, own/prior model 15.2%, OSM model 16.9%). Provinces: Şanlıurfa 13, Ordu 6, Samsun 4, Hatay/Rize/Trabzon 3,
  Antalya/Mersin/Diyarbakır 2, others 1. Reasons now: the six nb* features are one
  `neighbour_group` reason ("Measured hexes within ~1.5 km (2025): mean X Mb/s, Y% of N tests below
  10 Mb/s", ~4 km if no 2-ring neighbours), only when the hex has measured neighbours. Reason 1:
  neighbours 72%, earlier measurement 17%, settlement 7%, own few tests 4%; reason 2: settlement
  68%, neighbours 16%. Neighbours with e.g. 26 Mb/s and 4% slow can appear as a risk reason
  (below the national level) – reads oddly, worth a look.
  Plausible but not externally validated;
  Antalya #2 is driven by 31 measured underserved hexes – worth a look.
- Leftovers of the res-7 / res-8 experiments (`*_r7` features / grid / population / Ookla tables,
  `predictions_r8.parquet`, `cv_report*_r8.csv`, `models/*_r8.txt`) were deleted on 3 Dec 2026 (75 MB;
  nothing read them; `--res 7` rebuilds them). Main outputs have no suffix (res 8 is the config
  resolution; `features_r8.parquet` is the main feature table, keep it). Raw downloads whose outputs are
  cached (MLS 1.6 GB, VIIRS gz, GHSL, SEGE PDF, OSM pbf) were kept on purpose (user, 3 Dec 2026).

- **Reasons vs a typical blind spot (3 Dec 2026, branch `feature/reasons-blind-spot`, user: "açıklamaları
  daha iyi yapabiliriz").** Old reasons = LightGBM's built-in TreeSHAP, whose baseline is the training
  data (measured, mostly urban hexes) → "settlement" / "no test" for nearly every blind spot. Now
  `reasons.BlindSpotExplainer` = interventional TreeSHAP (shap package) against a fixed random sample of
  300 unmeasured hexes (`explain.background_size` / `background_seed`, saved with their medians in
  `models/reasons_background.json`): "why is this hex's gap score higher than a typical unmeasured
  hex's?". Background size: reason 1 agreed 88 / 93 / 94% between two random samples of 100 / 300 / 600
  rows (~30 / 85 / 170 ms per hex). explain_zones.py: 21,578 hexes in ~5–7 min (8 processes). Reason 1:
  neighbours 79.5%, own few tests 9.1%, earlier tests 4.6%, settlement 2.5% (was 7.3%; on random
  non-top unmeasured hexes 45.7% → 15.6%); reason 2: settlement 18.7%, main road 16.8%, Türk Telekom
  distance 10.3%, earlier tests 9.4%, secondary road 9.3% (was settlement 67.7%). Changes in the text:
  the neighbour sentence describes the ring whose features carry the SHAP (ring 5 did for 89% of hexes
  whose sentence showed ring 2); settlement and neighbour reasons show "typical unmeasured hex: …"
  (`reasons.reference`); top 2 factors that LOWER the score (`down1..2`); OpenCelliD named in the
  cell-distance labels. **No median next to single features:** with it 21% of reasons 2 and 33% of
  reasons 3 read as contradictions ("main road 3.0 km, typical 4.4 km" raising the score) – SHAP compares
  with every background hex, and the model's response to road / OpenCelliD distances is step-shaped or
  flat (partial dependence: main road 0.6 km → 3 km jumps, then flat; cell distances noisy). Grouping
  the cell / province features did not help (28% → 27%). These directions are a model limitation for
  the report, not a display bug. Web app: reasons for EVERY unmeasured / sparse / underserved hex on
  demand (`webdata.hex_reasons`, ~0.13 s, cached; model features of 342,684 hexes in memory, explainer
  built in the start-up warm-up, ~3 s shap import); factors < 0.05 log-odds hidden; when the score is
  below the typical one (`reasons_shift` < 0) the card leads with "Why the gap score is lower here".
  Panel and batch file agree (200/200 reason 1). All 50 zone reports still 2 pages, 109 hex reports
  (longest texts, land-use warnings) 1 page in WeasyPrint.

**Web app:** `src/gapmap/webdata.py` (data layer, tested in `tests/test_webdata.py`),
`app/backend/main.py`, `app/frontend/index.html` (single file, no build step – keep it that way).
- Redesign (branch `feature/web-redesign`, user feedback: panel too small / too little info,
  colours too loud): full-height 400 px side panel with tabs Overview (KPI tiles, people by
  status, 2026 check bars, legend with clickable category filters, top provinces) / Selection
  (hex: hero speed-vs-10-Mb/s scale or risk score + percentile, 2026 measurement, SHAP bars,
  "compared with all inhabited hexes" percentile strips, 2-ring neighbourhood mix, land-use
  warning, zone link; also coarse cell / zone / province views) / Zones (list of 50, fly-to).
  Hover tooltips, selection outline, province search, links `?hex=<h3>` / `?zone=<rank>`.
  API: `/api/summary` (country, provinces with bbox, zones), `/api/hex/{h3}` (+ context with
  percentiles, risk_pct, reasons with SHAP, neighbourhood, later-year measurement).
- **Colours (validated with the dataviz skill's palette validator – `validate_palette.py` runs in
  the venv with `PYTHONIOENCODING=utf-8`; no Node on this machine – against basemap land #fafaf8,
  checked on the colours AS DRAWN, i.e. blended with their alpha):** served `#c8c8c4` (receding
  neutral, alpha 150), measured underserved `#e0362c` (status red), unmeasured gap bands one
  **violet** ordinal ramp low `#c09aff` / medium `#955be3` / high `#611ba7`, fill alpha 240 (2D map
  and 3D tiles); coarse view violet sequential `#ebe3fc → #ceb6fc → #a97cf0 → #8044cb → #531d8d`;
  link / accent colour `#8044cb` (5.8:1 on white, same as the old blue); zones and selection = ink
  `#191919` outline with white halo. **Violet replaced blue (user, 4 Dec 2026, branch
  `feature/vivid-colours`: "hex colours too similar, grey + dark + blue looks dull"):** the old blue
  ramp (low `#6aabf1` / medium `#257de0` / high `#0f4a96`, alpha 190, red `#dc3c3d`) was only
  ΔE 11.3 low vs medium as drawn – below the normal-vision floor of 15, so the complaint was
  measurable. Violet at alpha 240: worst all-pairs ΔE 16.1 (incl. red and grey), CVD ≥ 13.1. A
  brighter blue at alpha 240 also passed (17.0) but looked almost unchanged; indigo (H 280) passed
  too. Checked on Map / Physical / Satellite / Night / 3D and in the PDF reports. Rejected earlier:
  orange zone outline (too close to the red, ΔE 12), served grey `#b4b4b4` (too close to the low
  band). **Sparse** = outline, not fill: grey `#9b9b97`
  1.2 px line (2.67:1 vs basemap) on a near-transparent fill (#fafaf8 @ 40, keeps it clickable).
  Every pale fill tested (8 warm neutrals at alpha 150/190) was within ΔE 1–5 of the served grey as
  drawn (#ddddd9), far below the validator's normal-vision floor of 15. Legend / report swatch =
  white with an inset grey ring.
- Zoom < 6 → res-5 aggregates (whole country, 3,079 cells, 0.4 MB); 6–7.5 → res 6, 7.5–9 → res 7,
  ≥ 9 → res-8 hexes (category + population), all in the viewport. Uninhabited hexes are never sent.
  Coarse colour = risk-weighted people / people (bins 5/15/30/50%), opacity by population.
  (User feedback: res 6 for the whole country looked pixelated/noisy → res 5 first.)
- An unfilled `H3HexagonLayer` drew nothing for the selection outline → use a `PathLayer` from
  `h3.cellToBoundary`. Headless Edge cannot go below ~500 px width (narrow screenshots crop).
- Readability (user feedback: place names hard to read, zones drawn over names): every data
  layer incl. zone outlines and selection goes **below** the basemap labels (`beforeId` = first
  symbol layer); only zone numbers stay on top. Basemap label paint is overridden on load (dark
  text, 1.5–2 px white halo). Fine-hex fill alpha 150 (served) / 190; coarse max 175.
  Selected zone = "spotlight": world polygon with the zone as a hole, dimmed (#fafaf8 @ 150),
  plus an ink outline – no fill inside the zone.
- Hexes are interleaved below the basemap's labels (`interleaved: true` + `beforeId`); zone
  numbers appear from zoom 6.5, thin outlines only before that.
- The panel shows **measured** speed only. The regression's predicted speed is hidden on purpose:
  it regresses to the mean (finds ~1% of slow hexes) and contradicts the risk score
  (e.g. P(slow) 0.88 but 88 Mb/s predicted).
- deck.gl's `dist.min.js` needs `h3-js` loaded first as a global – without it hexes silently fail.
- Data loading must not wait for the MapLibre `load` event (it waits for all basemap tiles).
- Basemap: CARTO Positron (free, attribution, non-commercial). URL hash `#zoom/lat/lon` = shareable view.
  **Key (Jan 2027, branch `fix/review-january`):** CARTO's raster tiles need a key since 25 Sep 2026;
  the vector style we use still loads without one, but CARTO says the rule may reach vector tiles too
  (docs.carto.com/faqs/carto-basemaps). Optional free `CARTO_KEY` in `.env` → `imagery.basemap_style()` →
  `/api/basemap.js` (loaded before the map, so no extra request chain). Without streets the hexes and
  zones still draw.
- First view (Jan 2027): the map fits all of Türkiye beside the panel (`TURKIYE`, `firstViewPadding()`);
  before, the panel covered İzmir at 1536 px and İstanbul + İzmir at 1366 px.
- Visual check without a GUI: headless Edge `--screenshot --virtual-time-budget=60000`.
- **Map layers (Dec 2026, branch `feature/map-layers`):** Overview → Layers has switches for zones,
  OpenCelliD cells (ink dots, all 20,164 in one `/api/points?layer=cells` request), OSM services
  (white discs with S / H / C / P, `/api/points?layer=services&bbox=…`, only from zoom 10; the
  letters in the panel toggle categories) and terrain relief (MapLibre hillshade from the open AWS
  Terrain Tiles, terrarium, inserted below `waterway`; source attribution shows only when it is on).
  Clicking a point opens the res-8 hex under it. `?layers=cells,services,relief` (`-zones` hides
  zones) for demo links / headless screenshots. The hex panel has "Look around" links (Google Street
  View `map_action=pano`, Mapillary, Google satellite, OSM) at the hex centre.
  First 3D attempt failed: with `map.setTerrain` the deck.gl hexes stay a flat sheet at sea level
  (labels sit on the terrain → misaligned); `_TerrainExtension` changed nothing. Native MapLibre
  layers drape correctly → the second drawing path below ("3D terrain view").
  **OpenCelliD is very uneven:** 2.4% of its cells lie east of 36° E where 28% of people live
  (`/api/summary` → `cells`, shown in the layer note); positions follow highways and ferry routes
  (drive / ride measurements). So the cell-distance model features are partly a data-coverage
  proxy in the east – worth remembering when reading "nearest cell 94 km" reasons.
- **Search, districts, backgrounds (Dec 2026, branch `feature/app-search-layers`):**
  - Search: `src/gapmap/search.py` + `/api/search?q=`, offline – no geocoding service is called
    (Burak's version falls back to Nominatim; not taken, to keep queries local and avoid its usage
    policy). Index: 81 provinces, 973 districts, OSM city / town / village / hamlet, named
    universities / hospitals / schools, plus "lat, lon" and H3 ids. Matching folds Turkish letters.
    Ranking: exact > prefix > word prefix > substring, then type, then people. About 20 ms per query.
    **Neighbourhoods (user, 3 Dec 2026, branch `feature/search-neighbourhoods`):** OSM place=suburb /
    quarter / neighbourhood nodes are kept as cat `neighbourhood` in `osm_context_points.parquet`
    (`osm_context.NEIGHBOURHOOD_PLACES`; NOT in `PLACE_CATS`, so "Near <place>" and the reports are
    unchanged; `build_osm_context.py --reread` re-reads the pbf, ~3.5 min). Turkey OSM (Dec 2026): 23,309 named
    such nodes (suburb 10,845, neighbourhood 11,790, quarter 674); admin_level=8 mahalle / köy
    boundaries (13,848 relations) are not used. Search: villages and mahalle share a type rank (many
    former villages are mahalle since 2012), a trailing "Mahallesi" / "Mah." is ignored on both sides,
    "<name> <district|province>" in either order narrows a common name (matched against the result's
    district / province line), and the same name within one res-6 cell is listed once. No people
    count is shown for mahalle (the node's hex is not the mahalle).
  - Districts: `districts_r8.parquet` is joined into the fine table (`district`, `district_key`).
    The panel header shows "District · Province"; the district link opens a district view
    (`/api/district/{key}`, same numbers as the province view). Province and district views draw
    the outline of their res-8 hexes (`webdata.area_outline`, h3.cells_to_geo, < 0.1 s even for
    Konya) with the zone-style spotlight. Province names are matched normalised ("Hakkâri" in
    BTK / summary = "Hakkari" in ADM1).
  - Zone report header: "Districts: A (74%), B (23%), C (2%)" (people share, top 3 + "and N more").
    All 50 reports still print as exactly 2 A4 pages (headless Edge, Dec 2026).
  - Backgrounds (Layers → Map / Satellite / Night lights) + hex-opacity slider (deck `opacity`).
    Satellite = **EOxCloudless Sentinel-2 2025** (user decision 2 Dec 2026, branch
    `fix/satellite-eox`): `tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2025_3857/default/
    GoogleMapsCompatible/{z}/{y}/{x}.jpg`, no key, CC BY-NC-SA 4.0 (non-commercial incl. academic /
    university projects; commercial needs a paid EOX licence; 2016–17 layers are CC BY 4.0).
    Required credit: "EOxCloudless https://cloudless.eox.at by EOX IT Services GmbH (Contains
    modified Copernicus Sentinel data 2025)". 10 m pixels: villages and fields, not houses (the
    panel's Google satellite link gives detail). The keyless legacy Esri endpoint
    (`server.arcgisonline.com`) is not used: its current terms are unclear.
    **Superseded (user, 2 Dec 2026, "Google Earth gibi", branch `feature/satellite-esri`):** with
    `ESRI_API_KEY` in `.env` (free ArcGIS Location Platform account, API key with only the
    Location services → Basemaps privilege) the satellite background is **Esri World Imagery**
    (`ibasemaps-api.arcgis.com/.../World_Imagery/MapServer/tile/{z}/{y}/{x}?token=`, URL and credit
    taken from Esri's `arcgis/imagery` style v2; 256 px; tiles exist to z 18 in villages checked
    (Siverek, Hakkari, Ordu; z 19 → 404), so the map's maxZoom is now 18). Without a key it falls
    back to EOX. `src/gapmap/imagery.py` + `/api/imagery`; the browser fetches the tiles directly.
    Location Platform Agreement E204 (rev. 21 Nov 2025, art. 3.1 d, read 2 Dec 2026): output only
    for visualisation inside our app, one request serves one user (→ no API proxy / server cache),
    caching only per HTTP cache headers (tiles send max-age 86400), Esri + licensor attribution
    ("Powered by Esri · Source: Esri, Vantor, GeoEye, …"); 3.1 c allows non-revenue apps. Free tier
    2 M basemap tiles a month. The key is visible in the browser (normal for Esri client keys); on
    2 Dec 2026 tiles loaded without a Referer too. The user then set referrer URLs
    (127.0.0.1:8000, localhost:8000); a re-test on fresh tiles still got tiles for any Referer, none,
    and even the real key with its last 6 characters changed (only a garbage token gave 498 "Token
    Invalid"; CloudFront also serves cached tiles without checking the token) → the restriction is
    not visible from outside. Fine for the local app; revisit before any public deployment.
    (Esri's tip about adding the Referer by hand is for the Native SDKs; browsers send it.)
    Keys expire after at most 1 year (renew before the demo if needed).
    3D view + satellite gives the "Google Earth" look (hexes are draped raster tiles). Google
    Photorealistic 3D Tiles (1,000 free a month, billing account) were not taken.
    **Outline style on satellite (user, 2 Dec 2026, branch `feature/satellite-hex-outline`):** with
    the satellite background the hexes no longer cover the imagery – coloured outline (category
    colour, 1 → 3 px with zoom) over a faint tint (alpha 28; sparse 12, so they stay clickable), coarse
    res-5–7 cells the same with a quarter of their alpha; important categories are drawn last
    (outlines share edges, else a red hex lost edges to grey neighbours). 3D tiles get the same style
    via `/api/tiles/hexes/...png?style=outline` (`hextiles.outline_width`). Map / night backgrounds
    unchanged.
    **Physical background (user, 2 Dec 2026, branch `feature/physical-map`):** Layers → Physical
    (`?bg=physical`) = atlas-style elevation colours + relief. The colours are computed in the
    browser: a custom MapLibre protocol `physical://{z}/{x}/{y}.png` fetches the same AWS terrarium
    tile as the relief, decodes elevation (R·256 + G + B/256 − 32768) and maps it through a muted
    ramp (`ELEV_STOPS`, 0 m green → 1,000 m sand → 2,000 m brown → 4,000 m snow; `ELEV_LUT` per metre)
    so the hex outlines stay the strongest colours. MapLibre 4 has no `color-relief` layer (added in
    MapLibre GL JS 5.6); upgrading MapLibre would also touch deck.gl's interleaving, so not done.
    The raster sits under the relief (inserted before `relief`, above landuse, below water); the
    relief is forced on (like 3D; the switch shows "always on with Physical"), the basemap's water
    fill turns atlas blue `#a9c8e0` (restored on other backgrounds), roads / buildings are hidden,
    hexes use the outline style (coarse outline alpha +60 to stay readable on the tints). Works in 3D
    (raster drapes). Panel note has an elevation key. The browser does the colouring (no API load);
    the country view takes a few seconds more to colour in headless Edge.
    Night lights = `/api/tiles/nightlights/{z}/{x}/{y}.png` rendered
    from `viirs_tur_<year>.tif` by `src/gapmap/tiles.py` (nearest pixel, log ramp 0.3–300 nW,
    lru-cached, 15–270 ms per tile, source maxzoom 9). Both rasters go below `aeroway-runway`
    (above land and water fills). In both modes the basemap's road / bridge / building layers are
    hidden: white roads dominated the imagery, and on the dark night raster they looked like lit
    streets.
    **Night lights clipped + dark basemap (user feedback 2 Dec 2026: "shows as a rectangle, blends
    badly with the hexes"; branch `feature/night-lights-clip`):** `NightLights.from_tif(path,
    clip=paths.boundary)` rasterises the ADM0 outline onto the VIIRS grid (all_touched, 64% of the
    window, ~2.7 s once on the first tile) and tiles are transparent outside it. In night mode the
    basemap goes dark (`BASEMAP_PAINT.night` in index.html: background `#1b1e27` = neighbouring
    countries without data, water `#0e1320`, land fills transparent, dim boundaries, light labels
    `#ecece8` with a dark halo); Türkiye's unlit land is the raster's darker navy. Original paint
    is saved on first change and restored on other backgrounds (`setBasemapPaint`, only the
    basemap's own layers – ids recorded at style load). Hexes use the outline style on every
    background except Map (`outlineMode`). High-gap outlines on the navy are the weakest
    contrast: violet `#611ba7` 1.84:1 (old blue `#0f4a96` 2.02:1) – readable as 2–3 px lines but
    worth knowing. A night-only ramp (bright = high) was tried and dropped: its brightest step was
    within CVD ΔE 3.2 of the served grey, so it would also need a night grey + legend (not done,
    feature freeze). The "High gap" filter isolates the band on any background.
    **Night lights zoomed in (user feedback 3 Dec 2026: "looks very bad when zoomed in", branch
    `fix/night-lights-zoom`):** source maxzoom 9 + `raster-resampling: nearest` drew hard ~460 m
    squares. Now tiles go to zoom 11 (MapLibre scales them up linearly beyond); `tiles.py` keeps the
    nearest pixel while a raster pixel is < 2 tile pixels (zoom ≤ 9, lone lit villages stay crisp) and
    from zoom 10 blurs the log radiance (Gaussian σ 0.6 px, `log_smooth`, ~0.5 s once, done in the
    start-up warm-up) and interpolates bilinearly, incl. the country mask (soft coast). Road centre
    lines come back on night lights from zoom 12 as dark lines (`NIGHT_ROAD`, no casings), so a city
    is not one shapeless glow.
  - **Selection clearing + zoom-aware selection (user feedback 2 Dec 2026, branch
    `feature/selection-clear`):** a click on an empty part of the map (deck `onClick` with nothing
    picked in 2D; in 3D a click on an uninhabited hex, `selectHex(..., emptyClears)`) or Escape
    calls `clearSelection()`: selection + search pin cleared, Selection tab emptied + disabled,
    back to Overview (a coverage scenario and its panel stay). The selection's decoration follows
    its size on screen (`selectionShape()`, bbox via `map.project`, also in 3D): ≥ 80 px →
    spotlight mask + thick outline (zones / areas; hexes never get a mask); 14–80 px → thinner
    outline, no mask; < 14 px → a ring marker at its centre (deck ScatterplotLayer in 2D,
    `selmark3d` circle layers in 3D). Before, a zoomed-out zone dimmed the whole map around a few
    pixels and a selected hex became a black-and-white blob. Checked with a DevTools script
    (empty click, hex click, Escape, zone at z 4.5 / 6.3, hex at z 8, 3D hex at z 7.5).
  - **Floating HUD (user feedback 3 Dec 2026, "Burak'ın hud'ı daha şık", branch `feature/hud-redesign`):**
    the map is full-screen; the panel (`#side`, 360 px) is a floating card (ink header, height = its
    content, max the window). Overview = 4 compact KPI tiles, **Coverage** with a segmented
    **coverage filter** (`FILTERS`: All / Underserved / High gap / All gaps / Served = presets of
    `state.hidden`; legend rows still toggle single categories and show hexes · people), **Province
    focus** select, then collapsible `details.more`: Layers (open state kept in settings as
    `layersOpen`, opened by `?layers=`), the 2026 check, top provinces. Long layer notes sit under
    "About these layers". **Quick bar** (`#quickbar`, top centre over the map): what the map shows
    (res label), backgrounds Map / Physical / Satellite / Night lights, **Hexes** on / off
    (`state.hexesOn`, kept) and **3D**. **Map key** (`#mapkey`, bottom left): elevation ramp,
    night-light ramp (tiles.py RAMP, 0.3–300 nW log), imagery note, 3D tips – the old background
    notes. **Filter at country zoom:** zoomed out (res 5–7) with a filter, the summary cells are
    replaced by the hex raster tiles in 2D (`rasterHexes()`; same `hex3d` source as 3D, with
    `&emph=1` = 5 x 5 opaque dots, `hextiles.EMPH_DOT_R`), so "High gap" shows the 20 k high-band
    hexes across Türkiye; a click there opens the res-8 hex under the pointer (deck picks first).
    Headless check: the overview fits except the collapsed sections (scroll 737 / 603 px at 900 px
    height). NOTE for headless scripts: the map now starts at x = 0 (centre x = 750 at 1500 px).
  - **Inspector card + stats PDFs (user feedback 3 Dec 2026, Burak's "zone banner", branch
    `feature/hex-popup`):** the Selection tab is gone; a click opens a floating card on the right
    (`#insp`, 380 px, `openInspector()`): ink header with chips (category, zone link), title ("Near
    <place>" / zone / province / district), location + H3 id; body = 2 x 2 tiles and the old panel
    details (reasons, around, compared, neighbourhood, coverage scenario); a sticky foot with ONE
    **Stats PDF** and ONE **Street View** button (the four look-around links are gone). Map
    controls moved to bottom right. Escape / empty click / × close it (with a coverage scenario on
    the map Escape keeps it; × closes). Street View point: the clicked / searched / picked point of
    a hex, else its centre; zones and areas: the centre of their most populous hex
    (`stats_report.look_point`, named after its OSM place ≤ 3 km; `look` in `/api/sites` features and
    in `/api/province|district`). It opens Google Maps' `map_action=pano` (nearest panorama, no
    documented radius) – replaced by the Street View viewer below. Stats PDFs
    (`src/gapmap/stats_report.py`, templates `hex_report.html` / `area_report.html`, shared CSS
    `report_base.css`, also used by the zone report): `/report/hex/{h3}[.pdf]`,
    `/report/province/{name}[.pdf]`, `/report/district/{key}[.pdf]` (.pdf routes are declared first;
    the HTML routes would match "<key>.pdf"). One A4 page each, 12 mm page margins: checked on 290
    hexes (incl. land-use warnings and reasons), all 81 provinces and 120 districts in WeasyPrint,
    and samples in headless Edge; zone reports still 2 pages. The hex report leaves out the
    per-operator cell distances and shows at most 3 nature rows (space); the area map = res-7 cells
    by gap-weighted share (web coarse colours, no white edges – they washed out the pale bins) with
    zone outlines + ranks (halo and digits as two SVG texts: WeasyPrint ignores paint-order).
    Zone shares inside an area use `h3int.isin` (Series.isin on Arrow strings: 5.9 s for Konya).
  - **Street View viewer (user, 3 Dec 2026, branch `feature/streetview-nearest`):** two Google keys in
    `.env` (never in Git): `GOOGLE_STREETVIEW_KEY` (server only, API restriction Street View Static
    API) for the metadata lookup – free, no quota – and `GOOGLE_MAPS_EMBED_KEY` (sent to the browser,
    API restriction Maps Embed API, referrers 127.0.0.1:8000 / localhost:8000; free, no limits).
    Tested 3 Dec 2026: the embed key is refused for metadata; Embed answers 200 with our Referer and
    403 for another site or none (Google enforces it, unlike Esri). `src/gapmap/streetview.py` +
    `/api/streetview?lat=&lon=`: radius 50 → 500 → 2,000 → 10,000 m, **source=google** (user photo
    spheres ignore the radius: a Lake Van point got one 45 km away at radius 2 km), results beyond
    radius + 100 m rejected, in-process cache only (Google: pano ids can change, do not persist).
    40 random high-gap hexes: all found, median 0.53 km, 90% ≤ 1.5 km, max 4.0 km. The inspector's
    Street View button opens a modal (`#sv`) with the Maps Embed iframe (`referrerpolicy=
    strict-origin-when-cross-origin`, Google's recommendation) facing the clicked point when the
    panorama is > 25 m away, plus distance, photo month and copyright; "Open in Google Maps" link;
    "no panorama within 10 km" message. Escape closes the viewer first. Without both keys
    (`/api/summary` → `streetview_viewer`) the button opens the Google Maps link as before.
  - **Introduction + glossary (user, 3 Dec 2026: "gap score" etc. not clear at first sight; branch
    `feature/intro-glossary`):** one `GLOSSARY` object in index.html (13 terms, one sentence each; the
    high-band sentence takes the forward-check shares from `/api/summary` → `validation`). Used by
    (1) a first-visit dialog (`#intro`: what the map shows with live hex counts, colour key, how to
    use it, terms; closing stores `gapmap.intro.v1` = seen in localStorage; **?** button in the panel
    header reopens it; Escape closes it first) and (2) small "i" marks (`ti(key)`) after terms in the
    legend, the overview tiles and the card tiles: hover / focus / tap shows `#gloss`; a click on an
    "i" is caught in the capture phase, so it never toggles the legend row around it. `?intro=1`
    forces the dialog, **`?intro=0` skips it – headless scripts with a fresh profile need it**, or
    the dialog covers the map. `.pane` has overflow-x hidden (a 1 px overflow showed a scrollbar).
  - **Load speed (user, 3 Dec 2026: "site çok yavaş mı", branch `feature/app-load-speed`):** the data
    used to load on the FIRST request (`get_data` lru_cache) and took ~24 s, so the first page after
    a server start waited that long. Cause: pandas 3 stores h3 ids as Arrow strings; per-row Python
    loops over them (`h3.cell_to_parent` in `aggregate`, `int(x, 16)` in `load_area_cells`) and
    `Series.isin` (3.8 s in `load_around`) were slow. `src/gapmap/h3int.py` does it on uint64 ids
    (parents by bit operations: res bits 52–55, unused digits = 7; `pyarrow.compute.is_in`), checked
    identical to the old results (res 5 / 6 / 7 aggregates, area cells, around rows). Load 23.7 →
    5.5 s. `main.py`: the data loads in a background thread at start-up (FastAPI lifespan; requests
    wait on a lock instead of loading twice), then the 3D hex-tile boundaries and the night-light
    mask (+3.5 s; first 3D / night tile 1.8 / 1.9 s → 25 / 47 ms); GZip for JSON and the page
    (5–10× smaller; PNG / PDF skipped); `/api/summary` cached in `MapData.cache` (0.35 s → 0.04 s).
    Browser (headless Edge with GPU): hexes visible after 1.4 s with an empty cache, 0.5 s cached;
    with `--disable-gpu` (software WebGL) 3.1 s – do not judge load speed from that mode.
    Remaining first-load cost is the CDN scripts / CARTO style (~0.3–0.5 s each).
  - **Load-order, credit and cache fixes (23 Dec 2026, branch `fix/label-order-cesium-credit`):**
    (1) when the hex data arrived before the CARTO style, the hexes were drawn above the place names, and
    a saved coverage filter showed no hexes at all, until the next redraw → `style.load` now ends with
    `redraw()`. Test it by holding `positron-gl-style/style.json` back (DevTools `Fetch.enable`).
    (2) Cesium writes `left: 5px` inline on every resize, so its logo / credits sat under the panel →
    `!important` in the CSS; the map key stands on top of the credits (`--credit-h`, ResizeObserver).
    (3) `/` is sent with `Cache-Control: no-cache`: without it browsers showed the old page after an
    update. A browser that still holds an older copy needs one Ctrl+F5; headless scripts that reuse a
    profile should call `Network.clearBrowserCache`.
  - **"Look around" at the clicked point (user feedback 2 Dec 2026, branch
    `feature/streetview-click-point`):** Street View / Mapillary / satellite / OSM links use the
    point that opened the hex (`selectHex(h3, fly, emptyClears, [lon, lat], how)` → `state.lookAt`:
    the map click in 2D / 3D, the point of a cell / service / mast, the search result); the hex
    centre only without one (`?hex=` links, zone buttons). Re-opening the same hex keeps the point;
    another hex or `clearSelection()` drops it. In 2D a small ink dot marks the point (not for
    search results – the pin is there). Links zoom 17 (was 15); OSM link has a marker. From the hex
    centre – often a field – Street View found nothing. Also: the selection outline (`sel`,
    `sel-halo`, `sel3d*`) now sits before `state.nameLayerId` (first symbol layer after the last
    road / building / boundary layer) instead of `labelLayerId` (`waterway_label`, below all roads):
    at city zoom the streets were drawn over it and cut it into dashes. Hex fills stay below roads.
  - Layers: "4G sites" = `lte_sites.parquet` (40,724 shown; 2,259 with cell spread > 10 km left
    out, `LTE_MAX_SPREAD_KM`; 64% last seen before 2021), drawn as dots with operator toggles; the
    approximate-area ring (radius max(spread, 300 m)) is drawn only for the site under the pointer
    (one ring per site drew a tangle of arcs over cities, user feedback 3 Dec 2026).
    **Hover snapping (user feedback 4 Dec 2026, branch `feature/station-hover`):** zoomed out the pointer
    had to hit a 1–2 px dot exactly (3 px off the hex below won), and at city zoom a 4G ring of up to
    10 km was wider than the screen. Now the overlay hover first picks point layers within
    `SNAP_PX` = 6 px (`snapToPoint`, `overlay.pickObject` on `SNAP_IDS`); EVERY station (2G / 3G / 4G /
    5G) gets the hover circle (4G spread, else 300 m = `STATION_MIN_M`) with a white halo plus a ring
    marker; the tooltip says when the circle is wider than the view or smaller than the dot. The
    circle = position uncertainty, not coverage (said in the layer note). Clicks are unchanged.
    **Point layers sit above roads and buildings** (deck `beforeId` = `state.nameLayerId`, still
    below place / street names): under `labelLayerId` the streets cut the dots and discs apart at
    city zoom (user feedback 3 Dec 2026, branch `fix/point-layers-readable`). Services are small
    rings below zoom 13 and lettered discs from 13 (`SERVICE_LETTER_ZOOM`), masts / exchanges from 11.
    **Base stations by technology (user choice 3 Dec 2026, branch `feature/sites-by-technology`):**
    the "Mobile cells (OpenCelliD)" and "4G sites" rows are one layer `stations` (old `cells` / `lte`
    keys in links and saved settings map to it) with 2G / 3G / 4G / 5G toggles (`state.techHidden`,
    2G / 3G hidden by default) and the operator toggles. 4G = `lte_sites` (eNodeB, loaded once);
    2G / 3G / 5G = `cell_groups.parquet` (`towers.cell_groups`, written by build_towers.py: cells of one
    operator and radio in the same 0.004° square, sample-weighted position; 64,834 GSM / 143,939 UMTS /
    30 NR points from 119,232 / 450,872 / 35 cells; 63% / 97% last seen before 2021), API layers
    `gsm` / `umts` (bbox, from zoom 10) and `nr`. Marks: 2G grey dot, 3G ring, 4G ink dot, 5G ink disc
    with "5G". **4.5G cannot be shown:** carrier aggregation is a site configuration, no cell database
    records it (said in the layer note). 5G: OpenCelliD (downloaded 30 Nov 2026) has 41 NR cells,
    35 after the registry merge – mostly İstanbul, Kayseri / Nevşehir, Muğla. "Communication towers and telephone exchanges" (user: "tower" reads better than "mast"; letter T, data key still `comm_mast`; RF texts say "antenna … m high") = OSM comm_mast + telecom
    (8,460), white discs T / E from zoom 8.
  - "The speed model agrees" note in the panel for high-band hexes whose raw stack prediction is
    below 10 Mb/s (5,227 hexes, user decision 2 Dec 2026: panel marker only, status logic and bands
    unchanged). The numbers come from `labelling_2026.csv` (ranked hexes: both agree 43.8% slow
    of 128 vs high band 37.1%).
  - Map settings (layers, background, hex opacity, hidden categories / services / operators) are
    kept in localStorage (`gapmap.settings.v1`); `?layers=` and `?bg=` override them.
- **PDF via WeasyPrint (Dec 2026, branch `feature/pdf-weasyprint`):** WeasyPrint 70 + MSYS2 Pango.
  `/report/zone/<rank>.pdf` ~0.8 s per report (plus the data load on the first call); the report
  toolbar shows "Download PDF" and the zone panel a "PDF" button when `pdf_available` (also in
  `/api/summary`). Same template for both engines; two fixes for WeasyPrint: the header's left
  block gets `flex: 1 1 auto` (WeasyPrint shrank it and wrapped the h1 of zone 19), and the reason
  rows are tighter (`table.reasons`, 0.7 mm padding, 1.6 mm bar) – zone 19 (land-use warning + 6
  reasons) went to 3 pages. Now all 50 reports are exactly 2 A4 pages in WeasyPrint AND Edge.
  Fonts in the WeasyPrint PDF: Segoe UI via fontconfig, as in Edge.
- **3D terrain view (Dec 2026, branch `feature/terrain-3d`; REPLACED by the Cesium 3D view, see above):** Layers → "3D terrain view" (or
  `?view=3d`, not kept in localStorage). MapLibre `setTerrain` on its own raster-dem source
  (`dem3d`, same AWS terrarium tiles as the hillshade, exaggeration 1.5), pitch 60, zoom ≥ 9.5.
  deck.gl layers do not drape, so in 3D the deck overlay is emptied and:
  - hexes = raster tiles `/api/tiles/hexes/{z}/{x}/{y}.png?hide=<categories>` from
    `src/gapmap/hextiles.py` (512 px tiles shown at 256; same colours / alphas as the 2D map;
    polygons when a hex is ≥ 3 tile px wide (z ≥ 8), else one dot per hex in draw order sparse <
    served < low < medium < high < underserved; white edges from z ≥ 10). Boundaries of the 369 k
    inhabited hexes are prepared on the first tile (~1.7 s), then 1–120 ms per tile, lru-cached;
  - zones, zone numbers, selected hex / zone / area outline, spotlight mask and search pin are
    native MapLibre layers (`sync3d()`), which drape;
  - a map click opens the zone whose outline is under the pointer, else the res-8 hex at
    `e.lngLat` (terrain-aware).
  Not in 3D: point layers (cells, 4G, masts, services), hover tooltips, the coarse res-5–7 views.
  **Relief always on in 3D (user feedback 2 Dec 2026: "hiç 3d gibi değil" – terrain alone only
  tilted a flat white map; branch `feature/3d-auto-relief`):** the hillshade under the hexes is
  shown in 3D whatever the Layers switch says (exaggeration 0.5 in 3D, 0.35 in 2D; the switch is
  shown checked + disabled "always on in 3D", the saved 2D setting is untouched), and on the map
  background a shadow-only hillshade (`shade3d`, shadow rgba(35,35,30,0.4), highlight / accent
  transparent, exaggeration 0.4) lies over the hex tiles so the hexes read as draped. Not on
  satellite (imagery has its own shadows; the relief sits under it) or night lights.
  Burak's app has no real 3D (its "terrain" mode is a 2D hillshade, no `setTerrain`); only the
  raster-tile idea came from there. Checked with headless Edge (Rize zone #17, Hatay with hidden
  categories, toggle on / off).
  - Headless check: `cdp_shots.py`-style DevTools script (websocket-client is installed) can type
    into the search box; plain `--screenshot` cannot.

- **3D view = CesiumJS in place (user, 4 Dec 2026, branch `feature/earth-view`).** First the user said the
  MapLibre 3D (terrain + pitch 60) "looks like a tilted map" → a separate `/earth` page with a Cesium globe
  and an Earth button was built; the user rejected that ("not a new Earth button, seeing the whole world is
  wrong; pressing 3D should really be 3D"). Now the **3D button** lays a Cesium viewer (`#globe3d`, sibling
  of `#map`, z-index 1, below panel / bar / card) over the map at the same place; `/earth` and
  `earth.html` are gone. Cesium 1.148 (~4 MB) loads from Cesium's CDN on the FIRST switch to 3D
  (`loadCesium`, `ensureGlobe`). `/api/earth` = `CESIUM_ION_TOKEN` from `.env` (user's ion token:
  `assets:read`, asset 1 = World Terrain (96188 = OSM Buildings, no longer used), allowed URLs 127.0.0.1:8000 / localhost:8000 → test on port 8000)
  + `/api/imagery`. Without a token: flat ground, no buildings. `baseLayer: false` and no geocoder
  (the token has no access to ion's default imagery). Pieces (`syncGlobe`, called from redraw via sync3d):
  backgrounds = Map / Physical → **EOX Terrain Light** (CARTO's raster tiles now return "API KEY
  REQUIRED"; maps.eox.at, read 4 Dec 2026: "Just feel free to use them" with a link back + credit
  "{ Data © OpenStreetMap contributors and others, Rendering © EOX }", rate-limited under load; Esri's
  ibasemaps key serves World_Imagery only – Light Gray / Topo / Hillshade gave 404), Satellite → the
  map's imagery, Night → Terrain Light at brightness 0.22 + `/api/tiles/nightlights?blank=1`; hexes =
  `/api/tiles/hexes?blank=1` (1 px transparent PNG instead of 204, which Cesium counts as failed),
  512 px tiles, `hide` = the legend's hidden categories, outline style off the Map background, alpha =
  hex opacity; zones = ground-clamped ink + white polylines and clamped rank labels (clickable,
  `properties.rank`); selection outline + search pin the same way. **Every background works in 3D + place names (user,
  4 Dec 2026: "satellite ile uyumlu değil, şehir isimleri yazmıyor"):** Physical = the 2D elevation colours
  (`colourDemTile`, shared with the 2D `physical://` protocol) through a `UrlTemplateImageryProvider` whose
  `requestImage` returns a plain CANVAS (an ImageBitmap drew every tile upside down: Cesium does not flip
  ImageBitmaps it did not make); sea = elevation ≤ 0 in `#a9c8e0` (inland lakes stay land-coloured in 3D).
  Names = Cesium `LabelCollection` clamped to the ground from `/api/places` (`search.place_labels` on the
  search index: city / town loaded once (~1,000), village / hamlet / neighbourhood around the view centre
  when close); each type up to `LABEL_FAR` metres from the camera (city 900 km, town 300, village 45,
  hamlet 18, neighbourhood 9); greedy screen-space declutter (important first) on camera moveEnd and when
  terrain tiles finish loading; dark text + white halo, light text on night lights. Checked: Trabzon in all
  four backgrounds, Central Anatolia far view (province centres), Kadıköy close (mahalle names).
  Hex columns in 3D (prisms, height = √people, Columns button) were built and **removed again (user,
  4 Dec 2026: "istediğim gibi olmadı … Google Earth'te de yere yapışık halı gibi, gerek yok")** – 3D keeps
  the draped hexes. Do not bring columns back unless asked. Lighting: `enableLighting` except on
  satellite, with a FIXED sun (22 Sep 2026 10:00 local, ~38° high): real time made buildings slate-blue
  at dusk; a noon sun left draped fills flat; a 25° sun darkened hexes enough to change their colour
  class. **No 3D buildings (user, 4 Dec 2026):** Cesium OSM Buildings were first hidden on satellite
  (one-colour boxes covered the real roofs like grey crates), then removed: their height comes from OSM
  `height` / `building:levels`, which almost no Turkish building has (picked in headless Edge: central
  Trabzon 0 + 4 of 333, Kadıköy 2 + 31 of 192), so nearly all were estimated 3–15 m boxes ("not
  realistic"). Realistic buildings would need Google Photorealistic 3D Tiles – ruled out (ToS, above). Camera: zoom ↔ distance = metres per 512-px
  pixel × view height × 0.866; 3D starts at max(zoom, 10), pitch −40° (−65° below z 8); zoom-out limit
  900 km (never the whole globe), min 80 m. App moves while in 3D (search, zone list, province focus,
  fly buttons): `map.flyTo / easeTo / fitBounds` are wrapped to `animate: false` in 3D, and the map's
  `moveend` flies the globe there; the globe's `camera.moveEnd` jumps the hidden map back
  (`mapToGlobe`, `G.following` flag stops the loop) – keeps the URL hash and the view on leaving 3D
  (call it BEFORE hiding `#globe3d`: hidden size 0 gave NaN zoom). Click = zone label / outline →
  `selectZone`, else `pickPosition` → res-8 hex → `selectHex` (uninhabited clears). Not in 3D: point
  layers, hover tooltips, coverage scenario, res-5–7 summary cells, physical colours, spotlight mask.
  The old MapLibre terrain layers (`dem3d`, `shade3d`, `*3d` sources) are removed; `hex3d` raster stays
  for the 2D zoomed-out filter view. Checked in headless Edge with GPU (sandbox off for the CDNs): Rize
  #17 (relief), hex click → card, satellite, zone #14 fly, back to 2D at the same place, from the country
  view → z ~10; no console errors besides aborted 2D tile fetches. Google Photorealistic 3D Tiles: ruled
  out (Google Maps Platform ToS 3.2.3(e), no Google content with or near a non-Google map); the same clause
  affects the Street View modal – user, 4 Dec 2026: leave it for now.
- **Coverage scenario / RF simulator (Dec 2026, branch `feature/rf-simulator`, user choice "signal +
  people": no Mb/s, no costs).** `src/gapmap/rf.py`, config `rf` (profiles lte800 / lte1800: EIRP
  61 dBm = 46 dBm + 17 dBi − 2 dB, 10 / 20 MHz, mast 30 m; phone 1.5 m; margin 8 dB; radius 15 km;
  RSRP bands good ≥ −95, fair ≥ −105, weak ≥ −115 dBm = rule of thumb). Per inhabited res-8 hex:
  Okumura-Hata (≤ 1500 MHz) / COST-231 Hata, environment by people in the hex (city / town
  thresholds of `context.places` scaled to the hex → urban / suburban / open correction; open vs
  suburban differs ~18 dB at 800 MHz, so neighbouring hexes can change band with their population –
  speckle is the model, not noise), effective mast height = mast + site ground − mean ground beyond
  20% of the path (clip 20–200 m), plus ONE knife edge (largest Fresnel v along the path, 4/3 earth,
  ITU-R P.526 J(v)) from the GLO-90 DEM (nearest pixel, ≤ 220 samples per path). RSRP = EIRP −
  10·log10(12 × resource blocks) − loss − diffraction − margin. One antenna for all directions, no
  interference, no buildings / indoor loss; Hata already contains average terrain → slight
  double-counting in hills (conservative). Sanity: 800 MHz open land, good to ~4.5 km, fair ~8 km.
  Upgrade vs new (rule of Burak's `derive_ground_truth_action`, costs removed): up to 5 existing 4G
  sites (`lte_sites`, spread ≤ 10 km) within 10 km are simulated with the same profile; "upgrade"
  when a site reaches the target hex with a good / fair signal, clear line of sight, ≤ 6 km, and
  ≥ 0.88 × the new site's gap-weighted people with a usable (good + fair) signal; else "new".
  Backhaul (his `evaluate_backhaul_los` idea): fibre if an OSM telephone exchange is ≤ 1.2 km (only
  57 mapped), else 7 GHz microwave with 60% first-Fresnel clearance (v ≤ −0.6·√2) to 4G sites / OSM
  masts / exchanges ≤ 25 km (both masts 30 m); reports the nearest clear end or the least-blocked one.
  API `/api/simulate?lat=&lon=&profile=` (0.1–0.4 s), `/api/coverage` (one site, for "Show" on an
  upgrade option). Panel: hex → "Coverage scenario" (profile select, "Simulate a site here"),
  recommendation box, band table (hexes, people, gap-weighted, high-gap), backhaul text, upgrade
  options with "Show", assumptions + note "illustrative … tower positions are estimates". Map (2D
  only): the scenario REPLACES the gap hexes (orange must not sit next to the slow red); the
  Overview legend switches to the scenario key with "Clear scenario". Colours: one-hue orange
  ordinal ramp weak `#f39a5e` / fair `#cf5512` / good `#86340b`, none = grey outline `#9b9b97`
  (dataviz validator vs #fafaf8: adjacent normal-vision ΔE ≥ 17.1, CVD ≥ 14.7; weak 2.09:1 → bands
  are labelled in table, legend and tooltip). Example: Şanlıurfa zone #19 hex (800 MHz) → upgrade of
  a Turkcell site 4.96 km away (111% of the new site's gap-weighted people), microwave backhaul;
  Rize zone #17 shows valley shadows. Not validated against operator coverage maps or drive tests.
  Not taken from Burak: Mb/s from `_engineered_fwa_mbps`, his "rural credit" on Hata, CAPEX utility,
  72-ray wave fronts.

- **4.5G / 5G profiles (user choice 3 Dec 2026, branch `feature/rf-5g`):** config `rf.profiles` now has
  lte800, lte1800, **lte_ca** ("4.5G (LTE-A), 800 + 1800 MHz": `carriers`, `rf.resolve_profile`;
  coverage = the 800 MHz anchor, extra column / table row "Aggregation possible" = every carrier
  usable; capacity not computed), **nr700** (5G n28, Hata, 10 MHz / 52 resource blocks) and **nr3500**
  (5G n78, 100 MHz / 273 RB, EIRP 74 dBm = ASSUMED massive-MIMO beam gain applied to every hex).
  RSRP per resource element uses `resource_blocks` (TS 36.101 / TS 38.101-1 values). 3.5 GHz uses
  **3GPP TR 38.901** (`rf.tr38901_loss_db`; formulas transcribed from ETSI TR 138 901 V17.0.0 Table
  7.4.1-1 / 7.4.2-1, checked by hand: UMa NLOS 1 km 3.5 GHz = 141.66 dB): RMa for open hexes, UMa
  for town / city hexes, h = 5 m, W = 20 m, LOS / NLOS weighted **in dB** by the LOS probability when
  the DEM path is clear (expected power let a 1.8% LOS chance lower the loss ~8 dB), NLOS + knife
  edge when blocked, min distance 200 m like Hata (else the site's own hex got −40 dBm). Model
  comparison at 800 MHz: UMa ≈ Hata urban (1800 MHz 1 km 135.4 vs 136.2 dB), but RMa loses 8–23 dB
  more than Hata's open-area formula at 0.5–3 km → 3.5 GHz vs low bands is only roughly comparable
  in open land (said in the panel note). Flat-terrain reach (mast 30 m, good / fair edge): 800 MHz
  open 4.5 / 8.7 km, 700 MHz 4.8 / 9.2 km, 3.5 GHz open 1.2 / 1.7 km, town 0.4 / 0.7 km. Bands =
  same rule-of-thumb levels for LTE RSRP and NR SS-RSRP. Profiles listed in `/api/summary` →
  `rf_profiles`. No 5G site data exists (no "5G sites" layer); upgrade = adding the layer to an
  existing 4G site.

**Roadmap (user, 2 Dec 2026; one branch per item, the user opens and merges the PRs):**
1. Model improvement – done (`feature/model-backtest`, nothing adopted, see section 7).
2. Sparse status – done (`feature/sparse-status`).
3. "Risk" → "gap score" in user-facing text – done (`feature/gap-score`).
4. Calibrate the score – done (`feature/score-calibration`, Platt, forward ECE 0.110 → 0.010).
5. Hex context in the panel and zone report – done (`feature/hex-context`).
6. Map: cell stations layer, POIs, 3D terrain / hillshade, Street View / Mapillary links – done
   (`feature/map-layers`, branched from `feature/hex-context`; see "Map layers" above).
7. District level (geoBoundaries ADM2) + comparison with SEGE (Sanayi ve Teknoloji Bakanlığı
   district socio-economic development index): readable for municipalities, external validation.
   Data + validation done (`feature/districts`, Dec 2026); district names in the panel / report
   come in the app step.
8. Population check: VIIRS night lights, building footprints, district-level TÜİK population
   (also test both as model features on the backtest).
9. Investment: line of sight to cell sites (DEM), per-zone technology rule set (fibre / FWA 4G-5G /
   satellite by density, distance to city and road, LoS; in line with Oughton's techno-economic
   work – verify the papers before citing), rough cost and cost per covered person with explicit
   unit-cost assumptions, zone ranking by gap and by cost per person.
   **Superseded for cost (2 Dec 2026):** no dollar / cost model; see "Burak's repo" below.

**Burak's repo – integration decision (user, 2 Dec 2026).** Burak built a separate version:
`..\GapMap-Turkiye-burak` = github.com/brkevrn/GapMap-Turkiye (MIT, same team, res 9). It is a
**read-only reference**: never edit, commit to, or bulk-copy it. **This repo is the base**; parts of
Burak's are ported one by one, adapted to res 8. Commits with ported code end with
`Co-authored-by: Burak Evren <56479605+brkevrn@users.noreply.github.com>`.
- Rule: every new model feature or method is tested with `compare_features.py` (spatial CV) and
  `validate_forward.py` (2026, paired bootstrap CIs); no clear forward gain → not in the model.
  (Select on the 2024 → 2025 backtest as before, confirm on 2026.)
- Take: data layers (Overture buildings; MLS + OpenCelliD + OSM tower registry; VIIRS; GHSL; Meta
  RWI; schools / health / public buildings; telecom infrastructure; distances to power lines,
  railways, motorways; mobile upload / latency). Method trials (IPW, Empirical Bayes with min 3
  tests, 8-quarter panel, kriging, P10–P90 via CQR, CatBoost / XGBoost / stacking). App (Street
  View / Mapillary – done, address search, school / health icons, satellite and night-light
  layers, telecom infrastructure layer, 3D terrain, cell stations drawn as approximate areas,
  WeasyPrint PDF via MSYS2 Pango on Windows, workspace persistence). RF simulator
  (`rf_propagation.py`, `simulator.py`, `placement_ai.py`: new station / upgrade, line of sight,
  backhaul check) **without dollars or costs**, with the UI note "illustrative mobile coverage
  scenario, tower positions are estimates".
- Do not take: res 9; `economics.py` cost model. Investment advice stays with our
  `select_sites.py`, at most a simple technology label per zone (FWA / new station / fibre).
- Test first, decide later: labelling by regression speed vs the current classifier bands on the
  2026 forward set (recall, precision, slow hexes caught). **Do not change the status logic
  before the user has seen the result.**
- Order: data layers → feature test → method test → app → RF simulator (one branch per step).
  Planned branches: `feature/data-buildings-lights` (Overture, VIIRS, GHSL, RWI),
  `feature/data-infra` (towers, telecom, power / rail / motorway, public buildings, mobile
  upload / latency), `feature/districts` (ADM2, SEGE, district TÜİK), `feature/feature-test-2`,
  `feature/method-tests` (labelling comparison first), `feature/app-search-layers`,
  `feature/pdf-weasyprint`, `feature/rf-simulator`.
- User answers (2 Dec 2026): VIIRS = current EOG annual VNL product, not Burak's 2016 WorldPop
  covariate. A free EOG account allows browser downloads only (scripted OAuth access needs a paid
  subscription), so the user downloads the newest annual `*average_masked*.tif.gz` by hand into
  `data/raw/viirs/`; no EOG credentials in `.env`; download the MLS archive; placement = Burak's
  rule (`derive_ground_truth_action`) used directly, no LightGBM layer trained on its labels; try
  3D terrain once more (Burak draws hexes as raster tiles, which can drape) – if it fails again,
  move on; the user installs MSYS2; switch the DEM to Copernicus GLO-30 and compare with GLO-90.
- Checked (2 Dec 2026): (1) Burak's "643,512 operator cell sites" are not physical towers: the
  dedup key is (operator, radio, area, eNodeB-or-cell) over the 10-year MLS archive (2014–24) +
  OpenCelliD + OSM masts – only LTE sectors are merged (cell // 256); GSM / UMTS cells stay one row
  each, and one mast counts once per operator and per technology. On our OpenCelliD table the same
  key turns 20,164 cells into 9,849 entries. (2) Res 9 with Burak's 1-to-1 centroid join: an Ookla
  tile (≈ 479 m, 0.229 km² at 38.4° N) is ≈ 2.2 res-9 hexes, so **47.7% of inhabited res-9 hexes
  whose centre lies in a measured 2025 tile get no test at all** (47.5% of their 70.35 M people;
  same share for ≥ 5 tests). At res 8 the share is 0.0%.
- Layer facts (Dec 2026, res 8): Overture 2026-11-18.0 = 20.87 M buildings in the grid, 27.2% OSM,
  rest Microsoft ML; inhabited hexes without a building 5.5% (OSM only 72.6%); buildings per 1,000
  people by province 70 (İstanbul) – 643 (Ardahan), 9.2× (OSM only 62×) → much less mapping bias,
  the rest looks like apartments vs village houses. GHSL: built pixels in only 66.2% of inhabited
  hexes (small villages are 0); Spearman with population: volume 0.79, height 0.62, RWI 0.36.
  RWI (82,845 tiles) reaches every hex within 30 km. VIIRS VNL 2025 (average_masked): every res-8
  hex has ≥ 4 pixel centres; 88.7% of inhabited hexes lit (99.8% of people); Spearman with population
  0.75, with fixed tests 0.48; 91 pixels > 1,000 nW (flares) clipped to 1,000.
- Cell registry (Dec 2026, `towers.py`): MLS 769,072 + OpenCelliD 20,164 → 747,763 unique cells
  in Turkey (UMTS 450,872, LTE 177,624, GSM 119,232, NR 35). **Burak's key on this registry gives
  623,966** – so his 643,512 = this + OSM masts, i.e. mostly single 2G / 3G cells. LTE grouped by
  eNodeB = **42,983 sites** (Turkcell 15,526, Vodafone 15,721, Türk Telekom 11,736); position spread
  median 0.52 km, 90th pct 5.4 km. **Stale:** 82% of cells were last seen 2015–2020 (MLS ended
  2024). East of 36° E: 8.8% of cells / 10.7% of LTE sites (OpenCelliD alone 2.4%; 28% of people).
  The model still uses `opencellid_tur.parquet`; registry candidates go to the feature test.
- OSM infrastructure (`osm_infra.py`): power lines 74,788 km, railways 16,023 km, motorways
  9,768 km; communication masts 8,403, substations 4,421, telecom exchanges 57; public
  institutions 12,558 (government offices 4,830, police 1,698, post 1,596, town halls 936 – fewer
  than Turkey's municipalities → lower bounds). Burak's hard-coded IXP / cable-landing / data-centre
  coordinates were not taken (not verifiable here). Mobile upload / latency already exist in the
  feature table (`mobile_upload_kbps`, `mobile_latency_ms`) but only 6.6% of fixed-unmeasured
  inhabited hexes have mobile tests.
- Districts (Dec 2026, `districts.py`): geoBoundaries ADM2 = 973 districts (OSM names; keys via
  `district_key`, aliases Imbros / Prince Islands / Karakeçeli; "Gediz Merkez" is Gediz, not a
  centre). Reference tables `sege_2022_district.csv` (from the SEGE-2022 PDF, tiers 67 / 173 / 175 /
  215 / 222 / 121) and `tuik_district_2025.csv` (nufusu.com, sums exact). **SEGE contains ADSL
  subscriptions per household (loading 0.90)** → SEGE vs broadband measures is "external", not
  independent. Results: WorldPop / TÜİK Spearman 0.997, median ratio 1.02, 84% within ±10%
  (outliers small or special: Termal 2.31, Ardanuç 2.12, Antakya 1.40 post-earthquake, Marmara
  0.64). Spearman with SEGE score (973 districts): tests per person 0.81, measured share 0.83,
  measured speed 0.60, gap-weighted share −0.61, high-band share −0.31, slow share among measured
  0.02 (n.s.; many districts have 0). By tier 1 → 6 (population-weighted): measured share 96.5 →
  27.7%, slow among measured 0.0 → 4.9%, gap-weighted share 0.3 → 15.0%, high band 0.0 → 4.8%,
  tests per 100 people 9.4 → 0.7 – monotone in every step.
- **Feature test round 2 (Dec 2026, branch `feature/feature-test-2`): no data layer adopted.**
  `src/gapmap/layer_features.py` builds the candidates from the interim layer files (same code for
  `backtest_features.py` → `LAYER_CANDIDATES` and `compare_features.py`, which now also reports a
  paired BLOCK bootstrap CI over res-4 blocks and has `--only`). Results (diff vs current, 95% CI):
  | candidate | spatial CV R² | backtest R² / ROC | forward 2026 R² (cal) / ROC |
  |---|---|---|---|
  | buildings+GHSL+VIIRS | +0.010 [0.007, 0.013] | +0.016 [0.007, 0.025] / +0.002 | +0.005 [−0.002, 0.013] / −0.006 [−0.012, 0.001] |
  | all new layers (58 feats) | +0.011 [0.008, 0.015] | +0.017 [0.008, 0.027] / +0.003 | +0.004 [−0.004, 0.012] / −0.006 [−0.014, 0.003] |
  | Overture buildings | +0.006 [0.004, 0.009] | +0.007 [−0.000, 0.014] / +0.007 [0.001, 0.014] | +0.002 / −0.007 [−0.014, 0.000] |
  | VIIRS | +0.004 [0.001, 0.007] | +0.008 [0.000, 0.016] / +0.001 | +0.002 / −0.005 [−0.011, 0.000] |
  | GHSL height+volume | +0.001 (n.s.) | −0.000 / −0.002 | **−0.007 [−0.012, −0.001]** / −0.003 |
  | power / rail / motorway | +0.000 | +0.004 / +0.002 | −0.005 / **−0.008 [−0.015, −0.002]** |
  | public institutions | +0.001 | −0.000 / +0.003 | −0.003 / **−0.007 [−0.012, −0.001]** |
  | Meta RWI, cell registry (add or replace OpenCelliD), telecom sites, mobile upload/latency | all within ±0.003, CIs include 0 (registry "replace" and mobile lean negative on the forward set) |
  Reading: the layers describe measured (mostly urban) hexes better, but that does not carry
  over to the blind spots measured a year later – the forward ROC leans negative for almost all.
  Rule (user, 2 Dec 2026): no clear forward gain → not in the model. Re-check buildings+GHSL+VIIRS
  with 2026 Q4. `validate_forward.py` was not re-run: the production model is unchanged
  (backtest_features' forward split reproduced the LightGBM-only model: R² 0.283, ROC 0.776).
- **Labelling by predicted speed vs bands (Dec 2026, branch `feature/method-tests`,
  `scripts/compare_labelling.py`, report only – status logic NOT changed, user decides).** Burak's
  rule = unmeasured hex is "underserved" iff predicted speed < 10 Mb/s. Forward 2026 test set (5,666
  blind spots, 577 slow = 10.2%), precision / recall [95% CI]:
  | rule | flagged | precision | recall | nationwide (unmeasured, ranked) |
  |---|---|---|---|---|
  | bands: high | 375 | 0.371 [0.318, 0.422] | 0.241 | 20,388 hexes / 0.92 M |
  | bands: high+medium | 920 | 0.272 | 0.433 | 61,162 / 2.99 M |
  | classifier P ≥ F1 cut 0.203 | 1,565 | 0.231 | 0.627 | 98,972 / 5.29 M |
  | calibrated P ≥ 0.5 | 45 | 0.489 | 0.038 | 1,464 / 0.07 M |
  | **speed raw < 10 (Burak)** | 228 | 0.360 [0.294, 0.428] | **0.142** [0.114, 0.170] | 9,032 / 0.43 M |
  | speed calibrated < 10 | 24 | 0.542 | 0.023 | 1,017 / 0.05 M |
  | speed P10 (quantile 0.1) < 10 | 1,905 | 0.210 | 0.693 | 143,000 / 7.45 M (70%) |
  Same number of flags from the top of the gap score: raw-speed rule precision −0.066
  [−0.121, −0.011] (its 228 hexes are worse than the top 228 by gap score; overlap 61%); P10 rule
  equal (+0.001, P10 ranks as well as the gap score, ROC 0.776). Ranking ROC: gap score 0.776,
  −calibrated speed 0.758, −P10 0.776. Reading: a speed threshold is a volume choice on a
  weaker or equal ranking – the regression regresses to the mean (finds 14% of slow hexes),
  P10 flags 70% of blind spots. Count without labels: sum of p_slow_cal = 592 expected slow hexes
  vs 577 real (people 111 k vs 90 k, +23%); nationwide that would be ~32 k hexes / 1.90 M people
  in unmeasured hexes – an extrapolation (calibration learned on blind spots that got measured).
- **Method tests (Dec 2026, branch `feature/method-tests`, `src/gapmap/methods.py` ported from
  Burak's calibration.py / kriging.py / ensemble.py, `scripts/backtest_methods.py`).** User asked
  (2 Dec 2026): "if Burak's R² is better, continue with it". Burak's README R²(log) 0.407 is res-9
  spatial block CV on measured hexes – NOT comparable with ours (different resolution, features,
  test hexes; our spatial CV 0.603 is inflated by priors). So his methods were run in our harness
  on the same blind spots. Diff vs current, 95% CI (backtest R² raw / forward R² calibrated / ROC):
  | variant | backtest R² | forward R² | forward ROC |
  |---|---|---|---|
  | IPW (his: IPW only) | −0.007 [−0.015, 0.001] | **−0.008 [−0.014, −0.001]** | 0.000 |
  | IPW × log1p(tests) | −0.009 | −0.007 | 0.000 |
  | EB min 3 (own_* masked on the 3–4 test rows, κ 1.5–1.7) | −0.004 | −0.002 | −0.002 |
  | EB min 3 + IPW (his setting) | **−0.017** | −0.003 | −0.002 |
  | XGBoost (his params) | +0.016 [0.009, 0.023] | +0.002 [−0.003, 0.008] | +0.004 |
  | CatBoost (his params) | +0.013 [0.006, 0.022] | +0.007 [0.001, 0.014] | −0.003 |
  | **stack LGB+XGB+Cat (simplex on spatial OOF)** | **+0.017 [0.010, 0.024]** | **+0.008 [0.002, 0.014]** | **+0.003 [0.001, 0.006]** |
  | kriging of OOF residuals | **−0.024** | **−0.017** | – |
  | kriging of fit residuals (his) | −0.004 | −0.006 | – |
  Stack weights: regression cat 0.56–0.67, xgb 0.29–0.38, lgb 0.04–0.06; classifier lgb 0.86–0.87.
  Kriging hurts: the nb2/nb5 features already carry the neighbours. Higher R² does NOT help the
  speed-threshold label: forward raw prediction < 10 Mb/s catches 14.2% of slow hexes (current),
  11.1% (stack), 9.7% (CatBoost) – better models flag fewer, more certain hexes. Only the stack
  passes the adoption rule (forward R² 0.283 → 0.291).
  **Adopted (user, 2 Dec 2026): the speed regression is the stack** (`config model.regression_stack`,
  `xgboost_params`, `catboost_params`; `methods.SpeedStack` in `train_model.py`, also for the
  calibration backtest). The classifier (gap score, bands, SHAP reasons) stays LightGBM and is
  unchanged. Production run: weights lgb 0.042 / xgb 0.291 / cat 0.668; spatial CV 0.619 / random
  0.622 / rural 0.502 (inflated as before); calibration a 0.227, b 0.942; **forward 2026 R² 0.291
  [0.268, 0.313]** (raw 0.241); with own/prior tests 0.319, without 0.143 [0.097, 0.185]; median
  abs. error 16.1 Mb/s. Models: `models/lgbm_fixed.txt` (LightGBM member), `xgb_fixed.json`,
  `cat_fixed.cbm`, `regression_stack.json`. train_model.py now takes ~3 min (was ~1). NOTE:
  `backtest_features.py` still scores the LightGBM-only regression (fast feature screening);
  compare feature variants within that script. Statuses, bands, zones unchanged.
- **Combined labelling (band + speed), user idea 2 Dec 2026 – measured, NOT applied** (status
  logic unchanged until the user decides; `compare_labelling.py` with the stack). User's view was
  that Burak's R² looks better because res 9 has more hexes – it is not: his 0.407 is spatial CV
  at res 9 (finer hexes are noisier: res 7 → 8 lowered our R² 0.307 → 0.292), ours 0.619; the
  numbers are not comparable. Forward 2026 (577 of 5,666 slow):
  | rule | flagged | precision [95% CI] | recall | nationwide (ranked unmeasured) |
  |---|---|---|---|---|
  | high band | 375 | 0.371 [0.318, 0.422] | 0.241 | 20,388 / 0.92 M |
  | speed (stack, raw) < 10 | 152 | 0.421 [0.342, 0.497] | 0.111 | 6,077 / 0.26 M |
  | **high AND speed < 10** | 128 | **0.438 [0.351, 0.524]** | 0.097 | 5,227 / 0.23 M |
  | high+medium AND speed < 10 | 138 | 0.428 | 0.102 | 6,011 / 0.26 M |
  | high OR speed < 10 | 399 | 0.368 | 0.255 | 21,238 / 0.95 M |
  | high+medium OR speed < 10 | 934 | 0.273 | 0.442 | 61,228 / 2.99 M |
  Inside the high band: both agree 43.8% (56 / 128) slow vs band only 33.6% (83 / 247), z ≈ 1.9
  (p ≈ 0.05). Same volume from the top of the gap score: 128 hexes 42.2% → AND rule +0.016
  [−0.062, 0.092], i.e. "both agree" ≈ "the very top of the gap score". OR adds 24 hexes, nothing
  in precision. Speed rule with the stack: precision 0.360 → 0.421 but recall 0.142 → 0.111.
- **8-quarter panel – NOT adopted (Dec 2026, branch `feature/panel-cqr`, `backtest_methods.py
  --only "panel 8q"`, `methods.recency_panel`).** Burak's panel: training year + the year before,
  recency weights 1.0 / 0.90 / 0.80 / 0.72 (Q4 → Q1) and 0.45 … 0.27 for the older year, older
  quarters scaled to the recent level (median ratio on hexes with ≥ 5 tests in both: 2024 quarters
  ×1.73 / 1.59 / 1.41 / 1.31 to 2025; 2023 Q2–Q4 ×1.46 / 1.36 / 1.23 to 2024 – 7 quarters, 2023 Q1
  missing), hexes with ≥ 5 recent tests keep the recent value. Effect: +6,738 (backtest) / +7,896
  (forward) training rows with < 5 tests in the year but ≥ 5 pooled; own_* / prior_* masked for
  them (they are in the label), weight log1p(Σ tests · recency). Diff vs current [95% CI]: backtest
  R² +0.022 [0.014, 0.030], ROC +0.010 [0.002, 0.018]; **forward R² (cal) −0.004 [−0.011, 0.002],
  ROC +0.002 [−0.007, 0.010]** (raw R² 0.226 → 0.232, calibration line moved). 32–35% of the test
  hexes are among the new training rows, but they are not where the gain is (backtest raw R²
  0.325 → 0.326 there; 0.119 → 0.151 on the other test hexes; forward 0.292 → 0.283 / 0.185 → 0.199).
  Same pattern as feature test 2: backtest gain that does not carry over to 2026.
- **P10–P90 intervals (CQR) – measured, NOT in production (Dec 2026, `scripts/backtest_intervals.py`,
  `methods.conformal_margin`).** LightGBM quantile 0.1 / 0.9, production features, 80% target.
  Forward 2026 (5,666 blind spots): raw quantiles cover 65.0%; Burak's CQR (margin from spatial OOF
  of the training hexes, 0.116 log) 71.6% – training hexes are not exchangeable with blind spots;
  margin from the 2024 → 2025 blind spots: symmetric (0.279) 78.7%, asymmetric (lower 0.040, upper
  0.519 – blind spots get faster) 77.1%, best interval score 3.18; point ± backtest residual
  quantiles 76.1%. Intervals are wide: median P90 / P10 ≈ 8× (e.g. 8–64 Mb/s), P90 never < 10 Mb/s.
  Coverage of hexes that turned out slow only 43–64% (they fall below P10). Coverage similar with
  and without own / prior tests (symmetric 78.2 / 80.6%). Reading: an interval with honest 80%
  coverage needs the blind-spot margin, and then it is too wide to add information beyond the gap
  score and the calibrated chance.

**Earlier next-steps list:**
- "Why this zone?" report – **done as HTML** (branch `feature/zone-report`):
  `src/gapmap/zone_report.py` (data + server-side SVG map from H3 boundaries, no tiles) +
  `reports/templates/zone_report.html` (A4, 2 pages: lead, KPI tiles, map, people by status,
  top-3 reason frequencies, unmeasured hexes sorted by people × risk with 2026 measurement,
  zone vs Türkiye medians, validation box, method, licences). Routes `/report/zone/{rank:int}`
  (HTML) and `/report/zone/{rank:int}.pdf` (501 without Pango). The `:int` converter matters:
  without it "1.pdf" hits the HTML route and returns 422. ROC numbers in the method box come
  from `cv_report_classifier.csv` / `validation_forward_<year>.csv`, not hard-coded.
  Finding: OpenCelliD Türk Telekom cells are sparse – national median distance 43 km.
- More features for rural accuracy: OSM roads are in; terrain tested and left out. Test every
  new feature with `compare_features.py` (edit `CANDIDATES`) **and** `validate_forward.py`.
- When Ookla 2026 Q4 is published: re-run the forward test (bigger test set), re-test terrain.
- **Special land use (user's idea, done on branch `feature/osm-landuse`, 1 Dec 2026):**
  Geofabrik Turkey extract (625 MB, MD5-checked; the server is slow, ~0.2–0.5 MB/s, and reset the
  connection once – use `curl -C - --retry-all-errors`). `build_landuse.py` → 11,736 OSM areas
  (OSB 219 by name, other industrial 8,904, military 2,465, airport 111, port 37); 16,193 hexes
  touched, 2,707 ≥ 50% covered. OSB name match misses some (TEKNOSAB, "Sanayi Bölgesi/Sitesi")
  – they still count as industrial, so the union (`share_special`) is complete.
  Finding: WorldPop puts people into factory buildings (Diyarbakır OSB hex: 5,387 "people",
  measured underserved) → old zone #14 got 72% of its demand from the OSB.
  User decision: (1) zone demand × (1 − share_special) (`siting.discount_special_landuse`),
  (2) warning in the map panel when ≥ 10% special. Model training and status/risk bands are
  unchanged. Effect: 1.2% of demand removed, 47 of 50 zones unchanged, Diyarbakır OSB zone and
  two Samsun zones replaced. Dense mixed hexes (e.g. İstanbul Bağcılar, ~31 k people, 58%
  "industrial") are only partly discounted – people do live there.
- **External validation vs BTK / TÜİK – done** (branch `feature/province-validation`,
  `validate_provinces.py`, Spearman over 81 provinces). Independent: Ookla tests per person vs
  BTK subscriptions per person 0.89 (raw counts 0.96, but that is mostly province size); tests per subscription vs uptake 0.72 (Ookla oversamples high-uptake /
  tourist provinces: Kars ~56 vs Muğla ~470 tests per 1,000 subs); Ookla speed vs fibre share 0.49;
  WorldPop vs TÜİK 0.999, median ratio 1.006, 80/81 within ±10% (WorldPop high in earthquake
  provinces Malatya 1.10, Hatay 1.09; low on coasts Yalova 0.94, Rize 0.95 – coast pixels dropped).
  Circular (BTK rates are model features): risk share vs uptake −0.31, vs fibre −0.32; high-band
  share vs uptake −0.11 (n.s.) with the own/prior model (OSM model: −0.22 / −0.34 / −0.05)
  → "consistent, not confirmed". TÜİK table is from nufusu.com
  (official portal not downloadable), sums exactly to 86,092,168.
- Update `docs/deliverables/GapMap_Turkiye_Literature_Data_Technology.docx` Part 2 (still says the
  tile data could not be downloaded) with the real findings; final report and demo.
- Possible tasks for Burak (web app and HTML zone report are done; these do not touch the model
  pipeline): EDA notebook with charts and maps (`notebooks/01_eda.ipynb`, README roadmap);
  XGBoost / Random Forest baselines on the same spatial folds and forward set; updating the
  docx Part 2 with the real findings; direct PDF rendering (WeasyPrint + Pango) if wanted;
  demo script and final-presentation slides.
