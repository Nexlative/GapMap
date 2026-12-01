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
- **Git: the user opens and merges pull requests himself.** Do not `git push`, open PRs or merge
  unless he explicitly asks in that session. Preparing changes on a local branch and committing
  is fine when asked.
- Ask before long-running or destructive commands (deleting data, re-downloading, force push).

## 3. Environment (user's machine)
- Windows, PowerShell. Repo: `C:\Users\sedat\Desktop\sic_capstone\GapMap`. Python 3.14 in `.venv`.
- Always activate first: `.venv\Scripts\activate` (prompt shows `(.venv)`).
- Run every command from the repo root (not from `src\gapmap`).
- **Never use paths with non-ASCII characters or spaces.** LightGBM's C library cannot write to
  them on Windows (the folder used to be `sıc capstone`). Models are therefore saved with
  `Path.write_text(booster.model_to_string())`, not `save_model()`. Keep it that way.
- `pytest` must pass before every commit (60 tests as of the forward regression check).
- Windows PowerShell 5.1 mangles double quotes in arguments to native programs: write
  multi-line commit messages to a file and use `git commit -F <file>`.
- WeasyPrint (PDF reports) needs Pango on Windows – not installed (user decision, Dec 2026: HTML
  report + browser "Save as PDF" for now, maybe Pango later). Headless Edge `--print-to-pdf` is
  how to check the printed layout here.
- httpx2 is a real PyPI package (pydantic/httpx2); Starlette's TestClient prefers it. Do not
  change it back to httpx.

## 4. Git workflow
1. `git checkout main && git pull`
2. `git checkout -b feature/<short-name>` (new, never-used name)
3. change → `pytest` → `git add <files>` → `git commit -m "..."`
4. user pushes and opens the PR, merges, deletes the branch.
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
| Features | `python scripts/build_features.py` | `data/processed/features_r{res}.parquet` |
| Regression | `python scripts/train_model.py` | `predictions.parquet`, `cv_report.csv`, `models/` |
| Classifier | `python scripts/train_classifier.py` (after train_model) | updates `predictions.parquet` |
| SHAP reasons | `python scripts/explain_zones.py` | `reasons.parquet` |
| OSM special land use (needs `data/raw/osm/turkey-latest.osm.pbf`) | `python scripts/build_landuse.py` (~3 min) | `osm_landuse_areas.parquet`, `landuse_r{res}.parquet` |
| OSM infrastructure (after build_landuse) | `python scripts/build_osm_features.py` (~6 min, cached) | `osm_points_*.parquet`, `osm_features_r{res}.parquet` → re-run build_features |
| DEM download (once) | `python scripts/download_dem.py` | `data/raw/dem/*.tif` (118 tiles) |
| Terrain | `python scripts/build_terrain.py` (~1.5 min) | `terrain_r{res}.parquet` → re-run build_features |
| Forward validation | `download_ookla.py --year 2026 --quarter 1..3` → `combine_ookla.py --year 2026` → `python scripts/validate_forward.py` | `validation_forward_2026*.csv` (read by the web panel) |
| Earlier years (once, for `prior_*` features, before build_features) | `download_ookla.py --year 2024 --quarter 1..4`, `--year 2023 --quarter 2..4` → `combine_ookla.py --year 2024` / `2023` | `ookla_fixed_{2023,2024}_r8.parquet` |
| Signal ablation (optional) | `python scripts/compare_signals.py` (~5 min) | `signal_ablation.csv` |
| Province check vs BTK / TÜİK | `python scripts/validate_provinces.py` (TÜİK part only if `data/reference/tuik_province_2025.csv` exists) | `validation_provinces.csv`, `validation_provinces_corr.csv` |
| Feature ablation (optional) | `python scripts/compare_features.py` (~10 min) | `feature_ablation.csv` |
| Expansion zones | `python scripts/select_sites.py [--n 50]` | `sites.parquet`, `sites.csv` |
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
- Hex status values: `served`, `underserved` (measured), `unmeasured` (inhabited, < 5 tests),
  `uninhabited`.
- Expansion-zone demand = population × risk (1 measured-underserved, 0 measured-served,
  P(slow) unmeasured). "Risk-weighted people" is a ranking score, not a head count.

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

| | Res 7 | Res 8 | Res 8 + OSM | + terrain (rejected) | **+ own/prior tests (current)** |
|---|---|---|---|---|---|
| Training hexes (≥ 5 tests) | 12,952 | 28,254 | 28,254 | 28,254 | 28,254 |
| Regression R² (log speed) spatial / random | 0.307 / 0.374 | 0.292 / 0.412 | 0.319 / 0.422 | 0.331 / 0.428 | **0.635 / 0.647** (inflated, see below) |
| Regression R², lowest-density 25% | −0.004 | 0.074 | 0.108 | 0.126 | **0.491** |
| Classifier ROC-AUC | 0.743 | 0.781 | 0.798 | 0.803 | **0.902** |
| Classifier PR-AUC (baseline = share slow) | 0.169 (0.077) | 0.153 (0.057) | 0.159 (0.057) | 0.165 | **0.385** (0.061) |
| Classifier rural ROC-AUC | 0.592 | 0.603 | 0.638 | 0.642 | **0.824** |
| **Forward test 2026** ROC-AUC / PR-AUC | – | 0.679 / 0.198 | 0.693 / 0.209 | 0.686 / 0.204 | **0.760 / 0.277** |
| **Forward test 2026 R²** (log speed, 95% bootstrap CI) | – | – | – | – | **0.175 [0.146, 0.204]** |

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

**Forward regression (`validate_forward.py` → `validation_forward_2026_regression.csv`, same
5,666 hexes, paired bootstrap 1,000):** model R² 0.175 [0.146, 0.204], MAE 0.73 log, median abs.
error 13.5 Mb/s, median ratio error 1.72×. Baselines: training median (47.4 Mb/s) R² −0.076,
median abs. error 29.8 Mb/s; prior-year speed only (median where missing) R² −0.469 – it is
biased low by 0.75 log (mean of log1p over 2023–24 tests vs log1p of the 2026 mean + speed growth),
corr with 2026 only 0.36. With own/prior tests (4,550 hexes) model R² 0.203 [0.168, 0.237];
without (1,116) 0.027 [−0.024, 0.070] → for hexes with no measurement at all the speed regression
is no better than a constant. Forward R² is far below the inflated spatial-CV 0.635.
Not computed for the older models (–).

**Forward validation (`validate_forward.py`, the most honest test):** model trained on 2025;
test = 5,666 hexes unmeasured in 2025 (< 5 tests) with ≥ 5 fixed tests in 2026 Q1–Q3 (1.94 M
people), 10.2% slow (vs 5.7% in training). Current model ROC-AUC 0.760, PR-AUC 0.277 (random
0.102); baselines: distance to city 0.594 / 0.125, fewer people 0.622 / 0.141. Slow share in 2026
by 2025 risk band: high 36.1%, medium 21.8%, low 7.0% (high = 5.1× low; OSM model: 26.0 / 19.9 /
8.1%, 3.2×). 61% of the test set had 1–4 tests in 2025 (vs 7% of all unmeasured hexes), so the
set over-represents the group where the new features help most. **The score is not
calibrated** (high band mean score 0.90 vs 36% real) → panel says "Risk score (relative, 0–1)"
and shows the band's real share (from `validation_forward_2026_bands.csv`). Bootstrap (1,000,
paired): OSM vs before ROC +0.014 [−0.000, +0.028]; terrain vs OSM −0.008 [−0.018, +0.004].
Test set is skewed to the west coast (İzmir, Antalya, Muğla, Aydın) and to the low band.
Ookla 2026 Q1–Q3 download: < 2 min (S3); Q4 not published yet (Dec 2026).

- Terrain (Dec 2026, Copernicus DEM GLO-90, `download_dem.py` 118 tiles / 464 MB / < 1 min from
  AWS, `build_terrain.py`): slope + ruggedness gave a small spatial-CV gain but the forward test
  leaned negative → **user decision: not in the model** (features still built; re-test with
  2026 Q4). Finding worth keeping: slowness is **U-shaped** in slope – flat plains (< 1°) 6.8%
  slow, gentle slopes 3.8%, steep (> 11°) 9.7%; not a Şanlıurfa artefact. `elev_mean_m` was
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
  341,106 / 17.27 M; uninhabited (< 1 person) 610,012 / 0.08 M. 291 hexes with ≥ 5 tests have
  < 1 person and count as uninhabited.
- Risk bands (unmeasured, own/prior model): high 34,111 hexes / 0.70 M people (mean P 0.89);
  medium 68,221 / 2.00 M (0.67); low 238,774 / 14.58 M (0.21). (OSM model: 0.66 / 1.83 / 14.78 M.)
- Reasons: the four population features **and `road_km_k1`** (corr 0.90 with population_k1) are
  merged into one `settlement_group` reason: "Settlement size: X people in the hex, Y with its 6
  neighbours; Z km of road nearby" (summed SHAP). It is reason 1 for 99.8% of explained hexes
  (SHAP baseline = mostly urban training hexes); reasons 2–3 carry the information
  (reason 2: dist_city_km 45%, dist_major_road_km 21%, province rates, operator distances).
  Do not call it "sparsely populated": the neighbourhood is often not sparse, the hex itself is small.
  Known oddity: short dist_city_km (e.g. 0.9 km) sometimes appears as a risk reason;
  OpenCelliD gaps can give very large operator distances (e.g. 94 km).
- 50 zones cover 15.2% of risk-weighted people (own/prior model + land-use correction; OSM model
  16.9%). Provinces: Şanlıurfa 15, Samsun 5, Ordu 5, Trabzon 4, Hatay/Mersin/Rize 3,
  Antalya/Diyarbakır 2, others 1. Reasons now: reason 1 for explained unmeasured hexes is the
  earlier measurement for 20% (else settlement); reason 2 dist_city_km 36%, settlement 21%,
  minor/major road 12/9%, own few tests 6%.
  Plausible but not externally validated;
  Antalya #2 is driven by 31 measured underserved hexes – worth a look.
- Leftovers from the res-8 experiment: `cv_report_r8.csv`, `cv_report_classifier_r8.csv`,
  `models/lgbm_fixed_r8.txt`, `models/lgbm_fixed_slow_r8.txt` are byte-identical to the main
  outputs; `predictions_r8.parquet` differs (older, stale). Main outputs have no suffix now that
  res 8 is the config resolution (`features_r8.parquet` is the main feature table, keep it).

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
- **Colours (validated with the dataviz skill's validate_palette.js in headless Edge – no Node
  on this machine – against basemap land #fafaf8):** served `#c8c8c4` (receding neutral),
  measured underserved `#dc3c3d` (status red), unmeasured risk bands one blue ordinal ramp
  low `#6aabf1` / medium `#257de0` / high `#0f4a96`; coarse view blue sequential
  `#cce3fd → #0e3d7e`; zones and selection = ink `#191919` outline with white halo. Rejected:
  orange zone outline (too close to the red, ΔE 12) and violet (merges with blue under CVD),
  served grey `#b4b4b4` (too close to low-risk blue).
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
- Visual check without a GUI: headless Edge `--screenshot --virtual-time-budget=60000`.

**Next (rough priority):**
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
