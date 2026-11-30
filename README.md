# GapMap Türkiye 🇹🇷📶
**An explainable AI planner for broadband expansion in Turkey**

*SIC 20 AI Capstone · Group 1 · Samsung Innovation Campus*
*Team: Yağız Sedat Metin, Burak Evren*

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![SDG 9](https://img.shields.io/badge/UN%20SDG-9.c-FD6925)
![Status](https://img.shields.io/badge/status-in%20development-orange)

![Turkey on an H3 hexagon grid](docs/img/turkey_hex.png)

GapMap Türkiye splits Turkey into hexagons, predicts the broadband speed of every
hexagon (including the many with no speed tests), explains each prediction in plain
language, and recommends where new sites would help the most people. Clicking a zone
on the map opens a one-page **"Why this zone?"** PDF report.

---

## Why – SDG 9, Target 9.c
SDG Target 9.c calls for universal and affordable Internet access. The ITU / UN Tech Envoy
2030 targets set **10 Mb/s** as the minimum for fixed broadband. We use this as our threshold:
a hexagon whose speed is below 10 Mb/s is **underserved**.

Official Turkish statistics (BTK, TÜİK) are published only per province or region. They cannot
show *where inside a province* the gaps are. GapMap works at roughly 5–6 km² resolution.

## Key findings so far
First results from the 2025 data, before any modelling (fixed broadband, H3 resolution 7):

| | Value |
|---|---|
| Hexagons covering Turkey | 139,846 |
| Hexagons with at least one Ookla test (2025, 4 quarters) | 24,523 |
| Hexagons with reliable data (≥ 5 tests) | 12,952 (9.3%) |
| Population in hexagons with reliable data | 74.7 M (87.5%) |
| Population in hexagons with **no or few tests** | **≈ 10.6 M (12.4%)** |
| Population in reliable hexagons below 10 Mb/s | 506 k (0.7%) |
| Hexagons with ≥ 1,000 people but **zero tests** in 2025 | **497** (≈ 791 k people) |

Speed tests are concentrated in cities. The places where data is missing are mostly rural –
exactly where the model has to predict. Population: WorldPop 2025 (total 85.3 M, 99.1% of the
TÜİK 2025 figure). Speed: Speedtest® by Ookla® open data.

## How it works

```mermaid
flowchart LR
    A[Ookla speed tiles] --> G[H3 grid<br/>res 7]
    B[OpenCelliD sites] --> F
    C[WorldPop] --> F
    D[OSM roads] --> F
    E[Copernicus DEM] --> F
    G --> F[Features per hex]
    F --> M[LightGBM<br/>spatial CV]
    M --> S[SHAP reasons]
    M --> P[Priority score]
    P --> O[Greedy max-coverage<br/>site selection, res 6]
    S --> R[PDF report]
    O --> W[Web map<br/>FastAPI + MapLibre/deck.gl]
    R --> W
```

| Step | What | Where in code |
|---|---|---|
| 1. Grid | Turkey → H3 hexagons (res 7 = 139,846 cells for prediction, res 6 = 19,992 cells for siting; geoBoundaries outline) | `src/gapmap/grid.py` |
| 2. Speed data | Ookla tiles → test-weighted mean speed per hex | `src/gapmap/ookla.py` |
| 3. Labels | `underserved` (< 10 Mb/s), `served`, or `unmeasured` (too few tests) | `src/gapmap/labels.py` |
| 4. Features | Distance to nearest site (any / 4G / 5G / per operator), sites within 5 km, population, terrain, roads | `src/gapmap/features.py` |
| 5. Model | LightGBM, validated with **spatial block cross-validation** | `src/gapmap/model.py` |
| 6. Explain | SHAP → top reasons in plain language | `src/gapmap/explain.py` |
| 7. Siting | Greedy maximal-coverage algorithm (≥ 63% of optimum guaranteed) | `src/gapmap/siting.py` |
| 8. App | REST API + interactive hex map + PDF report | `app/`, `src/gapmap/report.py` |

## Repository structure
```
├── app/
│   ├── backend/main.py        # FastAPI: /api/hexes, /api/zones/{h3}, /api/zones/{h3}/report.pdf
│   └── frontend/index.html    # MapLibre + deck.gl H3 map
├── configs/config.yaml        # all parameters (resolutions, 10 Mb/s threshold, model, budget)
├── data/                      # NOT committed – see data/README.md
│   ├── raw/  interim/  processed/  external/
├── docs/
│   ├── deliverables/          # proposal, presentation, literature/data/technology review
│   └── img/
├── notebooks/                 # exploration and training notebooks
├── reports/templates/         # HTML template of the zone report
├── scripts/                   # build_grid, download_ookla, download_opencellid
├── src/gapmap/                # the Python package
└── tests/                     # pytest unit tests
```

## Quick start
```bash
git clone https://github.com/Nexlative/GapMap.git
cd GapMap
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                       # makes `import gapmap` work
pytest                                                 # all tests should pass

# 1) put the Turkey outline at data/external/turkey_adm0.geojson (see data/README.md)
python scripts/build_grid.py                           # -> data/interim/grid_r7.parquet, grid_r6.parquet

# 2) speed data (reads the global file remotely, keeps Turkey only) – one run per quarter, then combine
python scripts/download_ookla.py --type fixed --year 2025 --quarter 4   # repeat for quarters 1-3
python scripts/combine_ookla.py --type fixed --year 2025                # -> ookla_fixed_2025_r7.parquet

# 3) cell sites (free token from opencellid.org; copy .env.example to .env)
python scripts/download_opencellid.py

# 4) population (put the WorldPop GeoTIFF in data/raw/worldpop/, see data/README.md)
python scripts/build_population.py                     # -> population_r7.parquet

# 5) model table: one row per hex with features + fixed/mobile speed targets
python scripts/build_features.py                       # -> data/processed/features_r7.parquet

# 6) run the app (after the training notebook writes data/processed/predictions.parquet)
uvicorn app.backend.main:app --reload                  # open http://127.0.0.1:8000
```
> WeasyPrint (PDF reports) needs the Pango library. On Windows, follow the
> [WeasyPrint install guide](https://doc.courtbouillon.org/weasyprint/stable/first_steps.html).

## Documentation
| Document | What it covers |
|---|---|
| [Literature, data & technology review (PDF)](docs/deliverables/GapMap_Turkiye_Literature_Data_Technology.pdf) | Part 1: literature review (21 studies, synthesis table) · Part 2: data research with BTK / TÜİK analysis · Part 3: technology comparison and choices ([Word version](docs/deliverables/GapMap_Turkiye_Literature_Data_Technology.docx)) |
| [Project proposal](docs/deliverables/SIC20_AI_Capstone_Idea_Proposal.docx) | One-page idea proposal |
| [Proposal presentation](docs/deliverables/SIC20_GapMap_Presentation.pptx) | Slides used to present the idea |

## Data sources
| Dataset | Use | Licence |
|---|---|---|
| [Speedtest® by Ookla® Open Data](https://github.com/teamookla/ookla-open-data) | Speed label (quarterly, ~610 m tiles) | CC BY-NC-SA 4.0 |
| [OpenCelliD](https://opencellid.org) | Cell sites, MCC 286 (Turkcell 01, Vodafone 02, Türk Telekom 03) | CC BY-SA 4.0 |
| [WorldPop](https://www.worldpop.org) | Population per 100 m cell | CC BY 4.0 |
| [OpenStreetMap](https://www.openstreetmap.org) via [Geofabrik](https://download.geofabrik.de/europe/turkey.html) | Roads, settlements, schools | ODbL |
| [Copernicus DEM GLO-30](https://registry.opendata.aws/copernicus-dem/) | Elevation, slope | Copernicus licence |
| [geoBoundaries](https://www.geoboundaries.org) | Country / province outlines | see dataset page |
| [BTK](https://www.btk.gov.tr) and [TÜİK](https://data.tuik.gov.tr) | Validation only (province / region statistics) | public statistics |

Ookla data is **non-commercial** (CC BY-NC-SA). This project is academic and non-commercial.

## Roadmap
- [x] Proposal, presentation, literature / data / technology review (`docs/deliverables/`)
- [x] Repository skeleton, config, H3 grid, Ookla and OpenCelliD loaders, siting algorithm, tests
- [x] H3 grid of Turkey built (139,846 hexes at res 7)
- [x] Ookla fixed 2025 (4 quarters combined), OpenCelliD (MCC 286) and WorldPop population on the grid
- [x] First EDA: 87.5% of the population lives in hexes with reliable speed data; ~10.6 M people (12.4%) in hexes with no or few tests
- [x] Ookla mobile 2025
- [x] Feature table (population, neighbour population, distances to cell sites per radio/operator, sites within 5 km, fixed + mobile speed)
- [ ] Terrain (Copernicus DEM) and road (OSM) features
- [ ] EDA notebook with charts and maps (`notebooks/01_eda.ipynb`)
- [ ] Train LightGBM with spatial CV, compare with XGBoost / Random Forest baselines
- [ ] SHAP reasons and priority score
- [ ] Site recommendations and validation against BTK / TÜİK figures
- [ ] Web app: map, filters, PDF report
- [ ] Final report and demo

## Team
| Name | GitHub | Role |
|---|---|---|
| Yağız Sedat Metin | [@Nexlative](https://github.com/Nexlative) | _to be agreed_ |
| Burak Evren | – | _to be agreed_ |

Programme: Samsung Innovation Campus (SIC) 20 – AI Capstone, Group 1.

## Attribution
Speedtest® by Ookla® Global Fixed and Mobile Network Performance Maps. Ookla trademarks used under
license and reprinted with permission. Map data © OpenStreetMap contributors. Cell data © OpenCelliD.

## License
Code: [MIT](LICENSE). The code licence does not change the licences of the datasets above –
in particular, Ookla data may only be used for non-commercial purposes (CC BY-NC-SA 4.0).
