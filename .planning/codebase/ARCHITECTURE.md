# Architecture

**Analysis Date:** 2026-05-30

## Pattern Overview

**Overall:** Layered offline data pipeline (ingest → process → model → analyze) with script-style entry points and a shared path module

**Key Characteristics:**
- No web server or job queue — each stage is a runnable Python script
- Single shared ingest client (`src/ingest/dc_open_data.py`) centralizes external APIs and file caching
- Repo-root-relative paths via `src/paths.py` so scripts run from any working directory
- Active migration: Wave 1 panel (`build_panel.py`) is canonical; legacy ZIP aggregation and misnamed `estimated_rat_population.csv` still feed the current PyMC model until Wave 2 (`docs/research_integration_roadmap.md`)

## Layers

**Ingest:**
- Purpose: Fetch and cache DC Open Data and optional Census ACS; expose typed loaders
- Location: `src/ingest/`
- Contains: `dc_open_data.py` (ArcGIS REST + cache), `fetch_dc_building_permits.py` (permits CLI)
- Depends on: `requests`, `pandas`, `geopandas` (lazy for geo), `src.paths.RAW_DIR`
- Used by: All `src/process/*` scripts that need source layers; `tests/test_census_tract_assignment.py`

**Process:**
- Purpose: Clean complaints, assign spatial units, build full unit×quarter panels, join covariates
- Location: `src/process/`
- Contains: `build_panel.py` (current), `join_datasets.py`, `join_datasets_zip_based.py`, `join_datasets_for_model.py`; deprecated `process_yearly_rodent_data.py`, `recreate_agged_with_coords.py`
- Depends on: ingest loaders, `scipy`, `sklearn`, `geopandas`
- Used by: Model layer (indirectly via interim CSVs); analysis reads model outputs

**Model:**
- Purpose: Fit hierarchical Bayesian count models with PyMC; write traces and enriched interim CSVs
- Location: `src/models/`
- Contains: `improved_bayesian_hierarchical_model.py` (active fitter), `bayesian_hierarchical_model_dependencies.py` (reference / dependency inventory)
- Depends on: `pymc`, `arviz`, `pytensor`, interim tables under `INTERIM_DIR`
- Used by: `analysis/analyze_improved_model.py`, `analysis/analyze_bayesian_model_results.py`

**Analyze:**
- Purpose: Convergence diagnostics, posterior summaries, plots
- Location: `analysis/`
- Contains: `analyze_improved_model.py`, `analyze_bayesian_model_results.py`
- Depends on: `arviz`, `matplotlib`, `seaborn`, `outputs/*.nc` and interim CSVs
- Used by: Human researcher / notebooks

**Cross-cutting:**
- `src/paths.py` — directory constants and `ensure_dirs()` on import
- `docs/` — model design, literature, integration roadmap (informs architecture evolution)

## Data Flow

**Canonical panel path (Wave 1 — current process target):**

1. `load_rodent_complaints(year)` pulls rodent-filtered 311 rows per year → cache `data/raw/311_rodent_complaints_in_<year>.csv`
2. `build_panel.build_panel(unit="tract")` geocodes/filters complaints, spatial-joins to census tracts, builds complete tract×quarter grid with zero-filled `complaint_count`
3. Covariates: tract-centroid distances to vacant buildings and trash points (`cKDTree`); `load_tract_population()` for exposure; optional `load_census_acs()` for poverty/education
4. Output: `data/interim/rat_activity_panel_tract.csv` (or `_zip.csv` for legacy resolution)

**Legacy model path (still wired in production scripts):**

1. Model reads `data/interim/estimated_rat_population.csv` (legacy naming; activity index not rat census)
2. `improved_bayesian_hierarchical_model.py` drops simulation columns, standardizes predictors, fits ZIP×quarter hierarchical model with simplified spatial weights
3. Writes `outputs/improved_bayesian_model_trace.nc` and `data/interim/improved_model_data.csv`
4. `join_datasets*.py` may enrich `improved_model_data.csv` → `data/processed/enhanced_model_data.csv`
5. `analysis/analyze_improved_model.py` loads trace + `improved_model_data.csv` for diagnostics

**Optional ingest side path:**

- `fetch_dc_building_permits.py` → combined `data/raw/dc_building_permits_new_construction_2019plus.csv` (not yet on main model critical path)

```mermaid
flowchart LR
  subgraph ingest [Ingest]
    API[DC ArcGIS REST]
    Cache[data/raw]
    API --> Cache
  end
  subgraph process [Process]
    Panel[build_panel.py]
    Join[join_datasets*.py]
    Cache --> Panel
    Panel --> Interim[data/interim]
    Interim --> Join
  end
  subgraph model [Model]
    PyMC[improved_bayesian_hierarchical_model.py]
    Interim --> PyMC
    PyMC --> OutNC[outputs/*.nc]
    PyMC --> ModelCSV[improved_model_data.csv]
  end
  subgraph analyze [Analyze]
    Az[analyze_improved_model.py]
    OutNC --> Az
    ModelCSV --> Az
  end
```

**State Management:**
- No application state server — state is files on disk (CSVs, GeoJSON, NetCDF)
- Categorical indices (`unit_index`, `quarter_index`, etc.) computed at model prep time from interim tables
- Spatial weights for the improved model are synthesized in-memory (`create_simple_spatial_weights`), not persisted Queen/Rook matrices yet

## Key Abstractions

**Dataset loaders (`load_*`):**
- Purpose: Stable names for external layers with caching semantics
- Examples: `src/ingest/dc_open_data.py` — `load_rodent_complaints`, `load_census_tracts`, `load_census_acs`, `load_building_permits`
- Pattern: `_cached_table` / `_cached_geo` wrapper around `fetch_table` / `fetch_geodataframe`

**Spatial unit × time panel:**
- Purpose: Model-ready rectangular panel with explicit zeros
- Examples: `src/process/build_panel.py` — `_complete_grid_counts`, `build_panel()`
- Pattern: `MultiIndex` full grid → `reindex(..., fill_value=0)` for counts

**Repo path resolution:**
- Purpose: Decouple scripts from cwd
- Examples: `src/paths.py` — `REPO_ROOT`, `INTERIM_DIR`, `OUTPUTS_DIR`
- Pattern: `Path(__file__).resolve().parents[N]` + `sys.path.insert` in script `__main__` blocks

## Entry Points

**Ingest / health check:**
- Location: `src/ingest/dc_open_data.py` (`__main__` → `_selftest()`)
- Triggers: Manual `python src/ingest/dc_open_data.py`
- Responsibilities: Verify ArcGIS endpoint reachability and record counts

**Panel build:**
- Location: `src/process/build_panel.py` (`__main__` → `build_panel()`)
- Triggers: CLI `--unit`, `--refresh`, `--census-key`
- Responsibilities: Produce `rat_activity_panel_{tract,zip}.csv`

**Model fit:**
- Location: `src/models/improved_bayesian_hierarchical_model.py`
- Triggers: Direct execution after interim data exists
- Responsibilities: MCMC sampling, save trace and `improved_model_data.csv`

**Post-fit analysis:**
- Location: `analysis/analyze_improved_model.py`
- Triggers: After model completes
- Responsibilities: R-hat, ESS, plots

**Exploratory:**
- Location: `notebooks/rodent_service_requests.ipynb`, `notebooks/rodent_population_nb.ipynb`
- Triggers: Jupyter
- Responsibilities: EDA outside the hardened pipeline

## Error Handling

**Strategy:** Fail loud on missing required data; degrade on optional layers

**Patterns:**
- ArcGIS fetch: retries with backoff in `_get_json()`; cache fallback in `_cached_table` / `_cached_geo` on network failure
- Optional layers (public housing, ACS without key): `try`/`except` or explicit `RuntimeError` with caller fallback — e.g. `build_panel` continues without ACS columns; `join_datasets_for_model.py` prints and skips failed datasets
- Per-year complaint load: skip year on exception in `_load_complaints()`; abort if no years load
- Model: `raise ValueError` if spatial weights shape mismatches `n_zips`

## Cross-Cutting Concerns

**Logging:** Console `print` with tagged prefixes (`[cache]`, `[warn]`, `[skip]`, `[info]`)

**Validation:** Geographic bounds filter on complaints in `build_panel._load_complaints`; coordinate dropna; INSPECTIONFLAG coverage reported then dropped

**Authentication:** Only Census API key for ACS; no auth on DC ArcGIS public services

---

*Architecture analysis: 2026-05-30*
