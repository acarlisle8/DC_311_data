# Technology Stack

**Analysis Date:** 2026-05-30

## Languages

**Primary:**
- Python 3.10 — all pipeline scripts, models, analysis, and tests (`configs/rats_env.yml`)

**Secondary:**
- Not applicable — no TypeScript, R, or other runtime languages in the repo

## Runtime

**Environment:**
- Conda environment `rats` (Python 3.10)
- Channels: `conda-forge`, `defaults`

**Package Manager:**
- Conda (environment defined in `configs/rats_env.yml`)
- Lockfile: not present (no `environment.lock` or pinned `conda-lock`)

## Frameworks

**Core (scientific / geospatial):**
- pandas — tabular data throughout ingest, process, and model prep
- geopandas — spatial joins, GeoDataFrame I/O, CRS transforms (`EPSG:4326` / `EPSG:3857`)
- numpy / scipy — numerics; `scipy.spatial.cKDTree` for nearest-neighbour distances in `src/process/build_panel.py` and join scripts
- scikit-learn — `StandardScaler` for predictor standardization in panel and model scripts
- shapely, fiona, gdal, rtree — GeoPandas stack dependencies (conda-forge)

**Bayesian modeling:**
- PyMC — hierarchical count models (`src/models/improved_bayesian_hierarchical_model.py`)
- PyTensor — computational backend (explicit `pt.config.cxx = "g++"` in the improved model)
- ArviZ — `InferenceData` traces; NetCDF export/load (`*.nc` in `outputs/`)

**Spatial statistics (planned / reference):**
- libpysal — listed in `configs/rats_env.yml` for Wave 3 CAR weights; imported in `src/models/bayesian_hierarchical_model_dependencies.py` (reference stack, not the active fit path)

**Notebooks & visualization:**
- Jupyter — exploratory work in `notebooks/`
- matplotlib — plots in `analysis/` and dependency reference module
- seaborn — used in `analysis/analyze_improved_model.py` and `analysis/analyze_bayesian_model_results.py` (not explicitly pinned in `rats_env.yml`; typically installed transitively or via conda)

**Declared but lightly used:**
- dask-geopandas — in `configs/rats_env.yml`; no imports detected under `src/` (reserved for large geospatial workloads)

## Key Dependencies

**Critical (pipeline):**
- `requests` — ArcGIS REST and Census API HTTP (`src/ingest/dc_open_data.py`)
- geopandas + scipy — panel construction and spatial assignment (`src/process/build_panel.py`)
- pymc + arviz — model fitting and posterior storage (`src/models/improved_bayesian_hierarchical_model.py`)

**Reference / optional (not all in `rats_env.yml`):**
- plotly, folium, pyproj, esda — demonstrated in `src/models/bayesian_hierarchical_model_dependencies.py` as the “full stack” for spatial diagnostics and maps; install manually if running that module’s self-checks

**Infrastructure:**
- None — no Docker, Kubernetes, or cloud SDK in repo

## Configuration

**Environment:**
- Conda: `conda env create -f configs/rats_env.yml` then `conda activate rats`
- Optional env var: `CENSUS_API_KEY` — ACS poverty/education in `build_panel.py` / `load_census_acs()` (documented in `README.md`; `.env` patterns gitignored)
- Repo-root paths: `src/paths.py` defines `DATA_DIR`, `RAW_DIR`, `INTERIM_DIR`, `PROCESSED_DIR`, `OUTPUTS_DIR` and creates directories on import

**Build:**
- No `pyproject.toml`, `setup.py`, or `requirements.txt`
- No Makefile or task runner
- Scripts are invoked directly: `python src/<layer>/<script>.py`

## Platform Requirements

**Development:**
- macOS/Linux recommended (model script sets `cores=1` to avoid multiprocessing issues; Windows guarded with `multiprocessing.freeze_support()` in `improved_bayesian_hierarchical_model.py`)
- GDAL/Fiona/RTree system libs via conda-forge
- C++ compiler (`g++`) for PyTensor C++ backend when fitting PyMC models
- Network access for first-run DC Open Data / Census API downloads (cached under `data/raw/`)

**Production:**
- Not applicable — offline research / batch pipeline; no deployed service artifact in repo

---

*Stack analysis: 2026-05-30*
