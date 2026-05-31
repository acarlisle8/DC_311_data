# DC 311 Rodent Complaints — Bayesian Hierarchical Modeling

Estimating spatial and temporal patterns of rat activity across Washington, DC
by combining 311 service requests with built-environment, demographic, and
geospatial datasets, then fitting hierarchical Bayesian models with PyMC.

The 311 complaint stream is treated as an *activity index* (not an absolute
census) — see `docs/rat_population_research_notes.md` for background on why
this framing is standard in urban rodent ecology.

## Project Structure

```
DC_311_data/
├── data/
│   ├── raw/          # 311 yearly CSVs, raw DC Open Data downloads (gitignored)
│   ├── interim/      # intermediate processed files (gitignored)
│   └── processed/    # final model-ready datasets (gitignored)
├── src/
│   ├── paths.py      # repo-root-relative data/output locations
│   ├── ingest/       # data fetching from the DC Open Data API
│   │   ├── dc_open_data.py            # shared ArcGIS REST client + dataset loaders
│   │   └── fetch_dc_building_permits.py
│   ├── process/      # cleaning, joining, feature engineering
│   │   ├── build_panel.py               # current: unit×quarter panel with true zeros
│   │   ├── join_datasets.py
│   │   ├── join_datasets_zip_based.py
│   │   ├── join_datasets_for_model.py
│   │   ├── process_yearly_rodent_data.py   # deprecated (see build_panel.py)
│   │   └── recreate_agged_with_coords.py   # deprecated (see build_panel.py)
│   └── models/       # Bayesian model definitions and fitting
│       ├── bayesian_hierarchical_model_dependencies.py
│       └── improved_bayesian_hierarchical_model.py
├── notebooks/        # exploratory Jupyter notebooks
├── analysis/         # post-fit analysis (convergence, posteriors, plots)
├── tests/            # test scripts
├── configs/          # legacy conda env (rats_env.yml); prefer uv + pyproject.toml
├── pyproject.toml    # Python dependencies (uv / pip)
├── uv.lock           # locked dependency versions for reproducible installs
├── .python-version   # Python 3.10 (used by uv)
├── outputs/          # plots, summaries, CSVs written by analysis (gitignored)
└── docs/             # design notes & research background
```

## Pipeline

The end-to-end flow runs in four stages:

1. **Ingest** (`src/ingest/`) — pull raw external data **live from the DC Open
   Data ArcGIS REST API**; nothing has to be downloaded by hand anymore.
   `dc_open_data.py` is the shared client: it knows the ArcGIS Feature/Map
   Service endpoint for every dataset the project uses (yearly 311 service
   requests, vacant buildings, trash collection points, parks, census tracts,
   street trees, tree canopy, built-environment indicators, building permits),
   paginates the `query` API, and returns ready-to-use `pandas`/`geopandas`
   frames. `fetch_dc_building_permits.py` is a thin wrapper for new-construction
   permits since 2019.

   > DC retired the old Socrata-style endpoints (`opendata.dc.gov/resource/<id>.json`);
   > they now redirect to `hub.arcgis.com/legacy` and serve no data. Everything
   > here uses the current ArcGIS services on `maps2.dcgis.dc.gov`.

   Each loader **caches** its download under `data/raw/` (tabular data as CSV,
   geospatial as GeoJSON) on first use. Later runs read the cache instead of the
   network, and if the API is unavailable but a cache exists, the loader falls
   back to it — so "just download the files" is built in. Pass `refresh=True`
   to force a re-download.

2. **Process** (`src/process/`) — clean and join.
   - **`build_panel.py`** *(current)* builds the complete **spatial-unit × quarter
     panel with true zeros** — the model-ready table. Canonical unit is the
     **census tract** (`--unit tract`, default; `--unit zip` is supported for
     continuity). It fixes the issues catalogued in
     `docs/research_integration_roadmap.md`: it materializes zero-count cells that
     the old aggregation silently dropped (B2), measures covariate distances from
     fixed tract centroids rather than complaint locations (B7), and sources
     socioeconomics from Census data rather than a hardcoded ZIP table (B5).
     Output: `data/interim/rat_activity_panel_{tract,zip}.csv`.
   - `join_datasets*.py` join additional DC Open Data layers (built environment,
     street trees, etc.) onto the panel.
   - *Deprecated (kept for reference):* `process_yearly_rodent_data.py` and
     `recreate_agged_with_coords.py` — the legacy ZIP aggregation that dropped
     zeros and used the hardcoded poverty table. Superseded by `build_panel.py`.

3. **Model** (`src/models/`) — Bayesian hierarchical models in PyMC.
   `improved_bayesian_hierarchical_model.py` is the current model (hierarchical
   structure over ZIP × quarter); `bayesian_hierarchical_model_dependencies.py`
   documents the full dependency stack. *Note:* this model still reads the legacy
   aggregated file; **Wave 2** rewires it to consume `build_panel.py`'s tract
   panel and adds the population exposure offset (see the roadmap).

4. **Analyze** (`analysis/`) — convergence diagnostics, posterior summaries,
   and plots from the saved `arviz` trace files.

## Environment Setup

The project targets **Python 3.10** with the PyMC + GeoPandas stack. Use **[uv](https://docs.astral.sh/uv/)** (recommended) or conda.

### uv (recommended)

```bash
# Install uv: https://docs.astral.sh/uv/getting-started/installation/
cd DC_311_data

uv sync                    # create .venv and install locked deps (+ dev tools)
uv run pytest              # run tests in the project environment
uv run python src/process/build_panel.py
```

`uv sync` reads `pyproject.toml` and `uv.lock` for reproducible installs. The repo-root `.env` file (gitignored) is loaded automatically by `build_panel.py` for `CENSUS_API_KEY`.

**Run scripts with the project env** (pick one):

```bash
# Option A — no activation needed (recommended)
uv run python src/process/build_panel.py

# Option B — activate the venv for this shell session
source .venv/bin/activate    # note: source, not ./.venv/bin/activate
python src/process/build_panel.py
deactivate                 # when done
```

Plain `python ...` uses whatever is on your PATH (e.g. conda `base`), which does **not** have this project's packages unless you activated `.venv` first.

Add a dependency and refresh the lockfile:

```bash
uv add some-package
# or for dev-only: uv add --group dev some-package
```

### conda (legacy)

`configs/rats_env.yml` mirrors the same stack for conda users:

```bash
conda env create -f configs/rats_env.yml
conda activate rats
```

## Running the Pipeline

Scripts resolve their data/output locations relative to the repo root
(`src/paths.py`), so they work from any working directory.

```bash
# 0. (optional) Check that every DC Open Data endpoint is reachable
uv run python src/ingest/dc_open_data.py

# 1. Ingest (optional — building permits; other sources are fetched on demand)
uv run python src/ingest/fetch_dc_building_permits.py

# 2. Process — build the model-ready unit x quarter panel (true zeros)
uv run python src/process/build_panel.py                 # tract panel (recommended)
# uv run python src/process/build_panel.py --unit zip     # legacy ZIP resolution

# 3. Fit the Wave 2 observation-process model (latent activity + exposure offset)
uv run python src/models/improved_bayesian_hierarchical_model.py
# uv run python src/models/improved_bayesian_hierarchical_model.py --fast   # smoke test

# 4. Analyze the fit (convergence, activity index, hotspot rank shifts)
uv run python analysis/analyze_improved_model.py
```

Source data is pulled from the DC Open Data API and cached under `data/`
automatically — there are no longer any hardcoded `datasets/...` or
`311_City_Service_Requests_in_<YEAR>.csv` paths to set up. The first run
downloads (and caches) what it needs; later runs reuse the cache.

**Census socioeconomics.** Per-tract **population and density** come keylessly from
the cached 2020 decennial layer (`load_tract_population`). Year-varying **poverty
and education** come from ACS (`load_census_acs`) and require a free
[Census API key](https://api.census.gov/data/key_signup.html) via `CENSUS_API_KEY`
in repo-root `.env` (loaded automatically by `build_panel.py`), an environment
export, or `--census-key`; without a key, the panel still builds and those two
columns are left empty.

> **Active work — research integration.** The model is being upgraded to match the
> urban-rodent literature (treat 311 as a biased *observation* of latent abundance,
> real spatial CAR, recommended covariates, a demographic module). The plan, a
> research→code gap analysis, and a critical audit of the current model's
> assumptions live in **`docs/research_integration_roadmap.md`**. Wave 1 (panel) and
> Wave 2 (observation-process model) are done; Waves 3–5 follow.

> One source layer, **Public Housing Areas**, has been retired from DC's live
> API and currently returns 404. The pipeline degrades gracefully: the
> public-housing distance feature is skipped, exactly as it would be for a
> missing file. The loader targets the canonical endpoint so it resumes
> automatically if DC restores the layer.

## Data

All data files are gitignored. The expected layout under `data/`:

- `data/raw/` — local cache of DC Open Data API downloads (311 CSVs, GeoJSON layers),
  written automatically by `src/ingest/dc_open_data.py`
- `data/interim/` — per-year cleaned complaint files, intermediate joins
- `data/processed/` — final model-ready aggregated tables

Model traces and analysis CSVs are written to `outputs/`.

## Background

See `docs/bayesian_hierarchical_model_steps.md` for the model design,
`docs/rat_population_research_notes.md` for the literature review on urban
rat population estimation methods, and
**`docs/research_integration_roadmap.md`** for the staged plan that maps that
research onto this codebase — including a critical audit of assumptions in the
current model and the wave-by-wave integration plan.
