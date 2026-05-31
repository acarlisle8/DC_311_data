# External Integrations

**Analysis Date:** 2026-05-30

## APIs & External Services

**DC Open Data (ArcGIS REST) — primary data plane:**
- Base host: `https://maps2.dcgis.dc.gov/dcgis/rest/services`
- Client: `requests` session in `src/ingest/dc_open_data.py` (`_get_json`, `_query_features`, paginated `query` endpoint)
- Auth: none (public REST)
- Datasets (Feature/Map Server layers):
  - 311 City Service Requests — yearly layers under `DCGIS_DATA/ServiceRequests/FeatureServer` (`SR_YEAR_LAYER`, rodent filter `RODENT_WHERE`)
  - Vacant & blighted buildings, trash collection points, parks, census tracts 2020, street trees, tree canopy parcels
  - DCRA building permits — yearly layers under `FEEDS/DCRA/FeatureServer` (`PERMIT_YEAR_LAYER`, `NEW_CONSTRUCTION_WHERE`)
  - Public Housing Areas — `MapServer/15` (optional; upstream 404; graceful skip)
- Built Environment Indicators — separate ArcGIS Online host: `https://services.arcgis.com/neT9SoYxizqTHZPH/arcgis/rest/services/Built_Environment_Indicators/FeatureServer/0`
- Legacy Socrata (`opendata.dc.gov/resource/...`) — **not used**; retired (redirects to ArcGIS Hub legacy)

**US Census Bureau API — optional socioeconomics:**
- ACS 5-year: `https://api.census.gov/data/{year}/acs/acs5`
- Functions: `load_census_acs()`, `_fetch_census_acs()` in `src/ingest/dc_open_data.py`
- Auth: `CENSUS_API_KEY` environment variable or `--census-key` / `api_key=` argument (free signup)
- Decennial tract population: keyless via cached 2020 tract layer (`load_tract_population()`)

**Connectivity check:**
- `python src/ingest/dc_open_data.py` runs `_selftest()` against required endpoints

## Data Storage

**Databases:**
- None — no SQL/NoSQL client or ORM

**File Storage:**
- Local filesystem under repo `data/` and `outputs/` (`src/paths.py`)
  - `data/raw/` — CSV (tabular) and GeoJSON (spatial) cache from API loaders
  - `data/interim/` — panels, per-year cleaned complaints, model intermediates
  - `data/processed/` — enhanced joins (e.g. `enhanced_model_data.csv` from `join_datasets_for_model.py`)
  - `outputs/` — ArviZ NetCDF traces (`improved_bayesian_model_trace.nc`), analysis exports
- Git: data contents and `*.nc` gitignored (`.gitignore`); directory skeleton kept via `.gitkeep`

**Caching:**
- Application-level file cache in `_cached_table()` / `_cached_geo()` (`src/ingest/dc_open_data.py`)
- `refresh=True` forces re-download; API failure falls back to existing cache when present

## Authentication & Identity

**Auth Provider:**
- Not applicable — no user accounts or app auth
- API keys: optional `CENSUS_API_KEY` only (see above)

## Monitoring & Observability

**Error Tracking:**
- None — no Sentry, Datadog, or similar

**Logs:**
- `print()`-based progress and diagnostics in scripts
- `logging` imported in `bayesian_hierarchical_model_dependencies.py` (reference module only)

## CI/CD & Deployment

**Hosting:**
- Not configured — no deployment target in repo

**CI Pipeline:**
- Not detected — no `.github/workflows`, GitLab CI, or pre-commit config

## Environment Configuration

**Required env vars:**
- None strictly required for core pipeline (DC ArcGIS + decennial population work keylessly)
- `CENSUS_API_KEY` — optional; enables ACS `poverty_rate` and `pct_bachelors_plus` on tract panel

**Secrets location:**
- `.env` / `*.env` patterns listed in `.gitignore` (existence only; do not commit values)
- Pass keys via shell export or CLI flags (`build_panel.py --census-key`)

**Other runtime config:**
- PyTensor: `pt.config.cxx = "g++"` in improved model script

## Webhooks & Callbacks

**Incoming:**
- None

**Outgoing:**
- None — batch HTTP GET only (ArcGIS query, Census ACS JSON)

---

*Integration audit: 2026-05-30*
