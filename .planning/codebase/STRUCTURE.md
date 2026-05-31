# Codebase Structure

**Analysis Date:** 2026-05-30

## Directory Layout

```
DC_311_data/
├── configs/              # Conda environment (rats_env.yml)
├── data/
│   ├── raw/              # API download cache (gitignored contents)
│   ├── interim/          # Panels, model prep CSVs (gitignored)
│   └── processed/        # Enhanced model tables (gitignored)
├── src/
│   ├── paths.py          # REPO_ROOT, data/output paths, ensure_dirs()
│   ├── ingest/           # DC Open Data + Census clients
│   ├── process/          # Panel build, joins, legacy aggregators
│   └── models/           # PyMC model definitions
├── analysis/             # Post-fit diagnostics and plots (not under src/)
├── notebooks/            # Jupyter exploration
├── tests/                # Manual/integration-style test scripts
├── docs/                 # Design notes, roadmap, literature
├── outputs/              # Traces, figures (gitignored)
├── .planning/codebase/   # GSD codebase map artifacts
└── README.md             # Pipeline overview and runbook
```

## Directory Purposes

**`configs/`:**
- Purpose: Environment specification
- Contains: `rats_env.yml` (conda package list)
- Key files: `configs/rats_env.yml`

**`data/`:**
- Purpose: All pipeline artifacts; never commit bulk data
- Contains: Cached raw downloads, interim panels, processed joins
- Key files: `data/interim/rat_activity_panel_tract.csv` (Wave 1 output); legacy `estimated_rat_population.csv`, `improved_model_data.csv` (model path)
- Generated: Yes (by ingest/process/model)
- Committed: Only `.gitkeep` placeholders; contents gitignored

**`src/ingest/`:**
- Purpose: External data access and caching
- Contains: `dc_open_data.py`, `fetch_dc_building_permits.py`, empty `__init__.py`
- Key files: `src/ingest/dc_open_data.py`

**`src/process/`:**
- Purpose: Feature engineering and tabular joins
- Contains: `build_panel.py` (canonical), join scripts, deprecated yearly/aggregation scripts
- Key files: `src/process/build_panel.py`, `src/process/join_datasets_for_model.py`

**`src/models/`:**
- Purpose: Bayesian model code
- Contains: Active improved model + dependency reference module
- Key files: `src/models/improved_bayesian_hierarchical_model.py`

**`analysis/`:**
- Purpose: Scripts run after model fit (kept separate from `src/` historically)
- Contains: ArviZ/matplotlib analysis entry points
- Key files: `analysis/analyze_improved_model.py`

**`notebooks/`:**
- Purpose: Interactive exploration
- Contains: `.ipynb` files (checkpoints gitignored)
- Key files: `notebooks/rodent_service_requests.ipynb`, `notebooks/rodent_population_nb.ipynb`

**`tests/`:**
- Purpose: Verification scripts (not pytest suite)
- Contains: `test_census_tract_assignment.py`
- Key files: `tests/test_census_tract_assignment.py`

**`docs/`:**
- Purpose: Human-readable design and migration plan
- Key files: `docs/research_integration_roadmap.md`, `docs/bayesian_hierarchical_model_steps.md`, `docs/rat_population_research_notes.md`

**`outputs/`:**
- Purpose: Model traces and analysis exports
- Generated: Yes
- Committed: No (gitignored except `.gitkeep`)

## Key File Locations

**Entry Points:**
- `src/ingest/dc_open_data.py`: API connectivity self-test and all `load_*` functions
- `src/ingest/fetch_dc_building_permits.py`: Building permit batch download
- `src/process/build_panel.py`: Build tract/ZIP activity panel
- `src/models/improved_bayesian_hierarchical_model.py`: Fit hierarchical model
- `analysis/analyze_improved_model.py`: Convergence and posterior analysis

**Configuration:**
- `configs/rats_env.yml`: Conda dependencies
- `src/paths.py`: Data/output directory layout
- `.gitignore`: Data binaries, env files, traces

**Core Logic:**
- `src/ingest/dc_open_data.py`: ArcGIS query + cache layer registry
- `src/process/build_panel.py`: Zero-filled panel, tract assignment, covariate distances
- `src/models/improved_bayesian_hierarchical_model.py`: PyMC model graph and sampling

**Testing:**
- `tests/test_census_tract_assignment.py`: Spatial join smoke test against live/cached API data

## Naming Conventions

**Files:**
- Snake_case Python modules: `build_panel.py`, `dc_open_data.py`
- Scripts runnable as files: shebang `#!/usr/bin/env python3` on pipeline entry points
- Interim outputs: descriptive snake_case CSV names (`rat_activity_panel_tract.csv`, `improved_model_data.csv`)
- Raw cache: human-readable names matching dataset (`311_rodent_complaints_in_2024.csv`, `Census_Tracts_in_2020.geojson`)

**Directories:**
- Lowercase functional buckets: `ingest`, `process`, `models`
- Data stage folders: `raw`, `interim`, `processed` (mirrors common ML layout)

**Functions:**
- Public loaders: `load_<dataset>()`
- Private helpers: leading underscore (`_cached_table`, `_build_tract_panel`)
- CLI blocks: `if __name__ == "__main__":` with `argparse` where needed (`build_panel.py`)

**Columns / indices:**
- Spatial keys: `GEOID` (tract), `ZIPCODE` (legacy)
- Time: `quarter` as `Period`; model indices `unit_index`, `quarter_index`, `year_index`
- Scaled predictors: `{feature}_scaled`

## Where to Add New Code

**New external dataset:**
- Implementation: add layer URL + `load_*()` in `src/ingest/dc_open_data.py`
- Cache naming: `data/raw/<Descriptive_Name>.{csv|geojson}`
- Wire into panel: `src/process/build_panel.py` or appropriate `join_datasets*.py`
- Self-test: extend `_selftest()` checks list in `dc_open_data.py`

**New processing stage (features / panel columns):**
- Primary code: `src/process/build_panel.py` for tract panel fields; `src/process/join_datasets_for_model.py` for post-model enrichment
- Output: `data/interim/` or `data/processed/` via `INTERIM_DIR` / `PROCESSED_DIR` from `src/paths.py`
- Avoid extending deprecated `process_yearly_rodent_data.py` / `recreate_agged_with_coords.py`

**New model or model revision (Wave 2+):**
- Implementation: new module under `src/models/` or extend `improved_bayesian_hierarchical_model.py`
- Input contract: prefer `rat_activity_panel_tract.csv` per roadmap; update read path off `estimated_rat_population.csv`
- Outputs: `OUTPUTS_DIR` for `.nc` traces; optional interim CSV for downstream joins
- Spatial weights: use `libpysal` Queen/Rook on tract geometries (roadmap Wave 3) instead of in-script diagonal adjacency hack

**New analysis / plots:**
- `analysis/<descriptive_name>.py` — mirror `analyze_improved_model.py` pattern (`sys.path` insert + `src.paths` imports)

**Utilities shared across layers:**
- If used by ingest and process: consider small helpers in `src/ingest/dc_open_data.py` or a future `src/utils/` only when duplication is real (repo currently avoids extra packages)

**Tests:**
- `tests/test_<behavior>.py` — follow `test_census_tract_assignment.py` (repo root on `sys.path`, live/cache data)

## Special Directories

**`data/raw/`, `data/interim/`, `data/processed/`, `outputs/`:**
- Purpose: Pipeline artifacts
- Generated: Yes
- Committed: Structure only (`.gitkeep`); contents ignored

**`.planning/codebase/`:**
- Purpose: GSD-generated codebase intelligence for planners/executors
- Generated: By `/gsd-map-codebase`
- Committed: Typically yes (markdown only)

**`.venv/`:**
- Purpose: Local virtualenv (if used alongside conda)
- Generated: Yes
- Committed: No (gitignored)

**`src/**/__pycache__/`:**
- Generated: Yes
- Committed: No

## Import / Execution Convention

When adding a runnable script under `src/`:

```python
_REPO_ROOT = Path(__file__).resolve().parents[2]  # adjust parents[N] for depth
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from src.paths import INTERIM_DIR, OUTPUTS_DIR
from src.ingest.dc_open_data import load_rodent_complaints
```

Use `parents[1]` for scripts in `analysis/` or `tests/` (one level shallower than `src/process/`).

---

*Structure analysis: 2026-05-30*
