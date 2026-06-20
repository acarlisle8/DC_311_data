# Research → Code Integration Roadmap

**Purpose.** Map the recommendations in [`rat_population_research_notes.md`](rat_population_research_notes.md)
onto this repository's modeling and data pipeline, audit assumptions in the current code that are
likely *wrong* (not merely improvable), and lay out a staged plan to close the gap.

**Status.** This document is the first checkpoint. No code changes are made until it is reviewed.
It supersedes nothing yet; the Waves in §C are proposals.

**Framing the goal honestly.** The research note is emphatic that urban-rat *absolute abundance*
is essentially unmeasurable and that 311 complaints are a **biased observation of human–rat
encounters and reporting propensity**, not of rats (notes §1, §3, §Rec 1). Accordingly, the target
of this work is a defensible **relative activity index with explicit uncertainty and bias
correction** — not a population census. Several current artifacts (`estimated_rat_population.csv`,
`estimated_rats`) imply more than the data can support and are renamed below.

**Out of scope (aspirational in the literature, no supporting data here).** Computer-vision /
thermal-camera detection (notes §6), the Random Encounter Model (§7, explicitly *unvalidated for
rats*), spatial capture–recapture, and index-to-density calibration against trapping/CMR (§Rec 3).
These require field/sensor data the project does not have. We keep the design *compatible* with a
future Integrated Population Model (§9) but do not claim one.

---

## A. Gap analysis: research recommendation → current code

| Research recommendation (notes §) | Current code state | Gap |
|---|---|---|
| Model 311 as an **observation process**, not truth; correct reporting bias (§Rec 1) | Response is raw `complaint_count`; the latent state in the notebook was dropped in the "improved" model | No latent abundance, no exposure offset, no reporting-bias term |
| **Hierarchical state-space backbone**; prefer **zero-inflated Poisson** over NB N-mixture (§Rec 2) | Poisson / NegBin GLM, NB auto-selected by a marginal var/mean test | No detection/observation layer; no ZIP; likelihood chosen by a flawed test |
| **CAR-Poisson** spatial autocorrelation (§5, Walsh 2014) | `pm.CAR` commented out; weights matrix is fake (index-order) | Real spatial structure absent |
| Use **inspection ground-truth** to de-bias complaints (§3, §Rec 1) | `INSPECTIONFLAG` / `INSPECTIONDATE` columns exist in raw 311 but are **null across 2016–2024** (only 2015), and DC publishes **no separate inspection-outcome dataset** (verified 2026-06-14, B12) | No usable second observation stream exists in open data |
| **Sanitation/garbage 311** as a leading indicator (~7-day lag) (§3, Chicago) | Not ingested | Missing covariate |
| **Climate / temperature** signal (§3, *Science Advances* 2025 — DC is the #1 riser) | Not ingested | Missing covariate |
| Covariates: **metro/subway proximity, education, vacant housing, population density** (§5, Walsh) | Only `distance_to_vacant_m` + `poverty_rate` (parks/trees in the enhanced pipeline) | Metro, education, population density missing |
| **Building permits / urbanization** (§9) | `load_building_permits()` exists, output never joined to the model frame | Ingested but unused |
| **Demographic models**: Leslie/Lefkovitch + logistic growth from vital rates (§4, §Rec 6) | Notebook uses ad-hoc extermination percentages only | No demographic / carrying-capacity model |

---

## B. Critical assumptions audit

These are assumptions baked into the current code that are **likely incorrect** and would bias or
invalidate results. Each lists the location, why it is wrong per the research, and the fix.

### B1. Complaints are treated as abundance (no exposure, no bias term)
`src/models/improved_bayesian_hierarchical_model.py:152-185` models `complaint_count` directly.
The note warns this approach risks "doubling down on people's uneven" reporting — the DC team's own
stated worry (§3, §Rec 1). A ZIP with more people/buildings produces more complaints regardless of
rat density; with no human-population **exposure offset**, that variation is mis-attributed to the
ZIP random effect, and socioeconomic reporting differences are absorbed into the "rat" signal.
**Fix:** add a population exposure offset and a reporting-propensity term on socioeconomics; report
a relative activity index (Wave 2).

### B2. True zeros are silently dropped (the single most damaging issue)
`src/process/recreate_agged_with_coords.py:141-149` builds the panel with
`groupby(['WARD','quarter','ZIPCODE']).agg(...)`. This **only emits cells that had ≥1 complaint** —
every ZIP×quarter with zero rodent complaints is absent. The model is therefore fit on a sample
conditioned on "at least one complaint," which biases every coefficient and makes the count
likelihood wrong. It also directly contradicts the research emphasis on **excess zeros /
zero-inflation** as the defining feature of patchy rat data (§5, §Rec 2). **Fix:** materialize the
complete spatial-unit × quarter grid with genuine zero counts before modeling (Wave 1).

### B3. The spatial weights matrix is geographically meaningless, and CAR is off anyway
`src/models/improved_bayesian_hierarchical_model.py:74-86` (`create_simple_spatial_weights`)
connects ZIP *i* to ZIP *i±1* in **categorical-code order** (≈ ZIP string-sort order), which has no
relation to geographic adjacency. And the CAR term is commented out
(`improved_bayesian_hierarchical_model.py:138-140, 157`), so the model claims spatial structure it
does not have. The research's canonical spatial model is **CAR-Poisson on real adjacency** (§5,
Walsh 2014). **Fix:** build real adjacency from geometry and re-enable `pm.CAR` (Wave 3). Note the
existing `create_spatial_weights()` helper (below) is the right tool but must be called on **one row
per spatial unit**, not on the full panel.

### B4. The `1/(1+distance_m)` proximity transform is a dead feature
The notebook model (`notebooks/rodent_population_nb.ipynb`, cell `eea4736e`) uses
`1 / (1 + distance_to_vacant_m)` and `1 / (1 + distance_to_trash_m)`. With distance in **meters**,
`1/(1+d) ≈ 0` for any `d` beyond ~10 m, so the covariate is numerically constant and its effect is
unidentifiable. **Fix:** use the standardized distance features the pipeline already computes
(`*_scaled`); drop the `1/(1+d)` form (Wave 1).

### B5. Poverty is a hardcoded 25-ZIP snapshot with missing → 0
`src/process/process_yearly_rodent_data.py:31-38` hardcodes `poverty_rate` for 25 ZIPs;
`:91-95` fills missing ZIPs with **0** (i.e., asserts "no poverty"), which biases exactly the areas
we most need to characterize, and the values are a single static snapshot applied to all years
2015–2024. **Fix:** ingest Census ACS poverty (and education, population) by **tract × year**
(Wave 1, `load_census_acs`).

### B6. ZIP code as the unit, plus an inverted ZIP→tract assignment
ZIP codes are postal constructs — large, heterogeneous, and few (~25–53 in DC) — while Walsh and the
modern literature work at **census-tract** resolution (§5). Worse, the enhanced pipeline
(`src/process/join_datasets_zip_based.py`) assigns **one census tract per ZIP centroid** and averages
tract-level Built-Environment indicators **up** to ZIP — tracts are *smaller* than ZIPs, so this
discards the very resolution the indicators provide. **Fix:** support census tract as the modeling
unit and stop the centroid→tract downgrade (Wave 1 flag; Wave 4 for tract-level covariates).

### B7. Distance features are averaged over complaint locations (selection on the outcome)
`recreate_agged_with_coords.py:133-148` computes distance-to-vacant/trash **per complaint** and then
takes the **mean per ZIP×quarter**. Because complaints cluster near these features by construction,
the per-cell mean distance is endogenous to the outcome — it partly measures *where complaints
happened*, not the unit's exposure. (The enhanced pipeline instead measures distance from the ZIP
centroid — a different, inconsistent method.) **Fix:** compute covariate distances from **fixed unit
reference points** (tract/ZIP centroids), independent of complaint locations (Wave 1).

### B8. The overdispersion test is marginal, so NegBin is effectively always chosen
`improved_bayesian_hierarchical_model.py:168-185` computes `var/mean` on **raw** counts, before any
covariates or random effects, and switches to NegBin when that exceeds 1.5. Marginal overdispersion
is almost always ≫1 because of heterogeneity the random effects will absorb, so the branch is a
foregone conclusion. The research explicitly prefers **zero-inflated Poisson** and warns that NB
specifications can yield "ecologically unrealistic estimates" (§5, §Rec 2). **Fix:** default to ZIP
and judge the likelihood by **posterior-predictive checks** (zero fraction, dispersion), not a
marginal ratio (Wave 3).

### B9. (Notebook) the latent state is a random walk over arbitrarily-ordered rows
`notebooks/rodent_population_nb.ipynb` (cell `eea4736e`) defines
`GaussianRandomWalk("rat_population_log", shape=len(agged))`. A random walk imposes sequential
dependence between **adjacent rows**, but the rows are ZIP×quarter in arbitrary group order — so the
latent process links unrelated cells. This misspecification (not merely "too many parameters") is a
likely cause of the poor convergence that motivated dropping the latent state. **Fix:** if a latent
abundance state is reintroduced, structure it over **true time within each spatial unit** (an
AR(1)/random walk per unit), not over the flat row index (Wave 2).

### B10. Misleading artifact naming
`improved_bayesian_hierarchical_model.py:30` loads `estimated_rat_population.csv` and immediately
drops `estimated_rats` (and the extermination columns) to model `complaint_count`. The names assert
an abundance estimate that was never produced. **Fix:** rename interim artifacts to reflect a
*relative activity index* (Wave 1).

### B11. Bugs in the "reusable" diagnostic helpers
The helpers in `src/models/bayesian_hierarchical_model_dependencies.py` that the Waves intend to
reuse have their own latent failures: `check_convergence()` (`:207-230`) calls `az.gelman_rubin`,
which **no longer exists** in current ArviZ (folded into `az.rhat`); `posterior_predictive_check()`
(`:232-246`) references `ppc.posterior_predictive['y']` though no model variable is named `y` (the
likelihood nodes are `complaints` / `complaints_observed`) and passes the **deprecated** `samples=`
kwarg to `pm.sample_posterior_predictive`. **Fix:** repair these helpers when first reused (Wave 2/3).

### B12. Caveats to avoid importing *new* wrong assumptions with the new data
- **Inspections are not ground truth — and in this feed they barely exist.** The note reports only
  ~46% of DC abatement inspections actually found burrows, and inspections depend on property
  access (§3). The original plan was to model `INSPECTIONFLAG`/`INSPECTIONDATE` as a **second,
  differently-biased observation**. **Empirical finding (Wave 1):** DC's 311 rodent feed only
  populates `INSPECTIONFLAG` in **2015** (1,765 of 1,779 records; integer 1/0) and a trace of 2019
  — it is *empty for 2016–2024*, and `INSPECTIONDATE` is essentially never populated. One year of
  coverage cannot support a panel-wide second-observation stream, so **Wave 2 drops the inspection
  component**. `build_panel.py` reports this coverage at runtime instead of shipping a silently
  near-empty column.
  **Stronger finding (2026-06-14, verified via API):** the hoped-for "separate rodent
  inspection/abatement dataset" *does not exist in open form*. DC's published
  "Rodent Inspection and Treatment in Last 30 Days" (AGOL item `f289da88487e465ca76ca71ef87db76e`,
  service `DCGIS_APPS/SR_30days_Open/MapServer/40`) is just a **30-day rolling slice of the same 311
  rodent service-request feed** — identical schema, and `INSPECTIONFLAG` / `INSPECTIONDATE` /
  `INSPECTORNAME` are **0% populated even in the live feed** (verified on a 1,751-row window,
  2024-08-16→09-15). Only `SERVICEORDERSTATUS` (Open/Closed) and `RESOLUTIONDATE` are populated — i.e.
  closure/resolution-time, never an inspection *outcome* ("found burrows"). The other published rodent
  layers (`Fiscal_Year_2025_Rodent_Control_SRs`, by-Ward/Zip aggregates, hotspot layers) are FY2025-only
  and also carry no outcomes. So the inspection-result fields are *never published*, not merely
  2015-only. A genuine second observation stream would require a FOIA / direct request to DC DOH's
  Rodent Control Division — there is no open-data path to it.
- **Temperature/seasonality is partly a reporting artifact.** Warm-month increases mix true activity
  with greater outdoor human exposure and reporting (§3). Separate seasonal *reporting* from seasonal
  *abundance*; do not attribute the whole seasonal swing to rats.
- **Building-permit effect sign is ambiguous.** New construction can *raise* activity (disturbance,
  temporary harborage) or *lower* it (replacing derelict harborage). Use a symmetric prior; do not
  hardcode a direction (§9).
- **No "absolute population" claims.** REM/N-mixture-as-abundance are unvalidated for urban rats
  (§7, §Caveats). Keep outputs as relative indices with explicit uncertainty.

---

## C. Staged integration plan

Sequencing rationale: the observation-process model (Wave 2) is only meaningful on a **complete,
correctly-georeferenced panel with real covariates**, so the data foundation (Wave 1) comes first.
Spatial structure (Wave 3) layers onto that model. New covariates (Wave 4) and the demographic
module (Wave 5) are largely independent and can proceed in parallel once Wave 1 lands.

**Wave 1 — Data foundation & honest framing.** *(unblocks Waves 2–4)*
- `src/process/build_panel.py`: emit the complete spatial-unit × quarter grid **with true zeros**;
  a `unit={"zip","tract"}` flag selects resolution. Reuse the aggregation logic from
  `recreate_agged_with_coords.py` but `reindex` against the full unit×quarter product.
- `load_census_acs()` in `src/ingest/dc_open_data.py`: population, poverty, education by tract×year;
  replace the hardcoded poverty table in `process_yearly_rodent_data.py:31-95`.
- Compute covariate distances from **fixed unit centroids** (B7); drop `1/(1+d)` (B4); rename
  `estimated_rat_population*` → activity-index artifacts (B10).

**Wave 2 — Observation-process model + bias correction.** *(Research Rec #1 — the core)*
- Rewrite `src/models/improved_bayesian_hierarchical_model.py` to consume the Wave 1 panel
  (`data/interim/rat_activity_panel_tract.csv`): latent log-abundance per unit (with a per-unit
  temporal process, B9); observed complaints as
  `Poisson(population_exposure · detection · exp(abundance))`, using the panel's `log_exposure`
  offset, where `detection`/reporting depends on socioeconomics (poverty, education, density).
- ~~Add `INSPECTIONFLAG`/`INSPECTIONDATE` as a second biased observation~~ — **dropped, permanently
  for open data:** the feed only populates inspections in 2015, and DC publishes no separate
  inspection-outcome dataset (verified 2026-06-14, see B12). Bias correction therefore rests on the
  exposure offset + socioeconomic propensity alone; treat the propensity coefficients as descriptive,
  not causal, and validate them with a **prior-sensitivity analysis** rather than a second stream.
- Repair and reuse `check_convergence` / `posterior_predictive_check` (B11).

**Wave 3 — Real spatial CAR + zero-inflated Poisson.** *(§5, Walsh 2014)*
- Replace `create_simple_spatial_weights()` with adjacency from `create_spatial_weights()`
  (`bayesian_hierarchical_model_dependencies.py:181-201`) called on **one row per unit**, converted
  to a dense `W`; re-enable `pm.CAR`.
- Default the response to **zero-inflated Poisson**; select the final likelihood via PPC (B8).

**Wave 4 — New recommended covariates.**
- Join the already-ingested building permits (`load_building_permits`); add a **lagged sanitation-311
  leading indicator** (new `load_sanitation_requests`, short lag); **metro-station proximity**
  (`load_metro_stations`); **temperature** (`load_weather`). Extend
  `join_datasets_zip_based.py` / `join_datasets_for_model.py`; carry tract-level Built-Environment
  features at native resolution when `unit="tract"` (B6).

**Wave 5 — Demographic dynamics module.** *(§4, §Rec 6 — independent)*
- New `src/models/rat_population_dynamics.py`: Leslie/Lefkovitch matrix + logistic growth from the
  note's vital rates (litter ~7–8, ~4–7 litters/yr, maturity ~2–3 mo, survival <1 yr); output the
  dominant eigenvalue λ, sensitivity/elasticity, and **carrying-capacity-aware** control scenarios
  that supersede the notebook's ad-hoc reduction percentages (the note stresses populations rebound
  to K unless K is lowered, §4).

---

## D. New data sources to add

| Source | Loader (new unless noted) | Feeds | Notes |
|---|---|---|---|
| Census ACS — population, poverty, education by tract×year | `load_census_acs()` | exposure offset, reporting propensity (B1, B5) | Replaces hardcoded poverty |
| Metro/rail station locations (WMATA / DC Open Data) | `load_metro_stations()` | `distance_to_metro_m` (Walsh §5) | Point layer, distance-to-nearest |
| Sanitation / non-rodent 311 (garbage, illegal dumping) | `load_sanitation_requests()` | lagged leading indicator (§3 Chicago) | Reuse `_query_features` + server-side filter |
| Temperature (NOAA / Open-Meteo) | `load_weather()` | seasonal/climate covariate (§3) | External API; cache like others |
| Building permits | `load_building_permits()` *(exists)* | urbanization covariate (§9) | Currently unused — just wire it in |

All loaders follow the existing pattern: paginated `_query_features`, cached via
`_cached_table` / `_cached_geo`, graceful fallback to cache on network failure.

---

## E. Validation strategy

- **Panel integrity (Wave 1):** assert the panel contains zero-count cells and that
  `rows ≈ n_units × n_quarters`; report the observed zero fraction.
- **Convergence (Waves 2–3):** repaired `check_convergence` must show R-hat < 1.01 and ESS > 400 for
  all parameters across 4 chains.
- **Posterior predictive (Waves 2–3):** PPC must reproduce the observed **zero fraction** and the
  count distribution; this — not a marginal var/mean ratio — chooses Poisson vs. ZIP (B8).
- **Bias-correction effect (Wave 2):** compare unit hotspot rankings **before vs. after** the
  exposure/propensity terms and document which areas move and why (expectation: high-poverty /
  low-reporting areas rise once exposure is removed).
- **Cross-observation coherence (Wave 2):** check that the latent state explains both complaints and
  inspection outcomes; large divergence ⇒ trust inspections and treat complaints as reporting signal
  (§Rec 1 benchmark-to-change).
- **Demographic sanity (Wave 5):** λ in a plausible range (>1, consistent with the note's increasing
  DC trend); elasticities sum to 1; control scenarios exhibit carrying-capacity bounce-back.
- **Reproducibility:** runs end-to-end on cached data via `src/paths.py`; no network needed once the
  raw layers are cached.

---

## Wave 1 — implementation status (done)

Implemented and verified on cached data:

- **`src/process/build_panel.py`** — builds the complete unit × quarter panel with **true zeros**.
  - *Canonical unit = census tract* (audit B6). Tract result: **206 tracts × 40 quarters = 8,240
    rows, complete grid, 19.0% zero-count cells** that the old pipeline dropped entirely.
  - *`zip` unit* supported in reduced form for continuity: **54 × 40 = 2,160 rows, 56.8% zeros** —
    i.e. **653 zero-cells were missing** from the legacy `improved_model_data_with_coords.csv`
    (1,507 rows). It carries counts/zeros + approximate (per-ZIP anchor) distances only; no native
    population (use tract for the Wave 2 exposure offset).
  - Covariate distances measured from **fixed tract centroids** (B7 fix; constant per tract across
    quarters, verified) — real metres (vacant median 174 m, trash 51 m), not the dead `1/(1+d)` (B4).
  - Outputs: `data/interim/rat_activity_panel_{tract,zip}.csv` (honest naming, B10), with
    `log_exposure`, `population_density`, indices, and standardized features.
- **`src/ingest/dc_open_data.py`** — new `load_tract_population()` (keyless; decennial population +
  density per tract; DC total 689,545 — correct) and `load_census_acs()` (ACS poverty/education by
  tract×year; requires a free `CENSUS_API_KEY`, graceful fallback when absent).
- **Deprecation banners** on `recreate_agged_with_coords.py` (B2/B7) and
  `process_yearly_rodent_data.py` (B5), pointing to `build_panel.py`.

**Known limitations to revisit:**
- `load_census_acs()` is written but **unexercised** (no Census key available in this environment);
  the panel currently carries `poverty_rate`/`pct_bachelors_plus` as NaN until a key is supplied.
- Inspection second-observation stream **dropped** (2015-only coverage, and no open-data
  inspection-outcome dataset exists — verified 2026-06-14; see B12).
- Distances use EPSG:3857 metres for pipeline consistency; a local CRS (EPSG:26985) would be marginally
  more accurate.

**Environment note:** for local runs use the conda env — `conda env create -f configs/rats_env.yml`
then `conda activate rats` — which has the full PyMC + GeoPandas stack (Waves 2–3 also use
`libpysal`, now listed there). *(The original VM session couldn't use conda: its working tree was an
sshfs mount where venvs can't exec, so a data/geo-only venv was built at `/home/ubuntu/rats-venv`;
that path is VM-specific and not needed locally.)*

---

## Wave 2 — implementation status (done)

Implemented on top of the Wave 1 tract panel:

- **`src/models/improved_bayesian_hierarchical_model.py`** — observation-process model:
  - Latent `log_activity` as an independent Gaussian random walk **per tract over time** (B9 fix).
  - Observed complaints: `Poisson(exposure × reporting × exp(activity))` with `log_exposure`
    population offset and socioeconomic reporting propensity (poverty, education, density).
  - Built-environment effects (vacant/trash distance) enter the latent activity layer.
  - Poisson likelihood (ZIP deferred to Wave 3).
  - Outputs: `outputs/improved_bayesian_model_trace.nc`,
    `outputs/rat_activity_index_posterior.csv`, `outputs/hotspot_rank_comparison.csv`.
- **`src/models/bayesian_hierarchical_model_dependencies.py`** — repaired `check_convergence`
  (removed deprecated `gelman_rubin`) and `posterior_predictive_check` (correct observed var,
  zero-fraction comparison).
- **`analysis/analyze_improved_model.py`** — updated for Wave 2 parameters, activity index,
  and before/after hotspot rank comparison.
- **`tests/test_observation_model.py`** — panel prep and model compile tests.

**Known limitations to revisit (Wave 3+):**
- No real spatial CAR adjacency yet (fake weights removed; CAR in Wave 3).
- Poisson only — zero-inflated Poisson and likelihood selection via PPC in Wave 3.
- Full MCMC on 8,240 tract×quarter rows is slow; use `--fast` for smoke tests.
