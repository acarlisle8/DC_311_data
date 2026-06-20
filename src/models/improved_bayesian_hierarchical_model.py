#!/usr/bin/env python3
"""
Wave 2 observation-process model for DC rodent 311 complaints.

Treats complaints as a biased observation of latent relative activity:
    complaints ~ Poisson(exposure * reporting_propensity * exp(log_activity))

where ``log_activity`` follows an independent Gaussian random walk over time
*within each spatial unit* (tract), and reporting propensity depends on
socioeconomic covariates (poverty, education, population density).

Requires the Wave 1 tract panel from ``src/process/build_panel.py``.
See ``docs/research_integration_roadmap.md`` Wave 2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.paths import INTERIM_DIR, OUTPUTS_DIR
from src import tracking

DEFAULT_PANEL = INTERIM_DIR / "rat_activity_panel_tract.csv"
OBSERVED_VAR = "complaints_observed"

# Columns the model expects (``*_scaled`` produced by build_panel or prepare_panel).
REQUIRED_COLS = [
    "GEOID",
    "quarter",
    "complaint_count",
    "log_exposure",
    "unit_index",
    "quarter_index",
    "distance_to_vacant_m_scaled",
    "distance_to_trash_m_scaled",
    "population_density_scaled",
    "poverty_rate_scaled",
    "pct_bachelors_plus_scaled",
]


def _ensure_scaled_columns(panel: pd.DataFrame) -> pd.DataFrame:
    """Add missing ``*_scaled`` socio columns when ACS was absent from the panel build."""
    panel = panel.copy()
    for feat in ("poverty_rate", "pct_bachelors_plus"):
        scaled = f"{feat}_scaled"
        if scaled in panel.columns:
            continue
        if feat in panel.columns and panel[feat].notna().any():
            mu = panel[feat].median()
            sd = panel[feat].std() or 1.0
            panel[scaled] = (panel[feat].fillna(mu) - mu) / sd
        else:
            panel[scaled] = 0.0
    return panel


def _filter_special_tracts(panel: pd.DataFrame) -> pd.DataFrame:
    """Drop non-residential 98xx census tracts (Mall/parks/institutional).

    These tracts have near-zero *residential* population, so the population
    exposure offset (``log_exposure``) is invalid: a handful of residents
    against hundreds of complaints from daytime/visitor activity yields a wildly
    inflated activity index (e.g. 11001980000: pop 176, 301 complaints) that
    dominates the hotspot ranking spuriously. ``unit_index`` is re-factorized so
    it stays contiguous (the model uses it as a direct array index).
    """
    geoid = panel["GEOID"].astype(str)
    mask = geoid.str[5:7] == "98"  # 6-digit tract code 9800xx-9899xx
    n = int(mask.sum())
    if n:
        dropped = sorted(geoid[mask].unique())
        panel = panel.loc[~mask].copy()
        panel["unit_index"] = pd.factorize(panel["GEOID"])[0]
        print(
            f"  [filter] dropped {len(dropped)} non-residential 98xx tract(s) "
            f"{dropped} ({n} rows) — population exposure invalid"
        )
    return panel


def load_panel(path: Path | str = DEFAULT_PANEL) -> pd.DataFrame:
    """Load the Wave 1 tract activity panel."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Panel not found at {path}. Run: python src/process/build_panel.py"
        )
    panel = pd.read_csv(path)
    panel["quarter"] = pd.to_datetime(panel["quarter"])
    panel = _filter_special_tracts(panel)
    panel = _ensure_scaled_columns(panel)
    missing = [c for c in REQUIRED_COLS if c not in panel.columns]
    if missing:
        raise ValueError(f"Panel missing required columns: {missing}")
    if panel["log_exposure"].isna().any():
        raise ValueError(
            "Panel has missing log_exposure — build with unit='tract', not zip."
        )
    return panel


def prepare_panel(panel: pd.DataFrame) -> dict:
    """Extract model arrays and dimensions from the panel."""
    panel = _ensure_scaled_columns(panel)
    panel = panel.sort_values(["unit_index", "quarter_index"]).reset_index(drop=True)

    n_units = int(panel["unit_index"].nunique())
    n_quarters = int(panel["quarter_index"].nunique())
    n_obs = len(panel)

    unit_idx = panel["unit_index"].to_numpy(dtype=np.int32)
    quarter_idx = panel["quarter_index"].to_numpy(dtype=np.int32)

    # Per-unit covariates that are CONSTANT over time within a tract (distances
    # from fixed centroids; decennial density). These have no within-tract
    # variation, so they identify only from between-tract differences and must
    # enter via the tract baseline (not as terms competing with a free tract
    # intercept). Time-varying ACS covariates (poverty, education) stay per-obs.
    unit_table = (
        panel.groupby("unit_index", as_index=False)
        .first()[
            [
                "unit_index",
                "GEOID",
                "distance_to_vacant_m_scaled",
                "distance_to_trash_m_scaled",
                "population_density_scaled",
            ]
        ]
        .sort_values("unit_index")
    )
    vacant_by_unit = unit_table["distance_to_vacant_m_scaled"].to_numpy()
    trash_by_unit = unit_table["distance_to_trash_m_scaled"].to_numpy()
    density_by_unit = unit_table["population_density_scaled"].to_numpy()
    geoid_by_unit = unit_table["GEOID"].astype(str).to_numpy()

    return {
        "panel": panel,
        "n_units": n_units,
        "n_quarters": n_quarters,
        "n_obs": n_obs,
        "unit_idx": unit_idx,
        "quarter_idx": quarter_idx,
        "log_exposure": panel["log_exposure"].to_numpy(),
        "complaint_count": panel["complaint_count"].to_numpy(),
        "vacant_by_unit": vacant_by_unit,
        "trash_by_unit": trash_by_unit,
        "density_by_unit": density_by_unit,
        "geoid_by_unit": geoid_by_unit,
        "poverty_scaled": panel["poverty_rate_scaled"].to_numpy(),
        "education_scaled": panel["pct_bachelors_plus_scaled"].to_numpy(),
        "density_scaled": panel["population_density_scaled"].to_numpy(),
    }


def build_observation_model(data: dict):
    """Build the Wave 2 PyMC model; returns the ``pm.Model`` context object."""
    n_units = data["n_units"]
    n_quarters = data["n_quarters"]
    unit_idx = data["unit_idx"]
    quarter_idx = data["quarter_idx"]

    # Each absolute quarter maps to a season (quarter-of-year) and a year. The
    # latent temporal signal is decomposed into shared season + year components
    # that all tracts share, replacing the saturated per-tract random walk
    # (~8,200 free states, weakly identified) with ~225 well-identified params.
    season_of_q = (np.arange(n_quarters) % 4).astype("int64")
    year_of_q = (np.arange(n_quarters) // 4).astype("int64")
    n_years = int(year_of_q.max()) + 1

    with pm.Model() as model:
        # ------------------------------------------------------------------
        # Latent log-activity = global level + tract baseline + shared seasonal
        # + shared year (trend) + environment. This reduced structure is the
        # fix for the over-parameterized per-cell RW (centered: R-hat 1.12;
        # non-centered: max tree depth, 87 min). Effects are ZeroSumNormal so
        # the global level lives entirely in ``mu_a`` (no additive-level ridge);
        # hierarchical scales are estimated.
        # ------------------------------------------------------------------
        mu_a = pm.Normal("mu_a", mu=0, sigma=5)

        # Tract-constant covariates predict the MEAN of the tract baseline
        # (hierarchical regression on group-level covariates). Entering them
        # here — rather than as separate additive terms beside a free tract
        # intercept — removes the collinearity ridge that left these slopes
        # weakly identified (ESS ~150) while a free ZeroSumNormal intercept
        # absorbed the same between-tract variance. ``vacant``/``trash``/
        # ``density`` are time-invariant, so this is their only identified role.
        vacancy_beta = pm.Normal("vacancy_beta", mu=0, sigma=1)
        trash_beta = pm.Normal("trash_beta", mu=0, sigma=1)
        density_beta = pm.Normal("density_beta", mu=0, sigma=1)
        tract_mu = (
            mu_a
            + vacancy_beta * data["vacant_by_unit"]
            + trash_beta * data["trash_by_unit"]
            + density_beta * data["density_by_unit"]
        )

        # Residual tract baseline around that regression mean, non-centered.
        sigma_tract = pm.HalfNormal("sigma_tract", sigma=1.0)
        tract_z = pm.Normal("tract_z", mu=0, sigma=1, shape=n_units)
        tract_effect = pm.Deterministic("tract_effect", tract_mu + tract_z * sigma_tract)

        # Shared temporal structure (well-identified: varies within tract).
        sigma_season = pm.HalfNormal("sigma_season", sigma=1.0)
        season_effect = pm.ZeroSumNormal("season_effect", sigma=sigma_season, shape=4)

        sigma_year = pm.HalfNormal("sigma_year", sigma=1.0)
        year_effect = pm.ZeroSumNormal("year_effect", sigma=sigma_year, shape=n_years)

        # Bias-corrected latent activity per tract x quarter. Kept as a
        # (n_units, n_quarters) Deterministic named ``log_activity`` so the
        # downstream activity-index / hotspot extraction is unchanged.
        log_activity = pm.Deterministic(
            "log_activity",
            tract_effect[:, None]
            + season_effect[season_of_q][None, :]
            + year_effect[year_of_q][None, :],
        )

        latent_log_rate = log_activity[unit_idx, quarter_idx]

        # ------------------------------------------------------------------
        # Reporting / detection propensity (socioeconomic bias correction).
        # Only the TIME-VARYING ACS covariates remain here (poverty, education):
        # they vary within tract across years, so they are identified separately
        # from the tract baseline. No global intercept (absorbed into ``mu_a``).
        # Density moved into the tract baseline above (it is tract-constant).
        # ------------------------------------------------------------------
        poverty_beta = pm.Normal("poverty_reporting_beta", mu=0, sigma=1)
        education_beta = pm.Normal("education_reporting_beta", mu=0, sigma=1)

        log_reporting = (
            poverty_beta * data["poverty_scaled"]
            + education_beta * data["education_scaled"]
        )

        # ------------------------------------------------------------------
        # Observation: Poisson with population exposure offset (B1).
        # log(mu) = log_exposure + log_reporting + latent_log_rate
        # ------------------------------------------------------------------
        log_mu = data["log_exposure"] + log_reporting + latent_log_rate
        mu = pm.math.exp(log_mu)

        pm.Poisson(
            OBSERVED_VAR,
            mu=mu,
            observed=data["complaint_count"],
        )

    return model


def fit_model(
    model,
    draws: int = 2000,
    tune: int = 2000,
    chains: int = 4,
    cores: int = 1,
    target_accept: float = 0.95,
    random_seed: int = 42,
):
    """Run MCMC and return an ArviZ InferenceData trace."""
    with model:
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            return_inferencedata=True,
            random_seed=random_seed,
        )
    return trace


def extract_activity_index(trace, data: dict) -> pd.DataFrame:
    """Posterior mean relative activity index (exp log_activity) by unit x quarter."""
    log_act = trace.posterior["log_activity"].mean(dim=("chain", "draw")).values
    rows = []
    for u in range(data["n_units"]):
        geoid = data["geoid_by_unit"][u]
        for t in range(data["n_quarters"]):
            rows.append(
                {
                    "GEOID": geoid,
                    "unit_index": u,
                    "quarter_index": t,
                    "log_activity": float(log_act[u, t]),
                    "activity_index": float(np.exp(log_act[u, t])),
                }
            )
    return pd.DataFrame(rows)


def raw_complaint_rankings(panel: pd.DataFrame) -> pd.Series:
    """Total complaints by tract (uncorrected hotspot ranking)."""
    return panel.groupby("GEOID")["complaint_count"].sum().sort_values(ascending=False)


def adjusted_activity_rankings(activity_index: pd.DataFrame) -> pd.Series:
    """Mean posterior activity index by tract (bias-corrected ranking)."""
    return (
        activity_index.groupby("GEOID")["activity_index"]
        .mean()
        .sort_values(ascending=False)
    )


def compare_hotspot_rankings(panel: pd.DataFrame, activity_index: pd.DataFrame) -> pd.DataFrame:
    """Rank shift before vs after exposure/propensity correction (Wave 2 validation)."""
    raw = raw_complaint_rankings(panel)
    adjusted = adjusted_activity_rankings(activity_index)

    comparison = pd.DataFrame(
        {
            "GEOID": raw.index.astype(str),
            "raw_complaints": raw.values,
            "raw_rank": np.arange(1, len(raw) + 1),
        }
    ).set_index("GEOID")

    adj_df = pd.DataFrame(
        {
            "activity_index": adjusted.values,
            "adjusted_rank": np.arange(1, len(adjusted) + 1),
        },
        index=adjusted.index.astype(str),
    )
    comparison = comparison.join(adj_df, how="outer")
    comparison["rank_change"] = comparison["raw_rank"] - comparison["adjusted_rank"]
    return comparison.sort_values("rank_change", ascending=False)


def run_pipeline(
    panel_path: Path | str = DEFAULT_PANEL,
    draws: int = 2000,
    tune: int = 2000,
    chains: int = 4,
    target_accept: float = 0.95,
    fast: bool = False,
    skip_ppc: bool = False,
):
    """Load panel, fit model, save trace and activity-index outputs.

    The whole run is wrapped in an MLflow run (experiment ``dc_rodent_wave2``)
    that logs panel metadata, model params, convergence diagnostics, PPC
    metrics, and output artifacts. All MLflow interaction is isolated in
    ``src.tracking`` and is a no-op if MLflow is unavailable, so the model
    always runs even without tracking.
    """
    if fast:
        draws, tune, chains = 100, 100, 2

    run_name = "wave2-fit-fast" if fast else "wave2-fit"
    with tracking.start_run(run_name=run_name):
        # --- tracking: tag run provenance (git, wave, timestamp) ---------
        tracking.tag_run(wave="wave2")

        print("Loading Wave 1 tract panel...")
        panel = load_panel(panel_path)
        data = prepare_panel(panel)

        print(f"Panel: {data['n_obs']:,} obs, {data['n_units']} tracts, {data['n_quarters']} quarters")
        zero_frac = float((panel["complaint_count"] == 0).mean())
        print(f"Zero-count fraction: {zero_frac:.1%}")

        # --- tracking: panel metadata + model params before sampling -----
        tracking.log_panel_metadata(panel)
        tracking.log_model_params(
            {
                "draws": draws,
                "tune": tune,
                "chains": chains,
                "target_accept": target_accept,
                "random_seed": 42,
                "likelihood": "Poisson",
                "latent_process": "shared_season_year_plus_tract_intercept",
                "reporting_propensity_covariates": [
                    "poverty_rate",
                    "pct_bachelors_plus",
                ],
                "tract_baseline_covariates": [
                    "distance_to_vacant_m",
                    "distance_to_trash_m",
                    "population_density",
                ],
                "fast": fast,
            }
        )

        print("Building observation-process model...")
        model = build_observation_model(data)

        print("Sampling...")
        trace = fit_model(model, draws=draws, tune=tune, chains=chains, target_accept=target_accept)

        # Persist the trace IMMEDIATELY, before any diagnostics. Computing R-hat
        # over the wide ``log_activity`` deterministic spikes memory and has twice
        # OOM-killed the process mid-diagnostic, losing the entire expensive run.
        # Saving first makes the samples recoverable no matter what follows.
        trace_path = OUTPUTS_DIR / "improved_bayesian_model_trace.nc"
        az.to_netcdf(trace, str(trace_path))
        print(f"Saved trace: {trace_path}")

        model_data_path = INTERIM_DIR / "observation_model_data.csv"
        panel.to_csv(model_data_path, index=False)
        print(f"Saved panel copy: {model_data_path}")

        # Diagnostics exclude the 8,200-element ``log_activity`` deterministic
        # (its convergence is implied by its component params) to keep R-hat /
        # ESS memory bounded.
        diag_vars = [v for v in trace.posterior.data_vars if v != "log_activity"]

        print("\nConvergence diagnostics:")
        from src.models.bayesian_hierarchical_model_dependencies import check_convergence

        diag = check_convergence(trace, var_names=diag_vars)

        # --- tracking: convergence diagnostics after sampling ------------
        tracking.log_convergence(trace, var_names=diag_vars)

        if not skip_ppc:
            print("\nPosterior predictive check:")
            from src.models.bayesian_hierarchical_model_dependencies import (
                posterior_predictive_check,
            )

            ppc_result = posterior_predictive_check(model, trace, data["complaint_count"])

            # --- tracking: PPC metrics after posterior predictive check --
            tracking.log_ppc_metrics(ppc_result["ppc"], data["complaint_count"])

        activity_index = extract_activity_index(trace, data)
        rankings = compare_hotspot_rankings(panel, activity_index)

        activity_path = OUTPUTS_DIR / "rat_activity_index_posterior.csv"
        activity_index.to_csv(activity_path, index=False)
        print(f"Saved activity index: {activity_path}")

        rankings_path = OUTPUTS_DIR / "hotspot_rank_comparison.csv"
        rankings.to_csv(rankings_path)
        print(f"Saved hotspot rank comparison: {rankings_path}")

        # --- tracking: hotspot stability + artifacts after saving --------
        tracking.log_hotspot_comparison(rankings)
        tracking.log_artifacts(OUTPUTS_DIR)

        print("\nTop 5 tracts rising in rank after bias correction:")
        print(rankings.head(5)[["raw_rank", "adjusted_rank", "rank_change", "raw_complaints"]])

    return model, trace, data, activity_index, rankings, diag


def main():
    parser = argparse.ArgumentParser(
        description="Wave 2 observation-process model for rodent 311 complaints"
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=DEFAULT_PANEL,
        help="Path to rat_activity_panel_tract.csv",
    )
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--tune", type=int, default=2000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Short run for smoke tests (100 draws/tune, 2 chains)",
    )
    parser.add_argument("--skip-ppc", action="store_true", help="Skip posterior predictive check")
    args = parser.parse_args()

    run_pipeline(
        panel_path=args.panel,
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        target_accept=args.target_accept,
        fast=args.fast,
        skip_ppc=args.skip_ppc,
    )


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
