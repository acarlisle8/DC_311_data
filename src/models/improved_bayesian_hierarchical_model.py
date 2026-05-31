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


def load_panel(path: Path | str = DEFAULT_PANEL) -> pd.DataFrame:
    """Load the Wave 1 tract activity panel."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Panel not found at {path}. Run: python src/process/build_panel.py"
        )
    panel = pd.read_csv(path)
    panel["quarter"] = pd.to_datetime(panel["quarter"])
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

    # Per-unit environmental covariates (constant over time within tract).
    unit_table = (
        panel.groupby("unit_index", as_index=False)
        .first()[["unit_index", "GEOID", "distance_to_vacant_m_scaled", "distance_to_trash_m_scaled"]]
        .sort_values("unit_index")
    )
    vacant_by_unit = unit_table["distance_to_vacant_m_scaled"].to_numpy()
    trash_by_unit = unit_table["distance_to_trash_m_scaled"].to_numpy()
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

    with pm.Model() as model:
        # ------------------------------------------------------------------
        # Latent log-activity: independent random walk over time per unit (B9).
        # ------------------------------------------------------------------
        activity_sigma = pm.HalfNormal("activity_sigma", sigma=0.5)
        log_activity = pm.GaussianRandomWalk(
            "log_activity",
            sigma=activity_sigma,
            init_dist=pm.Normal.dist(0, 1),
            shape=(n_units, n_quarters),
        )

        # Built-environment effects on latent activity (unit-level, constant).
        vacancy_beta = pm.Normal("vacancy_beta", mu=0, sigma=1)
        trash_beta = pm.Normal("trash_beta", mu=0, sigma=1)
        env_effect = vacancy_beta * data["vacant_by_unit"][unit_idx] + trash_beta * data[
            "trash_by_unit"
        ][unit_idx]

        latent_log_rate = log_activity[unit_idx, quarter_idx] + env_effect

        # ------------------------------------------------------------------
        # Reporting / detection propensity (socioeconomic bias correction).
        # ------------------------------------------------------------------
        reporting_intercept = pm.Normal("reporting_intercept", mu=0, sigma=1)
        poverty_beta = pm.Normal("poverty_reporting_beta", mu=0, sigma=1)
        education_beta = pm.Normal("education_reporting_beta", mu=0, sigma=1)
        density_beta = pm.Normal("density_reporting_beta", mu=0, sigma=1)

        log_reporting = (
            reporting_intercept
            + poverty_beta * data["poverty_scaled"]
            + education_beta * data["education_scaled"]
            + density_beta * data["density_scaled"]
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
    fast: bool = False,
    skip_ppc: bool = False,
):
    """Load panel, fit model, save trace and activity-index outputs."""
    if fast:
        draws, tune, chains = 100, 100, 2

    print("Loading Wave 1 tract panel...")
    panel = load_panel(panel_path)
    data = prepare_panel(panel)

    print(f"Panel: {data['n_obs']:,} obs, {data['n_units']} tracts, {data['n_quarters']} quarters")
    zero_frac = float((panel["complaint_count"] == 0).mean())
    print(f"Zero-count fraction: {zero_frac:.1%}")

    print("Building observation-process model...")
    model = build_observation_model(data)

    print("Sampling...")
    trace = fit_model(model, draws=draws, tune=tune, chains=chains)

    print("\nConvergence diagnostics:")
    from src.models.bayesian_hierarchical_model_dependencies import check_convergence

    diag = check_convergence(trace)

    if not skip_ppc:
        print("\nPosterior predictive check:")
        from src.models.bayesian_hierarchical_model_dependencies import (
            posterior_predictive_check,
        )

        posterior_predictive_check(model, trace, data["complaint_count"])

    activity_index = extract_activity_index(trace, data)
    rankings = compare_hotspot_rankings(panel, activity_index)

    trace_path = OUTPUTS_DIR / "improved_bayesian_model_trace.nc"
    az.to_netcdf(trace, str(trace_path))
    print(f"Saved trace: {trace_path}")

    model_data_path = INTERIM_DIR / "observation_model_data.csv"
    panel.to_csv(model_data_path, index=False)
    print(f"Saved panel copy: {model_data_path}")

    activity_path = OUTPUTS_DIR / "rat_activity_index_posterior.csv"
    activity_index.to_csv(activity_path, index=False)
    print(f"Saved activity index: {activity_path}")

    rankings_path = OUTPUTS_DIR / "hotspot_rank_comparison.csv"
    rankings.to_csv(rankings_path)
    print(f"Saved hotspot rank comparison: {rankings_path}")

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
        fast=args.fast,
        skip_ppc=args.skip_ppc,
    )


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
