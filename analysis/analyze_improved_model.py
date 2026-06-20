#!/usr/bin/env python3
"""
Analysis script for the Wave 2 observation-process Bayesian model.

Reads the MCMC trace and panel produced by
``src/models/improved_bayesian_hierarchical_model.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.models.bayesian_hierarchical_model_dependencies import check_convergence
from src.models.improved_bayesian_hierarchical_model import (
    compare_hotspot_rankings,
    extract_activity_index,
    prepare_panel,
)
from src.paths import INTERIM_DIR, OUTPUTS_DIR
from src import tracking

TRACE_PATH = OUTPUTS_DIR / "improved_bayesian_model_trace.nc"
PANEL_PATH = INTERIM_DIR / "observation_model_data.csv"
FALLBACK_PANEL = INTERIM_DIR / "rat_activity_panel_tract.csv"

KEY_PARAMS = [
    "activity_sigma",
    "vacancy_beta",
    "trash_beta",
    "reporting_intercept",
    "poverty_reporting_beta",
    "education_reporting_beta",
    "density_reporting_beta",
]


def load_inputs():
    if not TRACE_PATH.exists():
        raise FileNotFoundError(
            f"Trace not found at {TRACE_PATH}. "
            "Run: python src/models/improved_bayesian_hierarchical_model.py"
        )
    trace = az.from_netcdf(str(TRACE_PATH))
    panel_path = PANEL_PATH if PANEL_PATH.exists() else FALLBACK_PANEL
    panel = pd.read_csv(panel_path)
    panel["quarter"] = pd.to_datetime(panel["quarter"])
    return trace, panel


def main():
    print("Loading Wave 2 model results...")
    trace, panel = load_inputs()
    data = prepare_panel(panel)

    print(f"Trace: {trace.posterior.dims['chain']} chains, "
          f"{trace.posterior.dims['draw']} draws")

    print("\n" + "=" * 60)
    print("CONVERGENCE DIAGNOSTICS")
    print("=" * 60)
    diag = check_convergence(trace, var_names=KEY_PARAMS)

    print("\n" + "=" * 60)
    print("PARAMETER SUMMARY")
    print("=" * 60)
    summary = az.summary(trace, var_names=KEY_PARAMS, hdi_prob=0.95)
    print(summary)

    print("\n" + "=" * 60)
    print("PARAMETER INTERPRETATION")
    print("=" * 60)
    print("Latent activity (environment):")
    for p in ("vacancy_beta", "trash_beta", "activity_sigma"):
        mean = float(trace.posterior[p].mean())
        print(f"  {p}: {mean:.3f}")

    print("\nReporting propensity (bias correction):")
    for p in ("reporting_intercept", "poverty_reporting_beta",
              "education_reporting_beta", "density_reporting_beta"):
        mean = float(trace.posterior[p].mean())
        print(f"  {p}: {mean:.3f}")

    print("\n" + "=" * 60)
    print("ACTIVITY INDEX & HOTSPOT RANKINGS")
    print("=" * 60)
    activity_index = extract_activity_index(trace, data)
    rankings = compare_hotspot_rankings(panel, activity_index)

    print("Top 10 tracts by raw complaint count:")
    print(rankings.sort_values("raw_rank").head(10)[
        ["raw_rank", "adjusted_rank", "rank_change", "raw_complaints", "activity_index"]
    ])

    print("\nTop 10 tracts rising in rank after bias correction:")
    print(rankings.head(10)[
        ["raw_rank", "adjusted_rank", "rank_change", "raw_complaints", "activity_index"]
    ])

    print("\n" + "=" * 60)
    print("MODEL FIT (POSTERIOR MEAN RATE)")
    print("=" * 60)
    log_act = trace.posterior["log_activity"].mean(dim=("chain", "draw")).values
    unit_idx = data["unit_idx"]
    quarter_idx = data["quarter_idx"]

    log_mu = (
        data["log_exposure"]
        + float(trace.posterior["reporting_intercept"].mean())
        + float(trace.posterior["poverty_reporting_beta"].mean()) * data["poverty_scaled"]
        + float(trace.posterior["education_reporting_beta"].mean()) * data["education_scaled"]
        + float(trace.posterior["density_reporting_beta"].mean()) * data["density_scaled"]
        + log_act[unit_idx, quarter_idx]
        + float(trace.posterior["vacancy_beta"].mean()) * panel["distance_to_vacant_m_scaled"].to_numpy()
        + float(trace.posterior["trash_beta"].mean()) * panel["distance_to_trash_m_scaled"].to_numpy()
    )
    predicted = np.exp(log_mu)
    actual = panel["complaint_count"].to_numpy()

    fit_corr = float(np.corrcoef(predicted, actual)[0, 1])
    fit_rmse = float(np.sqrt(np.mean((predicted - actual) ** 2)))
    fit_mae = float(np.mean(np.abs(predicted - actual)))
    print(f"  Correlation: {fit_corr:.3f}")
    print(f"  RMSE:        {fit_rmse:.2f}")
    print(f"  MAE:         {fit_mae:.2f}")

    # Log summary stats + hotspot stability to the active MLflow run, if any.
    # (When the analysis runs standalone there is no active run and these no-op.)
    tracking.log_hotspot_comparison(rankings)
    tracking.log_metrics(
        {
            "analysis_fit_correlation": fit_corr,
            "analysis_fit_rmse": fit_rmse,
            "analysis_fit_mae": fit_mae,
        }
    )

    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)
    summary.to_csv(OUTPUTS_DIR / "improved_bayesian_model_summary.csv")
    activity_index.to_csv(OUTPUTS_DIR / "rat_activity_index_posterior.csv", index=False)
    rankings.to_csv(OUTPUTS_DIR / "hotspot_rank_comparison.csv")
    panel.assign(predicted_complaints=predicted).to_csv(
        OUTPUTS_DIR / "observation_model_with_predictions.csv", index=False
    )
    print(f"Saved summaries and rankings under {OUTPUTS_DIR}")

    if diag["converged"]:
        print("\nConvergence: OK")
    else:
        print("\nConvergence: issues detected — review R-hat and ESS above")


if __name__ == "__main__":
    main()
