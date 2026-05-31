"""Tests for the Wave 2 observation-process model."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.models.improved_bayesian_hierarchical_model import (
    OBSERVED_VAR,
    REQUIRED_COLS,
    _ensure_scaled_columns,
    build_observation_model,
    compare_hotspot_rankings,
    extract_activity_index,
    prepare_panel,
)


def _synthetic_panel(n_units=4, n_quarters=6) -> pd.DataFrame:
    """Minimal tract panel matching build_panel output shape."""
    rows = []
    geoids = [f"1100100{i:04d}" for i in range(n_units)]
    for u, geoid in enumerate(geoids):
        for t in range(n_quarters):
            rows.append(
                {
                    "GEOID": geoid,
                    "quarter": pd.Timestamp("2015-01-01") + pd.DateOffset(months=3 * t),
                    "complaint_count": int((u + t) % 3),
                    "distance_to_vacant_m": 100.0 + u * 10,
                    "distance_to_trash_m": 50.0 + u * 5,
                    "tract_population": 3000 + u * 100,
                    "population_density": 10000.0 + u * 500,
                    "exposure_population": 3000 + u * 100,
                    "log_exposure": np.log(3000 + u * 100),
                    "poverty_rate": 15.0 + u,
                    "pct_bachelors_plus": 40.0 - u,
                    "year": 2015 + t // 4,
                    "quarter_num": (t % 4) + 1,
                    "year_index": t // 4,
                    "quarter_index": t,
                    "unit_index": u,
                }
            )
    panel = pd.DataFrame(rows)
    for feat in (
        "distance_to_vacant_m",
        "distance_to_trash_m",
        "population_density",
        "poverty_rate",
        "pct_bachelors_plus",
    ):
        panel[f"{feat}_scaled"] = (panel[feat] - panel[feat].mean()) / panel[feat].std()
    return panel


def test_ensure_scaled_columns_when_acs_absent():
    panel = _synthetic_panel()
    panel = panel.drop(columns=["poverty_rate_scaled", "pct_bachelors_plus_scaled"])
    panel["poverty_rate"] = np.nan
    panel["pct_bachelors_plus"] = np.nan
    fixed = _ensure_scaled_columns(panel)
    assert "poverty_rate_scaled" in fixed.columns
    assert (fixed["poverty_rate_scaled"] == 0.0).all()


def test_required_columns_present():
    panel = _synthetic_panel()
    assert all(c in panel.columns for c in REQUIRED_COLS)


def test_prepare_panel_dimensions():
    panel = _synthetic_panel(n_units=3, n_quarters=5)
    data = prepare_panel(panel)
    assert data["n_units"] == 3
    assert data["n_quarters"] == 5
    assert data["n_obs"] == 15
    assert len(data["unit_idx"]) == 15


def test_build_observation_model_compiles():
    pytest.importorskip("pymc")
    panel = _synthetic_panel(n_units=3, n_quarters=4)
    data = prepare_panel(panel)
    model = build_observation_model(data)
    assert model is not None
    assert "log_activity" in model.named_vars
    observed_names = {rv.name for rv in model.observed_RVs}
    assert OBSERVED_VAR in observed_names


def test_hotspot_rank_comparison():
    panel = _synthetic_panel(n_units=3, n_quarters=4)
    data = prepare_panel(panel)
    # Fake uniform activity — ranks should still be computable.
    activity = extract_activity_index_from_means(
        np.zeros((data["n_units"], data["n_quarters"])), data
    )
    rankings = compare_hotspot_rankings(panel, activity)
    assert "rank_change" in rankings.columns
    assert len(rankings) == data["n_units"]


def extract_activity_index_from_means(log_act, data):
    rows = []
    for u in range(data["n_units"]):
        for t in range(data["n_quarters"]):
            rows.append(
                {
                    "GEOID": data["geoid_by_unit"][u],
                    "activity_index": float(np.exp(log_act[u, t])),
                }
            )
    return pd.DataFrame(rows)
