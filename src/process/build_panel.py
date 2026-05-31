#!/usr/bin/env python3
"""
Build the complete spatial-unit x quarter panel for rodent-activity modeling.

This script replaces the silent zero-dropping aggregation in
``recreate_agged_with_coords.py`` (see the assumptions audit in
``docs/research_integration_roadmap.md``, item B2). The old pipeline used
``groupby(...).agg(...)``, which only emitted cells that *had* a complaint, so
every spatial-unit x quarter with **zero** rodent complaints was missing and the
model was implicitly fit on data conditioned on "at least one complaint." Here we
materialize the *full* grid of units x quarters and fill genuine zeros.

It also fixes two related issues:
- **B7 (endogenous distances):** covariate distances (to vacant buildings and
  trash points) are measured from a **fixed unit reference point** (the tract
  centroid), not averaged over the complaint locations themselves.
- **B5 (hardcoded poverty):** socioeconomics come from Census data
  (``load_tract_population`` for the keyless exposure denominator, and
  ``load_census_acs`` for year-varying poverty/education when a key is set),
  not a static 25-ZIP lookup table.

Canonical unit is the **census tract** (audit B6: tracts are the resolution the
research uses and the one for which population is natively available). ``zip`` is
supported in a reduced form (counts/zeros + approximate distances) for continuity
with the legacy pipeline, but lacks the native population needed for the Wave 2
exposure offset.

Usage::

    python src/process/build_panel.py                 # tract panel (default)
    python src/process/build_panel.py --unit zip
    # CENSUS_API_KEY in repo-root .env is loaded automatically; or export / --census-key
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler

# Allow running directly: add the repo root so `src.*` imports resolve.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.paths import INTERIM_DIR, load_env_file
from src.ingest.dc_open_data import (
    load_rodent_complaints,
    load_vacant_buildings,
    load_trash_points,
    load_census_tracts,
    load_tract_population,
    load_census_acs,
)

# Web Mercator metres — consistent with the rest of the pipeline's distance work.
_PROJ_CRS = "EPSG:3857"
_DEFAULT_YEARS = list(range(2015, 2025))


# ---------------------------------------------------------------------------
# Loading & assignment
# ---------------------------------------------------------------------------
def _load_complaints(years) -> gpd.GeoDataFrame:
    """Load cached rodent complaints for ``years`` as a projected point GeoDataFrame.

    Keeps only the columns the panel needs, clips to the requested calendar years,
    and reports inspection-field coverage (see ``INSPECTIONFLAG`` note below).
    Rows without coordinates are dropped.
    """
    keep = ["ZIPCODE", "WARD", "SERVICEORDERDATE", "LATITUDE", "LONGITUDE",
            "INSPECTIONFLAG"]
    frames = []
    for year in years:
        try:
            df = load_rodent_complaints(year)
        except Exception as exc:  # missing layer / cache -> skip that year
            print(f"  [skip] {year}: {exc}")
            continue
        cols = [c for c in keep if c in df.columns]
        frames.append(df[cols])
    if not frames:
        raise RuntimeError("No rodent complaint data could be loaded for the requested years")

    df = pd.concat(frames, ignore_index=True)
    df["SERVICEORDERDATE"] = pd.to_datetime(df["SERVICEORDERDATE"], errors="coerce")
    df = df.dropna(subset=["LATITUDE", "LONGITUDE", "SERVICEORDERDATE"])
    df = df[(df["LATITUDE"].between(38.7, 39.1)) & (df["LONGITUDE"].between(-77.2, -76.9))]
    # Yearly layers can carry a few service dates that spill into the next
    # calendar year; clip to the requested years so the panel doesn't gain a
    # near-empty trailing quarter that would distort the temporal effects.
    df = df[df["SERVICEORDERDATE"].dt.year.isin(set(years))]
    df["quarter"] = df["SERVICEORDERDATE"].dt.to_period("Q")

    # The research recommends using inspection ground-truth as a second
    # observation stream (Wave 2). But DC's 311 rodent feed only populates
    # INSPECTIONFLAG in 2015 (and a trace of 2019) — it is empty for every other
    # year — so it cannot support a panel-wide second-observation stream. We
    # report coverage here rather than ship a silently near-empty column.
    if "INSPECTIONFLAG" in df.columns:
        by_year = df.groupby(df["SERVICEORDERDATE"].dt.year)["INSPECTIONFLAG"].apply(
            lambda s: float(s.notna().mean()))
        populated = [int(y) for y, frac in by_year.items() if frac > 0.5]
        print(f"  [info] INSPECTIONFLAG populated only for years {populated or 'none'}; "
              "not usable as a second-observation stream (see roadmap B12/Wave 2)")
        df = df.drop(columns=["INSPECTIONFLAG"])

    gdf = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df["LONGITUDE"], df["LATITUDE"]), crs="EPSG:4326"
    ).to_crs(_PROJ_CRS)
    return gdf


def _nearest_distance_m(ref_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Nearest-neighbour distance (metres) from each ref point to any target point."""
    tree = cKDTree(target_xy)
    dist, _ = tree.query(ref_xy, k=1)
    return dist


def _unit_distance_features(unit_ref: pd.DataFrame) -> pd.DataFrame:
    """Distance from each unit's fixed reference point to nearest vacant bldg / trash point.

    ``unit_ref`` has columns ``[unit_key, x, y]`` in EPSG:3857. Returns the same
    frame with ``distance_to_vacant_m`` and ``distance_to_trash_m`` appended.
    """
    ref_xy = unit_ref[["x", "y"]].to_numpy()

    vac = load_vacant_buildings().to_crs(_PROJ_CRS)
    vac_cent = vac.geometry.centroid
    vac_xy = np.c_[vac_cent.x.to_numpy(), vac_cent.y.to_numpy()]

    trash = load_trash_points().to_crs(_PROJ_CRS)
    trash_xy = np.c_[trash.geometry.x.to_numpy(), trash.geometry.y.to_numpy()]

    out = unit_ref.copy()
    out["distance_to_vacant_m"] = _nearest_distance_m(ref_xy, vac_xy)
    out["distance_to_trash_m"] = _nearest_distance_m(ref_xy, trash_xy)
    return out.drop(columns=["x", "y"])


# ---------------------------------------------------------------------------
# Panel assembly
# ---------------------------------------------------------------------------
def _complete_grid_counts(complaints: pd.DataFrame, unit_key: str, units) -> pd.DataFrame:
    """Counts + inspected-counts on the FULL units x quarters grid, zeros filled."""
    quarters = pd.period_range(complaints["quarter"].min(),
                               complaints["quarter"].max(), freq="Q")
    full = pd.MultiIndex.from_product([list(units), list(quarters)],
                                      names=[unit_key, "quarter"])

    counts = complaints.groupby([unit_key, "quarter"]).size()
    panel = counts.reindex(full, fill_value=0).rename("complaint_count").reset_index()
    return panel


def _add_indices(panel: pd.DataFrame, unit_key: str) -> pd.DataFrame:
    """Temporal/unit indices used by the hierarchical model."""
    panel["year"] = panel["quarter"].dt.year
    panel["quarter_num"] = panel["quarter"].dt.quarter
    base_year = panel["year"].min()
    panel["year_index"] = panel["year"] - base_year
    panel["quarter_index"] = (panel["year"] - base_year) * 4 + (panel["quarter_num"] - 1)
    panel["unit_index"] = panel[unit_key].astype("category").cat.codes
    return panel


def _standardize(panel: pd.DataFrame, features) -> pd.DataFrame:
    """Z-score continuous predictors (median-filled), one ``*_scaled`` column each."""
    scaler = StandardScaler()
    for feat in features:
        scaled = f"{feat}_scaled"
        if feat not in panel.columns:
            panel[scaled] = 0.0
            continue
        if panel[feat].notna().any():
            filled = panel[[feat]].fillna(panel[feat].median())
            panel[scaled] = scaler.fit_transform(filled)
        else:
            # ACS absent — neutral placeholder so the model can still run.
            panel[scaled] = 0.0
    return panel


def build_panel(unit="tract", years=None, census_api_key=None, refresh=False) -> pd.DataFrame:
    """Build and save the complete unit x quarter rodent-activity panel.

    Parameters
    ----------
    unit : {"tract", "zip"}
        Spatial resolution. ``tract`` (default) is fully featured: tract-centroid
        covariate distances, decennial population/density exposure, and (with a
        Census key) ACS poverty/education. ``zip`` is reduced — counts/zeros and
        approximate distances only — and is kept for legacy continuity.
    years : iterable[int], optional
        Calendar years of complaints to include (default 2015-2024).
    census_api_key : str, optional
        Census API key for ACS poverty/education; falls back to ``CENSUS_API_KEY``
        from the environment (including repo-root ``.env`` loaded at runtime).
    """
    load_env_file()
    years = list(years) if years is not None else _DEFAULT_YEARS
    if unit not in {"tract", "zip"}:
        raise ValueError(f"unit must be 'tract' or 'zip', got {unit!r}")

    print(f"Loading rodent complaints {years[0]}-{years[-1]} ...")
    complaints = _load_complaints(years)
    print(f"  {len(complaints):,} geocoded complaints")

    if unit == "tract":
        panel = _build_tract_panel(complaints, years, census_api_key, refresh)
        unit_key = "GEOID"
    else:
        panel = _build_zip_panel(complaints)
        unit_key = "ZIPCODE"

    panel = _add_indices(panel, unit_key)

    features = ["distance_to_vacant_m", "distance_to_trash_m",
                "population_density", "poverty_rate", "pct_bachelors_plus"]
    panel = _standardize(panel, features)

    # Store quarter as a timestamp (CSV-friendly) instead of a pandas Period.
    panel = panel.copy()
    panel["quarter"] = panel["quarter"].dt.to_timestamp()

    out_path = INTERIM_DIR / f"rat_activity_panel_{unit}.csv"
    panel.to_csv(out_path, index=False)

    _summary(panel, unit, unit_key, out_path)
    return panel


def _build_tract_panel(complaints, years, census_api_key, refresh) -> pd.DataFrame:
    """Tract-resolution panel: assignment, zeros, fixed-centroid distances, Census."""
    tracts = load_census_tracts(refresh=refresh).to_crs(_PROJ_CRS)
    tracts["GEOID"] = tracts["GEOID"].astype(str).str.zfill(11)

    # Assign each complaint to the tract that contains it.
    assigned = gpd.sjoin(complaints, tracts[["GEOID", "geometry"]],
                         how="left", predicate="within")
    n_outside = int(assigned["GEOID"].isna().sum())
    if n_outside:
        print(f"  [info] {n_outside:,} complaints fell outside all tracts; dropped")
    assigned = assigned.dropna(subset=["GEOID"])

    units = sorted(tracts["GEOID"].unique())
    panel = _complete_grid_counts(assigned, "GEOID", units)

    # Fixed reference point per tract = its centroid (B7: not complaint locations).
    centroids = tracts.geometry.centroid
    unit_ref = pd.DataFrame({"GEOID": tracts["GEOID"].to_numpy(),
                             "x": centroids.x.to_numpy(), "y": centroids.y.to_numpy()})
    print("  Computing tract-centroid distances to vacant buildings & trash points ...")
    dist = _unit_distance_features(unit_ref)
    panel = panel.merge(dist, on="GEOID", how="left")

    # Keyless population/density exposure (always available).
    pop = load_tract_population(refresh=refresh)
    panel = panel.merge(pop, on="GEOID", how="left")
    panel["exposure_population"] = panel["tract_population"].clip(lower=1)
    panel["log_exposure"] = np.log(panel["exposure_population"])
    panel["zero_population"] = panel["tract_population"] <= 0

    # Year-varying ACS poverty/education (requires a Census key; optional).
    key = census_api_key or os.environ.get("CENSUS_API_KEY")
    if key:
        print("  [info] Census API key found — fetching ACS poverty/education")
    try:
        acs = load_census_acs(years=sorted(panel["year"].unique()) if "year" in panel
                              else years, api_key=key, refresh=refresh)
    except Exception as exc:
        print(f"  [warn] {exc}")
        print("  [warn] proceeding without ACS poverty/education "
              "(population/density exposure still present)")
        panel["poverty_rate"] = np.nan
        panel["pct_bachelors_plus"] = np.nan
    else:
        # _add_indices runs later, so derive the join year here.
        panel["year"] = panel["quarter"].dt.year
        acs_cols = ["year", "GEOID", "poverty_rate", "pct_bachelors_plus", "acs_population"]
        panel = panel.merge(acs[acs_cols], on=["GEOID", "year"], how="left")
        panel = panel.drop(columns=["year"])
    return panel


def _build_zip_panel(complaints) -> pd.DataFrame:
    """Reduced ZIP-resolution panel: counts/zeros + approximate (anchor) distances.

    No native population/poverty (audit B6); those columns are NaN and the panel
    is intended for trend/diagnostic use, not the Wave 2 exposure offset.
    """
    c = complaints.dropna(subset=["ZIPCODE"]).copy()
    c["ZIPCODE"] = c["ZIPCODE"].astype(float).astype(int)

    units = sorted(c["ZIPCODE"].unique())
    panel = _complete_grid_counts(c, "ZIPCODE", units)

    # Stable per-ZIP anchor = median complaint location over ALL years (one point
    # per ZIP, so distances are not re-derived per quarter as in the old pipeline).
    anchor = (c.assign(x=c.geometry.x, y=c.geometry.y)
              .groupby("ZIPCODE")[["x", "y"]].median().reset_index())
    print("  Computing per-ZIP anchor distances to vacant buildings & trash points ...")
    dist = _unit_distance_features(anchor)
    panel = panel.merge(dist, on="ZIPCODE", how="left")

    for col in ("tract_population", "population_density", "poverty_rate",
                "pct_bachelors_plus", "exposure_population", "log_exposure"):
        panel[col] = np.nan
    print("  [warn] zip unit has no native population/poverty; use unit='tract' "
          "for the exposure offset and socioeconomics")
    return panel


def _summary(panel, unit, unit_key, out_path) -> None:
    n_units = panel[unit_key].nunique()
    n_quarters = panel["quarter"].nunique()
    zero_frac = float((panel["complaint_count"] == 0).mean())
    print("\n" + "=" * 60)
    print(f"PANEL BUILT ({unit})")
    print("=" * 60)
    print(f"  rows:            {len(panel):,}")
    print(f"  units:           {n_units}")
    print(f"  quarters:        {n_quarters}")
    print(f"  rows == units*q: {len(panel) == n_units * n_quarters}")
    print(f"  zero-count cells:{zero_frac:6.1%}  (these were absent in the old pipeline)")
    print(f"  complaint_count: mean {panel['complaint_count'].mean():.2f}, "
          f"max {int(panel['complaint_count'].max())}")
    if "poverty_rate" in panel and panel["poverty_rate"].notna().any():
        print(f"  ACS poverty:     present ({panel['poverty_rate'].notna().mean():.0%} of rows)")
    else:
        print("  ACS poverty:     absent (no Census key)")
    print(f"  saved:           {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the unit x quarter rodent-activity panel")
    ap.add_argument("--unit", choices=["tract", "zip"], default="tract")
    ap.add_argument("--census-key", default=None, help="Census API key (or set CENSUS_API_KEY)")
    ap.add_argument("--refresh", action="store_true", help="Force re-download of source layers")
    args = ap.parse_args()
    build_panel(unit=args.unit, census_api_key=args.census_key, refresh=args.refresh)
