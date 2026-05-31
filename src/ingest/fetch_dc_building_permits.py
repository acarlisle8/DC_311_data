#!/usr/bin/env python3
"""
Fetch Building Permit data from the DC Open Data ArcGIS REST API.

Filters for new-construction permits from 2019 onwards.

This used to call Socrata-style endpoints (opendata.dc.gov/resource/<id>.json),
which DC has retired — they now redirect to hub.arcgis.com/legacy and serve no
data. Building permits are published as one ArcGIS layer per year under the DCRA
feed FeatureServer; see ``src/ingest/dc_open_data.py`` for the registry and the
paginated query client.
"""
import sys
from pathlib import Path

# Allow running directly: add the repo root so `src.*` imports resolve.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd  # noqa: E402

from src.ingest.dc_open_data import load_building_permits, PERMIT_YEAR_LAYER  # noqa: E402
from src.paths import RAW_DIR  # noqa: E402


def main():
    print("=" * 60)
    print("Washington DC Building Permit Data Fetcher (ArcGIS REST API)")
    print("=" * 60)

    years = [y for y in PERMIT_YEAR_LAYER if y >= 2019]
    print(f"Fetching new-construction permits for years: {sorted(years)}")

    df = load_building_permits(years=years, new_construction_only=True)

    if df is None or df.empty:
        print("\n" + "=" * 60)
        print("ERROR: No building permit data retrieved.")
        print("=" * 60)
        print("Check connectivity to maps2.dcgis.dc.gov, or run")
        print("`python src/ingest/dc_open_data.py` for an endpoint health check.")
        return

    # Combined extract alongside the per-year cache files.
    out_path = RAW_DIR / "dc_building_permits_new_construction_2019plus.csv"
    df.to_csv(out_path, index=False)

    print("\n" + "=" * 60)
    print("SUCCESS: Building permit data retrieved!")
    print("=" * 60)
    print(f"Total new-construction permits: {len(df):,}")
    print(f"Saved combined extract to: {out_path}")

    if "ISSUE_DATE" in df.columns:
        issued = pd.to_datetime(df["ISSUE_DATE"], errors="coerce")
        print(f"Issue-date range: {issued.min()} to {issued.max()}")
    if "PERMIT_SUBTYPE_NAME" in df.columns:
        print("\nPermit subtypes:")
        print(df["PERMIT_SUBTYPE_NAME"].value_counts().head())
    if "WARD" in df.columns:
        print("\nPermits by ward:")
        print(df["WARD"].value_counts())


if __name__ == "__main__":
    main()
