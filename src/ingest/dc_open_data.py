"""
DC Open Data ingest client.

Replaces the project's hardcoded local-file reads (the yearly
``311_City_Service_Requests_in_<YEAR>.csv`` files and the ``datasets/*.geojson|.shp``
layers) with live access to the **DC Open Data ArcGIS REST services**.

Why ArcGIS and not Socrata
--------------------------
The old code (and a lot of stale documentation) points at Socrata-style
endpoints such as ``https://opendata.dc.gov/resource/<id>.json``. Those no
longer serve data — they now 302-redirect to ``hub.arcgis.com/legacy``.
DC Open Data is published through Esri ArcGIS Hub, and the actual data lives
in ArcGIS Feature/Map Services on ``maps2.dcgis.dc.gov`` (plus one DC-hosted
ArcGIS Online service for the Built Environment Indicators). This module
talks to the ArcGIS ``query`` API, which supports server-side filtering,
pagination, and GeoJSON output.

Caching / offline fallback
---------------------------
Every loader caches its download under ``data/raw/`` on first use (tabular
data as CSV, geospatial data as GeoJSON — the same formats the project used
to read from disk). Subsequent runs read the cache instead of hitting the
network, and if the API is ever unavailable but a cache exists, the loader
falls back to it. Pass ``refresh=True`` to force a re-download. This is the
built-in "if worse comes to worst, just download the files" path.

When the maps2 service host itself is down (observed 2026-06-14: full SSL
handshake failure on every ``maps2.dcgis.dc.gov`` endpoint), loaders that know
their ArcGIS Hub item id fall back to the **Hub CDN** export
(``hub.arcgis.com/api/download/v1/items/<id>/<fmt>``) — a cached copy on a
separate host — *before* resorting to a stale local cache. See
``HUB_ITEM_IDS`` and ``fetch_hub_table`` / ``fetch_hub_geodataframe``.

Quick connectivity check::

    python src/ingest/dc_open_data.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# Make `from src.paths import ...` work when run as a standalone script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.paths import RAW_DIR  # noqa: E402

# ---------------------------------------------------------------------------
# Service / layer registry  (resolved from DC's DCAT catalog + REST directory)
# ---------------------------------------------------------------------------
_BASE = "https://maps2.dcgis.dc.gov/dcgis/rest/services"

# 311 service requests: one layer per calendar year under one FeatureServer.
SERVICE_REQUESTS_FS = f"{_BASE}/DCGIS_DATA/ServiceRequests/FeatureServer"
SR_YEAR_LAYER = {
    2009: 0, 2010: 1, 2011: 2, 2012: 3, 2013: 4, 2014: 5, 2015: 6, 2016: 7,
    2017: 8, 2018: 9, 2019: 10, 2020: 11, 2021: 12, 2022: 14, 2023: 15,
    2024: 16, 2025: 18, 2026: 21,
}

# Building permits: one layer per year under the DCRA feed FeatureServer.
DCRA_PERMITS_FS = f"{_BASE}/FEEDS/DCRA/FeatureServer"
PERMIT_YEAR_LAYER = {
    2009: 12, 2010: 11, 2011: 10, 2012: 7, 2013: 6, 2014: 5, 2015: 25,
    2016: 24, 2017: 37, 2018: 9, 2019: 8, 2020: 2, 2021: 3, 2022: 14,
    2023: 15, 2024: 16, 2025: 17, 2026: 18,
}

# Supporting geospatial / tabular layers.
VACANT_BUILDINGS = f"{_BASE}/DCGIS_DATA/Property_and_Land_WebMercator/FeatureServer/81"
TRASH_POINTS = f"{_BASE}/DCGIS_DATA/Public_Service_WebMercator/MapServer/2"
PARKS = f"{_BASE}/DCGIS_DATA/Recreation_WebMercator/MapServer/9"
# NOTE: "Public Housing Areas" is still listed in DC's catalog (AGOL item
# 7f40eee5afaa4210959c2a55328a0cab, sublayer 15) but the sublayer has been
# retired from the live MapServer and currently returns HTTP 404. The loader
# below targets the canonical URL so it resumes working if DC restores it;
# until then callers degrade gracefully (the public-housing feature is simply
# skipped, exactly as it would be for a missing local file).
PUBLIC_HOUSING = f"{_BASE}/DCGIS_DATA/Public_Service_WebMercator/MapServer/15"
CENSUS_TRACTS_2020 = f"{_BASE}/DCGIS_DATA/Demographic_WebMercator/MapServer/8"
TREE_CANOPY_PARCEL_2020 = f"{_BASE}/DCGIS_DATA/Urban_Tree_Canopy/MapServer/7"
STREET_TREES = f"{_BASE}/DCGIS_DATA/Urban_Tree_Canopy/MapServer/23"
# Built Environment Indicators is a DC-hosted ArcGIS Online feature service.
BUILT_ENVIRONMENT = (
    "https://services.arcgis.com/neT9SoYxizqTHZPH/arcgis/rest/services/"
    "Built_Environment_Indicators/FeatureServer/0"
)

# Rodent complaints share a controlled SERVICECODEDESCRIPTION value ("Rodent ...").
# The match is case-sensitive on the server, hence the exact casing here.
RODENT_WHERE = "SERVICECODEDESCRIPTION LIKE '%Rodent%'"
# "New construction" = a CONSTRUCTION permit whose subtype is a NEW BUILDING.
NEW_CONSTRUCTION_WHERE = (
    "PERMIT_TYPE_NAME = 'CONSTRUCTION' AND PERMIT_SUBTYPE_NAME LIKE '%NEW%'"
)

_TIMEOUT = 180
_RETRIES = 4
_SESSION = requests.Session()

# ArcGIS Hub CDN download endpoint. Serves a *cached* CSV/GeoJSON export of a
# dataset straight from the Hub CDN, independent of the underlying ArcGIS
# service host. This matters because every loader above targets
# ``maps2.dcgis.dc.gov``; when that host is down (observed 2026-06-14: full SSL
# handshake failure), the CDN copy is still reachable. Used as an automatic
# fallback by the caching wrappers when a dataset's Hub item id is known.
_HUB_CDN = "https://hub.arcgis.com/api/download/v1/items/{item_id}/{fmt}"

# Friendly key -> ArcGIS Hub/AGOL item id. Seed with verified ids only; extend
# as item ids are confirmed (find one via the AGOL search API or the dataset's
# opendata.dc.gov "about" page). A loader opts into CDN fallback by passing the
# matching id as ``hub_item_id=`` to ``_cached_table`` / ``_cached_geo``.
HUB_ITEM_IDS = {
    # "Rodent Inspection and Treatment in Last 30 Days" — a 30-day rolling slice
    # of the same 311 rodent feed (verified 2026-06-14); kept here mainly as a
    # working example of the CDN fallback path.
    "rodent_inspection_30day": "f289da88487e465ca76ca71ef87db76e",
}


# ---------------------------------------------------------------------------
# Low-level ArcGIS REST query helpers
# ---------------------------------------------------------------------------
def _get_json(url: str, params: dict) -> dict:
    """GET `url` with retries; raise on transport errors and ArcGIS error bodies."""
    last_err = None
    for attempt in range(_RETRIES):
        try:
            resp = _SESSION.get(url, params=params, timeout=_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                raise RuntimeError(f"ArcGIS error from {url}: {data['error']}")
            return data
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_err = exc
            if attempt < _RETRIES - 1:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def _layer_metadata(layer_url: str) -> dict:
    return _get_json(layer_url, {"f": "json"})


def _query_features(layer_url, where="1=1", out_fields="*", geometry=False,
                    page_size=None, verbose=True):
    """Page through an ArcGIS layer's `query` endpoint and collect all features.

    Returns ``(features, fields_metadata)``. Uses the layer's own
    ``maxRecordCount`` as the page size so the "short page => last page"
    stop condition is correct.
    """
    meta = _layer_metadata(layer_url)
    page = page_size or meta.get("maxRecordCount") or 1000
    fields = meta.get("fields", [])
    fmt = "geojson" if geometry else "json"

    features, offset = [], 0
    while True:
        params = {
            "where": where,
            "outFields": out_fields,
            "returnGeometry": "true" if geometry else "false",
            "resultOffset": offset,
            "resultRecordCount": page,
            "f": fmt,
        }
        if geometry:
            params["outSR"] = 4326
        data = _get_json(f"{layer_url}/query", params)
        batch = data.get("features", [])
        features.extend(batch)
        if verbose and len(features) > page:
            print(f"      ...{len(features)} records", flush=True)
        # Last page when the server returns fewer than a full page (or nothing).
        if len(batch) < page or not batch:
            break
        offset += len(batch)
    return features, fields


def _features_to_dataframe(features, fields) -> pd.DataFrame:
    df = pd.DataFrame([f.get("attributes", {}) for f in features])
    # ArcGIS returns date fields as epoch-milliseconds; convert to datetime so
    # downstream pd.to_datetime(...) calls behave like they did on the CSVs.
    date_cols = [
        f["name"] for f in fields
        if f.get("type") == "esriFieldTypeDate" and f["name"] in df.columns
    ]
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], unit="ms", errors="coerce")
    return df


def _features_to_geodataframe(features):
    import geopandas as gpd
    if not features:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")


def fetch_table(layer_url, where="1=1", out_fields="*", verbose=True) -> pd.DataFrame:
    """Fetch an ArcGIS layer as a plain (attributes-only) DataFrame."""
    feats, fields = _query_features(layer_url, where, out_fields, geometry=False, verbose=verbose)
    return _features_to_dataframe(feats, fields)


def fetch_geodataframe(layer_url, where="1=1", out_fields="*", verbose=True):
    """Fetch an ArcGIS layer (with geometry) as a GeoDataFrame in EPSG:4326."""
    feats, _ = _query_features(layer_url, where, out_fields, geometry=True, verbose=verbose)
    return _features_to_geodataframe(feats)


def feature_count(layer_url, where="1=1") -> int:
    data = _get_json(f"{layer_url}/query",
                     {"where": where, "returnCountOnly": "true", "f": "json"})
    return int(data.get("count", 0))


# ---------------------------------------------------------------------------
# ArcGIS Hub CDN fallback (used when the maps2 service host is unreachable)
# ---------------------------------------------------------------------------
def _hub_cdn_download(item_id, fmt, layers=None) -> bytes:
    """Download a dataset export from the ArcGIS Hub CDN; return raw bytes.

    ``fmt`` is ``"csv"`` or ``"geojson"``. ``layers`` optionally selects a
    sublayer index for multi-layer services. The CDN occasionally answers 202
    while it (re)generates the export, so we retry on non-200 / empty bodies.
    """
    url = _HUB_CDN.format(item_id=item_id, fmt=fmt)
    params = {} if layers is None else {"layers": layers}
    last_err = None
    for attempt in range(_RETRIES):
        try:
            resp = _SESSION.get(url, params=params, timeout=_TIMEOUT)
            # 200 with a non-empty body is a ready export; anything else (202
            # "generating", transient 5xx) is retried.
            if resp.status_code == 200 and resp.content:
                return resp.content
            last_err = RuntimeError(f"HTTP {resp.status_code} (len={len(resp.content)})")
        except requests.RequestException as exc:
            last_err = exc
        if attempt < _RETRIES - 1:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Hub CDN download failed for item {item_id} ({fmt}): {last_err}")


def fetch_hub_table(item_id, layers=None) -> pd.DataFrame:
    """Fetch a dataset as a DataFrame from the Hub CDN (CSV export)."""
    import io
    raw = _hub_cdn_download(item_id, "csv", layers=layers)
    return pd.read_csv(io.BytesIO(raw), low_memory=False)


def fetch_hub_geodataframe(item_id, layers=None):
    """Fetch a dataset as a GeoDataFrame from the Hub CDN (GeoJSON export)."""
    import io
    import geopandas as gpd
    raw = _hub_cdn_download(item_id, "geojson", layers=layers)
    return gpd.read_file(io.BytesIO(raw))


# ---------------------------------------------------------------------------
# Caching wrappers
# ---------------------------------------------------------------------------
def _cached_table(filename, fetch_fn, refresh=False, hub_item_id=None, hub_layers=None) -> pd.DataFrame:
    path = RAW_DIR / filename
    if path.exists() and not refresh:
        print(f"  [cache] {path.name}")
        return pd.read_csv(path, low_memory=False)
    try:
        df = fetch_fn()
    except Exception as exc:  # primary (maps2) fetch failed
        # Before giving up, try the Hub CDN copy if we know the item id — it
        # lives on a different host that survives maps2 outages.
        if hub_item_id is not None:
            try:
                print(f"  [warn] API fetch failed ({exc}); trying Hub CDN for {path.name}")
                df = fetch_hub_table(hub_item_id, layers=hub_layers)
            except Exception as cdn_exc:
                exc = cdn_exc
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(path, index=False)
                print(f"  [saved] {path.name}  ({len(df):,} rows, via Hub CDN)")
                return df
        if path.exists():  # last resort: stale local cache
            print(f"  [warn] fetch failed ({exc}); using cached {path.name}")
            return pd.read_csv(path, low_memory=False)
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  [saved] {path.name}  ({len(df):,} rows)")
    return df


def _cached_geo(filename, fetch_fn, refresh=False, hub_item_id=None, hub_layers=None):
    import geopandas as gpd
    path = RAW_DIR / filename
    if path.exists() and not refresh:
        print(f"  [cache] {path.name}")
        return gpd.read_file(path)
    try:
        gdf = fetch_fn()
    except Exception as exc:
        if hub_item_id is not None:
            try:
                print(f"  [warn] API fetch failed ({exc}); trying Hub CDN for {path.name}")
                gdf = fetch_hub_geodataframe(hub_item_id, layers=hub_layers)
            except Exception as cdn_exc:
                exc = cdn_exc
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                gdf.to_file(path, driver="GeoJSON")
                print(f"  [saved] {path.name}  ({len(gdf):,} features, via Hub CDN)")
                return gdf
        if path.exists():
            print(f"  [warn] fetch failed ({exc}); using cached {path.name}")
            return gpd.read_file(path)
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GeoJSON")
    print(f"  [saved] {path.name}  ({len(gdf):,} features)")
    return gdf


# ---------------------------------------------------------------------------
# High-level dataset loaders  (these are what the pipeline scripts call)
# ---------------------------------------------------------------------------
def load_311(year, rodent_only=False, refresh=False) -> pd.DataFrame:
    """Load one year of 311 City Service Requests.

    ``rodent_only=True`` applies the rodent filter server-side (far smaller
    download). Date columns come back as proper datetimes.
    """
    if year not in SR_YEAR_LAYER:
        raise ValueError(f"No 311 layer for {year}; available: {sorted(SR_YEAR_LAYER)}")
    url = f"{SERVICE_REQUESTS_FS}/{SR_YEAR_LAYER[year]}"
    where = RODENT_WHERE if rodent_only else "1=1"
    tag = "rodent_complaints" if rodent_only else "City_Service_Requests"
    fname = f"311_{tag}_in_{year}.csv"
    print(f"  311 {('rodent ' if rodent_only else '')}requests {year} "
          f"(layer {SR_YEAR_LAYER[year]})")
    return _cached_table(fname, lambda: fetch_table(url, where), refresh=refresh)


def load_rodent_complaints(year, refresh=False) -> pd.DataFrame:
    """Rodent 311 complaints for one year (server-side filtered)."""
    return load_311(year, rodent_only=True, refresh=refresh)


def load_vacant_buildings(refresh=False):
    return _cached_geo("Vacant_and_Blighted_Building_Footprints.geojson",
                       lambda: fetch_geodataframe(VACANT_BUILDINGS), refresh=refresh)


def load_trash_points(refresh=False):
    return _cached_geo("Trash_and_Recycling_Collection_Points.geojson",
                       lambda: fetch_geodataframe(TRASH_POINTS), refresh=refresh)


def load_parks(refresh=False):
    return _cached_geo("Parks_and_Recreation_Areas.geojson",
                       lambda: fetch_geodataframe(PARKS), refresh=refresh)


def load_public_housing(refresh=False):
    """Public Housing Areas (polygons).

    Currently retired upstream (the DC sublayer returns 404); raises unless a
    prior cache exists. Callers should guard with try/except and treat a
    failure as "feature unavailable".
    """
    return _cached_geo("Public_Housing_Areas.geojson",
                       lambda: fetch_geodataframe(PUBLIC_HOUSING), refresh=refresh)


def load_census_tracts(refresh=False):
    """DC 2020 census tracts (polygons, EPSG:4326). TRACT / GEOID identifiers."""
    return _cached_geo("Census_Tracts_in_2020.geojson",
                       lambda: fetch_geodataframe(CENSUS_TRACTS_2020), refresh=refresh)


def load_tree_canopy(refresh=False):
    """Urban tree canopy at parcel level, 2020 (polygons).

    Only geometry + canopy fields are pulled (the layer has ~137k parcels and
    60+ columns). Canopy percentage is ``TCAN_PCT``.
    """
    return _cached_geo(
        "Urban_Tree_Canopy_at_Parcel_Level_in_2020.geojson",
        lambda: fetch_geodataframe(
            TREE_CANOPY_PARCEL_2020,
            out_fields="SSL,SQUARE,LOT,TCAN_PCT,TCAN_AC,UTC_PCT,GIS_ID"),
        refresh=refresh,
    )


def load_street_trees(refresh=False):
    """Urban Forestry street trees (~220k points). LONGITUDE/LATITUDE columns
    are derived from geometry for convenience."""
    def _fetch():
        gdf = fetch_geodataframe(STREET_TREES)
        if len(gdf):
            gdf["LONGITUDE"] = gdf.geometry.x
            gdf["LATITUDE"] = gdf.geometry.y
        return gdf
    return _cached_geo("Urban_Forestry_Street_Trees.geojson", _fetch, refresh=refresh)


def load_built_environment(refresh=False) -> pd.DataFrame:
    """Built Environment Indicators (census-tract level, tabular)."""
    return _cached_table("Built_Environment_Indicators.csv",
                         lambda: fetch_table(BUILT_ENVIRONMENT), refresh=refresh)


# ---------------------------------------------------------------------------
# Census demographics: decennial population (keyless) + ACS (key required)
# ---------------------------------------------------------------------------
# DC is its own state (FIPS 11) and a single county (FIPS 001).
DC_STATE_FIPS = "11"
DC_COUNTY_FIPS = "001"
# ACS 5-year availability window (used to clamp requested years to a real release).
EARLIEST_ACS5_YEAR = 2013
LATEST_ACS5_YEAR = 2023
_CENSUS_ACS5_URL = "https://api.census.gov/data/{year}/acs/acs5"
# ACS 5-year detail-table variables we request, then fold into friendly columns.
_ACS_GET_VARS = [
    "B01003_001E",  # total population
    "B17001_001E",  # poverty: universe (pop. for whom poverty is determined)
    "B17001_002E",  # poverty: income in past 12 months below poverty level
    "B15003_001E",  # education: population 25 years and over
    "B15003_022E",  # bachelor's degree
    "B15003_023E",  # master's degree
    "B15003_024E",  # professional school degree
    "B15003_025E",  # doctorate degree
]


def load_tract_population(refresh=False) -> pd.DataFrame:
    """Per-tract population & density from the cached 2020 decennial layer.

    Keyless and always available — it reads the same Census Tracts layer used
    elsewhere in the pipeline. Returns a tidy table keyed by the 11-digit
    ``GEOID`` with total population, land area (km^2), and population density
    (people per km^2). This is the human-**exposure** denominator the
    observation-process model needs (Wave 2), and does not depend on the Census
    API key that ACS poverty/education require.
    """
    tracts = load_census_tracts(refresh=refresh)
    out = pd.DataFrame({"GEOID": tracts["GEOID"].astype(str).str.zfill(11)})
    pop = None
    for col in ("P0010001", "POP100"):
        if col in tracts.columns:
            pop = pd.to_numeric(tracts[col], errors="coerce")
            break
    if pop is None:
        raise KeyError(
            "No decennial population column (P0010001/POP100) in the census tracts layer"
        )
    out["tract_population"] = pop.to_numpy()
    if "ALAND" in tracts.columns:
        land_km2 = pd.to_numeric(tracts["ALAND"], errors="coerce") / 1_000_000.0
    else:
        land_km2 = pd.Series(np.nan, index=tracts.index)
    out["tract_land_km2"] = land_km2.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        density = out["tract_population"] / out["tract_land_km2"]
    out["population_density"] = density.replace([np.inf, -np.inf], np.nan)
    return out


def _acs_year_for(data_year: int) -> int:
    """Map a calendar year to the nearest available ACS 5-year release."""
    return max(EARLIEST_ACS5_YEAR, min(int(data_year), LATEST_ACS5_YEAR))


def _fetch_census_acs(acs_year: int, api_key: str) -> pd.DataFrame:
    """Fetch one ACS 5-year release for all DC tracts and fold into friendly columns."""
    url = _CENSUS_ACS5_URL.format(year=acs_year)
    params = {
        "get": "NAME," + ",".join(_ACS_GET_VARS),
        "for": "tract:*",
        "in": f"state:{DC_STATE_FIPS} county:{DC_COUNTY_FIPS}",
        "key": api_key,
    }
    data = _get_json(url, params)  # Census returns a list-of-lists (header + rows)
    header, *rows = data
    raw = pd.DataFrame(rows, columns=header)
    num = raw[_ACS_GET_VARS].apply(pd.to_numeric, errors="coerce")

    out = pd.DataFrame()
    out["GEOID"] = (raw["state"] + raw["county"] + raw["tract"]).str.zfill(11)
    out["acs_year"] = acs_year
    out["acs_population"] = num["B01003_001E"]
    pov_universe = num["B17001_001E"].replace(0, np.nan)
    out["poverty_rate"] = 100.0 * num["B17001_002E"] / pov_universe
    edu_universe = num["B15003_001E"].replace(0, np.nan)
    bach_plus = num[["B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E"]].sum(axis=1)
    out["pct_bachelors_plus"] = 100.0 * bach_plus / edu_universe
    return out


def load_census_acs(years=None, api_key=None, refresh=False) -> pd.DataFrame:
    """ACS 5-year socioeconomics (poverty, education, population) by tract x year.

    Requires a free Census API key — pass ``api_key=...`` or set ``CENSUS_API_KEY``
    (sign up: https://api.census.gov/data/key_signup.html). Each requested data
    year is mapped to the nearest available ACS 5-year release and cached under
    ``data/raw/acs5_tract_<year>.csv``. Raises ``RuntimeError`` when no key is
    configured, so callers can fall back to keyless ``load_tract_population``.

    Returns columns: ``year, acs_year, GEOID, acs_population, poverty_rate,
    pct_bachelors_plus`` (one row per requested year x tract).
    """
    key = api_key or os.environ.get("CENSUS_API_KEY")
    if not key:
        raise RuntimeError(
            "Census API key required for ACS poverty/education. Set CENSUS_API_KEY "
            "or pass api_key=... (free key: https://api.census.gov/data/key_signup.html)."
        )
    if years is None:
        years = list(range(2015, 2025))
    years = list(years)
    frames = []
    for acs_year in sorted({_acs_year_for(y) for y in years}):
        df = _cached_table(
            f"acs5_tract_{acs_year}.csv",
            lambda y=acs_year: _fetch_census_acs(y, key),
            refresh=refresh,
        )
        df["GEOID"] = df["GEOID"].astype(str).str.zfill(11)
        frames.append(df)
    acs = pd.concat(frames, ignore_index=True)
    # Expand back to one row per requested calendar year via the release mapping.
    mapping = pd.DataFrame({"year": years})
    mapping["acs_year"] = mapping["year"].map(_acs_year_for)
    return mapping.merge(acs, on="acs_year", how="left")


def load_building_permits(years=None, new_construction_only=True, refresh=False) -> pd.DataFrame:
    """Building permits across the requested years (default: 2019 onward).

    ``new_construction_only=True`` filters server-side to new-building
    CONSTRUCTION permits.
    """
    if years is None:
        years = [y for y in PERMIT_YEAR_LAYER if y >= 2019]
    where = NEW_CONSTRUCTION_WHERE if new_construction_only else "1=1"
    tag = "new_construction" if new_construction_only else "all"
    frames = []
    for year in sorted(years):
        if year not in PERMIT_YEAR_LAYER:
            print(f"  [skip] no permit layer for {year}")
            continue
        url = f"{DCRA_PERMITS_FS}/{PERMIT_YEAR_LAYER[year]}"
        print(f"  building permits {year} (layer {PERMIT_YEAR_LAYER[year]})")
        df = _cached_table(
            f"dc_building_permits_{tag}_{year}.csv",
            lambda u=url, w=where: fetch_table(u, w),
            refresh=refresh,
        )
        if len(df):
            df["permit_year"] = year
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# CLI connectivity self-test
# ---------------------------------------------------------------------------
def _selftest():
    print("=" * 60)
    print("DC Open Data API connectivity check")
    print("=" * 60)
    # (label, url, where, required)
    checks = [
        ("311 rodent complaints 2024", f"{SERVICE_REQUESTS_FS}/{SR_YEAR_LAYER[2024]}", RODENT_WHERE, True),
        ("Vacant & blighted buildings", VACANT_BUILDINGS, "1=1", True),
        ("Trash & recycling points", TRASH_POINTS, "1=1", True),
        ("Parks & recreation areas", PARKS, "1=1", True),
        ("Census tracts 2020", CENSUS_TRACTS_2020, "1=1", True),
        ("Street trees", STREET_TREES, "1=1", True),
        ("Tree canopy parcels 2020", TREE_CANOPY_PARCEL_2020, "1=1", True),
        ("Built environment indicators", BUILT_ENVIRONMENT, "1=1", True),
        ("New-construction permits 2024", f"{DCRA_PERMITS_FS}/{PERMIT_YEAR_LAYER[2024]}", NEW_CONSTRUCTION_WHERE, True),
        # Optional: retired upstream, pipeline degrades gracefully without it.
        ("Public housing areas (optional)", PUBLIC_HOUSING, "1=1", False),
    ]
    ok = True
    for label, url, where, required in checks:
        try:
            n = feature_count(url, where)
            print(f"  OK   {label:<34} {n:>8,} records")
        except Exception as exc:
            if required:
                ok = False
                print(f"  FAIL {label:<34} {str(exc)[:80]}")
            else:
                print(f"  SKIP {label:<34} unavailable upstream (feature optional)")
    print("=" * 60)
    print("All required endpoints reachable."
          if ok else "Some required endpoints failed (see above).")
    return ok


if __name__ == "__main__":
    _selftest()
