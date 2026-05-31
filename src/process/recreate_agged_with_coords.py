#!/usr/bin/env python3
"""
Recreate the aggregated dataframe from rodent_population_nb.ipynb but preserve latitude and longitude

DEPRECATED — superseded by ``src/process/build_panel.py``.
This script's ``groupby(...).agg(...)`` only emits ZIP x quarter cells that had a
complaint, silently dropping every zero-count cell (research-integration roadmap
audit B2), and it averages distance features over complaint locations (B7). Use
``build_panel.py`` (canonical unit = census tract) instead; it materializes the
full unit x quarter grid with true zeros and fixed-centroid covariate distances.
Kept only for reference / reproducing the legacy ``improved_model_data_with_coords.csv``.
"""

import sys
from pathlib import Path

# Allow running directly: add the repo root so `src.*` imports resolve.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree
import warnings
warnings.filterwarnings("ignore")

from src.ingest.dc_open_data import (
    load_rodent_complaints, load_vacant_buildings, load_trash_points,
)
from src.paths import INTERIM_DIR

print("Recreating aggregated dataframe with coordinates...")
print("="*60)

# Load rodent complaints from 2015 to 2024 (filtered server-side via the API)
years = list(range(2015, 2025))
data_by_year = []

print("Loading 311 rodent data by year from DC Open Data API...")
for year in years:
    try:
        df = load_rodent_complaints(year)
        df["Year"] = year
        data_by_year.append(df)
        print(f"  Loaded {year}: {len(df)} rodent records")
    except Exception as e:
        print(f"  Could not load {year}: {e}")

# Align all datasets to common columns
common_cols = set(data_by_year[0].columns)
for df in data_by_year[1:]:
    common_cols &= set(df.columns)
common_cols = list(common_cols)
aligned_dfs = [df[common_cols] for df in data_by_year]

# Combine all years into one DataFrame
data_all = pd.concat(aligned_dfs, ignore_index=True)
print(f"Combined data shape: {data_all.shape}")

# Poverty data by ZIP Code
poverty_data = pd.DataFrame({
    "ZIPCODE": [20020, 20019, 20032, 20024, 20017, 20006, 20002, 20018, 20010, 20037,
                 20005, 20001, 20011, 20003, 20009, 20008, 20036, 20012, 20016, 20007,
                 20064, 20004, 20015, 20057, 20052],
    "poverty_rate": [25.97, 25.37, 21.52, 21.30, 15.36, 15.17, 14.57, 14.32, 13.33, 12.69,
                      11.06, 10.97, 9.77, 9.44, 8.50, 7.62, 7.57, 6.92, 6.75, 6.56,
                      3.26, 3.19, 2.40, 1.67, 0.61]
})

# Filter for rodent-related service requests
print("Filtering for rodent complaints...")
rodents = data_all[
    data_all["SERVICECODEDESCRIPTION"].str.lower().str.contains("rodent", na=False)
].copy()
print(f"Rodent complaints: {len(rodents)}")

# Merge in poverty rate using ZIP code (drop complaints with no ZIP first)
rodents = rodents.dropna(subset=["ZIPCODE"])
rodents["ZIPCODE"] = rodents["ZIPCODE"].astype(int)
rodents = rodents.merge(poverty_data, on="ZIPCODE", how="left")
rodents["poverty_rate_missing"] = rodents["poverty_rate"].isna()
rodents["poverty_rate"] = rodents["poverty_rate"].fillna(0)

# Preserve SERVICEORDERDATE for monthly aggregation later
rodents["SERVICEORDERDATE"] = pd.to_datetime(rodents["SERVICEORDERDATE"], errors='coerce')

# Drop irrelevant columns (SERVICEORDERDATE preserved)
cols_to_drop = ["SERVICECODEDESCRIPTION", "SERVICECALLCOUNT", "SERVICETYPECODEDESCRIPTION", "SERVICEREQUESTID", 
                "SERVICEDUEDATE", "SERVICECODE", "PRIORITY", "GIS_ID", "ORGANIZATIONACRONYM", "INSPECTORNAME", 
                "CREATED", "SERVICEORDERSTATUS", "CITY", "STATUS_CODE", 'MARADDRESSREPOSITORYID', "STATE", 
                'ADDDATE', 'GLOBALID', 'OBJECTID', "RESOLUTIONDATE"]
rodents.drop(columns=[col for col in cols_to_drop if col in rodents.columns], inplace=True)

# Drop rows with invalid coordinates
rodents = rodents.dropna(subset=["LATITUDE", "LONGITUDE"])
print(f"After dropping invalid coordinates: {len(rodents)}")

# Load and prepare geospatial vacant building dataset (DC API; EPSG:4326)
print("Loading geospatial data from DC Open Data API...")
vacant_land_gdf = load_vacant_buildings()
rodents_gdf = gpd.GeoDataFrame(rodents, geometry=gpd.points_from_xy(rodents["LONGITUDE"], rodents["LATITUDE"]))
rodents_gdf.set_crs(epsg=4326, inplace=True)

# Load and prepare geospatial trash pickup points
trash_location = load_trash_points()

# Project to metric CRS for distance calculations
rodents_proj = rodents_gdf.to_crs(epsg=3857)
vacant_proj = vacant_land_gdf.to_crs(epsg=3857)

# Add 50 meter buffer to vacant buildings
vacant_proj['buffer'] = vacant_proj.buffer(50)

# Add distance to nearest vacant building
def add_nearest_vacant_fast(rodents_gdf, vacant_gdf):
    vacant_gdf = vacant_gdf.copy()
    rodents_gdf = rodents_gdf.copy()
    vacant_gdf["centroid_geom"] = vacant_gdf.geometry.centroid
    vacant_coords = np.column_stack((vacant_gdf.centroid_geom.x.values, vacant_gdf.centroid_geom.y.values))
    rodent_coords = np.column_stack((rodents_gdf.geometry.x.values, rodents_gdf.geometry.y.values))
    tree = cKDTree(vacant_coords)
    distances, indices = tree.query(rodent_coords, k=1)
    rodents_gdf["distance_to_vacant_m"] = distances
    rodents_gdf["nearest_vacant_geom"] = vacant_gdf.iloc[indices]["centroid_geom"].values
    return rodents_gdf

# Add distance to nearest trash pickup point
def add_nearest_trash_feature(complaints_gdf, trash_gdf):
    complaints_gdf = complaints_gdf.to_crs(epsg=3857).copy()
    trash_gdf = trash_gdf.to_crs(epsg=3857).copy()
    trash_coords = np.column_stack((trash_gdf.geometry.x.values, trash_gdf.geometry.y.values))
    complaint_coords = np.column_stack((complaints_gdf.geometry.x.values, complaints_gdf.geometry.y.values))
    tree = cKDTree(trash_coords)
    dists, _ = tree.query(complaint_coords, k=1)
    complaints_gdf["distance_to_trash_m"] = dists
    return complaints_gdf.to_crs(epsg=4326)

print("Adding spatial features...")
rodents_proj = add_nearest_vacant_fast(rodents_proj, vacant_proj)
rodents_proj = add_nearest_trash_feature(rodents_proj, trash_location)

# Aggregate data by quarter and ward for Bayesian modeling
print("Aggregating data by quarter, ward, and ZIP code...")
rodents_proj["quarter"] = rodents_proj["SERVICEORDERDATE"].dt.to_period("Q").dt.to_timestamp()

# MODIFIED AGGREGATION: Include latitude and longitude as mean values
agged = rodents_proj.groupby(['WARD', 'quarter', 'ZIPCODE']).agg({
    'distance_to_vacant_m': 'mean',
    'distance_to_trash_m': 'mean',
    'poverty_rate': 'mean',
    'LATITUDE': 'mean',  # ADDED: Preserve latitude
    'LONGITUDE': 'mean', # ADDED: Preserve longitude
    'geometry': 'count'
}).reset_index()
agged = agged.rename(columns={'geometry': 'complaint_count'})

# Add ZIP code categorical index
agged["zip_index"] = agged["ZIPCODE"].astype("category").cat.codes.astype(np.int32)

# Add year and quarter indices for modeling
agged['year'] = agged['quarter'].dt.year
agged['quarter_num'] = agged['quarter'].dt.quarter
agged['quarter_index'] = (agged['year'] - agged['year'].min()) * 4 + agged['quarter_num'] - 1
agged['ward_index'] = agged['WARD'].astype("category").cat.codes.astype(np.int32)
agged['year_index'] = agged['year'] - agged['year'].min()

# Standardize features
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
agged['distance_to_vacant_m_scaled'] = scaler.fit_transform(agged[['distance_to_vacant_m']])
agged['distance_to_trash_m_scaled'] = scaler.fit_transform(agged[['distance_to_trash_m']])
agged['poverty_rate_scaled'] = scaler.fit_transform(agged[['poverty_rate']])

print(f"Final aggregated data shape: {agged.shape}")
print(f"Columns: {list(agged.columns)}")

# Save the enhanced aggregated data
out_path = INTERIM_DIR / "improved_model_data_with_coords.csv"
agged.to_csv(out_path, index=False)
print(f"Saved: {out_path}")

# Summary statistics
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)
print(f"Total observations: {len(agged)}")
print(f"Unique ZIP codes: {agged['ZIPCODE'].nunique()}")
print(f"Unique wards: {agged['WARD'].nunique()}")
print(f"Time period: {agged['quarter'].min()} to {agged['quarter'].max()}")
print(f"Coordinate range:")
print(f"  Latitude: {agged['LATITUDE'].min():.4f} to {agged['LATITUDE'].max():.4f}")
print(f"  Longitude: {agged['LONGITUDE'].min():.4f} to {agged['LONGITUDE'].max():.4f}")

print("\n" + "="*60)
print("AGGREGATED DATA WITH COORDINATES CREATED SUCCESSFULLY!")
print("="*60)
print("Next steps:")
print("1. Use this data for census tract assignment")
print("2. Run the join_datasets.py script with the new data")
print("3. Update your Bayesian model with census tract features") 