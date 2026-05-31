#!/usr/bin/env python3
"""
Process each 311 file individually to avoid memory issues
Purge non-rodent complaints and prepare for census tract assignment

DEPRECATED — superseded by ``src/process/build_panel.py``.
The hardcoded 25-ZIP ``poverty_data`` table below, with missing ZIPs filled as 0,
is a static snapshot that mislabels unlisted areas as "no poverty" (roadmap audit
B5). ``build_panel.py`` sources population/density from the cached decennial census
and (with a Census key) year-varying ACS poverty/education via ``load_census_acs``.
Kept for reference / reproducing the legacy individual-complaint extract.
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

print("Processing 311 files individually to avoid memory issues...")
print("="*60)

# Poverty data by ZIP Code
poverty_data = pd.DataFrame({
    "ZIPCODE": [20020, 20019, 20032, 20024, 20017, 20006, 20002, 20018, 20010, 20037,
                 20005, 20001, 20011, 20003, 20009, 20008, 20036, 20012, 20016, 20007,
                 20064, 20004, 20015, 20057, 20052],
    "poverty_rate": [25.97, 25.37, 21.52, 21.30, 15.36, 15.17, 14.57, 14.32, 13.33, 12.69,
                      11.06, 10.97, 9.77, 9.44, 8.50, 7.62, 7.57, 6.92, 6.75, 6.56,
                      3.26, 3.19, 2.40, 1.67, 0.61]
})

# Load geospatial data once (from the DC Open Data API; returned in EPSG:4326)
print("Loading geospatial data from DC Open Data API...")
vacant_land_gdf = load_vacant_buildings()
trash_location = load_trash_points()

# Functions for spatial features
def add_nearest_vacant_fast(rodents_gdf, vacant_gdf):
    vacant_gdf = vacant_gdf.copy()
    rodents_gdf = rodents_gdf.copy()
    vacant_gdf["centroid_geom"] = vacant_gdf.geometry.centroid
    vacant_coords = np.column_stack((vacant_gdf.centroid_geom.x.values, vacant_gdf.centroid_geom.y.values))
    rodent_coords = np.column_stack((rodents_gdf.geometry.x.values, rodents_gdf.geometry.y.values))
    tree = cKDTree(vacant_coords)
    distances, indices = tree.query(rodent_coords, k=1)
    rodents_gdf["distance_to_vacant_m"] = distances
    return rodents_gdf

def add_nearest_trash_feature(complaints_gdf, trash_gdf):
    complaints_gdf = complaints_gdf.to_crs(epsg=3857).copy()
    trash_gdf = trash_gdf.to_crs(epsg=3857).copy()
    trash_coords = np.column_stack((trash_gdf.geometry.x.values, trash_gdf.geometry.y.values))
    complaint_coords = np.column_stack((complaints_gdf.geometry.x.values, complaints_gdf.geometry.y.values))
    tree = cKDTree(trash_coords)
    dists, _ = tree.query(complaint_coords, k=1)
    complaints_gdf["distance_to_trash_m"] = dists
    return complaints_gdf.to_crs(epsg=4326)

# Process each year individually
years = list(range(2015, 2025))
all_rodent_data = []

for year in years:
    print(f"\nProcessing {year}...")
    
    try:
        # Load single year of rodent complaints (filtered server-side via the API)
        df = load_rodent_complaints(year)
        df["Year"] = year
        print(f"  Loaded {len(df)} rodent records (server-filtered)")

        # Defensive re-filter (no-op on already-filtered data, kept for clarity)
        rodents = df[
            df["SERVICECODEDESCRIPTION"].str.lower().str.contains("rodent", na=False)
        ].copy()
        print(f"  Found {len(rodents)} rodent complaints")
        
        if len(rodents) == 0:
            print(f"  No rodent complaints in {year}, skipping...")
            continue
        
        # Merge in poverty rate using ZIP code (drop complaints with no ZIP first)
        rodents = rodents.dropna(subset=["ZIPCODE"])
        rodents["ZIPCODE"] = rodents["ZIPCODE"].astype(int)
        rodents = rodents.merge(poverty_data, on="ZIPCODE", how="left")
        rodents["poverty_rate_missing"] = rodents["poverty_rate"].isna()
        rodents["poverty_rate"] = rodents["poverty_rate"].fillna(0)
        
        # Preserve SERVICEORDERDATE for temporal aggregation
        rodents["SERVICEORDERDATE"] = pd.to_datetime(rodents["SERVICEORDERDATE"], errors='coerce')
        
        # Drop irrelevant columns
        cols_to_drop = ["SERVICECODEDESCRIPTION", "SERVICECALLCOUNT", "SERVICETYPECODEDESCRIPTION", "SERVICEREQUESTID", 
                        "SERVICEDUEDATE", "SERVICECODE", "PRIORITY", "GIS_ID", "ORGANIZATIONACRONYM", "INSPECTORNAME", 
                        "CREATED", "SERVICEORDERSTATUS", "CITY", "STATUS_CODE", 'MARADDRESSREPOSITORYID', "STATE", 
                        'ADDDATE', 'GLOBALID', 'OBJECTID', "RESOLUTIONDATE"]
        rodents.drop(columns=[col for col in cols_to_drop if col in rodents.columns], inplace=True)
        
        # Drop rows with invalid coordinates
        rodents = rodents.dropna(subset=["LATITUDE", "LONGITUDE"])
        print(f"  After dropping invalid coordinates: {len(rodents)}")
        
        if len(rodents) == 0:
            print(f"  No valid coordinates in {year}, skipping...")
            continue
        
        # Convert to GeoDataFrame and add spatial features
        rodents_gdf = gpd.GeoDataFrame(rodents, geometry=gpd.points_from_xy(rodents["LONGITUDE"], rodents["LATITUDE"]))
        rodents_gdf.set_crs(epsg=4326, inplace=True)
        
        # Project to metric CRS for distance calculations
        rodents_proj = rodents_gdf.to_crs(epsg=3857)
        vacant_proj = vacant_land_gdf.to_crs(epsg=3857)
        
        # Add spatial features
        rodents_proj = add_nearest_vacant_fast(rodents_proj, vacant_proj)
        rodents_proj = add_nearest_trash_feature(rodents_proj, trash_location)
        
        # Convert back to regular DataFrame and add to collection
        rodents_df = pd.DataFrame(rodents_proj.drop(columns=['geometry']))
        all_rodent_data.append(rodents_df)
        
        print(f"  Processed {len(rodents_df)} rodent complaints for {year}")
        
        # Clear memory
        del df, rodents, rodents_gdf, rodents_proj
        
    except Exception as e:
        print(f"  Error processing {year}: {e}")
        continue

# Combine all processed data
if all_rodent_data:
    print(f"\nCombining all processed data...")
    data_all = pd.concat(all_rodent_data, ignore_index=True)
    print(f"Total rodent complaints: {len(data_all)}")
    
    # Save the processed individual complaint data
    out_path = INTERIM_DIR / "all_rodent_complaints_individual.csv"
    data_all.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    
    # Show summary
    print(f"\n" + "="*60)
    print("SUMMARY OF PROCESSED DATA")
    print("="*60)
    print(f"Total individual complaints: {len(data_all)}")
    print(f"Time period: {data_all['SERVICEORDERDATE'].min()} to {data_all['SERVICEORDERDATE'].max()}")
    print(f"Unique ZIP codes: {data_all['ZIPCODE'].nunique()}")
    print(f"Unique wards: {data_all['WARD'].nunique()}")
    print(f"Coordinate range:")
    print(f"  Latitude: {data_all['LATITUDE'].min():.4f} to {data_all['LATITUDE'].max():.4f}")
    print(f"  Longitude: {data_all['LONGITUDE'].min():.4f} to {data_all['LONGITUDE'].max():.4f}")
    
    print(f"\n" + "="*60)
    print("INDIVIDUAL COMPLAINT DATA PROCESSED SUCCESSFULLY!")
    print("="*60)
    print("Next steps:")
    print("1. Assign census tracts to individual complaints")
    print("2. Aggregate by census tract and quarter")
    print("3. Join with additional datasets")
    
else:
    print("No rodent data was processed successfully.") 