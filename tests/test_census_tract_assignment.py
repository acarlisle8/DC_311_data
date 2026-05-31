#!/usr/bin/env python3
"""
Test script to verify census tract assignment works correctly
"""

import sys
from pathlib import Path

# Allow running directly: add the repo root so `src.*` imports resolve.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import geopandas as gpd
import numpy as np

from src.ingest.dc_open_data import load_rodent_complaints, load_census_tracts

print("Testing Census Tract Assignment...")
print("="*50)

# Load a representative point dataset (2015 rodent complaints) from the API
print("Loading 311 rodent complaints (2015) from DC Open Data API...")
agged = load_rodent_complaints(2015)
print(f"Data shape: {agged.shape}")

# Load census tracts from the API
print("\nLoading census tracts from DC Open Data API...")
census_tracts = load_census_tracts()
print(f"Census tracts shape: {census_tracts.shape}")
print(f"Census tracts columns: {list(census_tracts.columns)}")

# Check for tract identifier columns
tract_cols = [col for col in census_tracts.columns if any(x in col.lower() for x in ['tract', 'geoid', 'fips'])]
if tract_cols:
    print(f"Tract identifier columns found: {tract_cols}")
    # Use the first tract column as the main identifier
    census_tracts['TRACT_ID'] = census_tracts[tract_cols[0]]
else:
    print("No tract identifier found, using index")
    census_tracts['TRACT_ID'] = census_tracts.index.astype(str)

# Convert main data to GeoDataFrame
print("\nConverting main data to GeoDataFrame...")
agged_gdf = gpd.GeoDataFrame(
    agged, 
    geometry=gpd.points_from_xy(agged['LONGITUDE'], agged['LATITUDE']),
    crs='EPSG:4326'
)

# Ensure both datasets are in the same CRS
census_tracts_proj = census_tracts.to_crs('EPSG:4326')

# Create a clean GeoDataFrame with just tract ID and geometry
tracts_for_join = gpd.GeoDataFrame(
    census_tracts_proj[['TRACT_ID', 'geometry']].copy(),
    crs='EPSG:4326'
)

print(f"Tracts for join shape: {tracts_for_join.shape}")

# Test spatial join with a small sample
print("\nTesting spatial join with sample data...")
sample_size = min(100, len(agged_gdf))
sample_gdf = agged_gdf.sample(n=sample_size, random_state=42)

# Spatial join to assign census tracts to points
tract_join = gpd.sjoin(sample_gdf, tracts_for_join, how='left', predicate='within')

print(f"Sample join results:")
print(f"  Total sample points: {len(sample_gdf)}")
print(f"  Points assigned to tracts: {tract_join['TRACT_ID'].notna().sum()}")
print(f"  Points without tracts: {tract_join['TRACT_ID'].isna().sum()}")

if tract_join['TRACT_ID'].notna().sum() > 0:
    print(f"  Sample tract IDs: {tract_join['TRACT_ID'].dropna().unique()[:5]}")
    
    # Show some sample assignments
    print("\nSample assignments:")
    sample_assignments = tract_join[['ZIPCODE', 'TRACT_ID', 'LATITUDE', 'LONGITUDE']].head(10)
    print(sample_assignments.to_string(index=False))

print("\n" + "="*50)
print("Census tract assignment test completed!")
print("If successful, you can now run the full join_datasets.py script.") 