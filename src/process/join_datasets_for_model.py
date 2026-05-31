#!/usr/bin/env python3
"""
Join all datasets from the datasets folder with existing data for Bayesian hierarchical model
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
    load_built_environment, load_street_trees, load_tree_canopy,
    load_parks, load_public_housing,
)
from src.paths import INTERIM_DIR, PROCESSED_DIR

MODEL_DATA = INTERIM_DIR / "improved_model_data.csv"
ENHANCED_OUT = PROCESSED_DIR / "enhanced_model_data.csv"

print("Loading existing model data...")
agged = pd.read_csv(MODEL_DATA)

print(f"Existing data shape: {agged.shape}")
print(f"Columns: {list(agged.columns)}")

# ============================================================================
# LOAD AND PROCESS EACH DATASET
# ============================================================================

print("\n" + "="*60)
print("LOADING AND PROCESSING DATASETS")
print("="*60)

# 1. Built Environment Indicators
print("\n1. Processing Built Environment Indicators...")
try:
    built_env = load_built_environment()
    print(f"  Shape: {built_env.shape}")
    print(f"  Columns: {list(built_env.columns)}")
    
    # Check for ZIP code column
    zip_cols = [col for col in built_env.columns if 'zip' in col.lower() or 'postal' in col.lower()]
    if zip_cols:
        print(f"  ZIP columns found: {zip_cols}")
        # Use the first ZIP column
        built_env['ZIPCODE'] = built_env[zip_cols[0]]
    else:
        print("  No ZIP code column found, will need spatial join")
        
except Exception as e:
    print(f"  Error loading Built Environment Indicators: {e}")
    built_env = None

# 2. Urban Forestry Street Trees
print("\n2. Processing Urban Forestry Street Trees...")
try:
    trees = load_street_trees()
    print(f"  Shape: {trees.shape}")
    print(f"  Columns: {list(trees.columns)}")
    
    # Check for coordinate columns
    coord_cols = [col for col in trees.columns if any(x in col.lower() for x in ['lat', 'lon', 'x', 'y'])]
    if coord_cols:
        print(f"  Coordinate columns found: {coord_cols}")
        
except Exception as e:
    print(f"  Error loading Urban Forestry Street Trees: {e}")
    trees = None

# 3. Urban Tree Canopy
print("\n3. Processing Urban Tree Canopy...")
try:
    tree_canopy = load_tree_canopy()
    print(f"  Shape: {tree_canopy.shape}")
    print(f"  Columns: {list(tree_canopy.columns)}")
    
except Exception as e:
    print(f"  Error loading Urban Tree Canopy: {e}")
    tree_canopy = None

# 4. Parks and Recreation Areas
print("\n4. Processing Parks and Recreation Areas...")
try:
    parks = load_parks()
    print(f"  Shape: {parks.shape}")
    print(f"  Columns: {list(parks.columns)}")
    
except Exception as e:
    print(f"  Error loading Parks and Recreation Areas: {e}")
    parks = None

# 5. Public Housing Areas
print("\n5. Processing Public Housing Areas...")
try:
    housing = load_public_housing()
    print(f"  Shape: {housing.shape}")
    print(f"  Columns: {list(housing.columns)}")
    
except Exception as e:
    print(f"  Error loading Public Housing Areas: {e}")
    housing = None

# ============================================================================
# CREATE SPATIAL FEATURES
# ============================================================================

print("\n" + "="*60)
print("CREATING SPATIAL FEATURES")
print("="*60)

# Convert agged to GeoDataFrame for spatial operations
print("Converting main data to GeoDataFrame...")
agged_gdf = gpd.GeoDataFrame(
    agged, 
    geometry=gpd.points_from_xy(agged['LONGITUDE'], agged['LATITUDE']),
    crs='EPSG:4326'
)

# Add distance to parks
if parks is not None:
    print("Adding distance to parks...")
    parks_proj = parks.to_crs('EPSG:3857')
    agged_proj = agged_gdf.to_crs('EPSG:3857')
    
    # Calculate distance to nearest park
    park_coords = np.column_stack((parks_proj.geometry.centroid.x, parks_proj.geometry.centroid.y))
    point_coords = np.column_stack((agged_proj.geometry.x, agged_proj.geometry.y))
    
    tree = cKDTree(park_coords)
    distances, _ = tree.query(point_coords, k=1)
    agged['distance_to_park_m'] = distances

# Add distance to public housing
if housing is not None:
    print("Adding distance to public housing...")
    housing_proj = housing.to_crs('EPSG:3857')
    
    # Calculate distance to nearest public housing
    housing_coords = np.column_stack((housing_proj.geometry.centroid.x, housing_proj.geometry.centroid.y))
    
    tree = cKDTree(housing_coords)
    distances, _ = tree.query(point_coords, k=1)
    agged['distance_to_public_housing_m'] = distances

# Add tree canopy coverage
if tree_canopy is not None:
    print("Adding tree canopy coverage...")
    tree_canopy_proj = tree_canopy.to_crs('EPSG:3857')
    
    # Spatial join to get tree canopy data
    joined = gpd.sjoin(agged_proj, tree_canopy_proj, how='left', predicate='intersects')
    
    # Aggregate tree canopy data by ZIP code and quarter
    if 'tree_canopy' in joined.columns:
        tree_canopy_agg = joined.groupby(['ZIPCODE', 'quarter'])['tree_canopy'].mean().reset_index()
        agged = agged.merge(tree_canopy_agg, on=['ZIPCODE', 'quarter'], how='left')
        agged['tree_canopy'] = agged['tree_canopy'].fillna(0)

# Add street tree density
if trees is not None:
    print("Adding street tree density...")
    # Check for coordinate columns
    lat_col = None
    lon_col = None
    for col in trees.columns:
        if 'lat' in col.lower():
            lat_col = col
        elif 'lon' in col.lower() or 'long' in col.lower():
            lon_col = col
    
    if lat_col and lon_col:
        trees_gdf = gpd.GeoDataFrame(
            trees, 
            geometry=gpd.points_from_xy(trees[lon_col], trees[lat_col]),
            crs='EPSG:4326'
        )
        
        # Count trees within 500m of each point
        trees_proj = trees_gdf.to_crs('EPSG:3857')
        tree_coords = np.column_stack((trees_proj.geometry.x, trees_proj.geometry.y))
        
        # Count trees within 500m buffer
        tree_counts = []
        for point in point_coords:
            count = len(tree.query_ball_point(point, 500))
            tree_counts.append(count)
        
        agged['street_trees_500m'] = tree_counts

# ============================================================================
# ADD BUILT ENVIRONMENT FEATURES
# ============================================================================

print("\n" + "="*60)
print("ADDING BUILT ENVIRONMENT FEATURES")
print("="*60)

if built_env is not None:
    print("Adding built environment indicators...")
    
    # Try to join by ZIP code
    if 'ZIPCODE' in built_env.columns:
        # Aggregate built environment data by ZIP code
        built_env_agg = built_env.groupby('ZIPCODE').agg({
            col: 'mean' for col in built_env.columns 
            if col != 'ZIPCODE' and built_env[col].dtype in ['float64', 'int64']
        }).reset_index()
        
        # Join with main data
        agged = agged.merge(built_env_agg, on='ZIPCODE', how='left', suffixes=('', '_built_env'))
        print(f"  Added {len(built_env_agg.columns)-1} built environment features")

# ============================================================================
# CREATE ADDITIONAL FEATURES
# ============================================================================

print("\n" + "="*60)
print("CREATING ADDITIONAL FEATURES")
print("="*60)

# Create interaction features
if 'distance_to_park_m' in agged.columns:
    agged['park_proximity'] = 1 / (1 + agged['distance_to_park_m'])

if 'distance_to_public_housing_m' in agged.columns:
    agged['housing_proximity'] = 1 / (1 + agged['distance_to_public_housing_m'])

if 'street_trees_500m' in agged.columns:
    agged['tree_density'] = agged['street_trees_500m'] / 500  # trees per meter

# Create seasonal features
agged['quarter'] = pd.to_datetime(agged['quarter'])
agged['month'] = agged['quarter'].dt.month
agged['season'] = pd.cut(agged['month'], bins=[0, 3, 6, 9, 12], labels=['Winter', 'Spring', 'Summer', 'Fall'])

# Create year trend
agged['year'] = agged['quarter'].dt.year
agged['year_trend'] = agged['year'] - agged['year'].min()

# ============================================================================
# STANDARDIZE NEW FEATURES
# ============================================================================

print("\n" + "="*60)
print("STANDARDIZING NEW FEATURES")
print("="*60)

from sklearn.preprocessing import StandardScaler

# Features to standardize
new_features = []
if 'distance_to_park_m' in agged.columns:
    new_features.append('distance_to_park_m')
if 'distance_to_public_housing_m' in agged.columns:
    new_features.append('distance_to_public_housing_m')
if 'street_trees_500m' in agged.columns:
    new_features.append('street_trees_500m')
if 'tree_canopy' in agged.columns:
    new_features.append('tree_canopy')

# Add built environment features
built_env_features = [col for col in agged.columns if col.endswith('_built_env')]
new_features.extend(built_env_features)

# Standardize new features
scaler = StandardScaler()
for feature in new_features:
    if feature in agged.columns:
        agged[f'{feature}_scaled'] = scaler.fit_transform(
            agged[[feature]].fillna(agged[feature].median())
        )
        print(f"  Standardized: {feature}")

# ============================================================================
# SAVE ENHANCED DATASET
# ============================================================================

print("\n" + "="*60)
print("SAVING ENHANCED DATASET")
print("="*60)

# Save the enhanced dataset
agged.to_csv(ENHANCED_OUT, index=False)
print(f"Saved: {ENHANCED_OUT}")

# Create summary of new features
new_columns = [col for col in agged.columns if col not in pd.read_csv(MODEL_DATA).columns]
print(f"\nNew features added: {len(new_columns)}")
print("New features:")
for col in new_columns:
    print(f"  - {col}")

# Summary statistics
print(f"\nFinal dataset shape: {agged.shape}")
print(f"Total features: {len(agged.columns)}")

print("\n" + "="*60)
print("DATASET JOINING COMPLETED!")
print("="*60)
print("Next steps:")
print("1. Review the enhanced dataset")
print("2. Update your Bayesian model to include new features")
print("3. Run the improved model with enhanced data") 