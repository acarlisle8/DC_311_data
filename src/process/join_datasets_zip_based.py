#!/usr/bin/env python3
"""
Join all datasets from the datasets folder with existing data for Bayesian hierarchical model
Modified to handle ZIP code level aggregation and census tract assignment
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
    load_rodent_complaints, load_built_environment, load_street_trees,
    load_tree_canopy, load_parks, load_public_housing, load_census_tracts,
)
from src.paths import INTERIM_DIR, PROCESSED_DIR

MODEL_DATA = INTERIM_DIR / "improved_model_data.csv"
ENHANCED_OUT = PROCESSED_DIR / "enhanced_model_data.csv"

print("Loading existing model data...")
agged = pd.read_csv(MODEL_DATA)

print(f"Existing data shape: {agged.shape}")
print(f"Columns: {list(agged.columns)}")

# ============================================================================
# GET ZIP CODE CENTROIDS
# ============================================================================

print("\n" + "="*60)
print("GETTING ZIP CODE CENTROIDS")
print("="*60)

# We need to get representative coordinates for each ZIP code
# Let's use the original 311 data to get ZIP code centroids

print("Loading original 311 data to get ZIP code centroids...")
try:
    # Load a sample of the original data to get coordinates
    sample_data = []
    for year in [2020, 2021, 2022]:  # Use recent years
        try:
            # Rodent complaints (server-filtered via the API) provide
            # representative coordinates for each ZIP code.
            rodent_data = load_rodent_complaints(year)
            if len(rodent_data) > 0:
                sample_data.append(rodent_data[['ZIPCODE', 'LATITUDE', 'LONGITUDE']].dropna())
        except Exception as e:
            print(f"  Could not load {year} data: {e}")
    
    if sample_data:
        all_coords = pd.concat(sample_data, ignore_index=True)
        print(f"  Loaded {len(all_coords)} coordinate records")
        
        # Get ZIP code centroids
        zip_centroids = all_coords.groupby('ZIPCODE').agg({
            'LATITUDE': 'mean',
            'LONGITUDE': 'mean'
        }).reset_index()
        
        print(f"  Created centroids for {len(zip_centroids)} ZIP codes")
        
        # Merge centroids with main data
        agged = agged.merge(zip_centroids, on='ZIPCODE', how='left')
        
        # Check how many ZIP codes got coordinates
        coords_missing = agged['LATITUDE'].isna().sum()
        print(f"  ZIP codes without coordinates: {coords_missing}")
        
    else:
        print("  No coordinate data found, will use alternative approach")
        # Create dummy coordinates (we'll handle this later)
        agged['LATITUDE'] = 38.9072  # DC approximate center
        agged['LONGITUDE'] = -77.0369
        
except Exception as e:
    print(f"  Error loading coordinate data: {e}")
    # Use DC center coordinates as fallback
    agged['LATITUDE'] = 38.9072
    agged['LONGITUDE'] = -77.0369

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

# 6. Census Tracts
print("\n6. Processing Census Tracts...")
try:
    census_tracts = load_census_tracts()
    print(f"  Shape: {census_tracts.shape}")
    print(f"  Columns: {list(census_tracts.columns)}")
    
    # Check for tract identifier columns
    tract_cols = [col for col in census_tracts.columns if any(x in col.lower() for x in ['tract', 'geoid', 'fips'])]
    if tract_cols:
        print(f"  Tract identifier columns found: {tract_cols}")
        # Use the first tract column as the main identifier
        census_tracts['TRACT_ID'] = census_tracts[tract_cols[0]]
    else:
        print("  No tract identifier found, using index")
        census_tracts['TRACT_ID'] = census_tracts.index.astype(str)
        
except Exception as e:
    print(f"  Error loading Census Tracts: {e}")
    census_tracts = None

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

# Add census tract assignment
if census_tracts is not None:
    print("Adding census tract assignment...")
    
    # Ensure both datasets are in the same CRS
    census_tracts_proj = census_tracts.to_crs('EPSG:4326')
    
    # Create a clean GeoDataFrame with just tract ID and geometry
    tracts_for_join = gpd.GeoDataFrame(
        census_tracts_proj[['TRACT_ID', 'geometry']].copy(),
        crs='EPSG:4326'
    )
    
    # Spatial join to assign census tracts to ZIP code centroids
    tract_join = gpd.sjoin(agged_gdf, tracts_for_join, how='left', predicate='within')
    
    # Get the tract ID for each ZIP code
    tract_assignment = tract_join[['ZIPCODE', 'TRACT_ID']].drop_duplicates()
    
    # Merge back to main dataset
    agged = agged.merge(tract_assignment, on='ZIPCODE', how='left')
    
    # For ZIP codes that didn't get assigned (outside tract boundaries), use nearest tract
    missing_tracts = agged[agged['TRACT_ID'].isna()]
    if len(missing_tracts) > 0:
        print(f"  {len(missing_tracts)} ZIP codes outside tract boundaries, using nearest tract...")
        
        missing_gdf = gpd.GeoDataFrame(
            missing_tracts, 
            geometry=gpd.points_from_xy(missing_tracts['LONGITUDE'], missing_tracts['LATITUDE']),
            crs='EPSG:4326'
        )
        
        # Find nearest tract for each ZIP code
        nearest_tracts = gpd.sjoin_nearest(missing_gdf, tracts_for_join, 
                                         how='left', max_distance=10000)  # 10km max distance
        
        # Update the main dataset
        for idx, row in nearest_tracts.iterrows():
            mask = agged['ZIPCODE'] == row['ZIPCODE']
            agged.loc[mask, 'TRACT_ID'] = row['TRACT_ID']
    
    print(f"  Census tract assignment completed. {agged['TRACT_ID'].notna().sum()} ZIP codes assigned to tracts")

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
    
    # Aggregate tree canopy data by ZIP code
    if 'tree_canopy' in joined.columns:
        tree_canopy_agg = joined.groupby('ZIPCODE')['tree_canopy'].mean().reset_index()
        agged = agged.merge(tree_canopy_agg, on='ZIPCODE', how='left')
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
        
        # Count trees within 1km of each ZIP code centroid
        trees_proj = trees_gdf.to_crs('EPSG:3857')
        tree_coords = np.column_stack((trees_proj.geometry.x, trees_proj.geometry.y))
        
        # Count trees within 1km buffer
        tree_counts = []
        for point in point_coords:
            count = len(tree.query_ball_point(point, 1000))
            tree_counts.append(count)
        
        agged['street_trees_1km'] = tree_counts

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

if 'street_trees_1km' in agged.columns:
    agged['tree_density'] = agged['street_trees_1km'] / 1000  # trees per meter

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
if 'street_trees_1km' in agged.columns:
    new_features.append('street_trees_1km')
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

# Note: Census tract (TRACT_ID) is categorical and doesn't need standardization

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
print("Key additions:")
print("- Census tract assignment (TRACT_ID) - primary spatial unit")
print("- ZIP code preserved for compatibility")
print("- ZIP code centroids for spatial operations")
print("- Spatial features: parks, housing, trees, tree canopy")
print("- Built environment indicators")
print("- Seasonal and temporal features")
print("\nNext steps:")
print("1. Review the enhanced dataset")
print("2. Update your Bayesian model to use census tracts as primary spatial unit")
print("3. Run the improved model with enhanced data") 