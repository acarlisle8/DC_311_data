#!/usr/bin/env python3
"""
Bayesian Hierarchical Model Dependencies and Basic Structure
For DC 311 Complaints Analysis
"""

# =============================================================================
# CORE BAYESIAN MODELING DEPENDENCIES
# =============================================================================

# Allow running directly: add the repo root so `src.*` imports resolve.
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

# PyMC ecosystem for Bayesian modeling
import pymc as pm
import arviz as az
import pytensor as pt
pt.config.cxx = "g++"  # For Windows compatibility

# =============================================================================
# DATA MANIPULATION AND ANALYSIS
# =============================================================================

# Core data science libraries
import pandas as pd
import numpy as np
import geopandas as gpd
from scipy import stats
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

# =============================================================================
# VISUALIZATION LIBRARIES
# =============================================================================

# Static plotting
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Interactive plotting
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# =============================================================================
# GEOSPATIAL ANALYSIS
# =============================================================================

# Spatial data handling
from shapely.geometry import Point, Polygon, LineString
import folium
from folium import plugins

# Coordinate reference systems
import pyproj
from pyproj import CRS

# =============================================================================
# STATISTICAL UTILITIES
# =============================================================================

# Machine learning utilities
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import DBSCAN
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

# Spatial statistics
from libpysal.weights import W, WSP
from libpysal.weights import Queen, Rook, KNN
from libpysal.weights import DistanceBand
from esda.moran import Moran
from esda.geary import Geary

# =============================================================================
# SYSTEM AND UTILITIES
# =============================================================================

# Warnings and logging
import warnings
warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# System utilities
import os
import sys
from pathlib import Path
import pickle
import json
from datetime import datetime, timedelta
import time

# =============================================================================
# CUSTOM FUNCTIONS FOR DATA PREPARATION
# =============================================================================

def load_311_data(years=None, rodent_only=False):
    """
    Load 311 complaint data for specified years from the DC Open Data API.

    Set ``rodent_only=True`` to filter to rodent complaints server-side
    (much smaller download).
    """
    from src.ingest.dc_open_data import load_311

    if years is None:
        years = list(range(2019, 2025))

    data_by_year = []
    for year in years:
        try:
            df = load_311(year, rodent_only=rodent_only)
            df["Year"] = year
            data_by_year.append(df)
            logger.info(f"Loaded {len(df)} records from {year}")
        except Exception as exc:
            logger.warning(f"Could not load 311 data for {year}: {exc}")
    
    if data_by_year:
        # Find common columns
        common_cols = set(data_by_year[0].columns)
        for df in data_by_year[1:]:
            common_cols &= set(df.columns)
        
        # Combine datasets
        combined_data = pd.concat([df[list(common_cols)] for df in data_by_year], 
                                ignore_index=True)
        logger.info(f"Combined dataset shape: {combined_data.shape}")
        return combined_data
    else:
        logger.error("No data files found")
        return None

def create_hierarchical_indices(df):
    """
    Create hierarchical indices for ZIP codes, quarters, and wards
    """
    # Create quarter variable
    df['SERVICEORDERDATE'] = pd.to_datetime(df['SERVICEORDERDATE'], errors='coerce')
    df['quarter'] = df['SERVICEORDERDATE'].dt.to_period('Q').dt.to_timestamp()
    
    # Create categorical indices
    df['zip_index'] = df['ZIPCODE'].astype('category').cat.codes
    df['quarter_index'] = df['quarter'].astype('category').cat.codes
    df['ward_index'] = df['WARD'].astype('category').cat.codes
    
    # Store mapping dictionaries
    zip_mapping = dict(enumerate(df['ZIPCODE'].astype('category').cat.categories))
    quarter_mapping = dict(enumerate(df['quarter'].astype('category').cat.categories))
    ward_mapping = dict(enumerate(df['WARD'].astype('category').cat.categories))
    
    return df, {
        'zip_mapping': zip_mapping,
        'quarter_mapping': quarter_mapping,
        'ward_mapping': ward_mapping
    }

def standardize_features(df, features_to_standardize):
    """
    Standardize continuous features for modeling
    """
    scaler = StandardScaler()
    df_scaled = df.copy()
    
    for feature in features_to_standardize:
        if feature in df.columns:
            df_scaled[f'{feature}_scaled'] = scaler.fit_transform(
                df[[feature]].fillna(df[feature].median())
            )
    
    return df_scaled, scaler

def create_spatial_weights(df, method='knn', k=5):
    """
    Create spatial weights matrix for CAR model
    """
    # Convert to projected coordinates for distance calculations
    gdf = gpd.GeoDataFrame(df, 
                          geometry=gpd.points_from_xy(df['LONGITUDE'], df['LATITUDE']),
                          crs='EPSG:4326')
    gdf_proj = gdf.to_crs('EPSG:3857')  # Web Mercator for distance calculations
    
    # Create spatial weights
    if method == 'knn':
        weights = KNN.from_dataframe(gdf_proj, k=k)
    elif method == 'queen':
        weights = Queen.from_dataframe(gdf_proj)
    elif method == 'rook':
        weights = Rook.from_dataframe(gdf_proj)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return weights

# =============================================================================
# MODEL DIAGNOSTIC FUNCTIONS
# =============================================================================

def check_convergence(trace, rhat_threshold=1.01, ess_threshold=400, var_names=None):
    """Check MCMC convergence via R-hat and effective sample size.

    Returns a dict with diagnostics and a boolean ``converged`` flag.
    """
    rhat = az.rhat(trace, var_names=var_names)
    ess = az.ess(trace, var_names=var_names)

    max_rhat = float(rhat.to_array().max())
    min_ess = float(ess.to_array().min())
    converged = max_rhat <= rhat_threshold and min_ess >= ess_threshold

    print("R-hat (max):", f"{max_rhat:.4f}", f"(threshold {rhat_threshold})")
    print("ESS (min):  ", f"{min_ess:.0f}", f"(threshold {ess_threshold})")
    print("Converged:  ", converged)

    return {
        "rhat": rhat,
        "ess": ess,
        "max_rhat": max_rhat,
        "min_ess": min_ess,
        "converged": converged,
    }


def posterior_predictive_check(model, trace, observed_data, observed_var="complaints_observed"):
    """Posterior predictive check for count data.

    Compares observed vs replicated mean counts and zero fractions.
    """
    with model:
        ppc = pm.sample_posterior_predictive(
            trace, var_names=[observed_var], random_seed=42
        )

    replicated = ppc.posterior_predictive[observed_var].values
    observed = np.asarray(observed_data)

    observed_mean = float(observed.mean())
    predicted_mean = float(replicated.mean())
    zero_frac_obs = float((observed == 0).mean())
    zero_frac_pred = float((replicated == 0).mean())

    print(f"Observed mean:       {observed_mean:.2f}")
    print(f"Predicted mean:      {predicted_mean:.2f}")
    print(f"Observed zero frac:  {zero_frac_obs:.3f}")
    print(f"Predicted zero frac: {zero_frac_pred:.3f}")

    return {
        "ppc": ppc,
        "observed_mean": observed_mean,
        "predicted_mean": predicted_mean,
        "zero_frac_observed": zero_frac_obs,
        "zero_frac_predicted": zero_frac_pred,
    }

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def plot_trace(trace, var_names=None):
    """
    Plot trace plots for model parameters
    """
    az.plot_trace(trace, var_names=var_names)
    plt.tight_layout()
    plt.show()

def plot_forest(trace, var_names=None):
    """
    Plot forest plots for parameter estimates
    """
    az.plot_forest(trace, var_names=var_names)
    plt.tight_layout()
    plt.show()

def create_spatial_map(df, column, title="Spatial Distribution"):
    """
    Create interactive spatial map
    """
    fig = px.scatter_mapbox(
        df, 
        lat='LATITUDE', 
        lon='LONGITUDE',
        color=column,
        hover_data=['ZIPCODE', 'WARD'],
        title=title,
        mapbox_style="carto-positron"
    )
    fig.show()

# =============================================================================
# MAIN EXECUTION BLOCK
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("BAYESIAN HIERARCHICAL MODEL DEPENDENCIES LOADED")
    print("=" * 60)
    
    # Check if all dependencies are available
    try:
        import pymc
        print("✅ PyMC loaded successfully")
    except ImportError:
        print("❌ PyMC not found. Install with: pip install pymc")
    
    try:
        import arviz
        print("✅ ArviZ loaded successfully")
    except ImportError:
        print("❌ ArviZ not found. Install with: pip install arviz")
    
    try:
        import geopandas
        print("✅ GeoPandas loaded successfully")
    except ImportError:
        print("❌ GeoPandas not found. Install with: pip install geopandas")
    
    try:
        import plotly
        print("✅ Plotly loaded successfully")
    except ImportError:
        print("❌ Plotly not found. Install with: pip install plotly")
    
    print("\nReady to build Bayesian Hierarchical Model!")
    print("Follow the steps in 'bayesian_hierarchical_model_steps.md'") 