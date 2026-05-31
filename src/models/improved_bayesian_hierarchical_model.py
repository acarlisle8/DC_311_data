#!/usr/bin/env python3
"""
Improved Bayesian Hierarchical Model for DC 311 Complaints
Addresses convergence issues and implements proper hierarchical structure
"""

import sys
from pathlib import Path

# Allow running directly: add the repo root so `src.*` imports resolve.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import numpy as np
import geopandas as gpd
from scipy.spatial import cKDTree
import pytensor as pt
pt.config.cxx = "g++"
import pymc as pm
import arviz as az
import warnings
warnings.filterwarnings("ignore")

from src.paths import INTERIM_DIR, OUTPUTS_DIR

# Load your existing aggregated data
print("Loading existing aggregated data...")
agged = pd.read_csv(INTERIM_DIR / "estimated_rat_population.csv")
agged = agged.drop(columns= ['estimated_rats','random_extermination','rats_after_random','reactive_extermination','rats_after_reactive','needs_extermination'])

# Create proper hierarchical indices
print("Creating hierarchical indices...")
agged['quarter'] = pd.to_datetime(agged['quarter'])
agged['year'] = agged['quarter'].dt.year
agged['quarter_num'] = agged['quarter'].dt.quarter

# Create categorical indices for hierarchical modeling
agged['zip_index'] = agged['ZIPCODE'].astype('category').cat.codes
agged['quarter_index'] = agged['quarter'].astype('category').cat.codes
agged['ward_index'] = agged['WARD'].astype('category').cat.codes
agged['year_index'] = agged['year'].astype('category').cat.codes

# Get dimensions for model
n_zips = agged['zip_index'].nunique()
n_quarters = agged['quarter_index'].nunique()
n_wards = agged['ward_index'].nunique()
n_years = agged['year_index'].nunique()

print(f"Model dimensions:")
print(f"  ZIP codes: {n_zips}")
print(f"  Quarters: {n_quarters}")
print(f"  Wards: {n_wards}")
print(f"  Years: {n_years}")
print(f"  Total observations: {len(agged)}")

# Standardize continuous predictors for better convergence
print("Standardizing continuous predictors...")
from sklearn.preprocessing import StandardScaler

# Features to standardize
features_to_standardize = ['distance_to_vacant_m', 'distance_to_trash_m', 'poverty_rate']
scaler = StandardScaler()

for feature in features_to_standardize:
    if feature in agged.columns:
        agged[f'{feature}_scaled'] = scaler.fit_transform(
            agged[[feature]].fillna(agged[feature].median())
        )

# Create simplified spatial weights matrix
print("Creating simplified spatial weights matrix...")
def create_simple_spatial_weights(n_zips):
    """Create a simple spatial weights matrix based on ZIP code adjacency"""
    W = np.eye(n_zips) * 0.1
    for i in range(n_zips):
        if i > 0:
            W[i, i-1] = 0.1
        if i < n_zips - 1:
            W[i, i+1] = 0.1
    row_sums = W.sum(axis=1)
    W = W / row_sums[:, np.newaxis]
    return W

spatial_weights = create_simple_spatial_weights(n_zips)

# Print shape checks
print(f"spatial_weights shape: {spatial_weights.shape}")
print(f"n_zips: {n_zips}")

if spatial_weights.shape != (n_zips, n_zips):
    raise ValueError(f"Spatial weights matrix shape {spatial_weights.shape} does not match n_zips {n_zips}")

print("Building improved hierarchical model...")

# Improved Bayesian Hierarchical Model
with pm.Model() as improved_model:
    
    # ============================================================================
    # PRIOR SPECIFICATIONS (more informative based on your data)
    # ============================================================================
    
    # Global intercept
    intercept = pm.Normal("intercept", mu=0, sigma=2)
    
    # Fixed effects with more reasonable priors
    vacancy_effect = pm.Normal("vacancy_effect", mu=0, sigma=1)
    poverty_effect = pm.Normal("poverty_effect", mu=0, sigma=1)
    trash_effect = pm.Normal("trash_effect", mu=0, sigma=1)
    
    # ============================================================================
    # HIERARCHICAL RANDOM EFFECTS
    # ============================================================================
    
    # Level 1: ZIP code random intercepts (spatial)
    zip_sigma = pm.HalfNormal("zip_sigma", sigma=1)
    zip_effects = pm.Normal("zip_effects", mu=0, sigma=zip_sigma, shape=n_zips)
    
    # Level 2: Quarter random intercepts (temporal)
    quarter_sigma = pm.HalfNormal("quarter_sigma", sigma=1)
    quarter_effects = pm.Normal("quarter_effects", mu=0, sigma=quarter_sigma, shape=n_quarters)
    
    # Level 3: Year random intercepts (longer temporal)
    year_sigma = pm.HalfNormal("year_sigma", sigma=1)
    year_effects = pm.Normal("year_effects", mu=0, sigma=year_sigma, shape=n_years)
    
    # Level 4: ZIP × Quarter interaction effects
    interaction_sigma = pm.HalfNormal("interaction_sigma", sigma=0.5)
    zip_quarter_effects = pm.Normal("zip_quarter_effects", mu=0, sigma=interaction_sigma, 
                                   shape=(n_zips, n_quarters))
    
    # ============================================================================
    # SPATIAL AUTOCORRELATION (temporarily disabled)
    # ============================================================================
    
    # Comment out spatial effects for now to focus on hierarchical structure
    # alpha = pm.Uniform("alpha", lower=0, upper=1)
    # tau = pm.HalfNormal("tau", sigma=1)
    # spatial_effects = pm.CAR("spatial_effects", mu=0, alpha=alpha, tau=tau, W=spatial_weights, shape=n_zips)
    
    # ============================================================================
    # LINEAR PREDICTOR
    # ============================================================================
    
    # Extract indices for vectorized operations
    zip_idx = agged['zip_index'].values
    quarter_idx = agged['quarter_index'].values
    year_idx = agged['year_index'].values
    
    # Linear predictor with hierarchical components (no spatial for now)
    mu = (
        intercept
        + zip_effects[zip_idx]
        + quarter_effects[quarter_idx]
        + year_effects[year_idx]
        # + spatial_effects[zip_idx]  # Commented out
        + zip_quarter_effects[zip_idx, quarter_idx]
        + vacancy_effect * agged['distance_to_vacant_m_scaled'].values
        + poverty_effect * agged['poverty_rate_scaled'].values
        + trash_effect * agged['distance_to_trash_m_scaled'].values
    )
    
    # ============================================================================
    # RESPONSE DISTRIBUTION
    # ============================================================================
    
    # Check for overdispersion
    complaint_mean = agged['complaint_count'].mean()
    complaint_var = agged['complaint_count'].var()
    overdispersion = complaint_var / complaint_mean
    
    print(f"Overdispersion ratio: {overdispersion:.2f}")
    
    if overdispersion > 1.5:
        # Use Negative Binomial for overdispersed data
        alpha = pm.HalfNormal("alpha", sigma=1)
        complaints = pm.NegativeBinomial("complaints", mu=pm.math.exp(mu), alpha=alpha, 
                                        observed=agged['complaint_count'].values)
        print("Using Negative Binomial distribution")
    else:
        # Use Poisson for well-behaved data
        complaints = pm.Poisson("complaints", mu=pm.math.exp(mu), 
                               observed=agged['complaint_count'].values)
        print("Using Poisson distribution")
    
    # ============================================================================
    # SAMPLING STRATEGY
    # ============================================================================
    
    print("Starting MCMC sampling...")
    
    # Use more conservative sampling parameters
    trace = pm.sample(
        draws=2000,           # More draws for better convergence
        tune=2000,            # More tuning for better adaptation
        chains=4,             # Multiple chains
        cores=1,              # Single core to avoid multiprocessing issues
        target_accept=0.95,   # Higher acceptance rate for stability
        return_inferencedata=True,
        random_seed=42
    )

print("Sampling completed!")

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)

# Save the trace
trace_path = OUTPUTS_DIR / "improved_bayesian_model_trace.nc"
az.to_netcdf(trace, str(trace_path))
print(f"Saved: {trace_path}")

# Save the enhanced dataset (consumed by src/process/join_datasets*.py)
model_data_path = INTERIM_DIR / "improved_model_data.csv"
agged.to_csv(model_data_path, index=False)
print(f"Saved: {model_data_path}")

print("\n" + "="*60)
print("MODEL BUILDING COMPLETED!")
print("="*60)
print("Next steps:")
print("  1. Run: python analyze_improved_model.py")
print("  2. Check convergence diagnostics")
print("  3. Analyze parameter estimates")
print("  4. Create visualizations")

# Add multiprocessing guard for Windows
if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support() 