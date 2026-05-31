#!/usr/bin/env python3
"""
Analysis script for the improved Bayesian hierarchical model results
"""

import sys
from pathlib import Path

# Allow running directly: add the repo root so `src.*` imports resolve.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import numpy as np
import arviz as az
import matplotlib.pyplot as plt
import seaborn as sns

from src.paths import INTERIM_DIR, OUTPUTS_DIR

# Load the trace and data
print("Loading model results...")
trace = az.from_netcdf(str(OUTPUTS_DIR / "improved_bayesian_model_trace.nc"))
agged = pd.read_csv(INTERIM_DIR / "estimated_rat_population.csv")

# ============================================================================
# CONVERGENCE DIAGNOSTICS
# ============================================================================

print("\n" + "="*60)
print("CONVERGENCE DIAGNOSTICS")
print("="*60)

# Check R-hat statistics
rhat = az.rhat(trace)
print(f"R-hat statistics:")
print(f"  Max R-hat: {float(rhat.max()):.3f}")
print(f"  Min R-hat: {float(rhat.min()):.3f}")
print(f"  Mean R-hat: {float(rhat.mean()):.3f}")

# Check effective sample size
ess = az.ess(trace)
print(f"\nEffective sample size:")
print(f"  Min ESS: {ess.min():.0f}")
print(f"  Mean ESS: {ess.mean():.0f}")

# Check for convergence issues
convergence_issues = []
if rhat.max() > 1.01:
    convergence_issues.append(f"R-hat too high: {rhat.max():.3f}")
if ess.min() < 400:
    convergence_issues.append(f"Low ESS: {ess.min():.0f}")

if convergence_issues:
    print(f"\n⚠️  CONVERGENCE ISSUES DETECTED:")
    for issue in convergence_issues:
        print(f"  - {issue}")
else:
    print(f"\n✅ GOOD CONVERGENCE ACHIEVED!")

# ============================================================================
# MODEL SUMMARY
# ============================================================================

print("\n" + "="*60)
print("MODEL SUMMARY")
print("="*60)

# Get summary of key parameters
key_params = ['intercept', 'vacancy_effect', 'poverty_effect', 'trash_effect', 
              'zip_sigma', 'quarter_sigma', 'year_sigma', 'interaction_sigma']

summary = az.summary(trace, var_names=key_params, hdi_prob=0.95)
print(summary)

# ============================================================================
# PARAMETER INTERPRETATION
# ============================================================================

print("\n" + "="*60)
print("PARAMETER INTERPRETATION")
print("="*60)

# Extract parameter means and credible intervals
intercept_mean = trace.posterior['intercept'].mean().values
vacancy_mean = trace.posterior['vacancy_effect'].mean().values
poverty_mean = trace.posterior['poverty_effect'].mean().values
trash_mean = trace.posterior['trash_effect'].mean().values

print(f"Intercept: {intercept_mean:.3f}")
print(f"Vacancy effect: {vacancy_mean:.3f}")
print(f"Poverty effect: {poverty_mean:.3f}")
print(f"Trash effect: {trash_mean:.3f}")

# Random effect standard deviations
zip_sigma_mean = trace.posterior['zip_sigma'].mean().values
quarter_sigma_mean = trace.posterior['quarter_sigma'].mean().values
year_sigma_mean = trace.posterior['year_sigma'].mean().values
interaction_sigma_mean = trace.posterior['interaction_sigma'].mean().values

print(f"\nRandom effect standard deviations:")
print(f"  ZIP code variation: {zip_sigma_mean:.3f}")
print(f"  Quarter variation: {quarter_sigma_mean:.3f}")
print(f"  Year variation: {year_sigma_mean:.3f}")
print(f"  ZIP×Quarter interaction variation: {interaction_sigma_mean:.3f}")

# ============================================================================
# HIERARCHICAL EFFECTS ANALYSIS
# ============================================================================

print("\n" + "="*60)
print("HIERARCHICAL EFFECTS ANALYSIS")
print("="*60)

# Create hierarchical indices
agged['quarter'] = pd.to_datetime(agged['quarter'])
agged['year'] = agged['quarter'].dt.year
agged['zip_index'] = agged['ZIPCODE'].astype('category').cat.codes
agged['quarter_index'] = agged['quarter'].astype('category').cat.codes
agged['year_index'] = agged['year'].astype('category').cat.codes

n_zips = agged['zip_index'].nunique()
n_quarters = agged['quarter_index'].nunique()
n_years = agged['year_index'].nunique()

# Extract random effects
zip_effects_post = trace.posterior['zip_effects'].mean(dim=('chain', 'draw')).values
quarter_effects_post = trace.posterior['quarter_effects'].mean(dim=('chain', 'draw')).values
year_effects_post = trace.posterior['year_effects'].mean(dim=('chain', 'draw')).values

# Create mapping back to original values
zip_mapping = dict(enumerate(agged['ZIPCODE'].unique()))
quarter_mapping = dict(enumerate(agged['quarter'].unique()))
year_mapping = dict(enumerate(agged['year'].unique()))

# Top ZIP codes by effect size
zip_effects_df = pd.DataFrame({
    'ZIPCODE': [zip_mapping[i] for i in range(n_zips)],
    'effect': zip_effects_post
}).sort_values('effect', ascending=False)

print("Top 10 ZIP codes by random effect:")
print(zip_effects_df.head(10))

# Top quarters by effect size
quarter_effects_df = pd.DataFrame({
    'quarter': [quarter_mapping[i] for i in range(n_quarters)],
    'effect': quarter_effects_post
}).sort_values('effect', ascending=False)

print("\nTop 5 quarters by random effect:")
print(quarter_effects_df.head())

# ============================================================================
# POSTERIOR PREDICTIVE CHECKS
# ============================================================================

print("\n" + "="*60)
print("POSTERIOR PREDICTIVE CHECKS")
print("="*60)

# Load the model to do posterior predictive checks
import pymc as pm
import pytensor as pt
pt.config.cxx = "g++"

# Recreate the model structure (simplified version)
with pm.Model() as model:
    # Priors
    intercept = pm.Normal("intercept", mu=0, sigma=2)
    vacancy_effect = pm.Normal("vacancy_effect", mu=0, sigma=1)
    poverty_effect = pm.Normal("poverty_effect", mu=0, sigma=1)
    trash_effect = pm.Normal("trash_effect", mu=0, sigma=1)
    
    # Random effects
    zip_sigma = pm.HalfNormal("zip_sigma", sigma=1)
    zip_effects = pm.Normal("zip_effects", mu=0, sigma=zip_sigma, shape=n_zips)
    
    quarter_sigma = pm.HalfNormal("quarter_sigma", sigma=1)
    quarter_effects = pm.Normal("quarter_effects", mu=0, sigma=quarter_sigma, shape=n_quarters)
    
    year_sigma = pm.HalfNormal("year_sigma", sigma=1)
    year_effects = pm.Normal("year_effects", mu=0, sigma=year_sigma, shape=n_years)
    
    interaction_sigma = pm.HalfNormal("interaction_sigma", sigma=0.5)
    zip_quarter_effects = pm.Normal("zip_quarter_effects", mu=0, sigma=interaction_sigma, 
                                   shape=(n_zips, n_quarters))
    
    # Linear predictor
    zip_idx = agged['zip_index'].values
    quarter_idx = agged['quarter_index'].values
    year_idx = agged['year_index'].values
    
    mu = (
        intercept
        + zip_effects[zip_idx]
        + quarter_effects[quarter_idx]
        + year_effects[year_idx]
        + zip_quarter_effects[zip_idx, quarter_idx]
        + vacancy_effect * agged['distance_to_vacant_m'].values
        + poverty_effect * agged['poverty_rate'].values
        + trash_effect * agged['distance_to_trash_m'].values
    )
    
    # Response distribution
    alpha = pm.HalfNormal("alpha", sigma=1)
    complaints = pm.NegativeBinomial("complaints", mu=pm.math.exp(mu), alpha=alpha, 
                                    observed=agged['complaint_count'].values)

# Sample posterior predictive
with model:
    ppc = pm.sample_posterior_predictive(trace, samples=1000)

# Compare observed vs predicted
observed_mean = agged['complaint_count'].mean()
predicted_mean = ppc.posterior_predictive['complaints'].mean().values

print(f"Observed mean complaints: {observed_mean:.2f}")
print(f"Predicted mean complaints: {predicted_mean:.2f}")
print(f"Prediction accuracy: {100 * (1 - abs(observed_mean - predicted_mean) / observed_mean):.1f}%")

# ============================================================================
# SAVE ANALYSIS RESULTS
# ============================================================================

print("\n" + "="*60)
print("SAVING ANALYSIS RESULTS")
print("="*60)

# Save ZIP effects
zip_effects_df.to_csv(OUTPUTS_DIR / "zip_code_effects.csv", index=False)
print(f"Saved: {OUTPUTS_DIR / 'zip_code_effects.csv'}")

# Save quarter effects
quarter_effects_df.to_csv(OUTPUTS_DIR / "quarter_effects.csv", index=False)
print(f"Saved: {OUTPUTS_DIR / 'quarter_effects.csv'}")

# Save model summary
summary.to_csv(OUTPUTS_DIR / "improved_bayesian_model_summary.csv", index=True)
print(f"Saved: {OUTPUTS_DIR / 'improved_bayesian_model_summary.csv'}")

print("\n" + "="*60)
print("ANALYSIS COMPLETED!")
print("="*60)
print("Key findings:")
print("1. Check convergence diagnostics above")
print("2. Review parameter estimates in the summary")
print("3. Examine ZIP code and quarter effects")
print("4. Assess model fit with posterior predictive checks") 