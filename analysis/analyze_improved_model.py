#!/usr/bin/env python3
"""
Analysis script for the improved Bayesian hierarchical model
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
import warnings
warnings.filterwarnings("ignore")

from src.paths import INTERIM_DIR, OUTPUTS_DIR

print("Loading improved model results...")

# Load the improved trace and data
trace = az.from_netcdf(str(OUTPUTS_DIR / "improved_bayesian_model_trace.nc"))
agged = pd.read_csv(INTERIM_DIR / "improved_model_data.csv")

print(f"Trace loaded successfully!")
print(f"Number of chains: {trace.posterior.dims['chain']}")
print(f"Number of draws: {trace.posterior.dims['draw']}")

# ============================================================================
# CONVERGENCE DIAGNOSTICS
# ============================================================================

print("\n" + "="*60)
print("CONVERGENCE DIAGNOSTICS")
print("="*60)

# Check R-hat statistics for key parameters
key_params = ['intercept', 'vacancy_effect', 'poverty_effect', 'trash_effect', 
              'zip_sigma', 'quarter_sigma', 'year_sigma', 'interaction_sigma']

rhat = az.rhat(trace, var_names=key_params)
print(f"R-hat statistics for key parameters:")
for param in key_params:
    if param in rhat:
        print(f"  {param}: {float(rhat[param]):.3f}")

# Check effective sample size
ess = az.ess(trace, var_names=key_params)
print(f"\nEffective sample size for key parameters:")
for param in key_params:
    if param in ess:
        print(f"  {param}: {float(ess[param]):.0f}")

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
summary = az.summary(trace, var_names=key_params, hdi_prob=0.95)
print(summary)

# ============================================================================
# PARAMETER INTERPRETATION
# ============================================================================

print("\n" + "="*60)
print("PARAMETER INTERPRETATION")
print("="*60)

# Extract parameter means
intercept_mean = trace.posterior['intercept'].mean().values
vacancy_mean = trace.posterior['vacancy_effect'].mean().values
poverty_mean = trace.posterior['poverty_effect'].mean().values
trash_mean = trace.posterior['trash_effect'].mean().values

print(f"Fixed Effects:")
print(f"  Intercept: {intercept_mean:.3f}")
print(f"  Vacancy effect: {vacancy_mean:.3f}")
print(f"  Poverty effect: {poverty_mean:.3f}")
print(f"  Trash effect: {trash_mean:.3f}")

# Random effect standard deviations
zip_sigma_mean = trace.posterior['zip_sigma'].mean().values
quarter_sigma_mean = trace.posterior['quarter_sigma'].mean().values
year_sigma_mean = trace.posterior['year_sigma'].mean().values
interaction_sigma_mean = trace.posterior['interaction_sigma'].mean().values

print(f"\nRandom Effect Standard Deviations:")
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

# Get dimensions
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
# MODEL FIT ASSESSMENT
# ============================================================================

print("\n" + "="*60)
print("MODEL FIT ASSESSMENT")
print("="*60)

# Get predicted values
predicted_mu = trace.posterior['intercept'].mean().values
predicted_mu += trace.posterior['zip_effects'].mean(dim=('chain', 'draw')).values[agged['zip_index']]
predicted_mu += trace.posterior['quarter_effects'].mean(dim=('chain', 'draw')).values[agged['quarter_index']]
predicted_mu += trace.posterior['year_effects'].mean(dim=('chain', 'draw')).values[agged['year_index']]
predicted_mu += trace.posterior['zip_quarter_effects'].mean(dim=('chain', 'draw')).values[agged['zip_index'], agged['quarter_index']]
predicted_mu += vacancy_mean * agged['distance_to_vacant_m_scaled']
predicted_mu += poverty_mean * agged['poverty_rate_scaled']
predicted_mu += trash_mean * agged['distance_to_trash_m_scaled']

predicted_complaints = np.exp(predicted_mu)
actual_complaints = agged['complaint_count']

# Calculate fit metrics
correlation = np.corrcoef(predicted_complaints, actual_complaints)[0, 1]
mse = np.mean((predicted_complaints - actual_complaints) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(predicted_complaints - actual_complaints))

print(f"Model Fit Metrics:")
print(f"  Correlation: {correlation:.3f}")
print(f"  RMSE: {rmse:.2f}")
print(f"  MAE: {mae:.2f}")

# ============================================================================
# SAVE RESULTS
# ============================================================================

print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)

# Save parameter summary
summary.to_csv(OUTPUTS_DIR / "improved_bayesian_model_summary.csv", index=True)
print(f"Saved: {OUTPUTS_DIR / 'improved_bayesian_model_summary.csv'}")

# Save ZIP effects
zip_effects_df.to_csv(OUTPUTS_DIR / "improved_zip_effects.csv", index=False)
print(f"Saved: {OUTPUTS_DIR / 'improved_zip_effects.csv'}")

# Save quarter effects
quarter_effects_df.to_csv(OUTPUTS_DIR / "improved_quarter_effects.csv", index=False)
print(f"Saved: {OUTPUTS_DIR / 'improved_quarter_effects.csv'}")

# Save enhanced dataset with predictions
agged['predicted_complaints'] = predicted_complaints
agged.to_csv(OUTPUTS_DIR / "improved_model_with_predictions.csv", index=False)
print(f"Saved: {OUTPUTS_DIR / 'improved_model_with_predictions.csv'}")

print("\n" + "="*60)
print("ANALYSIS COMPLETED!")
print("="*60)
print("Key findings:")
print("1. Check convergence diagnostics above")
print("2. Review parameter estimates and interpretations")
print("3. Examine hierarchical effects by ZIP code and quarter")
print("4. Assess model fit with correlation and error metrics")
print("5. Compare with your original model results") 