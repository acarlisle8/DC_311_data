# Bayesian Hierarchical Model for DC 311 Complaints
## Model Hierarchy: Complaint Counts → Zip Code/Quarter → Geolocation/Social Statistics

### Required Dependencies

```python
# Core Bayesian modeling
import pymc as pm
import arviz as az
import pytensor as pt
pt.config.cxx = "g++"  # For Windows compatibility

# Data manipulation and analysis
import pandas as pd
import numpy as np
import geopandas as gpd
from scipy import stats
from scipy.spatial import cKDTree

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Geospatial analysis
from shapely.geometry import Point
import folium
from folium import plugins

# Statistical utilities
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

# Warnings and logging
import warnings
warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.INFO)
```

---

## Step-by-Step Model Building Process

### Phase 1: Data Preparation and Exploration

#### Step 1.1: Load and Combine Data Sources
1. **Load 311 complaint data** (2019-2024) from your existing CSV files
2. **Load geospatial data**:
   - Vacant building footprints
   - Trash collection points
   - Parcel/lot boundaries
3. **Load social statistics**:
   - Poverty rates by ZIP code
   - Demographics data
   - Economic indicators

#### Step 1.2: Data Cleaning and Feature Engineering
1. **Filter for relevant complaints** (rodent-related or your target category)
2. **Handle missing values**:
   - Impute missing coordinates using address geocoding
   - Fill missing ZIP codes using spatial joins
   - Handle missing poverty rates with median imputation
3. **Create temporal features**:
   - Quarter/year indicators
   - Seasonal variables (spring, summer, fall, winter)
   - Day of week effects
4. **Create spatial features**:
   - Distance to nearest vacant building
   - Distance to trash collection points
   - ZIP code centroids
   - Ward boundaries

#### Step 1.3: Aggregation Strategy
1. **Define aggregation levels**:
   - Level 1: Individual complaints (raw data)
   - Level 2: ZIP code × Quarter combinations
   - Level 3: ZIP code level (spatial)
   - Level 4: Quarter level (temporal)
2. **Create hierarchical indices**:
   - ZIP code index (categorical)
   - Quarter index (categorical)
   - Ward index (categorical)

### Phase 2: Exploratory Data Analysis

#### Step 2.1: Distribution Analysis
1. **Analyze complaint count distributions**:
   - Check for overdispersion (variance > mean)
   - Identify zero-inflation patterns
   - Test for seasonal trends
2. **Examine spatial patterns**:
   - Hotspot analysis by ZIP code
   - Spatial autocorrelation tests
   - Distance decay relationships

#### Step 2.2: Correlation and Multicollinearity
1. **Correlation matrix** for all predictors
2. **Variance Inflation Factor (VIF)** analysis
3. **Principal Component Analysis** for highly correlated features
4. **Feature selection** based on domain knowledge and statistical tests

### Phase 3: Model Specification

#### Step 3.1: Define Model Structure
1. **Response Variable**: Complaint counts (Poisson or Negative Binomial)
2. **Hierarchical Levels**:
   - **Level 1**: Individual complaint observations
   - **Level 2**: ZIP code × Quarter random effects
   - **Level 3**: ZIP code level effects (spatial)
   - **Level 4**: Quarter level effects (temporal)

#### Step 3.2: Prior Specification
1. **Global parameters**:
   - Intercept: Normal(0, 10)
   - Fixed effects: Normal(0, 2)
2. **Random effects**:
   - ZIP code effects: Normal(0, σ_zip)
   - Quarter effects: Normal(0, σ_quarter)
   - ZIP×Quarter interactions: Normal(0, σ_interaction)
3. **Hyperparameters**:
   - σ_zip: HalfNormal(1)
   - σ_quarter: HalfNormal(1)
   - σ_interaction: HalfNormal(0.5)

#### Step 3.3: Model Components
1. **Fixed Effects**:
   - Poverty rate (continuous)
   - Distance to vacant buildings (continuous)
   - Distance to trash points (continuous)
   - Seasonal indicators (categorical)
2. **Random Effects**:
   - ZIP code random intercepts
   - Quarter random intercepts
   - ZIP×Quarter random slopes
3. **Spatial Effects**:
   - Spatial autocorrelation (CAR model)
   - Distance-based weights

### Phase 4: Model Implementation

#### Step 4.1: Data Preprocessing for PyMC
1. **Standardize continuous variables** (mean=0, std=1)
2. **Create categorical indices** for ZIP codes and quarters
3. **Prepare design matrices** for fixed and random effects
4. **Create spatial weight matrices** for CAR components

#### Step 4.2: Model Building
1. **Start with simple model** (fixed effects only)
2. **Add random effects** incrementally
3. **Include spatial components**
4. **Add interaction terms**

#### Step 4.3: Sampling Strategy
1. **Initial sampling** with NUTS sampler
2. **Multiple chains** (4 chains recommended)
3. **Adequate warmup** (1000+ iterations)
4. **Convergence diagnostics** (R-hat, effective sample size)

### Phase 5: Model Diagnostics and Validation

#### Step 5.1: Convergence Diagnostics
1. **R-hat statistics** (should be < 1.01)
2. **Effective sample size** (ESS > 400 per chain)
3. **Trace plots** for all parameters
4. **Gelman-Rubin diagnostics**

#### Step 5.2: Model Fit Assessment
1. **Posterior predictive checks**:
   - Compare observed vs. predicted distributions
   - Residual analysis
   - Overdispersion tests
2. **Cross-validation**:
   - Leave-one-out (LOO) cross-validation
   - WAIC (Widely Applicable Information Criterion)
   - DIC (Deviance Information Criterion)

#### Step 5.3: Residual Analysis
1. **Spatial residuals** (check for spatial autocorrelation)
2. **Temporal residuals** (check for temporal patterns)
3. **Normality of random effects**
4. **Heteroscedasticity tests**

### Phase 6: Model Interpretation and Inference

#### Step 6.1: Parameter Interpretation
1. **Fixed effects**:
   - Effect sizes and credible intervals
   - Odds ratios for binary outcomes
   - Rate ratios for count outcomes
2. **Random effects**:
   - ZIP code rankings
   - Temporal trends
   - Interaction patterns

#### Step 6.2: Spatial Analysis
1. **Hotspot identification** using posterior means
2. **Risk mapping** by ZIP code
3. **Spatial clustering** analysis
4. **Distance decay** relationships

#### Step 6.3: Temporal Analysis
1. **Seasonal patterns** in complaint rates
2. **Trend analysis** over quarters
3. **Forecasting** future complaint rates
4. **Intervention analysis** (if applicable)

### Phase 7: Model Comparison and Selection

#### Step 7.1: Model Comparison
1. **Compare nested models** using likelihood ratio tests
2. **Information criteria** comparison (WAIC, LOO)
3. **Predictive accuracy** on holdout data
4. **Computational efficiency** considerations

#### Step 7.2: Sensitivity Analysis
1. **Prior sensitivity** analysis
2. **Data subset** analysis
3. **Outlier influence** analysis
4. **Model specification** robustness

### Phase 8: Results Communication and Visualization

#### Step 8.1: Summary Statistics
1. **Parameter estimates** with credible intervals
2. **Model fit statistics**
3. **Prediction accuracy** metrics
4. **Effect size** interpretations

#### Step 8.2: Visualization
1. **Parameter plots** (forest plots, caterpillar plots)
2. **Spatial maps** of predicted rates
3. **Temporal plots** of trends
4. **Diagnostic plots** (residuals, trace plots)

#### Step 8.3: Reporting
1. **Model specification** documentation
2. **Assumptions** and limitations
3. **Policy implications** and recommendations
4. **Future research** directions

---

## Key Considerations

### Computational Considerations
- **Memory management** for large datasets
- **Parallel sampling** across multiple cores
- **GPU acceleration** if available
- **Sampling efficiency** optimization

### Model Complexity Trade-offs
- **Parsimony** vs. predictive accuracy
- **Computational cost** vs. model flexibility
- **Interpretability** vs. model performance
- **Robustness** vs. sensitivity

### Validation Strategies
- **Cross-validation** approaches
- **Bootstrap** methods
- **Sensitivity analysis** to priors
- **Out-of-sample** prediction

### Practical Implementation Tips
- **Start simple** and build complexity gradually
- **Use informative priors** when available
- **Monitor convergence** carefully
- **Document model choices** thoroughly 