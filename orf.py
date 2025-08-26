import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from econml.orf import DMLOrthoForest

# --------------------------
# 1. Load dataset
# --------------------------
df = pd.read_csv("synthetic_leases_20000.csv")

y_col = "residual_amount"

treatment_variables = [
    "total_mileage_km",
    "lease_term_months",
    "vehicle_age_months",
    "msrp",
    "market_CPI_index",
    "market_IR10",
    "market_unemployment"
]

base_covariates = [
    "region",
    "make",
    "model",
    "model_year",
    "segment",
    "fuel_type",
    "cylinders"
]

# --------------------------
# 2. Encode categorical variables
# --------------------------
enc = OneHotEncoder(sparse=False, drop="first")
X_encoded = enc.fit_transform(df[base_covariates])
X = pd.DataFrame(X_encoded, columns=enc.get_feature_names_out(base_covariates))


Y = df[y_col].values
T = df[treatment_variables].values  


orf = DMLOrthoForest(
    n_trees=200,
    min_leaf_size=10,
    max_depth=10,
    subsample_ratio=0.7,
    model_T=RandomForestRegressor(n_estimators=100, max_depth=5),
    model_Y=RandomForestRegressor(n_estimators=100, max_depth=5)
)

orf.fit(Y=Y, T=T, X=X)

# --------------------------
# 5. Estimate global causal effects
# --------------------------
treatment_effects = orf.const_marginal_effect(X)
avg_effects = treatment_effects.mean(axis=0)

feature_importance = pd.DataFrame({
    "Treatment": treatment_variables,
    "Avg_Causal_Effect": avg_effects
}).sort_values(by="Avg_Causal_Effect", key=abs, ascending=False)

print("\n🔎 Ranking of Features by Causal Impact on Residual Amount:\n")
print(feature_importance)
