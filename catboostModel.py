import pandas as pd
from doubleml import DoubleMLData, DoubleMLPLR
from catboost import CatBoostRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
import numpy as np
import warnings
import os
import joblib
from joblib import Parallel, delayed

# Suppress warnings
warnings.filterwarnings("ignore")

# === 1. Load and prepare data ===
df = pd.read_csv('synthetic_leases_20000.csv')  # Replace with actual path

y_col = 'residual_amount'

treatment_variables = [
    'total_mileage_km',
    'lease_term_months',
    'vehicle_age_months',
    'msrp',
    'market_CPI_index',
    'market_IR10',
    'market_unemployment'
]

base_covariates = [
    "region",
    "make",
    "model",
    "model_year",
    "segment",
    "fuel_type",
    "cylinders",
    "lease_term_months",
    "vehicle_age_months",
    "msrp",
    "market_CPI_index",
    "market_IR10",
    "market_unemployment",
    "total_mileage_km"
]

# Create results folder
os.makedirs('results', exist_ok=True)
os.makedirs('catboost_models', exist_ok=True)

# === 2. Define CatBoost learners and tuning ===
param_dist = {
    'iterations': [200],       # fix at 200 (early stopping will handle convergence)
    'depth': [5, 6],           # smaller search space
    'learning_rate': [0.03, 0.05, 0.1],
    'l2_leaf_reg': [3, 5, 10],
    'subsample': [0.7, 0.8]
}

tscv = TimeSeriesSplit(n_splits=3)  # smaller CV, faster

def tune_catboost(X, y, cat_features, model_dir):
    """Tune or load cached CatBoost model"""
    model_path = f"{model_dir}/best_params.joblib"
    if os.path.exists(model_path):
        print("Loading cached best params...")
        return joblib.load(model_path)

    model = CatBoostRegressor(loss_function='RMSE', verbose=0, random_seed=42)
    
    rand_search = RandomizedSearchCV(
        model,
        param_distributions=param_dist,
        n_iter=5,  # fewer iterations (5 vs 20)
        cv=tscv,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    
    rand_search.fit(X, y, cat_features=cat_features)
    best_params = rand_search.best_params_
    print(f"Best parameters: {best_params}")
    print(f"Best score: {-rand_search.best_score_:.4f} MSE")

    # Cache best params
    joblib.dump(best_params, model_path)
    return best_params


def analyze_treatment(treatment_var):
    print(f"\n\n{'='*50}")
    print(f"ANALYZING TREATMENT VARIABLE: {treatment_var}")
    print(f"{'='*50}\n")

    d_col = treatment_var
    covariates = [col for col in base_covariates if col != d_col]

    df_clean = df[[y_col, d_col] + covariates].dropna()

    # Identify categorical and numerical columns
    categorical_cols = df_clean[covariates].select_dtypes(include=['object']).columns.tolist()
    X_processed = df_clean[covariates]
    cat_indices = [X_processed.columns.get_loc(c) for c in categorical_cols]

    # Encode for DoubleML
    df_encoded = df_clean.copy()
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

    data = DoubleMLData(
        df_encoded[[y_col, d_col] + covariates],
        y_col=y_col,
        d_cols=d_col,
        x_cols=covariates
    )

    # === Tune once per treatment variable ===
    model_dir = f"catboost_models/{d_col}"
    os.makedirs(model_dir, exist_ok=True)

    best_params = tune_catboost(X_processed, df_clean[d_col], cat_features=cat_indices, model_dir=model_dir)

    # Build learners with same params
    d_learner = CatBoostRegressor(**best_params, loss_function='RMSE', verbose=0, random_seed=42)
    y_learner = CatBoostRegressor(**best_params, loss_function='RMSE', verbose=0, random_seed=42)
    l_learner = CatBoostRegressor(**best_params, loss_function='RMSE', verbose=0, random_seed=42)

    d_learner.fit(X_processed, df_clean[d_col], cat_features=cat_indices)
    y_learner.fit(X_processed, df_clean[y_col], cat_features=cat_indices)
    l_learner.fit(X_processed, df_clean[d_col], cat_features=cat_indices)

    # Run DoubleML PLR
    dml_plr = DoubleMLPLR(
        data,
        ml_g=y_learner,
        ml_m=d_learner,
        ml_l=l_learner,
        n_folds=3,   # reduce folds for speed
        score='partialling out'
    )
    dml_plr.fit()

    ate = dml_plr.coef[0]
    stderr = dml_plr.se[0]
    ci_lower = ate - 1.96 * stderr
    ci_upper = ate + 1.96 * stderr

    summary = (
        f"Treatment Variable: {d_col}\n"
        f"{dml_plr.summary}\n"
        f"ATE Estimate: {ate:.6f}\n"
        f"95% CI: [{ci_lower:.6f}, {ci_upper:.6f}]\n{'-'*50}\n\n"
    )

    with open("results/treatment_effects_summary.txt", "a") as f:
        f.write(summary)

    # Save DoubleML model
    joblib.dump(dml_plr, f"{model_dir}/doubleml_plr_model.joblib")
    joblib.dump(cat_indices, f"{model_dir}/cat_feature_indices.joblib")

    return summary


# === Run in parallel across treatments ===
if __name__ == "__main__":
    open('results/treatment_effects_summary.txt', 'w').write("=== TREATMENT EFFECTS ANALYSIS ===\n\n")
    results = Parallel(n_jobs=-1)(delayed(analyze_treatment)(t) for t in treatment_variables)
    print("\nAll analyses complete. Results saved to 'results/treatment_effects_summary.txt'")
