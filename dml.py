import pandas as pd
from doubleml import DoubleMLData, DoubleMLPLR
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np
import warnings
import os
import joblib

# Suppress warnings for cleaner output (optional)
warnings.filterwarnings("ignore")

# === 1. Load and prepare data ===
df = pd.read_csv('synthetic_leases_20000.csv')  # Replace with actual path

# Define variable names - residual_amount is now the outcome variable
y_col = 'residual_amount'

# List of treatment variables to analyze
treatment_variables = [
    'total_mileage_km',
    'lease_term_months',
    'vehicle_age_months',
    'msrp',
    'market_CPI_index',
    'market_IR10',
    'market_unemployment'
]

# Create a file to store all summaries
os.makedirs('results', exist_ok=True)
summary_file = open('results/treatment_effects_summary.txt', 'w')
summary_file.write("=== TREATMENT EFFECTS ANALYSIS ===\n\n")

# Base covariates list - we'll modify this for each treatment variable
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
    "total_mileage_km"  # Added total_mileage_km instead of residual_amount
]

# === 2. Define learners and tune with RandomizedSearchCV and TimeSeriesSplit ===
# Enhanced parameter grid with regularization to prevent overfitting
param_dist = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [3, 4, 5, 6],  # Reduced max depth to prevent overfitting
    'learning_rate': [0.01, 0.03, 0.05, 0.1],  # Lower learning rates
    'subsample': [0.6, 0.7, 0.8],  # Subsampling to reduce overfitting
    'colsample_bytree': [0.6, 0.7, 0.8],  # Feature subsampling
    'reg_alpha': [0, 0.1, 0.5, 1.0],  # L1 regularization
    'reg_lambda': [0.1, 0.5, 1.0, 5.0],  # L2 regularization
    'gamma': [0, 0.1, 0.2],  # Minimum loss reduction for split
    'min_child_weight': [1, 3, 5]  # Minimum sum of instance weight in child
}

# Use 5-fold cross-validation
tscv = TimeSeriesSplit(n_splits=5)

def tune_xgb(X, y):
    # Create a base model with regularization parameters to prevent overfitting
    model = XGBRegressor(
        objective='reg:squarederror',
        verbosity=0
    )
    
    rand_search = RandomizedSearchCV(
        model,
        param_distributions=param_dist,
        n_iter=20,  # Number of parameter settings sampled
        cv=tscv,
        scoring='neg_mean_squared_error',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    # Fit without early stopping for compatibility with DoubleML
    rand_search.fit(X, y)
    
    print(f"Best parameters: {rand_search.best_params_}")
    print(f"Best score: {-rand_search.best_score_:.4f} MSE")
    
    # Get the best model and configure it without early_stopping_rounds
    best_model = XGBRegressor(
        objective='reg:squarederror',
        verbosity=0,
        **rand_search.best_params_
    )
    
    # Train the final model on all data
    best_model.fit(X, y)
    
    return best_model

# Loop through each treatment variable
for treatment_var in treatment_variables:
    print(f"\n\n{'='*50}")
    print(f"ANALYZING TREATMENT VARIABLE: {treatment_var}")
    print(f"{'='*50}\n")
    
    # Set current treatment variable
    d_col = treatment_var
    
    # Create covariates list excluding the current treatment variable
    covariates = [col for col in base_covariates if col != d_col]
    
    # Drop rows with missing values
    df_clean = df[[y_col, d_col] + covariates].dropna()
    
    # Identify categorical and numerical columns
    categorical_cols = df_clean[covariates].select_dtypes(include=['object']).columns.tolist()
    numerical_cols = df_clean[covariates].select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"Categorical columns: {categorical_cols}")
    print(f"Numerical columns: {numerical_cols}")
    
    # One-hot encode categorical variables
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoded_cats = encoder.fit_transform(df_clean[categorical_cols])
    
    # Get the feature names from the encoder
    cat_feature_names = encoder.get_feature_names_out(categorical_cols)
    
    # Create a DataFrame with the encoded features
    encoded_df = pd.DataFrame(encoded_cats, columns=cat_feature_names, index=df_clean.index)
    
    # Combine with numerical features
    X_processed = pd.concat([df_clean[numerical_cols], encoded_df], axis=1)
    
    print(f"Shape after one-hot encoding: {X_processed.shape}")
    
    # Create new list of covariates (numerical + encoded categorical)
    processed_covariates = numerical_cols + list(cat_feature_names)
    
    # Create a new DataFrame with processed features
    df_processed = pd.concat([df_clean[[y_col, d_col]], X_processed], axis=1)
    
    # Wrap data for DoubleML
    data = DoubleMLData(df_processed, y_col=y_col, d_cols=d_col, x_cols=processed_covariates)
    
    # Tune separate learners for treatment (m), outcome (g), and nuisance (l)
    print("Tuning learners (this may take a few minutes)...")
    print(f"Using processed data with shape: {X_processed.shape}")
    
    print("\nTuning treatment model (d_learner)...")
    d_learner = tune_xgb(X_processed, df_processed[d_col])
    
    print("\nTuning outcome model (y_learner)...")
    y_learner = tune_xgb(X_processed, df_processed[y_col])
    
    print("\nTuning nuisance model (l_learner)...")
    l_learner = tune_xgb(X_processed, df_processed[d_col])
    
    # Run Double Machine Learning PLR
    dml_plr = DoubleMLPLR(
        data,
        ml_g=y_learner,  # Model for outcome variable
        ml_m=d_learner,  # Model for treatment variable
        ml_l=l_learner,  # Model for nuisance component
        n_folds=5,       # Use smaller fold count for time-series and small samples
        score='partialling out'
    )
    
    dml_plr.fit()
    
    # Output results
    print('=== DMLPLR Summary ===')
    print(dml_plr.summary)
    
    # Calculate ATE with confidence interval
    ate = dml_plr.coef[0]
    stderr = dml_plr.se[0]
    ci_lower = ate - 1.96 * stderr
    ci_upper = ate + 1.96 * stderr
    
    print(f"\n=== Average Treatment Effect (ATE) for {d_col} ===")
    print(f"ATE Estimate: {ate:.6f}")
    print(f"Standard Error: {stderr:.6f}")
    print(f"95% Confidence Interval: [{ci_lower:.6f}, {ci_upper:.6f}]")
    
    # Write results to summary file
    summary_file.write(f"Treatment Variable: {d_col}\n")
    summary_file.write(f"{dml_plr.summary}\n\n")
    summary_file.write(f"ATE Estimate: {ate:.6f}\n")
    summary_file.write(f"Standard Error: {stderr:.6f}\n")
    summary_file.write(f"95% Confidence Interval: [{ci_lower:.6f}, {ci_upper:.6f}]\n")
    summary_file.write(f"{'-'*50}\n\n")
    
    # Save model and metadata for this treatment variable
    model_dir = f"models/{d_col}"
    os.makedirs(model_dir, exist_ok=True)
    
    # Save the DML model
    joblib.dump(dml_plr, f"{model_dir}/doubleml_plr_model.joblib")
    
    # Save the encoder for future transformations
    joblib.dump(encoder, f"{model_dir}/categorical_encoder.joblib")
    
    # Save feature means for potential normalization in the future
    joblib.dump(X_processed.mean().to_dict(), f"{model_dir}/feature_means.joblib")
    
    # Store metadata
    metadata = {
        "original_covariates": covariates,
        "categorical_cols": categorical_cols,
        "numerical_cols": numerical_cols,
        "processed_covariates": processed_covariates,
        "treatment_variable": d_col,
        "outcome_variable": y_col,
        "ate": float(ate),
        "stderr": float(stderr),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper)
    }
    joblib.dump(metadata, f"{model_dir}/metadata.joblib")
    print(f"Models and metadata saved to '{model_dir}/' directory")

# Close the summary file
summary_file.close()
print("\nAll analyses complete. Results saved to 'results/treatment_effects_summary.txt'")