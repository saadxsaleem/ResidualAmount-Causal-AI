import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import os

# Create directory for analysis outputs
os.makedirs('analysis_results', exist_ok=True)

# Load the dataset
print("Loading dataset...")
df = pd.read_csv('synthetic_leases_20000.csv')

# Display basic information
print("\n=== Dataset Overview ===")
print(f"Shape: {df.shape}")
print("\nFirst few rows:")
print(df.head())

# Summary statistics
print("\n=== Summary Statistics ===")
print(df.describe())

# Check for missing values
print("\n=== Missing Values ===")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "No missing values found")

# Data types
print("\n=== Data Types ===")
print(df.dtypes)

# Target variable: residual_amount
target = 'residual_amount'

# Separate numerical and categorical columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

print(f"\nNumerical columns: {len(numerical_cols)}")
print(f"Categorical columns: {len(categorical_cols)}")

# Create lists without the target variable for modeling purposes
numerical_cols_no_target = [col for col in numerical_cols if col != target]
all_cols_no_target = numerical_cols_no_target + categorical_cols

# ===== Distribution Analysis =====
print("\n=== Distribution Analysis ===")

# Distribution of target variable
plt.figure(figsize=(10, 6))
sns.histplot(df[target], kde=True)
plt.title(f'Distribution of {target}')
plt.savefig(f'analysis_results/target_distribution.png')
plt.close()

# Check if target variable is normally distributed
stat, p = stats.normaltest(df[target])
print(f"Target variable normality test - p-value: {p:.6f}")
print(f"Target variable is {'normally' if p > 0.05 else 'not normally'} distributed")

# Skewness and kurtosis
print(f"Skewness: {stats.skew(df[target]):.4f}")
print(f"Kurtosis: {stats.kurtosis(df[target]):.4f}")

# ===== Trend Analysis for Numerical Variables =====
print("\n=== Trend Analysis for Numerical Variables ===")

# Plot trends for key numerical variables against residual_amount
key_numerical_vars = [col for col in numerical_cols if col != target][:8]  # Limit to 8 variables for clarity
fig, axes = plt.subplots(len(key_numerical_vars), 1, figsize=(12, 4*len(key_numerical_vars)))

for i, col in enumerate(key_numerical_vars):
    # Sort by the variable to see trends
    sorted_df = df.sort_values(by=col)
    
    # Plot the trend
    axes[i].scatter(sorted_df[col], sorted_df[target], alpha=0.5, s=10)
    
    # Add trend line
    z = np.polyfit(sorted_df[col], sorted_df[target], 1)
    p = np.poly1d(z)
    axes[i].plot(sorted_df[col], p(sorted_df[col]), "r--", linewidth=2)
    
    # Calculate correlation
    corr = df[col].corr(df[target])
    
    axes[i].set_title(f'{col} vs {target} (Correlation: {corr:.4f})')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel(target)
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analysis_results/numerical_trends.png')
plt.close()

# ===== Correlation Analysis =====
print("\n=== Correlation Analysis ===")

# Calculate correlations between numerical variables
corr_matrix = df[numerical_cols].corr()

# Plot correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Matrix of Numerical Variables')
plt.tight_layout()
plt.savefig('analysis_results/correlation_heatmap.png')
plt.close()

# Find top correlations with target variable
target_corrs = corr_matrix[target].drop(target).sort_values(ascending=False)
print("Top correlations with residual_amount:")
print(target_corrs)

# ===== Categorical Variable Analysis =====
print("\n=== Categorical Variable Analysis ===")

# Plot the distribution of categorical variables and their relationship with target
for col in categorical_cols[:3]:  # Limit to first 3 categorical variables for brevity
    plt.figure(figsize=(12, 6))
    
    # Left subplot: Count of categories
    plt.subplot(1, 2, 1)
    category_counts = df[col].value_counts().sort_values(ascending=False).head(10)
    sns.barplot(x=category_counts.index, y=category_counts.values)
    plt.title(f'Top 10 {col} Categories')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Count')
    
    # Right subplot: Box plot of target by category
    plt.subplot(1, 2, 2)
    top_categories = category_counts.index[:5]  # Top 5 categories
    category_data = df[df[col].isin(top_categories)]
    sns.boxplot(x=col, y=target, data=category_data)
    plt.title(f'{target} by {col} (Top 5 Categories)')
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(f'analysis_results/categorical_{col}.png')
    plt.close()

# ===== Time Series Analysis (if applicable) =====
# Check if there's a date column for time series analysis
date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]

if date_cols:
    print("\n=== Time Series Analysis ===")
    date_col = date_cols[0]
    
    # Convert to datetime
    df[date_col] = pd.to_datetime(df[date_col])
    
    # Sort by date
    df_sorted = df.sort_values(by=date_col)
    
    # Plot target variable over time
    plt.figure(figsize=(14, 6))
    plt.plot(df_sorted[date_col], df_sorted[target], marker='.', linestyle='-', alpha=0.7)
    plt.title(f'{target} Over Time')
    plt.xlabel(date_col)
    plt.ylabel(target)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('analysis_results/time_series.png')
    plt.close()

# ===== Feature Importance Analysis =====
print("\n=== Feature Importance Analysis ===")

# Prepare data for modeling
X = df.drop(columns=[target])
y = df[target]

# Handle categorical variables
categorical_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
numerical_features = X[numerical_cols_no_target]

# One-hot encode categorical features
if categorical_cols:
    categorical_features = categorical_encoder.fit_transform(X[categorical_cols])
    categorical_feature_names = categorical_encoder.get_feature_names_out(categorical_cols)
    
    # Combine numerical and categorical features
    X_encoded = pd.DataFrame(
        np.hstack([numerical_features, categorical_features]),
        columns=list(numerical_features.columns) + list(categorical_feature_names)
    )
else:
    X_encoded = numerical_features

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# Train a Random Forest model for feature importance
print("Training Random Forest for feature importance...")
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)  # Use single thread
rf.fit(X_train, y_train)

# Evaluate the model
y_pred = rf.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Model performance - MSE: {mse:.2f}, R²: {r2:.4f}")

# Get feature importances
feature_importances = pd.DataFrame({
    'Feature': X_encoded.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 most important features:")
print(feature_importances.head(10))

# Plot feature importances
plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=feature_importances.head(20))
plt.title('Top 20 Feature Importances')
plt.tight_layout()
plt.savefig('analysis_results/feature_importances.png')
plt.close()

# ===== Principal Component Analysis =====
print("\n=== Principal Component Analysis ===")

# Standardize numerical features
scaler = StandardScaler()
numerical_data = df[numerical_cols].drop(columns=[target], errors='ignore')
numerical_scaled = scaler.fit_transform(numerical_data)

# Apply PCA
pca = PCA()
pca_result = pca.fit_transform(numerical_scaled)

# Calculate explained variance
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

# Plot explained variance
plt.figure(figsize=(10, 6))
plt.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.7, label='Individual')
plt.step(range(1, len(cumulative_variance) + 1), cumulative_variance, where='mid', label='Cumulative')
plt.axhline(y=0.95, color='r', linestyle='--', label='95% Explained Variance')
plt.xlabel('Principal Components')
plt.ylabel('Explained Variance Ratio')
plt.title('PCA Explained Variance')
plt.legend()
plt.tight_layout()
plt.savefig('analysis_results/pca_variance.png')
plt.close()

# Number of components for 95% variance
n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
print(f"Number of components for 95% variance: {n_components_95}")

# Plot first two principal components
plt.figure(figsize=(10, 8))
scatter = plt.scatter(pca_result[:, 0], pca_result[:, 1], c=df[target], cmap='viridis', alpha=0.6)
plt.colorbar(scatter, label=target)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA: First Two Principal Components')
plt.tight_layout()
plt.savefig('analysis_results/pca_scatter.png')
plt.close()

# ===== Clustering Analysis =====
print("\n=== Clustering Analysis ===")

# Suppress specific warnings
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Set environment variable to avoid subprocess call in joblib
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # Set a fixed number of CPUs

# Determine optimal number of clusters using the Elbow method
inertia = []
k_range = range(1, 11)
for k in k_range:
    # KMeans doesn't have n_jobs parameter
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(numerical_scaled)
    inertia.append(kmeans.inertia_)

# Plot Elbow method
plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia, 'o-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.grid(True, alpha=0.3)
plt.savefig('analysis_results/kmeans_elbow.png')
plt.close()

# Choose optimal k (this is a simple heuristic, could be improved)
k_optimal = 3  # This should be determined from the elbow plot

# Perform K-means clustering with optimal k
kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
clusters = kmeans.fit_predict(numerical_scaled)

# Add cluster labels to the dataframe
df['cluster'] = clusters

# Analyze clusters
cluster_stats = df.groupby('cluster').agg({
    target: ['mean', 'std', 'min', 'max', 'count'],
    **{col: 'mean' for col in numerical_cols if col != target}
})

print("\nCluster statistics:")
print(cluster_stats)

# Plot clusters in PCA space
plt.figure(figsize=(10, 8))
scatter = plt.scatter(pca_result[:, 0], pca_result[:, 1], c=clusters, cmap='viridis', alpha=0.6)
plt.colorbar(scatter, label='Cluster')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('Clusters in PCA Space')
plt.tight_layout()
plt.savefig('analysis_results/clusters_pca.png')
plt.close()

# ===== Residual Amount by Key Variables =====
print("\n=== Residual Amount Analysis by Key Variables ===")

# Plot residual amount against key variables
key_vars = ['total_mileage_km', 'vehicle_age_months', 'msrp', 'lease_term_months']
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for i, var in enumerate(key_vars):
    sns.regplot(x=var, y=target, data=df, ax=axes[i], scatter_kws={'alpha': 0.3}, line_kws={'color': 'red'})
    axes[i].set_title(f'{target} vs {var}')
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analysis_results/residual_key_vars.png')
plt.close()

# ===== Pair Plot of Key Variables =====
print("\n=== Pair Plot of Key Variables ===")

# Create pair plot for key variables
key_vars_with_target = key_vars + [target, 'cluster']
pair_plot_df = df[key_vars_with_target].sample(min(1000, len(df)))  # Sample to avoid overcrowding

plt.figure(figsize=(16, 14))
sns.pairplot(pair_plot_df, hue='cluster', diag_kind='kde', plot_kws={'alpha': 0.5})
plt.suptitle('Pair Plot of Key Variables', y=1.02)
plt.savefig('analysis_results/pair_plot.png')
plt.close()

# ===== Summary =====
print("\n=== Analysis Summary ===")
print(f"Total records analyzed: {len(df)}")
print(f"Target variable: {target}")
print(f"Mean {target}: {df[target].mean():.2f}")
print(f"Median {target}: {df[target].median():.2f}")
print(f"Standard deviation of {target}: {df[target].std():.2f}")
print(f"Range of {target}: {df[target].min():.2f} to {df[target].max():.2f}")

print("\nTop 3 variables correlated with residual_amount:")
for var, corr in target_corrs.head(3).items():
    print(f"- {var}: {corr:.4f}")

print("\nAnalysis complete. Results saved to 'analysis_results/' directory.")
