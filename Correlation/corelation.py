import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("synthetic_leases_20000.csv")

# Treatment variables
treatment_variables = [
    'total_mileage_km',
    'lease_term_months',
    'vehicle_age_months',
    'msrp',
    'market_CPI_index',
    'market_IR10',
    'market_unemployment',
    'residual_amount'
]

# Convert to numeric (force errors to NaN if parsing fails)
df[treatment_variables] = df[treatment_variables].apply(pd.to_numeric, errors='coerce')

# Compute correlation matrix
corr = df[treatment_variables].corr()

# Plot correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Plot of Treatment Variables vs Residual Amount")

# Save plot
plt.savefig("correlation_plot.png", dpi=300, bbox_inches="tight")

plt.show()
