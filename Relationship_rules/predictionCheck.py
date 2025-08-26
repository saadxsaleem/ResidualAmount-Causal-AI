import pandas as pd
import numpy as np

# Load your dataset (replace with your CSV if needed)
df = pd.read_csv("synthetic_leases_20000.csv")

# --- Rule functions ---
def rv_age(m):
    if m <= 12:
        return -1.2 * m
    elif m <= 36:
        return -14.4 - 0.85 * (m - 12)
    else:
        return -34.8 - 0.5 * (m - 36)

def rv_mileage(mileage, age_months):
    baseline = 15000 * (age_months / 12)
    excess = max(0, mileage - baseline)
    penalty = 0
    if excess > 0:
        if excess <= 10000:
            penalty -= (excess / 10000) * 1
        elif excess <= 30000:
            penalty -= 1 + (excess - 10000) / 10000 * 3
        else:
            penalty -= 1 + 6 + (excess - 30000) / 10000 * 5
    return penalty

def rv_segment(seg):
    return {"SUV": 4, "Truck": 3, "Sedan": 0, "Sports": -3, "Luxury": 2}.get(seg, 0)

def rv_fuel(ft):
    return {"Hybrid": 2, "Gasoline": 0, "Diesel": -1, "EV": -5}.get(ft, 0)

def rv_cpi(cpi):
    return 0.05 * (cpi - 100)

def rv_ir(ir):
    return -0.20 * ir

def rv_unemp(u):
    return -0.30 * u

def rv_lease(d):
    if d < 36:
        return 0.3 * (36 - d)
    elif d > 36:
        return -0.25 * (d - 36)
    else:
        return 0

# --- Apply rules ---
df["RV_age"] = df["vehicle_age_months"].apply(rv_age)
df["RV_mileage"] = df.apply(lambda r: rv_mileage(r["total_mileage_km"], r["vehicle_age_months"]), axis=1)
df["RV_segment"] = df["segment"].apply(rv_segment)
df["RV_fuel"] = df["fuel_type"].apply(rv_fuel)
df["RV_CPI"] = df["market_CPI_index"].apply(rv_cpi)
df["RV_IR"] = df["market_IR10"].apply(rv_ir)
df["RV_Unemp"] = df["market_unemployment"].apply(rv_unemp)
df["RV_lease"] = df["lease_term_months"].apply(rv_lease)

# Final RV% (ignoring options + model-age for now)
df["RV_percent"] = 100 + df[["RV_age","RV_mileage","RV_segment","RV_fuel","RV_CPI","RV_IR","RV_Unemp","RV_lease"]].sum(axis=1)
df["RV_percent"] = df["RV_percent"].clip(lower=5, upper=120)

# Predicted residual amount = RV% * MSRP / 100
df["predicted_residual"] = df["RV_percent"] * df["msrp"] / 100

# Error analysis
df["error"] = df["predicted_residual"] - df["residual_amount"]

# Print some results
print(df[["id","residual_amount","predicted_residual","error"]].head())

# Error metrics
mae = df["error"].abs().mean()
rmse = np.sqrt((df["error"]**2).mean())
print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}")


import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))
plt.scatter(df["residual_amount"], df["predicted_residual"], alpha=0.7)
plt.plot([df["residual_amount"].min(), df["residual_amount"].max()],
         [df["residual_amount"].min(), df["residual_amount"].max()],
         color="red", linestyle="--", label="Perfect Fit")

plt.xlabel("Actual Residual Amount")
plt.ylabel("Predicted Residual Amount")
plt.title("Predicted vs Actual Residuals")
plt.legend()
plt.grid(True)
plt.show()
