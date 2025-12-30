import pandas as pd
import numpy as np

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("data/final_forensic_scores.csv")

# Drop unnamed columns
df = df.loc[:, ~df.columns.str.contains("^unnamed", case=False)]

# Ensure numeric conversion
numeric_cols = [
    "net_profit",
    "cfo",
    "cfi",
    "cff",
    "capex",
    "loans_advances",
    "investments"
]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# -----------------------------
# AGGRESSIVE FORENSIC FEATURES
# -----------------------------

# 1. Cash conversion stress
df["cash_conversion"] = df["cfo"] / df["net_profit"]

# 2. Capex absorption pressure (aggressive)
df["capex_pressure"] = df["capex"] / (df["cfo"].abs() + 1)

# 3. Investing leakage proxy (captures loans + investments implicitly)
df["investing_leakage"] = df["cfi"].abs() / (df["cfo"].abs() + 1)

# 4. Financing masking index
df["financing_mask"] = df["cff"] / (df["cfo"].abs() + 1)

# 5. Cash flow imbalance (should theoretically be small)
df["cash_flow_gap"] = (df["cfo"] + df["cfi"] + df["cff"]).abs()

# 6. Operating cash volatility (3-year rolling, company-wise)
df = df.sort_values(["company", "year"])
df["cfo_volatility"] = (
    df.groupby("company")["cfo"]
      .rolling(window=3, min_periods=1)
      .std()
      .reset_index(level=0, drop=True)
)

# -----------------------------
# SAVE ENHANCED DATA
# -----------------------------
df.to_csv("data/final_forensic_scores_enhanced.csv", index=False)

print("Enhanced forensic feature file created successfully.")
