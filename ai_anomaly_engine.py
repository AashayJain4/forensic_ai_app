import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("data/final_forensic_scores_enhanced.csv")

feature_cols = [
    "cash_conversion",
    "capex_pressure",
    "investing_leakage",
    "financing_mask",
    "cash_flow_gap",
    "cfo_volatility"
]

X = (
    df[feature_cols]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

# -----------------------------
# STANDARDIZE FEATURES
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# ISOLATION FOREST
# -----------------------------
iso = IsolationForest(
    n_estimators=300,
    contamination=0.15,
    random_state=42
)

iso.fit(X_scaled)

# decision_function: higher = more normal
decision_scores = iso.decision_function(X_scaled)

# invert so higher = more anomalous
raw_anomaly = -decision_scores

# -----------------------------
# Z-SCORE NORMALIZATION (KEY FIX)
# -----------------------------
mean = raw_anomaly.mean()
std = raw_anomaly.std() if raw_anomaly.std() != 0 else 1

df["ai_anomaly_score"] = (raw_anomaly - mean) / std

# rescale to 0–1 for dashboard friendliness
df["ai_anomaly_score"] = (
    df["ai_anomaly_score"] - df["ai_anomaly_score"].min()
) / (
    df["ai_anomaly_score"].max() - df["ai_anomaly_score"].min()
)

# -----------------------------
# FLAG (AGGRESSIVE EARLY WARNING)
# -----------------------------
df["ai_flag"] = df["ai_anomaly_score"].apply(
    lambda x: "Abnormal" if x >= 0.75 else "Normal"
)

# -----------------------------
# SAVE
# -----------------------------
df.to_csv("data/final_forensic_scores_ai.csv", index=False)

print("AI anomaly detection completed successfully (Isolation Forest + z-score).")
