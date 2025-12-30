import pandas as pd
import numpy as np

# -----------------------------
# STEP 1: LOAD INPUT FILES
# -----------------------------

financial_df = pd.read_csv("financial_data.csv")
notes_df = pd.read_csv("notes_text.csv")

# Standardize column names
financial_df.columns = financial_df.columns.str.lower()
notes_df.columns = notes_df.columns.str.lower()

# -----------------------------
# STEP 2: BASIC VALIDATION
# -----------------------------

required_fin_cols = ["company", "year", "net_profit", "cfo", "cfi", "cff",
                     "total_assets", "total_borrowings", "loans_advances",
                     "investments", "capex"]

required_notes_cols = ["company", "year", "disclosure_text"]

missing_fin = set(required_fin_cols) - set(financial_df.columns)
missing_notes = set(required_notes_cols) - set(notes_df.columns)

if missing_fin:
    raise Exception(f"Missing financial columns: {missing_fin}")

if missing_notes:
    raise Exception(f"Missing notes columns: {missing_notes}")

# -----------------------------
# STEP 3: NUMERIC FORENSIC FEATURES
# -----------------------------

def safe_divide(a, b):
    return np.where((b == 0) | (pd.isna(b)), np.nan, a / b)

financial_df["qoe"] = safe_divide(financial_df["cfo"], financial_df["net_profit"])
financial_df["accrual_proxy"] = safe_divide(
    financial_df["net_profit"] - financial_df["cfo"],
    financial_df["total_assets"]
)
financial_df["capex_to_cfo"] = safe_divide(financial_df["capex"], financial_df["cfo"])
financial_df["cfi_intensity"] = safe_divide(
    np.abs(financial_df["cfi"]),
    financial_df["total_assets"]
)
financial_df["cff_dependency"] = safe_divide(
    np.abs(financial_df["cff"]),
    financial_df["total_assets"]
)
financial_df["leverage"] = safe_divide(
    financial_df["total_borrowings"],
    financial_df["total_assets"]
)
financial_df["loans_adv_intensity"] = safe_divide(
    financial_df["loans_advances"],
    financial_df["total_assets"]
)
financial_df["investment_intensity"] = safe_divide(
    financial_df["investments"],
    financial_df["total_assets"]
)

feature_cols = [
    "qoe", "accrual_proxy", "capex_to_cfo", "cfi_intensity",
    "cff_dependency", "leverage",
    "loans_adv_intensity", "investment_intensity"
]

X = financial_df[feature_cols].fillna(financial_df[feature_cols].median())

# -----------------------------
# STEP 4: ISOLATION FOREST
# -----------------------------

from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

iso = IsolationForest(
    n_estimators=300,
    contamination=0.05,
    random_state=42
)

iso.fit(X_scaled)
raw_score = iso.decision_function(X_scaled)

financial_df["numeric_risk_score"] = 1 - (
    (raw_score - raw_score.min()) /
    (raw_score.max() - raw_score.min())
)

# -----------------------------
# STEP 5: SIMPLE NLP RISK (TEMPORARY)
# -----------------------------
# (We will upgrade this later, don't worry)

notes_df["nlp_risk_score"] = notes_df["disclosure_text"].str.len()
notes_df["nlp_risk_score"] = (
    notes_df["nlp_risk_score"] / notes_df["nlp_risk_score"].max()
)

# -----------------------------
# STEP 6: MERGE & FINAL SCORE
# -----------------------------

final_df = financial_df.merge(
    notes_df[["company", "year", "nlp_risk_score"]],
    on=["company", "year"],
    how="left"
)

final_df["final_forensic_risk"] = (
    0.65 * final_df["numeric_risk_score"] +
    0.35 * final_df["nlp_risk_score"]
)

# -----------------------------
# STEP 7: SAVE OUTPUT
# -----------------------------

final_df.to_csv("final_forensic_scores.csv", index=False)

print("✅ final_forensic_scores.csv created successfully")
