import streamlit as st
import pandas as pd

# ---------------------------------
# PAGE CONFIG
# ---------------------------------
st.set_page_config(
    page_title="Forensic AI Platform",
    layout="wide"
)

st.title("Forensic AI – Cash Flow Risk Engine")

# ---------------------------------
# LOAD DATA
# ---------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/final_forensic_scores.csv")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False)]
    return df

df = load_data()

# ---------------------------------
# BASIC CLEANING
# ---------------------------------
df["year"] = df["year"].astype(str)
df["company"] = df["company"].astype(str)
df = df[df["company"].str.lower() != "nan"]

# ---------------------------------
# RISK BAND CLASSIFICATION
# ---------------------------------
low_cutoff = df["final_forensic_risk"].quantile(0.40)
high_cutoff = df["final_forensic_risk"].quantile(0.80)

def assign_risk_band(score):
    if score >= high_cutoff:
        return "High Risk"
    elif score >= low_cutoff:
        return "Medium Risk"
    else:
        return "Low Risk"

df["Risk Band"] = df["final_forensic_risk"].apply(assign_risk_band)

# ---------------------------------
# PAGE SELECTION
# ---------------------------------
page = st.sidebar.radio(
    "Select View",
    ["Portfolio View", "Company Deep-Dive"]
)

# =================================
# PORTFOLIO VIEW
# =================================
if page == "Portfolio View":

    st.sidebar.header("Filters")

    year_selected = st.sidebar.selectbox(
        "Select Financial Year",
        sorted(df["year"].unique(), reverse=True)
    )

    df_year = df[df["year"] == year_selected]

    df_ranked = df_year.sort_values(
        by="final_forensic_risk",
        ascending=False
    ).reset_index(drop=True)

    df_ranked["Risk Rank"] = df_ranked.index + 1

    st.subheader(f"Portfolio Risk Overview – {year_selected}")

    st.dataframe(
        df_ranked[
            [
                "Risk Rank",
                "company",
                "Risk Band",
                "final_forensic_risk",
                "numeric_risk_score",
                "nlp_risk_score"
            ]
        ]
    )

    st.subheader("High-Risk Companies (Top 20%)")

    threshold = df_ranked["final_forensic_risk"].quantile(0.80)

    high_risk = df_ranked[
        df_ranked["final_forensic_risk"] >= threshold
    ]

    st.dataframe(
        high_risk[
            ["Risk Rank", "company", "final_forensic_risk"]
        ]
    )

# =================================
# COMPANY DEEP-DIVE
# =================================
if page == "Company Deep-Dive":

    st.subheader("Company Forensic Deep-Dive")

    company_selected = st.selectbox(
        "Select Company",
        sorted(df["company"].unique())
    )

    company_df = df[df["company"] == company_selected].copy()

    # Extract numeric year safely
    company_df["year_num"] = (
        company_df["year"]
        .str.extract(r"(\d{4})")
        .astype(float)
    )

    company_df = company_df.dropna(subset=["year_num"])
    company_df = company_df.sort_values("year_num")

    st.write("### Forensic Risk Trend Over Time")
    st.line_chart(
        company_df.set_index("year_num")["final_forensic_risk"]
    )

    latest = company_df.iloc[-1]

    st.write("### Forensic Risk Interpretation")

    if latest["Risk Band"] == "High Risk":
        st.error(
            "High forensic risk detected. Significant anomalies in cash flows "
            "and/or disclosures. Deeper forensic review recommended."
        )
    elif latest["Risk Band"] == "Medium Risk":
        st.warning(
            "Moderate forensic risk. Some inconsistencies detected. Monitoring advised."
        )
    else:
        st.success(
            "Low forensic risk. Financial behaviour broadly consistent with peers."
        )

    st.write("### Risk Composition (Latest Year)")

    st.bar_chart({
        "Cash Flow Risk": latest["numeric_risk_score"],
        "Disclosure Risk": latest["nlp_risk_score"]
    })

    st.write("### Underlying Data (Latest Year)")
    st.dataframe(latest.to_frame(name="Value"))
