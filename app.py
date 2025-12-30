import streamlit as st
import pandas as pd
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="Forensic AI Platform", layout="wide")

st.title("Forensic AI – Cash Flow Risk Engine")
st.caption(
    "AI-based forensic risk screening using public cash-flow data. "
    "This tool provides early-warning signals, not proof of fraud."
)

# =========================================================
# UI HELPERS
# =========================================================
def section(title):
    st.markdown(f"## {title}")
    st.markdown("---")

def badge(text, color):
    st.markdown(
        f"""
        <span style="
        background-color:{color};
        color:white;
        padding:6px 14px;
        border-radius:20px;
        font-size:14px;">
        {text}
        </span>
        """,
        unsafe_allow_html=True
    )

# =========================================================
# LOAD DATA
# =========================================================
@st.cache_data
def load_data():
    df = pd.read_csv("data/final_forensic_scores_ai.csv")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False)]
    return df

df = load_data()

df["year"] = df["year"].astype(str)
df["company"] = df["company"].astype(str)
df = df[df["company"].str.lower() != "nan"]

# =========================================================
# RISK BAND
# =========================================================
low_cutoff = df["final_forensic_risk"].quantile(0.40)
high_cutoff = df["final_forensic_risk"].quantile(0.80)

def assign_risk_band(score):
    if score >= high_cutoff:
        return "High Risk"
    elif score >= low_cutoff:
        return "Medium Risk"
    return "Low Risk"

df["Risk Band"] = df["final_forensic_risk"].apply(assign_risk_band)

# =========================================================
# PAGE SELECTION
# =========================================================
page = st.sidebar.radio("Select View", ["Portfolio View", "Company Deep-Dive"])

# =========================================================
# PORTFOLIO VIEW
# =========================================================
if page == "Portfolio View":

    section("Portfolio Risk Overview")

    year_selected = st.sidebar.selectbox(
        "Select Financial Year",
        sorted(df["year"].unique(), reverse=True)
    )

    df_year = df[df["year"] == year_selected].copy()
    df_year = df_year.sort_values("final_forensic_risk", ascending=False)
    df_year["Risk Rank"] = range(1, len(df_year) + 1)

    display_df = df_year[
        [
            "Risk Rank",
            "company",
            "Risk Band",
            "final_forensic_risk",
            "numeric_risk_score",
            "nlp_risk_score",
        ]
    ].rename(
        columns={
            "company": "Company",
            "final_forensic_risk": "Final Forensic Risk",
            "numeric_risk_score": "Numeric Risk Score",
            "nlp_risk_score": "NLP Risk Score",
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

# =========================================================
# HIGH-RISK COMPANIES (TOP 20%)
# =========================================================
section("High-Risk Companies (Top 20%)")

cutoff = df_year["final_forensic_risk"].quantile(0.80)

high_risk_df = (
    df_year[df_year["final_forensic_risk"] >= cutoff]
    .loc[:, ["Risk Rank", "company", "Risk Band", "final_forensic_risk"]]
    .rename(columns={
        "company": "Company",
        "final_forensic_risk": "Final Forensic Risk"
    })
)

st.dataframe(
    high_risk_df,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# COMPANY DEEP-DIVE
# =========================================================
if page == "Company Deep-Dive":

    section("Company Forensic Deep-Dive")

    company_selected = st.selectbox(
        "Select Company",
        sorted(df["company"].unique())
    )

    company_df = df[df["company"] == company_selected].copy()

    company_df["year_num"] = (
        company_df["year"].str.extract(r"(\d{4})").astype(float)
    )
    company_df = company_df.dropna(subset=["year_num"]).sort_values("year_num")

    latest = company_df.iloc[-1]

    # -------------------------
    # BADGES
    # -------------------------
    c1, c2, c3 = st.columns(3)
    with c1:
        badge(
            f"Risk Band: {latest['Risk Band']}",
            "#DC2626" if latest["Risk Band"] == "High Risk" else "#F59E0B"
        )
    with c2:
        badge(
            f"AI Flag: {latest['ai_flag']}",
            "#7C3AED" if latest["ai_flag"] == "Abnormal" else "#16A34A"
        )
    with c3:
        badge(f"Year: {latest['year']}", "#2563EB")

    # -------------------------
    # PERSISTENCE
    # -------------------------
    anomaly_freq = (company_df["ai_flag"] == "Abnormal").mean()

    if anomaly_freq >= 0.6:
        persistence = "Persistent Risk"
    elif anomaly_freq >= 0.3:
        persistence = "Intermittent Risk"
    else:
        persistence = "One-off Spike"

    section("AI & Persistence Signals")

    m1, m2, m3 = st.columns(3)
    m1.metric("AI Anomaly Score", round(latest["ai_anomaly_score"], 2))
    m2.metric("Abnormal Years (%)", f"{round(anomaly_freq*100,1)}%")
    m3.metric("Risk Persistence", persistence)

    # -------------------------
    # VERDICT
    # -------------------------
    section("Overall Forensic Risk Verdict")

    if latest["Risk Band"] == "High Risk" or persistence == "Persistent Risk":
        st.error("High forensic risk detected. Structural cash-flow anomalies observed.")
    elif latest["Risk Band"] == "Medium Risk":
        st.warning("Moderate forensic risk. Continued monitoring advised.")
    else:
        st.success("Low forensic risk based on current analysis.")

    # -------------------------
    # RISK DRIVERS
    # -------------------------
    section("Key Cash Diversion Risk Drivers (Latest Year)")

    risk_drivers = {
        "Cash Conversion Stress": latest["cash_conversion"],
        "Capex Pressure": latest["capex_pressure"],
        "Investing Leakage": latest["investing_leakage"],
        "Financing Masking": latest["financing_mask"],
        "Cash Flow Gap": latest["cash_flow_gap"],
        "CFO Volatility": latest["cfo_volatility"],
    }

    st.dataframe(
        pd.DataFrame.from_dict(risk_drivers, orient="index", columns=["Value"])
        .sort_values("Value", ascending=False),
        use_container_width=True,
    )

    # -------------------------
    # TREND
    # -------------------------
    section("Risk Trend Over Time")
    st.line_chart(company_df.set_index("year_num")["final_forensic_risk"])

    # -------------------------
    # RAW DATA
    # -------------------------
    with st.expander("View Detailed Financial & Model Data"):
        st.dataframe(latest.to_frame(name="Value"), use_container_width=True)

    # -------------------------
    # PDF EXPORT
    # -------------------------
    section("Export Forensic Report")

    def generate_pdf():
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph("Forensic AI – Corporate Fund Diversion Report", styles["Title"]))
        story.append(Spacer(1, 12))
        story.append(Paragraph(f"Company: {company_selected}", styles["Normal"]))
        story.append(Paragraph(f"Year: {latest['year']}", styles["Normal"]))
        story.append(Paragraph(f"Risk Band: {latest['Risk Band']}", styles["Normal"]))
        story.append(Paragraph(f"AI Flag: {latest['ai_flag']}", styles["Normal"]))
        story.append(Paragraph(f"Risk Persistence: {persistence}", styles["Normal"]))
        story.append(Spacer(1, 12))

        for k, v in risk_drivers.items():
            story.append(Paragraph(f"{k}: {round(v,2)}", styles["Normal"]))

        doc.build(story)
        buffer.seek(0)
        return buffer

    if st.button("📄 Generate Forensic PDF"):
        pdf = generate_pdf()
        st.download_button(
            "⬇️ Download Report",
            pdf,
            file_name=f"{company_selected}_Forensic_Report.pdf",
            mime="application/pdf",
        )
