import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from datetime import datetime

# ============================================================
# FRAUD RISK ASSESSMENT SYSTEM - STREAMLIT FRONTEND
# ============================================================

API_URL = "http://127.0.0.1:8007"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
REVIEW_OPTIONS = [
    "Suspected Fraud",
    "Legitimate",
    "Needs Further Investigation",
]

st.set_page_config(
    page_title="Fraud Risk Assessment",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------- Styling ---------------------------

st.markdown(
    """
    <style>
    

    html, body, [class*="css"] {
        font-family: Arial, sans-serif;
    }
    .stApp {
        background: #f4f7fb;
        color: #17243a;
    }
    [data-testid="stHeader"] {
        background: rgba(244,247,251,0.92);
    }
    [data-testid="stSidebar"] {
        background: #101d35;
        border-right: 1px solid #20324f;
    }
    [data-testid="stSidebar"] * {
        color: #eaf1fb !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 8px 10px;
        border-radius: 8px;
    }
    h1, h2, h3 {
        font-family: Arial, sans-serif !important;
        color: #14233b;
        letter-spacing: -0.4px;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
    }
    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 0 22px 0;
    }
    .brand-mark {
        width: 42px;
        height: 42px;
        border-radius: 13px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #17b7a2;
        color: #062b35;
        font-size: 23px;
        font-weight: 800;
    }
    .brand-name {
        font-family: 'Manrope', sans-serif;
        font-size: 17px;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.2;
    }
    .brand-sub {
        color: #9fb0c9;
        font-size: 11px;
        margin-top: 3px;
    }
    .hero {
        background: linear-gradient(115deg, #142743 0%, #1c3c5b 62%, #126c70 100%);
        border-radius: 18px;
        padding: 26px 30px;
        color: white;
        margin: 4px 0 24px 0;
        box-shadow: 0 10px 26px rgba(19,43,69,.12);
    }
    .hero-kicker {
        color: #8ce4d8;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }
    .hero-title {
        color: #ffffff;
        font-family: 'Manrope', sans-serif;
        font-size: 27px;
        line-height: 1.25;
        font-weight: 800;
        margin-bottom: 8px;
    }
    .hero-copy {
        color: #d4e1ef;
        font-size: 14px;
        max-width: 760px;
    }
    .section-kicker {
        color: #168f89;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1.3px;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e5ebf3;
        border-radius: 15px;
        padding: 17px 18px;
        box-shadow: 0 4px 14px rgba(22,42,69,.045);
        min-height: 112px;
    }
    .metric-label {
        color: #6b7a90;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 9px;
    }
    .metric-value {
        color: #172b46;
        font-family: 'Manrope', sans-serif;
        font-size: 27px;
        font-weight: 800;
        line-height: 1.1;
    }
    .metric-note {
        color: #8a97a9;
        font-size: 11px;
        margin-top: 7px;
    }
    .panel {
        background: #ffffff;
        border: 1px solid #e5ebf3;
        border-radius: 15px;
        padding: 20px 22px;
        box-shadow: 0 4px 14px rgba(22,42,69,.04);
        margin-bottom: 16px;
    }
    .panel-title {
        color: #1a2c45;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 16px;
        margin-bottom: 5px;
    }
    .muted {
        color: #748399;
        font-size: 13px;
    }
    .risk-pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 100px;
        font-weight: 700;
        font-size: 12px;
    }
    .risk-low { background: #e2f6ed; color: #16734b; }
    .risk-moderate { background: #fff2d9; color: #98600a; }
    .risk-high { background: #fde8e8; color: #b52e36; }
    div.stButton > button[kind="primary"] {
        background: #087f83;
        border: 1px solid #087f83;
        border-radius: 9px;
        color: white;
        font-weight: 700;
        padding: 9px 18px;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #06696d;
        border-color: #06696d;
    }
    div[data-testid="stDownloadButton"] button {
        border-radius: 9px;
        font-weight: 600;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #e5ebf3;
        border-radius: 10px;
        overflow: hidden;
    }
    .footer {
        color: #8a97a9;
        font-size: 11px;
        text-align: center;
        padding: 18px 0 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session state 

if "assessments" not in st.session_state:
    st.session_state.assessments = []
if "last_assessment" not in st.session_state:
    st.session_state.last_assessment = None
if "last_batch" not in st.session_state:
    st.session_state.last_batch = []
if "reviewed_keys" not in st.session_state:
    st.session_state.reviewed_keys = set()

# API helpers 
def api_get(path, timeout=10):
    response = requests.get(f"{API_URL}{path}", timeout=timeout)
    response.raise_for_status()
    return response.json()


def api_post(path, payload, timeout=30):
    response = requests.post(
        f"{API_URL}{path}", json=payload, timeout=timeout
    )
    response.raise_for_status()
    return response.json()


def get_reviews():
    data = api_get("/reviews")
    if isinstance(data, dict):
        reviews = data.get("reviews") or []
    elif isinstance(data, list):
        reviews = data
    else:
        reviews = []
    return reviews if isinstance(reviews, list) else []


def validate_transaction_data(data):
    missing = [feature for feature in FEATURES if feature not in data.columns]
    if missing:
        return False, f"Missing required columns: {', '.join(missing)}"

    try:
        clean = data[FEATURES].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError):
        return False, "All 30 model features must contain numeric values."

    if clean.isnull().any().any():
        return False, "The uploaded data contains missing values."
    return True, clean


def assess_one(features, transaction_id):
    result = api_post(
        "/predict",
        {"features": [float(value) for value in features]},
        timeout=30,
    )
    return {
        "transaction_id": transaction_id,
        "fraud_probability": float(result["fraud_probability"]),
        "risk_percentage": float(result["risk_percentage"]),
        "risk_level": result["risk_level"],
    }


def assess_many(data):
    payload = [
        {"features": [float(value) for value in row]}
        for row in data[FEATURES].values.tolist()
    ]
    return api_post("/predict/batch", payload, timeout=120)


def save_review(assessment, decision, notes):
    payload = {
        "transaction_id": assessment["transaction_id"],
        "fraud_probability": float(assessment["fraud_probability"]),
        "decision": decision,
        "notes": notes or None,
    }
    return api_post("/reviews", payload, timeout=15)


def risk_class(level):
    level = str(level).lower()
    if level == "low":
        return "risk-low"
    if level == "moderate":
        return "risk-moderate"
    return "risk-high"


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_assessment(assessment):
    probability = float(assessment["fraud_probability"])
    percentage = float(assessment["risk_percentage"])
    level = assessment["risk_level"]

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">ASSESSMENT</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
            <div>
                <div class="muted">Transaction reference</div>
                <div style="font-size:19px;font-weight:800;color:#172b46;">{assessment['transaction_id']}</div>
            </div>
            <span class="risk-pill {risk_class(level)}">{level.upper()} RISK</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div style="display:flex;align-items:baseline;gap:8px;margin-top:18px;">
            <span style="font-family:Arial,sans-serif;font-size:38px;font-weight:800;color:#142743;">{percentage:.2f}%</span>
            <span class="muted">Fraud risk score</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(max(0.0, min(1.0, probability)))
    st.markdown("</div>", unsafe_allow_html=True)


def csv_template():
    return pd.DataFrame(columns=FEATURES).to_csv(index=False).encode("utf-8")


# Sidebar 

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">F</div>
            <div>
                <div class="brand-name">FRAUD RISK ASSESSMENT</div>
                <div class="brand-sub">TRANSACTION MONITORING</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Workspace")
    page = st.radio(
        "Navigate",
        [
            "Dashboard",
            "Transaction Assessment",
            "Batch Assessment",
            "Review Decisions",
            "Review Records",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**SYSTEM STATUS**")
    try:
        health = requests.get(API_URL, timeout=3)
        if health.status_code == 200:
            st.success("API connected")
        else:
            st.warning(f"API responded: {health.status_code}")
    except requests.exceptions.RequestException:
        st.error("API offline")


#  Header 

st.title("Fraud Risk Assessment")
st.caption("Transaction monitoring and review")

# Dashboard 

if page == "Dashboard":
    
    st.header("Dashboard")


    session_assessments = st.session_state.assessments
    try:
        reviews = get_reviews() or []
        review_count = len(reviews)
        suspected = sum(r.get("decision") == "Suspected Fraud" for r in reviews)
        legitimate = sum(r.get("decision") == "Legitimate" for r in reviews)
        investigate = sum(
            r.get("decision") == "Needs Further Investigation" for r in reviews
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("HUMAN REVIEWS", review_count, "Saved review records")
        with c2:
            metric_card("SUSPECTED FRAUD", suspected, "Reviewer-selected outcome")
        with c3:
            metric_card("LEGITIMATE", legitimate, "Reviewer-selected outcome")
        with c4:
            metric_card("NEEDS INVESTIGATION", investigate, "Reviewer-selected outcome")

        st.markdown("<br>", unsafe_allow_html=True)
        left, right = st.columns([1.25, 1])
        with left:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title">Assessment activity</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div style="font-size:30px;font-weight:800;color:#142743;">{len(session_assessments)}</div>'
                '<div class="muted">Model assessments in this browser session only</div>',
                unsafe_allow_html=True,
            )
            if session_assessments:
                activity = pd.DataFrame(session_assessments)
                counts = (
                    activity["risk_level"].value_counts()
                    .reindex(["Low", "Moderate", "High"], fill_value=0)
                    .rename_axis("Risk level")
                    .reset_index(name="Transactions")
                )
                fig = px.bar(
                    counts,
                    x="Risk level",
                    y="Transactions",
                    color="Risk level",
                    color_discrete_map={
                        "Low": "#20a779",
                        "Moderate": "#e5a12b",
                        "High": "#d9535d",
                    },
                )
                fig.update_layout(
                    height=260,
                    margin=dict(l=5, r=5, t=10, b=5),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    font_color="#52647b",
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No assessment activity yet.")
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title">Human review outcomes</div>', unsafe_allow_html=True)
            if reviews:
                outcome_data = pd.DataFrame(
                    {
                        "Decision": [
                            "Suspected Fraud",
                            "Legitimate",
                            "Needs Further Investigation",
                        ],
                        "Reviews": [suspected, legitimate, investigate],
                    }
                )
                outcome_data = outcome_data[outcome_data["Reviews"] > 0]
                fig = px.pie(
                    outcome_data,
                    names="Decision",
                    values="Reviews",
                    hole=0.65,
                    color="Decision",
                    color_discrete_map={
                        "Suspected Fraud": "#d9535d",
                        "Legitimate": "#20a779",
                        "Needs Further Investigation": "#e5a12b",
                    },
                )
                fig.update_layout(
                    height=260,
                    margin=dict(l=5, r=5, t=10, b=5),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#52647b",
                    legend=dict(orientation="h", y=-0.15),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No review records available.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.subheader("Recent human reviews")
        if reviews:
            recent = pd.DataFrame(reviews).head(8)
            st.dataframe(recent, use_container_width=True, hide_index=True)
        else:
            st.info("No human reviews have been recorded yet.")

    except requests.exceptions.RequestException as error:
        st.error(f"Could not retrieve review data from the API: {error}")
        

# Single transaction

elif page == "Transaction Assessment":
    
    st.header("Transaction assessment")


    with st.container(border=True):
        transaction_id = st.text_input("Transaction reference", value="TXN-001")
        st.markdown("**Transaction input**")
        st.caption("Required fields: Time, V1–V28 and Amount.")
        st.download_button(
            "Download single-transaction CSV template",
            data=csv_template(),
            file_name="single_transaction_template.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader(
            "Upload a CSV containing exactly one transaction",
            type=["csv"],
            key="single_csv",
        )
        manual = st.text_area(
            "Or paste 30 comma-separated numerical values",
            placeholder="Time, V1, V2, ... V28, Amount",
            height=100,
        )

        if st.button("Assess transaction", type="primary", use_container_width=True):
            if not transaction_id.strip():
                st.error("Enter a transaction reference.")
            else:
                try:
                    feature_values = None
                    if uploaded is not None:
                        frame = pd.read_csv(uploaded)
                        if "Class" in frame.columns:
                            frame = frame.drop(columns=["Class"])
                        if len(frame) != 1:
                            st.error("The single-transaction file must contain exactly one row.")
                        else:
                            valid, checked = validate_transaction_data(frame)
                            if valid:
                                feature_values = checked.iloc[0].tolist()
                            else:
                                st.error(checked)
                    elif manual.strip():
                        try:
                            parsed = [float(v.strip()) for v in manual.split(",")]
                            if len(parsed) != 30:
                                st.error(f"Expected 30 values; received {len(parsed)}.")
                            else:
                                feature_values = parsed
                        except ValueError:
                            st.error("All 30 values must be numeric.")
                    else:
                        st.warning("Upload a CSV or paste the 30 feature values.")

                    if feature_values is not None:
                        with st.spinner("Assessing transaction..."):
                            assessment = assess_one(feature_values, transaction_id.strip())
                        st.session_state.last_assessment = assessment
                        st.session_state.assessments.append(assessment)
                        st.success("Assessment completed.")
                except requests.exceptions.RequestException as error:
                    st.error(f"Prediction request failed: {error}")
                except Exception as error:
                    st.error(f"Could not process this transaction: {error}")

    if st.session_state.last_assessment:
        render_assessment(st.session_state.last_assessment)
    

# Batch assessment

elif page == "Batch Assessment":
    st.markdown('<div class="section-kicker">MULTI-TRANSACTION ANALYSIS</div>', unsafe_allow_html=True)
    st.header("Batch assessment")

    st.download_button(
        "Download batch CSV template",
        data=csv_template(),
        file_name="batch_transactions_template.csv",
        mime="text/csv",
    )
    uploaded_batch = st.file_uploader(
        "Choose transaction CSV",
        type=["csv"],
        key="batch_csv",
    )

    if uploaded_batch is not None:
        try:
            batch_data = pd.read_csv(uploaded_batch)
            if "Class" in batch_data.columns:
                batch_data = batch_data.drop(columns=["Class"])
            st.markdown("**File preview**")
            st.dataframe(batch_data.head(8), use_container_width=True, hide_index=True)
            st.caption(f"{len(batch_data):,} transaction rows loaded.")

            valid, checked = validate_transaction_data(batch_data)
            if not valid:
                st.error(checked)
            elif len(checked) == 0:
                st.warning("The uploaded CSV contains no transactions.")
            elif len(checked) > 5000:
                st.warning("For this demo, upload no more than 5,000 transactions at a time.")
            elif st.button("Assess all transactions", type="primary"):
                try:
                    with st.spinner(f"Assessing {len(checked):,} transactions..."):
                        response_data = assess_many(checked)
                    results = response_data.get("results", [])
                    if len(results) != len(checked):
                        st.error("The API returned a different number of results than the uploaded rows.")
                    else:
                        assessed = []
                        for index, item in enumerate(results):
                            assessed.append(
                                {
                                    "transaction_id": f"BATCH-{index + 1:05d}",
                                    "fraud_probability": float(item["fraud_probability"]),
                                    "risk_percentage": float(item["risk_percentage"]),
                                    "risk_level": item["risk_level"],
                                }
                            )
                        st.session_state.last_batch = assessed
                        st.session_state.assessments.extend(assessed)
                        st.success(f"Completed risk assessment for {len(assessed):,} transactions.")
                except requests.exceptions.RequestException as error:
                    st.error(f"Batch API request failed: {error}")

        except Exception as error:
            st.error(f"Could not read the uploaded CSV: {error}")

    if st.session_state.last_batch:
        results_df = pd.DataFrame(st.session_state.last_batch)
        high = int((results_df["risk_level"] == "High").sum())
        moderate = int((results_df["risk_level"] == "Moderate").sum())
        low = int((results_df["risk_level"] == "Low").sum())
        st.subheader("Batch results")
        a, b, c = st.columns(3)
        with a:
            metric_card("HIGH RISK", f"{high:,}", "Model risk category")
        with b:
            metric_card("MODERATE RISK", f"{moderate:,}", "Model risk category")
        with c:
            metric_card("LOW RISK", f"{low:,}", "Model risk category")
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download assessment results",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="fraud_risk_assessment_results.csv",
            mime="text/csv",
        )
        

# Human review 
elif page == "Review Decisions":
    
    st.header("Review decisions")


    if not st.session_state.assessments:
        st.info("No assessments available.")
    else:
        assessment_frame = pd.DataFrame(st.session_state.assessments)
        st.dataframe(assessment_frame, use_container_width=True, hide_index=True)

        # Build unique labels if the same transaction reference was assessed more than once.
        choices = {}
        for index, assessment in enumerate(st.session_state.assessments):
            label = (
                f"{assessment['transaction_id']} | "
                f"{assessment['risk_percentage']:.2f}% risk | "
                f"{assessment['risk_level']}"
            )
            choices[label] = (index, assessment)

        selected_label = st.selectbox("Select an assessment", list(choices.keys()))
        selected_index, selected = choices[selected_label]
        render_assessment(selected)

        st.markdown("**Record human decision**")
        with st.form("human_review_form"):
            decision = st.selectbox("Reviewer decision", REVIEW_OPTIONS)
            notes = st.text_area(
                "Review notes",
                placeholder="Optional",
            )
            submitted = st.form_submit_button("Save human review", type="primary")

        if submitted:
            try:
                with st.spinner("Saving review..."):
                    result = save_review(selected, decision, notes)
                st.success("Review saved successfully.")
                if isinstance(result, dict) and result.get("review_id") is not None:
                    st.caption(f"Review reference: #{result['review_id']}")
            except requests.exceptions.RequestException as error:
                st.error(f"Could not save the review: {error}")

# Review history 

elif page == "Review Records":
    
    st.header("Review records")

    col_refresh, col_space = st.columns([1, 5])
    with col_refresh:
        refresh = st.button("Refresh records")
    try:
        reviews = get_reviews()
        if reviews:
            history = pd.DataFrame(reviews)
            if "review_date" in history.columns:
                history = history.sort_values("review_date", ascending=False)
            st.caption(f"{len(history):,} saved review record(s).")
            st.dataframe(history, use_container_width=True, hide_index=True)
            st.download_button(
                "Download review history",
                data=history.to_csv(index=False).encode("utf-8"),
                file_name="human_review_history.csv",
                mime="text/csv",
            )
        else:
            st.info("No review records found.")
    except requests.exceptions.RequestException as error:
        st.error(f"Could not retrieve review history from the API: {error}")

