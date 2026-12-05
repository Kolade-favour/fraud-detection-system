import streamlit as st
import pandas as pd
import requests

API_URL = "http://localhost:8007/predict"

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

st.title("Credit Card Fraud Detection System")

st.write(
    "Analyse transactions and identify potentially fraudulent activity."
)

# For the former initial duplicate list of feature_names V26,as a PCA transformed
# feature was duplicated

feature_names = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount"
]
# more specific exception handling for the requests.post call, to catch connection errors, timeouts, and HTTP errors separately. 

def call_prediction_api(payload: dict) -> tuple[dict | None, str | None]:
    """Send a single transaction payload and return (result_dict, error_message)."""
    try:
        response = requests.post(API_URL, json=payload, timeout=30)
        response.raise_for_status()
        return response.json(), None
    except requests.exceptions.ConnectionError:
        return None, f"Connection refused at {API_URL}. Verify the backend server is running."
    except requests.exceptions.Timeout:
        return None, "Prediction server timed out after 30 seconds."
    except requests.exceptions.HTTPError as e:
        detail = e.response.text if e.response is not None else str(e)
        status = e.response.status_code if e.response is not None else "Unknown"
        return None, f"Server returned HTTP {status}: {detail}"
    except requests.exceptions.RequestException as e:
        return None, f"Unexpected request error: {e}"

#Section for manual transaction analysis

st.header("Manual Transaction Analysis")

transaction = {}

with st.form("transaction_form"):

    for feature in feature_names:

        transaction[feature] = st.number_input(
            feature,
            value=0.0,
            format="%.6f"
        )

    submitted = st.form_submit_button(
        "Analyse Transaction"
    )

if submitted:
    data, error = call_prediction_api(transaction)
    if error:
        st.error(error)
    else:
        st.session_state.result = data
        st.success("Transaction analysed successfully")

if "result" in st.session_state:
    result = st.session_state.result
    prob = result.get("probability")
    pred = result.get("prediction")

#previous try except block removed, 
# as the call_prediction_api function now handles exceptions and returns error messages.
   
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Fraud Probability",
            f"{prob:.2%}" if isinstance(prob, (int, float)) else "N/A"
        )
    with col2:
        st.metric(
            "Prediction",
            "Fraud" if pred == 1 else ("Legitimate" if pred == 0 else str(pred))
        )

    st.subheader("Model Explanation")
    st.write(result.get("explanation", "No explanation available."))

#CSV uploader for batch transaction analysis

st.header("Batch Transaction Analysis")

uploaded_file = st.file_uploader(
    "Upload your transaction CSV",
    type=["csv"]
)

#Next 2 lines might be redundant, but I want to test first

df = pd.DataFrame()
final_df = pd.DataFrame()

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Transactions")

    st.dataframe(df.head())

    missing_columns = set(feature_names) - set(df.columns)

#Treat with caution.

    if missing_columns:
        st.error(f"Missing columns: {sorted(missing_columns)}")
    elif df[feature_names].isna().any().any():
        st.error("CSV contains missing (NaN) values in feature columns. Clean or impute them before running predictions.")
    else:
        st.success("CSV structure is valid")

        if st.button("Analyse All Transactions"):
            results = []
            first_error = None
            progress = st.progress(0)

            for index, (_, row) in enumerate(df.iterrows()):
                payload = {k: float(row[k]) for k in feature_names}
                data, error = call_prediction_api(payload)

                if error:
                    if first_error is None:
                        first_error = error
                    results.append({
                        "prediction": None,
                        "probability": None,
                        "explanation": error
                    })
                else:
                    results.append({
                        "prediction": data.get("prediction"),
                        "probability": data.get("probability"),
                        "explanation": data.get("explanation", "No explanation available.")
                    })

                progress.progress((index + 1) / len(df))

            if first_error:
                st.error(f"Batch analysis encountered errors. First error: {first_error}")

            results_df = pd.DataFrame(results)
            st.session_state.batch_results = pd.concat(
                [df.reset_index(drop=True), results_df.reset_index(drop=True)],
                axis=1
            )
            
if "batch_results" in st.session_state and not st.session_state.batch_results.empty:
    final_df = st.session_state.batch_results

    st.subheader("Transaction Analysis Results")
    st.dataframe(final_df)

    fraud_count = int((final_df["prediction"] == 1).sum())
    legitimate_count = int((final_df["prediction"] == 0).sum())
    failed_count = int(final_df["prediction"].isna().sum())

    col1, col2, col3 = st.columns(3)
    col1.metric("Flagged Transactions", fraud_count)
    col2.metric("Legitimate Predictions", legitimate_count)
    col3.metric("Failed Rows", failed_count)

    for index, row in final_df.iterrows():
        if row["prediction"] == 1:
            with st.expander(f"Transaction {index + 1}: View Explanation"):
                st.write(row["explanation"])