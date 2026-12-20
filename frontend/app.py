import os
import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import numpy as np


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

API_BASE_URL = os.getenv("CHURN_API_URL", "http://127.0.0.1:8000").rstrip("/")


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 0%, rgba(41, 98, 255, 0.10), transparent 30%),
            #0b1120;
    }

    [data-testid="stSidebar"] {
        background: #101a2d;
        border-right: 1px solid #26354d;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    .hero {
        background: linear-gradient(120deg, #172b4d 0%, #182a46 55%, #243b63 100%);
        border: 1px solid #334c72;
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 25px;
    }

    .hero-title {
        color: #ffffff;
        font-size: 30px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .hero-subtitle {
        color: #bdcbe0;
        font-size: 14px;
        line-height: 1.7;
    }

    .section-heading {
        color: #f1f5f9;
        font-size: 19px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 15px;
    }

    .info-card {
        background: #142238;
        border: 1px solid #293d5a;
        border-radius: 14px;
        padding: 18px 20px;
        margin-top: 12px;
        margin-bottom: 12px;
    }

    .info-title {
        color: #dbeafe;
        font-size: 14px;
        font-weight: 700;
        margin-bottom: 7px;
    }

    .info-text {
        color: #a9bad2;
        font-size: 13px;
        line-height: 1.6;
    }

    .footer {
        color: #8293ad;
        text-align: center;
        font-size: 12px;
        padding-top: 25px;
        border-top: 1px solid #26354d;
        margin-top: 35px;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        border-radius: 10px;
        min-height: 45px;
        font-weight: 700;
        border: 1px solid #4778dc;
        background: linear-gradient(100deg, #2563eb, #4f46e5);
        color: white;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        border: 1px solid #93c5fd;
        color: white;
        background: linear-gradient(100deg, #1d4ed8, #4338ca);
    }

    div[data-testid="stMetric"] {
        background: #17243a;
        border: 1px solid #2b3b54;
        border-radius: 14px;
        padding: 15px;
    }

    div[data-testid="stMetricLabel"] {
        color: #a9bad2;
    }

    div[data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    div[data-testid="stExpander"] {
        background: #142238;
        border: 1px solid #293d5a;
        border-radius: 10px;
    }

    div[data-testid="stTabs"] button {
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# API HELPERS
# ==========================================================

def call_api(endpoint: str, customer_data: dict, timeout: int = 60):
    """Call a FastAPI endpoint and display a useful error if it fails."""
    try:
        response = requests.post(
            f"{API_BASE_URL}{endpoint}",
            json=customer_data,
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.ConnectionError:
        st.error(
            "Backend connection failed. Start FastAPI in a separate terminal:\n\n"
            "`python -m uvicorn backend.app.main:app --reload`"
        )
    except requests.exceptions.Timeout:
        st.error("The API request timed out. Please try again.")
    except requests.exceptions.HTTPError:
        st.error(
            f"API returned HTTP {response.status_code} for `{endpoint}`.\n\n"
            f"Response: {response.text[:1500]}"
        )
    except requests.exceptions.RequestException as error:
        st.error(f"Request error: {error}")
    except ValueError:
        st.error(f"The API returned an invalid JSON response for `{endpoint}`.")

    return None


def prepare_customer_csv(uploaded_file):
    """
    Prepare an uploaded customer CSV for the batch prediction API.
    Supports the original Telco Customer Churn dataset.
    """

    df = pd.read_csv(uploaded_file)

    # Remove columns not used by the prediction model.
    df = df.drop(
        columns=["customerID", "Churn"],
        errors="ignore",
    )

    required_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    # Keep the exact feature order used by the API.
    df = df[required_columns].copy()

    # Convert numerical columns.
    numeric_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # TotalCharges can be blank in the original dataset.
    # The trained preprocessing pipeline handles missing values.
    df["TotalCharges"] = df["TotalCharges"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Other numerical fields must be valid.
    if df[["SeniorCitizen", "tenure", "MonthlyCharges"]].isna().any().any():
        raise ValueError(
            "SeniorCitizen, tenure and MonthlyCharges "
            "must contain valid numerical values."
        )

    if (
        not df["SeniorCitizen"].isin([0, 1]).all()
        or (df["tenure"] < 0).any()
        or (df["MonthlyCharges"] < 0).any()
        or (df["TotalCharges"].dropna() < 0).any()
    ):
        raise ValueError(
            "Invalid numerical values found in customer records."
        )

    # Convert numeric values to Python-compatible types.
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["tenure"] = df["tenure"].astype(int)

    # Convert missing TotalCharges values to None for JSON.
    df = df.astype(object).where(pd.notna(df), None)

    return df


def readable_feature_name(feature: str) -> str:
    """Convert transformed sklearn feature names into readable labels."""
    name = str(feature).strip()

    for prefix in ("num__", "cat__", "remainder__"):
        if name.startswith(prefix):
            name = name[len(prefix):]

    categorical_features = {
        "Contract": "Contract",
        "PaymentMethod": "Payment Method",
        "InternetService": "Internet Service",
        "MultipleLines": "Multiple Lines",
        "OnlineSecurity": "Online Security",
        "OnlineBackup": "Online Backup",
        "DeviceProtection": "Device Protection",
        "TechSupport": "Tech Support",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming Movies",
        "gender": "Gender",
        "Partner": "Partner",
        "Dependents": "Dependents",
        "PhoneService": "Phone Service",
        "PaperlessBilling": "Paperless Billing",
    }

    for column, label in categorical_features.items():
        if name.startswith(column + "_"):
            value = name[len(column) + 1:].replace("_", " ")
            return f"{label}: {value}"

    replacements = {
        "SeniorCitizen": "Senior Citizen",
        "MonthlyCharges": "Monthly Charges",
        "TotalCharges": "Total Charges",
        "tenure": "Tenure (months)",
        "gender": "Gender",
    }

    if name in replacements:
        return replacements[name]

    return name.replace("_", " ").strip().title()


def normalize_shap_data(explanation: dict) -> pd.DataFrame:
    """Validate and normalize the top-feature payload from the explanation API."""
    features = explanation.get("top_features", [])

    if not isinstance(features, list) or not features:
        return pd.DataFrame(columns=["Feature", "SHAP Value", "Impact"])

    df = pd.DataFrame(features)

    if "feature" not in df.columns or "shap_value" not in df.columns:
        raise ValueError(
            "The explanation response must contain `feature` and `shap_value` "
            "for every item in `top_features`."
        )

    df["SHAP Value"] = pd.to_numeric(df["shap_value"], errors="coerce")
    df = df.dropna(subset=["SHAP Value"]).copy()
    df["Feature"] = df["feature"].map(readable_feature_name)

    if "impact" in df.columns:
        df["Impact"] = df["impact"].fillna("").astype(str)
    else:
        df["Impact"] = df["SHAP Value"].apply(
            lambda value: "Pushes towards churn" if value > 0
            else "Pushes away from churn" if value < 0
            else "Little or no directional impact"
        )

    # Keep the strongest contributions first in the table.
    df["Absolute impact"] = df["SHAP Value"].abs()
    df = df.sort_values("Absolute impact", ascending=False)

    return df[["Feature", "SHAP Value", "Impact", "Absolute impact"]]


# ==========================================================
# HEADER
# ==========================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">📊 ChurnIQ — Customer Intelligence</div>
        <div class="hero-subtitle">
            Predict customer churn. Understand model decisions.
            Discover the factors influencing customer retention
            through machine learning and SHAP explainability.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# CUSTOMER INPUT WORKSPACE
# ==========================================================

st.markdown(
    '<div class="section-heading">👤 Customer Profile Configuration</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="info-card">
        <div class="info-text">
            Configure customer demographics, account details, subscribed services
            and billing information. All customer inputs are available directly
            on this dashboard.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown("### 👤 Demographics")

        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No",
        )
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])

        st.divider()
        st.markdown("### 📁 Account Details")

        tenure = st.slider("Tenure (months)", 0, 72, 12)
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"],
        )
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    with col2:
        st.markdown("### 🌐 Subscription Services")

        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"],
        )
        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"],
        )

        internet_options = (
            ["No internet service"] if internet_service == "No" else ["Yes", "No"]
        )

        st.divider()
        st.markdown("### 🔐 Additional Services")

        online_security = st.selectbox("Online Security", internet_options)
        online_backup = st.selectbox("Online Backup", internet_options)
        device_protection = st.selectbox("Device Protection", internet_options)
        tech_support = st.selectbox("Tech Support", internet_options)
        streaming_tv = st.selectbox("Streaming TV", internet_options)
        streaming_movies = st.selectbox("Streaming Movies", internet_options)

    with col3:
        st.markdown("### 💳 Billing Information")

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0,
            format="%.2f",
        )
        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0,
            step=1.0,
            format="%.2f",
        )

        st.divider()
        st.markdown("### 📌 Analysis Configuration")
        st.info(
            "Model: Logistic Regression\n\n"
            "Decision threshold: 0.35\n\n"
            "Explainability: SHAP"
        )
        st.caption(
            "The model identifies the strongest feature contributions "
            "after the customer analysis."
        )

    st.divider()
    analyze_button = st.form_submit_button(
        "🚀 Analyze Customer Churn",
        type="primary",
        use_container_width=True,
    )


# ==========================================================
# BUILD CUSTOMER INPUT
# ==========================================================

customer_data = {
    "SeniorCitizen": senior_citizen,
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "gender": gender,
    "Partner": partner,
    "Dependents": dependents,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
}


# ==========================================================
# RUN ANALYSIS
# ==========================================================

if analyze_button:
    with st.spinner("Running prediction and SHAP analysis..."):
        # These endpoint paths follow the API routes in the supplied app.py.
        prediction_result = call_api("/predict", customer_data)

        if prediction_result is not None:
            explanation_result = call_api("/explain", customer_data)

            if explanation_result is not None:
                st.session_state["prediction"] = prediction_result
                st.session_state["explanation"] = explanation_result
                st.session_state["analyzed_customer"] = customer_data.copy()
                st.success("Customer analysis completed successfully!")



# ==========================================================
# BATCH CUSTOMER CHURN ANALYSIS
# ==========================================================

st.divider()

st.markdown(
    '<div class="section-heading">'
    '📂 Batch Customer Churn Analysis'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="info-card">
        <div class="info-title">
            Analyze multiple customers simultaneously
        </div>
        <div class="info-text">
            Upload a customer CSV file to generate churn predictions,
            risk classifications and a downloadable customer report.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_csv = st.file_uploader(
    "Upload Customer CSV",
    type=["csv"],
    help=(
        "Upload the original Telco Customer Churn dataset "
        "or a CSV containing all 19 required customer features."
    ),
    key="batch_customer_csv",
)

if uploaded_csv is not None:

    try:

        batch_df = prepare_customer_csv(uploaded_csv)

        st.markdown("#### Uploaded Dataset Preview")

        st.caption(
            f"Records detected: {len(batch_df)}"
        )

        st.dataframe(
            batch_df.head(10),
            width="stretch",
            hide_index=True,
        )

        if len(batch_df) == 0:
            st.warning("The uploaded CSV contains no customer records.")

        else:
            total_records = len(batch_df)

            # Accept large CSV files and submit them to FastAPI in chunks.
            # Each API request contains at most 5,000 customers.
            API_BATCH_SIZE = 5000

            st.info(
                f"Ready to analyze {total_records:,} customer records. "
                f"They will be submitted in batches of up to "
                f"{API_BATCH_SIZE:,} customers."
            )

            if st.button(
                "🚀 Run Batch Prediction",
                type="primary",
                width="stretch",
                key="run_batch_prediction",
            ):
                with st.spinner("Analyzing customer records..."):
                    try:
                        all_results = []
                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        for start in range(0, total_records, API_BATCH_SIZE):
                            end = min(start + API_BATCH_SIZE, total_records)
                            chunk = batch_df.iloc[start:end].copy()
                            chunk = chunk.astype(object).where(
                                pd.notna(chunk), None
                            )
                            batch_payload = chunk.to_dict(orient="records")

                            status_text.info(
                                f"Processing customers {start + 1:,}–{end:,} "
                                f"of {total_records:,}..."
                            )

                            response = requests.post(
                                f"{API_BASE_URL}/predict/batch",
                                json=batch_payload,
                                timeout=300,
                            )
                            response.raise_for_status()

                            chunk_result = response.json()
                            if not isinstance(chunk_result, dict):
                                raise ValueError(
                                    "Batch API response must be a JSON object."
                                )

                            chunk_predictions = chunk_result.get("results")
                            if not isinstance(chunk_predictions, list):
                                raise ValueError(
                                    "Batch API response is missing a `results` list."
                                )

                            if len(chunk_predictions) != len(chunk):
                                raise ValueError(
                                    f"Batch {start + 1:,}–{end:,}: expected "
                                    f"{len(chunk):,} predictions but received "
                                    f"{len(chunk_predictions):,}."
                                )

                            all_results.extend(chunk_predictions)
                            progress_bar.progress(end / total_records)

                        results_df = pd.DataFrame(all_results)
                        required_result_columns = {
                            "churn_prediction",
                            "churn_probability",
                            "risk_level",
                            "decision_threshold",
                        }
                        missing_result_columns = (
                            required_result_columns - set(results_df.columns)
                        )
                        if missing_result_columns:
                            raise ValueError(
                                "Batch API response is missing required fields: "
                                + ", ".join(sorted(missing_result_columns))
                            )

                        if len(results_df) != total_records:
                            raise ValueError(
                                f"Expected {total_records:,} predictions, "
                                f"but received {len(results_df):,}."
                            )

                        results_df["churn_probability"] = pd.to_numeric(
                            results_df["churn_probability"],
                            errors="coerce",
                        )
                        results_df["decision_threshold"] = pd.to_numeric(
                            results_df["decision_threshold"],
                            errors="coerce",
                        )

                        if (
                            results_df["churn_probability"].isna().any()
                            or results_df["decision_threshold"].isna().any()
                            or not results_df["churn_probability"].between(0, 1).all()
                            or not results_df["decision_threshold"].between(0, 1).all()
                        ):
                            raise ValueError(
                                "Batch API returned invalid probability or threshold values."
                            )

                        final_df = batch_df.reset_index(drop=True).copy()
                        final_df.insert(
                            0,
                            "Customer Number",
                            range(1, total_records + 1),
                        )
                        final_df["Churn Prediction"] = (
                            results_df["churn_prediction"].astype(str).values
                        )
                        final_df["Churn Probability (%)"] = (
                            results_df["churn_probability"].values * 100
                        ).round(2)
                        final_df["Risk Level"] = (
                            results_df["risk_level"].astype(str).values
                        )
                        final_df["Decision Threshold (%)"] = (
                            results_df["decision_threshold"].values * 100
                        ).round(0)

                        churned = int(
                            (results_df["churn_prediction"] == "Yes").sum()
                        )
                        retained = int(
                            (results_df["churn_prediction"] == "No").sum()
                        )

                        batch_summary = {
                            "total_customers": total_records,
                            "predicted_churn": churned,
                            "predicted_retained": retained,
                        }

                        st.session_state["batch_results"] = final_df
                        st.session_state["batch_summary"] = batch_summary

                        progress_bar.progress(1.0)
                        status_text.success(
                            f"Successfully analyzed {total_records:,} customers!"
                        )
                        st.success("Batch prediction completed successfully!")

                    except requests.exceptions.HTTPError as error:
                        response_text = ""
                        if error.response is not None:
                            response_text = error.response.text[:2000]
                        st.error(
                            f"Batch API returned an HTTP error: {error}\n\n"
                            f"{response_text}"
                        )
                    except requests.exceptions.RequestException as error:
                        st.error(f"Batch API request failed: {error}")
                    except (ValueError, KeyError, TypeError) as error:
                        st.error(f"Batch processing failed: {error}")
                    except Exception as error:
                        st.error(f"Unexpected batch processing error: {error}")

    except Exception as error:

        st.error(
            f"Could not process CSV file: {error}"
        )


# ==========================================================
# DISPLAY BATCH RESULTS
# ==========================================================

if "batch_results" in st.session_state:

    batch_results = st.session_state["batch_results"]

    batch_summary = st.session_state["batch_summary"]

    st.markdown("### 📊 Batch Prediction Dashboard")

    total = batch_summary["total_customers"]

    churned = batch_summary["predicted_churn"]

    retained = batch_summary["predicted_retained"]

    churn_rate = (
        churned / total * 100
        if total > 0 else 0
    )

    # ------------------------------------------------------
    # SUMMARY METRICS
    # ------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        total,
    )

    c2.metric(
        "Predicted Churn",
        churned,
    )

    c3.metric(
        "Predicted Retained",
        retained,
    )

    c4.metric(
        "Predicted Churn Rate",
        f"{churn_rate:.2f}%",
    )

    st.divider()

    # ------------------------------------------------------
    # RISK DISTRIBUTION
    # ------------------------------------------------------

    st.markdown("#### Customer Risk Distribution")

    risk_counts = (
        batch_results["Risk Level"]
        .value_counts()
        .reindex(
            ["High", "Medium", "Low"],
            fill_value=0,
        )
    )

    risk_col1, risk_col2 = st.columns([2, 1])

    with risk_col1:

        st.bar_chart(
            risk_counts,
            horizontal=True,
            width="stretch",
        )

    with risk_col2:

        st.markdown("**Risk breakdown**")

        st.write(f"🔴 High risk: {risk_counts['High']}")

        st.write(f"🟡 Medium risk: {risk_counts['Medium']}")

        st.write(f"🟢 Low risk: {risk_counts['Low']}")

    st.divider()

    # ------------------------------------------------------
    # CUSTOMER FILTER
    # ------------------------------------------------------

    st.markdown("#### Customer Prediction Records")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        risk_filter = st.selectbox(
            "Filter by Risk Level",
            [
                "All",
                "High",
                "Medium",
                "Low",
            ],
            key="batch_risk_filter",
        )

    with filter_col2:

        prediction_filter = st.selectbox(
            "Filter by Prediction",
            [
                "All",
                "Yes",
                "No",
            ],
            key="batch_prediction_filter",
        )

    filtered_df = batch_results.copy()

    if risk_filter != "All":

        filtered_df = filtered_df[
            filtered_df["Risk Level"] == risk_filter
        ]

    if prediction_filter != "All":

        filtered_df = filtered_df[
            filtered_df["Churn Prediction"] == prediction_filter
        ]

    st.dataframe(
        filtered_df,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        f"Displaying {len(filtered_df)} of {total} customer records."
    )

    # ------------------------------------------------------
    # DOWNLOAD REPORT
    # ------------------------------------------------------

    st.markdown("#### 📥 Export Batch Report")

    csv_output = batch_results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Complete Prediction Report",
        data=csv_output,
        file_name="churniq_batch_prediction_report.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )


# ==========================================================
# RESULTS DASHBOARD
# ==========================================================

if (
    "prediction" in st.session_state
    and "explanation" in st.session_state
    and "analyzed_customer" in st.session_state
):
    prediction = st.session_state["prediction"]
    explanation = st.session_state["explanation"]
    analyzed_customer = st.session_state["analyzed_customer"]

    try:
        probability = float(prediction["churn_probability"])
        threshold = float(prediction["decision_threshold"])
        churn_prediction = str(prediction["churn_prediction"])
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Prediction response is missing a required field: {error}")
        st.stop()

    # Keep the progress bar within Streamlit's expected 0..1 range.
    probability = min(max(probability, 0.0), 1.0)
    risk_percentage = probability * 100

    if probability >= 0.70:
        risk_level = "High"
        risk_color = "#fb7185"
        risk_description = "The model estimates a high likelihood of customer churn."
    elif probability >= 0.35:
        risk_level = "Medium"
        risk_color = "#fbbf24"
        risk_description = "The model estimates a moderate likelihood of customer churn."
    else:
        risk_level = "Low"
        risk_color = "#34d399"
        risk_description = "The model estimates a relatively low likelihood of customer churn."

    st.divider()
    st.markdown(
        '<div class="section-heading">📈 Prediction Overview</div>',
        unsafe_allow_html=True,
    )

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Churn Probability", f"{risk_percentage:.2f}%")
    metric2.metric("Prediction", churn_prediction)
    metric3.metric("Risk Level", risk_level)
    metric4.metric("Decision Threshold", f"{threshold * 100:.0f}%")

    st.markdown(
        '<div class="section-heading">Customer Risk Assessment</div>',
        unsafe_allow_html=True,
    )

    # Use native Streamlit elements for the risk display. This avoids raw HTML
    # appearing in the page if a browser/Streamlit version handles HTML differently.
    with st.container(border=True):
        st.markdown(f"**Churn Probability: {risk_percentage:.2f}%**")
        st.progress(probability)
        st.markdown(
            f"<h3 style='color:{risk_color}; margin: 0.4rem 0;'>"
            f"{risk_level} Risk — {churn_prediction}</h3>",
            unsafe_allow_html=True,
        )
        st.caption(risk_description)

    st.caption(
        "Risk bands are dashboard presentation labels. The model's actual "
        "Yes/No classification uses the configured decision threshold."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🧠 SHAP Explainability",
        "👤 Customer Profile",
        "💡 Retention Insights",
        "⚙️ Technical Details",
    ]
    )

    # ======================================================
    # TAB 1: SHAP EXPLAINABILITY
    # ======================================================

    with tab1:
        st.markdown("### What influenced this prediction?")
        st.write(
            "SHAP values show how individual transformed features contribute "
            "to the model's raw output."
        )

        try:
            shap_df = normalize_shap_data(explanation)
        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Could not interpret the SHAP response: {error}")
            shap_df = pd.DataFrame(
                columns=["Feature", "SHAP Value", "Impact", "Absolute impact"]
            )

        if shap_df.empty:
            st.warning(
                "No SHAP feature contributions were returned by the explanation API."
            )
        else:
            # --------------------------------------------------
            # INTERACTIVE SHAP VISUALIZATION
            # --------------------------------------------------

            st.markdown("#### Feature Contribution Analysis")

            # Sort features by absolute SHAP contribution.
            plot_df = shap_df.copy()
            plot_df["Absolute SHAP"] = plot_df["SHAP Value"].abs()
            plot_df = plot_df.sort_values("Absolute SHAP", ascending=True)

            # Red = increases churn output; green = decreases churn output.
            bar_colors = [
                "#ef5350" if value > 0 else "#10b981"
                for value in plot_df["SHAP Value"]
            ]

            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=plot_df["SHAP Value"],
                    y=plot_df["Feature"],
                    orientation="h",
                    marker=dict(
                        color=bar_colors,
                        line=dict(
                            color="rgba(255,255,255,0.15)",
                            width=1,
                        ),
                    ),
                    customdata=plot_df["Impact"],
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "SHAP Value: %{x:.5f}<br>"
                        "Impact: %{customdata}"
                        "<extra></extra>"
                    ),
                )
            )

            fig.add_vline(
                x=0,
                line_width=2,
                line_dash="dash",
                line_color="#94a3b8",
            )

            fig.update_layout(
                height=max(420, len(plot_df) * 48),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.55)",
                font=dict(
                    family="Inter",
                    size=12,
                    color="#e2e8f0",
                ),
                xaxis=dict(
                    title="SHAP Value (log-odds contribution)",
                    zeroline=False,
                    showgrid=True,
                    gridcolor="rgba(148,163,184,0.15)",
                ),
                yaxis=dict(
                    title="",
                    showgrid=False,
                    automargin=True,
                    tickfont=dict(size=12),
                ),
                margin=dict(l=15, r=25, t=25, b=55),
                showlegend=False,
                hoverlabel=dict(
                    bgcolor="#17243a",
                    font_size=13,
                    font_family="Inter",
                ),
            )

            st.plotly_chart(
                fig,
                width="stretch",
                config={
                    "displayModeBar": True,
                    "displaylogo": False,
                    "responsive": True,
                },
            )

            # --------------------------------------------------
            # CONTRIBUTION SUMMARY
            # --------------------------------------------------

            positive_count = int((shap_df["SHAP Value"] > 0).sum())
            negative_count = int((shap_df["SHAP Value"] < 0).sum())
            neutral_count = int((shap_df["SHAP Value"] == 0).sum())

            positive_total = float(
                shap_df.loc[shap_df["SHAP Value"] > 0, "SHAP Value"].sum()
            )
            negative_total = float(
                shap_df.loc[shap_df["SHAP Value"] < 0, "SHAP Value"].sum()
            )

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric(
                    "Pushing Towards Churn",
                    positive_count,
                    help="Number of displayed features with positive SHAP values.",
                )
            with c2:
                st.metric(
                    "Pushing Away From Churn",
                    negative_count,
                    help="Number of displayed features with negative SHAP values.",
                )
            with c3:
                st.metric(
                    "Neutral Features",
                    neutral_count,
                    help="Number of displayed features with zero SHAP values.",
                )

            st.markdown("#### Contribution Summary")
            summary_col1, summary_col2 = st.columns(2)

            with summary_col1:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div style="color:#ef5350;font-weight:700;">
                            Positive Contributions
                        </div>
                        <div style="font-size:24px;font-weight:800;color:#f8fafc;margin-top:8px;">
                            +{positive_total:.4f}
                        </div>
                        <div class="info-text">
                            Combined positive SHAP values among the displayed features.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with summary_col2:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div style="color:#10b981;font-weight:700;">
                            Negative Contributions
                        </div>
                        <div style="font-size:24px;font-weight:800;color:#f8fafc;margin-top:8px;">
                            {negative_total:.4f}
                        </div>
                        <div class="info-text">
                            Combined negative SHAP values among the displayed features.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("#### Detailed SHAP Contributions")
            display_df = shap_df[["Feature", "SHAP Value", "Impact"]].copy()
            display_df["SHAP Value"] = display_df["SHAP Value"].round(6)

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Feature": st.column_config.TextColumn(
                        "Feature",
                        width="large",
                    ),
                    "SHAP Value": st.column_config.NumberColumn(
                        "SHAP Value",
                        format="%.6f",
                    ),
                    "Impact": st.column_config.TextColumn(
                        "Model Impact",
                        width="large",
                    ),
                },
            )

            st.info(
                "Positive SHAP values increase the model's raw log-odds output, "
                "while negative values decrease it. They are not direct "
                "percentage-point changes in churn probability."
            )
            st.caption(
                "The table shows the top features returned by the explanation API, "
                "not necessarily every transformed feature."
            )

    # ======================================================
    # TAB 2: CUSTOMER PROFILE
    # ======================================================

    with tab2:
        st.markdown("### Customer Information")

        profile_df = pd.DataFrame(
            [
                {"Feature": key, "Customer Value": str(value)}
                for key, value in analyzed_customer.items()
            ]
        )

        profile_col1, profile_col2 = st.columns(2)

        with profile_col1:
            st.markdown("#### Account & Demographics")
            account_keys = [
                "gender",
                "SeniorCitizen",
                "Partner",
                "Dependents",
                "tenure",
                "Contract",
                "PaperlessBilling",
                "PaymentMethod",
            ]
            account_df = profile_df[profile_df["Feature"].isin(account_keys)]
            st.dataframe(
                account_df,
                use_container_width=True,
                hide_index=True,
            )

        with profile_col2:
            st.markdown("#### Services & Billing")
            service_keys = [
                "PhoneService",
                "MultipleLines",
                "InternetService",
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
                "MonthlyCharges",
                "TotalCharges",
            ]
            service_df = profile_df[profile_df["Feature"].isin(service_keys)]
            st.dataframe(
                service_df,
                use_container_width=True,
                hide_index=True,
            )


    # ======================================================
    # TAB 3: CUSTOMER RETENTION INSIGHTS
    # ======================================================

    with tab3:

        st.markdown("### 💡 Customer Retention Intelligence")

        st.write(
            "Business-oriented observations based on this customer's "
            "profile, churn prediction and SHAP contributions."
        )

        # Use the original SHAP feature names and values.
        raw_shap = pd.DataFrame(
            explanation["top_features"]
        )

        recommendations = []

        def add_recommendation(
            title,
            reason,
            action,
            priority="Medium",
        ):
            recommendations.append(
                {
                    "title": title,
                    "reason": reason,
                    "action": action,
                    "priority": priority,
                }
            )

        # --------------------------------------------------
        # 1. CONTRACT INSIGHTS
        # --------------------------------------------------

        contract_contribution = raw_shap[
            raw_shap["feature"].str.contains(
                "Contract_Month-to-month",
                case=False,
                regex=False,
            )
        ]

        if (
            analyzed_customer["Contract"] == "Month-to-month"
            and not contract_contribution.empty
            and contract_contribution.iloc[0]["shap_value"] > 0
        ):
            add_recommendation(
                "Encourage a longer-term contract",
                "The month-to-month contract feature is pushing "
                "the model output towards churn.",
                "Offer a transparent comparison of annual and "
                "two-year plans, including any available loyalty benefits.",
                "High",
            )

        # --------------------------------------------------
        # 2. TENURE INSIGHTS
        # --------------------------------------------------

        tenure_contribution = raw_shap[
            raw_shap["feature"].str.contains(
                "tenure",
                case=False,
                regex=False,
            )
        ]

        if (
            analyzed_customer["tenure"] <= 12
            and not tenure_contribution.empty
            and tenure_contribution.iloc[0]["shap_value"] > 0
        ):
            add_recommendation(
                "Strengthen early customer engagement",
                "The customer has relatively short tenure, and "
                "the tenure feature increases the model output.",
                "Schedule an onboarding follow-up, check service "
                "satisfaction and provide guidance on available benefits.",
                "High",
            )

        # --------------------------------------------------
        # 3. ONLINE SECURITY
        # --------------------------------------------------

        security_contribution = raw_shap[
            raw_shap["feature"].str.contains(
                "OnlineSecurity_No",
                case=False,
                regex=False,
            )
        ]

        if (
            analyzed_customer["OnlineSecurity"] == "No"
            and not security_contribution.empty
            and security_contribution.iloc[0]["shap_value"] > 0
        ):
            add_recommendation(
                "Review online security needs",
                "The absence of online security is associated "
                "with a higher model output for this customer.",
                "Explain the available online security service "
                "and let the customer decide whether it meets their needs.",
                "Medium",
            )

        # --------------------------------------------------
        # 4. TECH SUPPORT
        # --------------------------------------------------

        support_contribution = raw_shap[
            raw_shap["feature"].str.contains(
                "TechSupport_No",
                case=False,
                regex=False,
            )
        ]

        if (
            analyzed_customer["TechSupport"] == "No"
            and not support_contribution.empty
            and support_contribution.iloc[0]["shap_value"] > 0
        ):
            add_recommendation(
                "Offer support assistance",
                "The absence of tech support contributes "
                "positively to the model output.",
                "Offer a support consultation or explain "
                "available technical assistance options.",
                "Medium",
            )

        # --------------------------------------------------
        # 5. PAYMENT METHOD
        # --------------------------------------------------

        payment_contribution = raw_shap[
            raw_shap["feature"].str.contains(
                "PaymentMethod_Electronic check",
                case=False,
                regex=False,
            )
        ]

        if (
            analyzed_customer["PaymentMethod"] == "Electronic check"
            and not payment_contribution.empty
            and payment_contribution.iloc[0]["shap_value"] > 0
        ):
            add_recommendation(
                "Review payment convenience",
                "The electronic check feature contributes "
                "positively to the model output.",
                "Explain available automatic payment methods "
                "and ask whether the customer would prefer one.",
                "Low",
            )

        # --------------------------------------------------
        # 6. INTERNET SERVICE
        # --------------------------------------------------

        internet_features = raw_shap[
            raw_shap["feature"].str.contains(
                "InternetService_",
                case=False,
                regex=False,
            )
        ]

        positive_internet = internet_features[
            internet_features["shap_value"] > 0
        ]

        if (
            analyzed_customer["InternetService"] != "No"
            and not positive_internet.empty
        ):
            add_recommendation(
                "Check internet service satisfaction",
                "An internet service category contributes "
                "positively to the model output.",
                "Ask about connection reliability, speed and "
                "service satisfaction before suggesting a plan change.",
                "Medium",
            )

        # --------------------------------------------------
        # 7. STREAMING SERVICES
        # --------------------------------------------------

        streaming_fields = [
            "StreamingTV",
            "StreamingMovies",
        ]

        for field in streaming_fields:

            if analyzed_customer[field] == "No":

                feature_name = field + "_No"

                contribution = raw_shap[
                    raw_shap["feature"].str.contains(
                        feature_name,
                        case=False,
                        regex=False,
                    )
                ]

                if (
                    not contribution.empty
                    and contribution.iloc[0]["shap_value"] > 0
                ):
                    add_recommendation(
                        f"Review {field.replace('Streaming', 'streaming ')} options",
                        f"The {field} feature contributes positively "
                        "to the model output.",
                        "Ask about the customer's entertainment "
                        "preferences and explain relevant available plans.",
                        "Low",
                    )

        # --------------------------------------------------
        # RETENTION INSIGHTS DISPLAY
        # --------------------------------------------------

        st.divider()

        st.markdown("#### Recommended Retention Actions")

        if recommendations:

            priority_order = {
                "High": 0,
                "Medium": 1,
                "Low": 2,
            }

            recommendations.sort(
                key=lambda item: priority_order[item["priority"]]
            )

            high_count = sum(
                item["priority"] == "High"
                for item in recommendations
            )

            medium_count = sum(
                item["priority"] == "Medium"
                for item in recommendations
            )

            low_count = sum(
                item["priority"] == "Low"
                for item in recommendations
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("High Priority", high_count)
            c2.metric("Medium Priority", medium_count)
            c3.metric("Low Priority", low_count)

            for index, item in enumerate(recommendations, start=1):

                priority_colors = {
                    "High": "#ef5350",
                    "Medium": "#f59e0b",
                    "Low": "#10b981",
                }

                priority_color = priority_colors[
                    item["priority"]
                ]

                with st.container(border=True):

                    col_left, col_right = st.columns(
                        [4, 1]
                    )

                    with col_left:

                        st.markdown(
                            f"#### {index}. {item['title']}"
                        )

                    with col_right:

                        st.markdown(
                            f"""
                            <div style="
                                text-align:center;
                                padding:6px;
                                border-radius:8px;
                                background:{priority_color}22;
                                color:{priority_color};
                                font-weight:700;
                            ">
                                {item['priority']}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.markdown("**Why this insight?**")
                    st.write(item["reason"])

                    st.markdown("**Suggested action**")
                    st.write(item["action"])

        else:

            st.success(
                "No specific positive SHAP feature matched "
                "the current retention rules. Continue normal "
                "customer engagement and monitor future activity."
            )

        st.divider()

        st.caption(
            "These are rule-based business suggestions generated "
            "from the customer profile and available SHAP values. "
            "They are not causal findings or guaranteed churn-prevention actions."
        )

    # ======================================================
    # TAB 4: TECHNICAL DETAILS
    # ======================================================

    with tab4:
        st.markdown("### Model Information")

        st.json(
            {
                "model": "Logistic Regression",
                "prediction": churn_prediction,
                "churn_probability": probability,
                "decision_threshold": threshold,
                "explanation_output": explanation.get(
                    "explanation_output", "log_odds"
                ),
                "baseline_value": explanation.get("baseline_value"),
                "features_explained": len(explanation.get("top_features", [])),
            }
        )

        st.markdown("#### API Endpoints")
        st.code(
            """
GET  /health
POST /predict
POST /explain
            """.strip(),
            language="text",
        )

        st.markdown("#### Prediction Configuration")
        st.write(
            f"The Logistic Regression model uses a decision threshold of "
            f"{threshold:.2f}. A probability equal to or greater than this "
            f"threshold produces a Yes prediction."
        )

        st.caption(f"API base URL: {API_BASE_URL}")


# ==========================================================
# EMPTY STATE
# ==========================================================

else:
    st.divider()
    with st.container(border=True):
        st.markdown("## 🔍 Ready to analyze your customer")
        st.write(
            "Complete the customer profile above and select "
            "**Analyze Customer Churn** to generate a machine learning "
            "prediction and SHAP explanation."
        )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown(
    """
    <div class="footer">
        ChurnIQ · Customer Churn Prediction &amp; Intelligence<br>
        Built with Python · Scikit-learn · FastAPI · Streamlit · SHAP
    </div>
    """,
    unsafe_allow_html=True,
)
