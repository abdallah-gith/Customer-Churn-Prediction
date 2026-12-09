import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Ensure local and root modules (churn_features, analyst, retention) can be imported
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
for _p in (str(BASE_DIR), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import churn_features  # noqa: F401


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Customer Churn | Retention Intelligence",
    page_icon="📊",
    layout="wide",
)

DATA_PATH = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
METADATA_PATH = BASE_DIR / "model_metadata.json"
MODEL_PATHS = [
    BASE_DIR / "churn_pipeline.pkl",
    BASE_DIR / "churn_pipeline(1).pkl",
]

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


# =========================================================
# 2. LOAD MODEL, METADATA AND DATA
# =========================================================

@st.cache_resource
def load_model():
    for path in MODEL_PATHS:
        if path.exists():
            return joblib.load(path), path.name
    raise FileNotFoundError(
        "Model file not found. Add churn_pipeline.pkl to the application folder."
    )


@st.cache_data
def load_metadata():
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {
        "model": "Logistic Regression",
        "decision_threshold": 0.31,
        "raw_features": list(churn_features.RAW_FEATURES),
        "risk_bands": [
            {"band": "Low", "min_prob": 0.0, "max_prob": 0.25},
            {"band": "Medium", "min_prob": 0.25, "max_prob": 0.50},
            {"band": "High", "min_prob": 0.50, "max_prob": 1.0},
        ],
    }


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset file not found. Add WA_Fn-UseC_-Telco-Customer-Churn.csv to the application folder."
        )

    data = pd.read_csv(DATA_PATH)
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0.0)
    return data


try:
    model, loaded_model_name = load_model()
    metadata = load_metadata()
    df = load_data()
except Exception as error:
    st.error(f"Could not load the application files: {error}")
    st.stop()

if "Churn" not in df.columns:
    st.error("The dataset must contain the Churn target column.")
    st.stop()

THRESHOLD = float(metadata.get("decision_threshold", 0.31))
MODEL_NAME = str(metadata.get("model", "Logistic Regression"))
MODEL_FEATURES = list(
    getattr(model, "feature_names_in_", metadata.get("raw_features", churn_features.RAW_FEATURES))
)

RISK_BANDS = sorted(
    metadata.get(
        "risk_bands",
        [
            {"band": "Low", "min_prob": 0.0, "max_prob": 0.25},
            {"band": "Medium", "min_prob": 0.25, "max_prob": 0.50},
            {"band": "High", "min_prob": 0.50, "max_prob": 1.0},
        ],
    ),
    key=lambda b: float(b["min_prob"]),
)


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def prepare_model_input(data):
    """Align input DataFrame columns with the schema expected by churn_pipeline.pkl."""
    result = data.copy()

    for column in MODEL_FEATURES:
        if column not in result.columns:
            if column in df.columns:
                if pd.api.types.is_numeric_dtype(df[column]):
                    result[column] = float(df[column].median())
                else:
                    result[column] = str(df[column].mode()[0])
            else:
                result[column] = 0.0

    result = result[MODEL_FEATURES].copy()

    for column in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)

    return result


def positive_class_probability(data):
    prepared = prepare_model_input(data)
    probabilities = model.predict_proba(prepared)
    classifier = model.named_steps.get("classifier", model[-1])
    classes = list(classifier.classes_)
    positive_index = classes.index(1) if 1 in classes else 1
    return probabilities[:, positive_index]


def risk_label(probability):
    for band in RISK_BANDS:
        lo = float(band["min_prob"])
        hi = float(band["max_prob"])
        is_last = band is RISK_BANDS[-1]
        if (probability >= lo and probability < hi) or (is_last and probability >= lo):
            return f"{band['band']} Risk"
    return "High Risk" if probability >= 0.50 else "Low Risk"


def make_histogram(series, bins, label):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return pd.DataFrame({label: []})

    counts, edges = np.histogram(values, bins=bins)
    labels = [f"{edges[i]:.0f}–{edges[i + 1]:.0f}" for i in range(len(edges) - 1)]
    return pd.DataFrame({label: counts}, index=labels)


def calculate_retention(
    probabilities,
    monthly_charges,
    annual_gross_margin,
    intervention_success_rate,
    intervention_cost,
):
    revenue_at_risk = np.maximum(monthly_charges, 0) * 12
    expected_retained_value = (
        probabilities
        * intervention_success_rate
        * revenue_at_risk
        * annual_gross_margin
    )
    net_benefit = expected_retained_value - intervention_cost
    return revenue_at_risk, expected_retained_value, net_benefit


@st.cache_resource
def get_shap_explainer():
    import shap

    preprocessor = model[:-1]
    classifier = model.steps[-1][1]

    background_raw = prepare_model_input(
        df.sample(min(100, len(df)), random_state=42)
    )
    background = preprocessor.transform(background_raw)
    if hasattr(background, "toarray"):
        background = background.toarray()

    if hasattr(model.named_steps.get("preprocessor"), "get_feature_names_out"):
        feature_names = list(model.named_steps["preprocessor"].get_feature_names_out())
    else:
        feature_names = [f"Feature {i}" for i in range(background.shape[1])]

    explainer = shap.Explainer(classifier, background)
    return explainer, feature_names


def get_shap_values(customer):
    preprocessor = model[:-1]
    explainer, feature_names = get_shap_explainer()

    customer_raw = prepare_model_input(customer)
    transformed_customer = preprocessor.transform(customer_raw)
    if hasattr(transformed_customer, "toarray"):
        transformed_customer = transformed_customer.toarray()

    shap_values = explainer(transformed_customer)
    values = shap_values.values
    if values.ndim == 3:
        values = values[:, :, -1]

    return feature_names, np.asarray(values).reshape(-1)


# =========================================================
# 4. SIDEBAR
# =========================================================

st.sidebar.title("Customer Churn Intelligence")
st.sidebar.caption("Prediction | Explainability | Retention Decisions")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Churn Prediction",
        "SHAP Explainability",
        "Retention Intelligence",
        "Customer Insights",
        "AI Analyst Chat",
    ],
)

st.sidebar.divider()
st.sidebar.info(f"Model: {MODEL_NAME}")
st.sidebar.caption(f"Loaded file: {loaded_model_name}")
st.sidebar.caption(f"Pipeline raw features: {len(MODEL_FEATURES)}")
st.sidebar.caption(f"Decision threshold: {THRESHOLD:.2f}")
if "test_metrics" in metadata:
    tm = metadata["test_metrics"]
    st.sidebar.caption(
        f"Test ROC-AUC: {tm.get('roc_auc', 0):.3f} | PR-AUC: {tm.get('pr_auc', 0):.3f}"
    )


# =========================================================
# 5. DASHBOARD
# =========================================================

if page == "Dashboard":
    st.title("Customer Churn Dashboard")
    st.write("Monitor customer behavior, churn patterns, and retention performance.")
    st.divider()

    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        contract_options = ["All"] + sorted(df["Contract"].dropna().unique().tolist())
        selected_contract = st.selectbox("Contract Type", contract_options)
    with filter_col2:
        payment_options = ["All"] + sorted(df["PaymentMethod"].dropna().unique().tolist())
        selected_payment = st.selectbox("Payment Method", payment_options)

    filtered = df.copy()
    if selected_contract != "All":
        filtered = filtered[filtered["Contract"] == selected_contract]
    if selected_payment != "All":
        filtered = filtered[filtered["PaymentMethod"] == selected_payment]

    total_customers = len(filtered)
    churn_mask = filtered["Churn"].astype(str).str.lower().eq("yes")
    churned = int(churn_mask.sum())
    retained = total_customers - churned

    churn_rate = (churned / total_customers * 100) if total_customers else 0
    retention_rate = (retained / total_customers * 100) if total_customers else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", f"{total_customers:,}")
    k2.metric("Churned Customers", f"{churned:,}")
    k3.metric("Churn Rate", f"{churn_rate:.2f}%")
    k4.metric("Retention Rate", f"{retention_rate:.2f}%")

    st.divider()

    chart1, chart2 = st.columns(2)
    with chart1:
        st.subheader("Churn Distribution")
        churn_counts = (
            filtered["Churn"]
            .value_counts()
            .reindex(["No", "Yes"], fill_value=0)
            .to_frame("Customers")
        )
        st.bar_chart(churn_counts)

    with chart2:
        st.subheader("Churn by Contract")
        contract_churn = pd.crosstab(filtered["Contract"], filtered["Churn"])
        st.bar_chart(contract_churn)

    chart3, chart4 = st.columns(2)
    with chart3:
        st.subheader("Churn by Payment Method")
        payment_churn = pd.crosstab(filtered["PaymentMethod"], filtered["Churn"])
        st.bar_chart(payment_churn)

    with chart4:
        st.subheader("Monthly Charges Distribution")
        st.bar_chart(make_histogram(filtered["MonthlyCharges"], 20, "Customers"))
        st.caption("Number of customers in each monthly-charge range.")

    st.subheader("Customer Tenure Distribution")
    st.bar_chart(make_histogram(filtered["tenure"], 12, "Customers"))
    st.caption("Number of customers in each tenure range.")


# =========================================================
# 6. CHURN PREDICTION
# =========================================================

elif page == "Churn Prediction":
    st.title("Customer Churn Prediction")
    st.write("Enter the customer's information to estimate the probability of churn.")

    st.info(
        f"All {len(MODEL_FEATURES)} raw features used by the calibrated pipeline can be configured below "
        f"(decision threshold: {THRESHOLD:.2f}; risk bands: Low < 25%, Medium 25%–50%, High ≥ 50%)."
    )

    with st.form("prediction_form"):
        left, right = st.columns(2)

        with left:
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=1000.0, value=70.0, step=1.0)
            suggested_total = float(tenure * monthly_charges)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=100000.0, value=suggested_total, step=1.0)
            contract = st.selectbox("Contract", sorted(df["Contract"].dropna().unique()))
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

        with right:
            internet_service = st.selectbox("Internet Service", sorted(df["InternetService"].dropna().unique()))
            payment_method = st.selectbox("Payment Method", sorted(df["PaymentMethod"].dropna().unique()))
            online_security = st.selectbox("Online Security", ["No", "Yes"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes"])

        with st.expander("Additional Services & Customer Profile", expanded=False):
            p1, p2, p3 = st.columns(3)
            with p1:
                senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
            with p2:
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes"])
                online_backup = st.selectbox("Online Backup", ["No", "Yes"])
            with p3:
                device_protection = st.selectbox("Device Protection", ["No", "Yes"])
                streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
                streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes"])

        submitted = st.form_submit_button("Predict Churn", use_container_width=True)

    if submitted:
        customer = pd.DataFrame([{
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": 0.0 if tenure == 0 else total_charges,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "PhoneService": phone_service,
            "PaperlessBilling": paperless_billing,
            "MultipleLines": "No" if phone_service == "No" else multiple_lines,
            "OnlineSecurity": "No" if internet_service == "No" else online_security,
            "OnlineBackup": "No" if internet_service == "No" else online_backup,
            "DeviceProtection": "No" if internet_service == "No" else device_protection,
            "TechSupport": "No" if internet_service == "No" else tech_support,
            "StreamingTV": "No" if internet_service == "No" else streaming_tv,
            "StreamingMovies": "No" if internet_service == "No" else streaming_movies,
            "InternetService": internet_service,
            "Contract": contract,
            "PaymentMethod": payment_method,
        }])

        try:
            probability = float(positive_class_probability(customer)[0])
            prediction = "Yes" if probability >= THRESHOLD else "No"
            band_label = risk_label(probability)
            st.session_state["last_customer"] = customer

            st.divider()
            st.subheader("Prediction Result")

            result1, result2, result3 = st.columns(3)
            result1.metric("Churn Probability", f"{probability * 100:.2f}%")
            result2.metric("Prediction", "Likely to Churn" if prediction == "Yes" else "Likely to Stay")
            result3.metric("Risk Level", band_label)

            st.progress(float(np.clip(probability, 0, 1)))

            if probability >= 0.50:
                st.error("High churn risk! Prioritize a retention action.")
            elif prediction == "Yes":
                st.warning(
                    f"Medium churn risk (above the {THRESHOLD:.2f} decision threshold). Consider a retention action."
                )
            else:
                st.success("Low churn risk (below the decision threshold).")

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# =========================================================
# 7. SHAP EXPLAINABILITY
# =========================================================

elif page == "SHAP Explainability":
    st.title("SHAP Explainability")
    st.write("Understand how the model's transformed input features contribute to an individual prediction.")

    if "last_customer" not in st.session_state:
        st.info("Go to Churn Prediction, make a prediction, then return here to explain it.")
    else:
        customer = st.session_state["last_customer"]

        try:
            probability = float(positive_class_probability(customer)[0])
            st.metric("Customer Churn Probability", f"{probability * 100:.2f}%")
        except Exception as error:
            st.error(f"Could not calculate probability: {error}")
            st.stop()

        if st.button("Generate SHAP Explanation"):
            try:
                with st.spinner("Calculating SHAP values..."):
                    feature_names, values = get_shap_values(customer)

                explanation = pd.DataFrame({
                    "Feature": feature_names,
                    "SHAP Value": values,
                })
                explanation["Absolute Impact"] = explanation["SHAP Value"].abs()
                explanation = explanation.sort_values("Absolute Impact", ascending=False)

                st.subheader("Feature Contributions")
                st.caption("Positive SHAP values push the prediction toward Churn; negative values push toward Retention.")

                chart_data = explanation.head(15).set_index("Feature")[["SHAP Value"]]
                st.bar_chart(chart_data)

                st.subheader("Top Influential Features")
                st.dataframe(explanation[["Feature", "SHAP Value"]].head(10), use_container_width=True, hide_index=True)

            except ImportError:
                st.error("SHAP is not installed. Install it with: pip install shap")
            except Exception as error:
                st.error(f"Could not generate SHAP explanation: {error}")


# =========================================================
# 8. COST-SENSITIVE RETENTION INTELLIGENCE
# =========================================================

elif page == "Retention Intelligence":
    st.title("Cost-Sensitive Retention Intelligence")
    st.write("Prioritize customers using churn probability and an estimated economic value of retention.")

    st.info(
        "This is a business decision layer built on top of the model. "
        "The success rate, gross margin, and intervention cost are business assumptions."
    )

    data_source = st.radio(
        "Customer Data Source",
        ["Built-in Historical Dataset (7,043 customers)", "Upload Customer CSV"],
        horizontal=True,
    )

    target_df = df
    if data_source == "Upload Customer CSV":
        uploaded = st.file_uploader("Upload CSV with raw Telco customer columns", type=["csv"])
        if uploaded is not None:
            try:
                target_df = pd.read_csv(uploaded)
                missing_cols = [c for c in MODEL_FEATURES if c not in target_df.columns]
                if missing_cols:
                    st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
                    st.stop()
                if "TotalCharges" in target_df.columns:
                    target_df["TotalCharges"] = pd.to_numeric(
                        target_df["TotalCharges"], errors="coerce"
                    ).fillna(0.0)
            except Exception as error:
                st.error(f"Could not read uploaded CSV: {error}")
                st.stop()
        else:
            st.info("Upload a CSV file or switch back to the built-in dataset to run the analysis.")
            st.stop()
    else:
        st.caption("Note: Running on the built-in Telco dataset scores the full historical dataset for retention simulation.")

    assumption1, assumption2, assumption3 = st.columns(3)
    with assumption1:
        success_rate = st.slider("Intervention Success Rate (%)", 5, 100, 30, 5) / 100
    with assumption2:
        gross_margin = st.slider("Estimated Gross Margin (%)", 5, 100, 40, 5) / 100
    with assumption3:
        intervention_cost = st.number_input("Intervention Cost ($ per customer)", min_value=0.0, value=25.0, step=5.0)

    if st.button("Calculate Retention Priorities", use_container_width=True):
        try:
            with st.spinner("Analyzing customers..."):
                results = target_df.copy()
                probabilities = positive_class_probability(results)

                revenue_at_risk, expected_value, net_benefit = calculate_retention(
                    probabilities,
                    pd.to_numeric(results["MonthlyCharges"], errors="coerce").fillna(0).to_numpy(),
                    gross_margin,
                    success_rate,
                    intervention_cost,
                )

                results["Churn Probability"] = probabilities
                results["Risk Level"] = [risk_label(p) for p in probabilities]
                results["12-Month Revenue at Risk"] = revenue_at_risk
                results["Expected Retained Gross Value"] = expected_value
                results["Expected Net Benefit"] = net_benefit
                results["Recommended Action"] = np.where(
                    results["Expected Net Benefit"] > 0,
                    "Consider Retention Intervention",
                    "No Intervention Under Current Assumptions",
                )

                results = results.sort_values("Expected Net Benefit", ascending=False)
                st.session_state["retention_results"] = results

        except Exception as error:
            st.error(f"Retention analysis failed: {error}")

    if "retention_results" in st.session_state:
        results = st.session_state["retention_results"]
        positive = results[results["Expected Net Benefit"] > 0]

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Customers Analyzed", f"{len(results):,}")
        metric2.metric("Positive Net Benefit", f"{len(positive):,}")
        metric3.metric("Combined Expected Net Benefit", f"${positive['Expected Net Benefit'].sum():,.2f}")

        st.divider()
        st.subheader("Highest Priority Customers")

        display_columns = [
            "customerID",
            "Churn Probability",
            "Risk Level",
            "12-Month Revenue at Risk",
            "Expected Retained Gross Value",
            "Expected Net Benefit",
            "Recommended Action",
        ]
        available_columns = [c for c in display_columns if c in results.columns]
        st.dataframe(results[available_columns].head(50), use_container_width=True, hide_index=True)

        st.subheader("Expected Net Benefit — Top 30 Customers")
        top30 = results.head(30).copy()
        if "customerID" in top30.columns:
            top30 = top30.set_index("customerID")
        st.bar_chart(top30[["Expected Net Benefit"]])

        csv_data = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Full Retention Analysis",
            data=csv_data,
            file_name="retention_analysis.csv",
            mime="text/csv",
        )


# =========================================================
# 9. CUSTOMER INSIGHTS
# =========================================================

elif page == "Customer Insights":
    st.title("Customer Insights")
    st.write("Explore customer characteristics and understand historical churn patterns.")

    insight1, insight2 = st.columns(2)
    with insight1:
        st.subheader("Churn by Internet Service")
        st.bar_chart(pd.crosstab(df["InternetService"], df["Churn"]))

    with insight2:
        st.subheader("Churn by Tech Support")
        st.bar_chart(pd.crosstab(df["TechSupport"], df["Churn"]))

    st.divider()

    charge_col, tenure_col = st.columns(2)
    with charge_col:
        st.subheader("Average Monthly Charges by Churn")
        avg_charges = df.groupby("Churn")["MonthlyCharges"].mean().to_frame("Average Monthly Charges")
        st.bar_chart(avg_charges)

    with tenure_col:
        st.subheader("Average Tenure by Churn")
        avg_tenure = df.groupby("Churn")["tenure"].mean().to_frame("Average Tenure")
        st.bar_chart(avg_tenure)

    st.divider()
    st.subheader("Customer Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)


# =========================================================
# 10. AI ANALYST CHAT (analyst.py + retention.py)
# =========================================================

elif page == "AI Analyst Chat":
    st.title("AI Churn Analyst Chat")
    st.write(
        "Ask natural-language questions about customer churn risk, drivers, segment summaries, "
        "priority call lists, and approved retention strategies."
    )

    env_key = os.environ.get("GEMINI_API_KEY", "")
    if not env_key:
        try:
            env_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            env_key = ""

    with st.expander("Gemini API Configuration", expanded=not bool(env_key)):
        user_key = st.text_input(
            "GEMINI_API_KEY",
            value="",
            type="password",
            placeholder="Paste your Gemini API key (or set GEMINI_API_KEY in environment)",
        )
        active_key = user_key.strip() or env_key
        if active_key:
            st.success("Gemini API key is configured.")
        else:
            st.warning("Set GEMINI_API_KEY in your environment or paste it above to use AI Analyst Chat.")

    if "analyst_messages" not in st.session_state:
        st.session_state["analyst_messages"] = []

    sample_prompts = [
        "Why is customer 7590-VHVEG at risk, and what would you suggest to retain them?",
        "Which 5 customers should we call first, and what do they have in common?",
        "Give me a segment summary grouped by Contract.",
    ]

    top_cols = st.columns([1, 1, 1, 0.7])
    queued_prompt = None
    for idx, sample in enumerate(sample_prompts):
        if top_cols[idx].button(sample, use_container_width=True, key=f"sample_prompt_{idx}"):
            queued_prompt = sample
    if top_cols[3].button("Clear Chat", use_container_width=True):
        st.session_state["analyst_messages"] = []
        st.rerun()

    for msg in st.session_state["analyst_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    chat_prompt = st.chat_input("Ask about a customer ID (e.g. 7590-VHVEG), top-risk customers, or segments...")
    prompt = queued_prompt or chat_prompt

    if prompt:
        st.session_state["analyst_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not active_key:
                reply = "Please provide a valid `GEMINI_API_KEY` above to run the AI Churn Analyst."
                st.warning(reply)
                st.session_state["analyst_messages"].append({"role": "assistant", "content": reply})
            else:
                with st.spinner("Analyzing customer data and retention rules..."):
                    try:
                        import analyst

                        root_pipe = ROOT_DIR / "models" / "churn_pipeline.pkl"
                        analyst.PIPELINE_PATH = str(root_pipe if root_pipe.exists() else BASE_DIR / loaded_model_name)
                        analyst.DATA_PATH = str(DATA_PATH)

                        if os.environ.get("GEMINI_API_KEY") != active_key:
                            os.environ["GEMINI_API_KEY"] = active_key
                            analyst._client_cache.clear()

                        reply = analyst.ask(prompt)
                        st.markdown(reply)
                        st.session_state["analyst_messages"].append({"role": "assistant", "content": reply})
                    except ImportError as error:
                        reply = f"Missing dependency for AI Analyst Chat: `{error}`. Install `google-genai`."
                        st.error(reply)
                        st.session_state["analyst_messages"].append({"role": "assistant", "content": reply})
                    except Exception as error:
                        reply = f"AI Analyst request failed: {error}"
                        st.error(reply)
                        st.session_state["analyst_messages"].append({"role": "assistant", "content": reply})


# =========================================================
# 11. FOOTER
# =========================================================

st.sidebar.divider()
st.sidebar.caption("Customer Churn Prediction & Retention Intelligence Platform")
