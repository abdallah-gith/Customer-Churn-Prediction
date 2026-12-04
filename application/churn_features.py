"""Feature engineering + preprocessing pipeline for the churn model.

The pipeline takes RAW customer columns (as in the Telco CSV, without
customerID / Churn) and returns churn probabilities, so the same object
can be used in the notebook, the Streamlit app and batch scoring.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---- raw input schema -------------------------------------------------
RAW_NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_BINARY = ["SeniorCitizen", "Partner", "Dependents", "PhoneService",
              "PaperlessBilling"]
RAW_ADDON = ["MultipleLines", "OnlineSecurity", "OnlineBackup",
             "DeviceProtection", "TechSupport", "StreamingTV",
             "StreamingMovies"]
RAW_CATEGORICAL = ["InternetService", "Contract", "PaymentMethod"]
RAW_FEATURES = (RAW_NUMERIC + RAW_BINARY + RAW_ADDON + RAW_CATEGORICAL)

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity",
                "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies"]

# ---- engineered / model-side column groups ----------------------------
NUMERIC_MODEL = ["tenure", "MonthlyCharges", "TotalCharges",
                 "avg_monthly_spend", "charge_diff", "num_services"]
BINARY_MODEL = (RAW_BINARY + RAW_ADDON +
                ["is_new_customer", "has_protection", "has_family",
                 "has_streaming", "autopay"])
CATEGORICAL_MODEL = ["InternetService", "Contract", "PaymentMethod",
                     "tenure_group"]


def _yes_no(series):
    """Map Yes/No (and 'No internet service' etc.) to 1/0."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(int)
    return (series.astype(str).str.strip().str.lower() == "yes").astype(int)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Cleans raw columns and adds engineered features (row-wise, no leakage)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        missing = [c for c in RAW_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        self.feature_names_in_ = np.array(RAW_FEATURES, dtype=object)
        self.n_features_in_ = len(RAW_FEATURES)
        return self

    def transform(self, X):
        missing = [c for c in RAW_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        d = X[RAW_FEATURES].copy()

        for c in RAW_NUMERIC:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        # blank TotalCharges only happen for tenure == 0 (not billed yet)
        d["TotalCharges"] = d["TotalCharges"].fillna(0.0)
        d["tenure"] = d["tenure"].fillna(0.0)
        d["MonthlyCharges"] = d["MonthlyCharges"].fillna(0.0)

        for c in RAW_BINARY + RAW_ADDON:
            d[c] = _yes_no(d[c])

        d["num_services"] = d[SERVICE_COLS].sum(axis=1) + (
            d["InternetService"] != "No").astype(int)
        avg = d["TotalCharges"] / d["tenure"].replace(0, np.nan)
        d["avg_monthly_spend"] = avg.fillna(d["MonthlyCharges"])
        d["charge_diff"] = d["MonthlyCharges"] - d["avg_monthly_spend"]
        d["is_new_customer"] = (d["tenure"] <= 12).astype(int)
        d["has_protection"] = ((d["OnlineSecurity"] == 1) |
                               (d["TechSupport"] == 1) |
                               (d["DeviceProtection"] == 1)).astype(int)
        d["has_family"] = ((d["Partner"] == 1) |
                           (d["Dependents"] == 1)).astype(int)
        d["has_streaming"] = ((d["StreamingTV"] == 1) |
                              (d["StreamingMovies"] == 1)).astype(int)
        d["autopay"] = d["PaymentMethod"].astype(str).str.contains(
            "automatic", case=False).astype(int)
        d["tenure_group"] = pd.cut(
            d["tenure"], bins=[-1, 12, 24, 48, 60, np.inf],
            labels=["0-12", "13-24", "25-48", "49-60", "61+"]).astype(str)
        return d

    def get_feature_names_out(self, input_features=None):
        return np.array(NUMERIC_MODEL + BINARY_MODEL + CATEGORICAL_MODEL,
                        dtype=object)


def build_pipeline(classifier):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_MODEL),
            ("bin", "passthrough", BINARY_MODEL),
            ("cat", OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False), CATEGORICAL_MODEL),
        ]
    )
    return Pipeline(steps=[
        ("features", FeatureEngineer()),
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])