"""Feature engineering for the Telco churn project.

Kept in a module (not in the notebook) so the saved pipeline can be loaded
from any script or service.
"""
import numpy as np
import pandas as pd

ADDON_COLS = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
              'TechSupport', 'StreamingTV', 'StreamingMovies', 'MultipleLines']
BINARY_COLS = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling'] + ADDON_COLS
SERVICE_COLS = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
TENURE_ORDER = {'0-12': 0, '13-24': 1, '25-48': 2, '49-60': 3, '61-72': 4}
NUM_FEATURES = ['tenure', 'MonthlyCharges', 'TotalCharges',
                'avg_monthly_spend', 'charge_diff', 'num_services']
ONEHOT_FEATURES = ['InternetService', 'Contract', 'PaymentMethod']


def engineer_features(X):
    """Raw Telco columns -> cleaned, engineered, numerically-encoded columns.

    Works row by row (no statistics learned from the data), so it is safe to
    use before the train/test split and inside a Pipeline.
    One-hot encoding and scaling are left to the ColumnTransformer.
    """
    X = X.copy()
    X = X.drop(columns=['customerID', 'Churn'], errors='ignore')
    X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce').fillna(0)

    for col in ADDON_COLS:
        X[col] = X[col].replace({'No internet service': 'No', 'No phone service': 'No'})

    X['tenure_group'] = pd.cut(X['tenure'], bins=[-1, 12, 24, 48, 60, 72],
                               labels=list(TENURE_ORDER)).astype(str)
    X['num_services'] = (X[SERVICE_COLS] == 'Yes').sum(axis=1)
    X['num_services'] += (X['InternetService'] != 'No').astype(int)

    avg = X['TotalCharges'] / X['tenure'].replace(0, np.nan)
    X['avg_monthly_spend'] = avg.fillna(X['MonthlyCharges'])
    X['charge_diff'] = X['MonthlyCharges'] - X['avg_monthly_spend']

    X['is_month_to_month'] = (X['Contract'] == 'Month-to-month').astype(int)
    X['is_electronic_check'] = (X['PaymentMethod'] == 'Electronic check').astype(int)
    X['is_fiber'] = (X['InternetService'] == 'Fiber optic').astype(int)
    X['is_new_customer'] = (X['tenure'] <= 12).astype(int)
    X['has_protection'] = ((X['OnlineSecurity'] == 'Yes') | (X['TechSupport'] == 'Yes') |
                           (X['DeviceProtection'] == 'Yes')).astype(int)
    X['has_family'] = ((X['Partner'] == 'Yes') | (X['Dependents'] == 'Yes')).astype(int)

    # binary text -> 0/1, tenure_group -> ordinal
    for col in BINARY_COLS:
        X[col] = X[col].map({'No': 0, 'Yes': 1, 'Female': 0, 'Male': 1})
    X['tenure_group'] = X['tenure_group'].map(TENURE_ORDER)
    return X


def build_preprocessor():
    """ColumnTransformer: scale numerics, one-hot the multi-class columns."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    return ColumnTransformer(
        [('num', StandardScaler(), NUM_FEATURES),
         ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False),
          ONEHOT_FEATURES)],
        remainder='passthrough', verbose_feature_names_out=False)


def build_pipeline(model):
    """Raw dataframe -> engineered features -> preprocessing -> model."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    return Pipeline([
        ('features', FunctionTransformer(engineer_features)),
        ('prep', build_preprocessor()),
        ('model', model),
    ])
