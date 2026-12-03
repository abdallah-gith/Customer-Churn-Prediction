"""Score customers with the saved pipeline.

Usage:  python predict.py customers.csv
The CSV needs the original Telco columns (customerID and Churn are optional).
"""
import sys

import joblib
import pandas as pd

import churn_features  # noqa: F401  (needed so the pipeline can be unpickled)

THRESHOLD = 0.5  # lower it to catch more churners at the cost of more false alarms

pipe = joblib.load('models/churn_pipeline.pkl')
data = pd.read_csv(sys.argv[1])
data['churn_probability'] = pipe.predict_proba(data)[:, 1].round(3)
data['will_churn'] = (data['churn_probability'] >= THRESHOLD).astype(int)
cols = [c for c in ['customerID'] if c in data] + ['churn_probability', 'will_churn']
print(data[cols].sort_values('churn_probability', ascending=False).to_string(index=False))
