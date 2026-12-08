# Customer Churn Prediction & Retention Intelligence

End-to-end binary classification on the Telco Customer Churn dataset (7,043 customers, 20 features). The model produces calibrated churn probabilities so the retention team can target interventions using expected net economic value rather than risk alone.

## Live Demo
🔗 **[Open the Streamlit App](https://customer-churn-prediction-app-ewsbmnjp64ihcztr45rpfh.streamlit.app/)**

![Workflow](docs/workflow.png)

## Project Structure

```text
Customer_Churn_Prediction.ipynb   Main notebook (EDA -> models -> MLflow -> calibration -> SHAP -> retention ROI)
churn_features.py                 Feature engineering + preprocessing Pipeline module (raw schema -> model)
predict.py                        CLI batch scoring script using saved pipeline and calibrated threshold
requirements.txt                  Root project dependencies
data/                             Raw dataset (WA_Fn-UseC_-Telco-Customer-Churn.csv)
models/                           Saved pipeline & metadata (churn_pipeline.pkl, model_metadata.json)
application/                      Deployable Streamlit application
  ├── app.py                      Dashboard, Prediction UI, SHAP Explainability, Retention Intelligence
  ├── churn_features.py           Pipeline module bundled for standalone app deployment
  ├── churn_pipeline.pkl          Saved sklearn Pipeline
  ├── model_metadata.json         Model metrics, risk bands, calibration curve & decision threshold
  └── requirements.txt            App-specific dependencies
docs/workflow.mmd / workflow.png  Project workflow diagram
mlruns/                           MLflow experiment tracking runs
```

## How to Run

### 1. Install dependencies & run the Streamlit app locally
```bash
pip install -r application/requirements.txt
streamlit run application/app.py
```

### 2. Score a batch CSV from the CLI
```bash
pip install -r requirements.txt
python predict.py data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 3. Reproduce training & inspect experiments
```bash
# Run all cells of Customer_Churn_Prediction.ipynb from the project root
mlflow ui   # Compare experiment runs at http://127.0.0.1:5000
```

## What the Notebook Does

| Step | Summary |
|---|---|
| EDA | Distributions, churn rate per feature, chi-square ranking, correlations |
| Cleaning | 11 blank `TotalCharges` (`tenure = 0`) set to 0; `"No internet/phone service"` normalized inside `FeatureEngineer` |
| Feature engineering | `tenure_group`, `num_services`, `avg_monthly_spend`, `charge_diff`, `is_new_customer`, `has_protection`, `has_family`, `has_streaming`, `autopay` |
| Encoding / scaling | `StandardScaler` for numeric features, passthrough for binary indicators, `OneHotEncoder` for multi-class columns inside `ColumnTransformer` |
| Class imbalance | ~73:27 split; compares `class_weight='balanced'` (recall 0.79, inflated probabilities) vs. calibrated Logistic Regression + CV threshold tuning (`0.31`) |
| Models | Logistic Regression, Decision Tree, KNN, SVM, Gradient Boosting (5-fold stratified CV) |
| Feature selection & PCA | SelectKBest, RFE, Random Forest importance, and PCA (95% variance) evaluated inside `Pipeline` |
| Tuning & Calibration | 1-SE rule on CV log-loss (`C = 0.03`), out-of-fold threshold tuning (`0.31`), Brier score & decile calibration check |
| Evaluation & Tracking | Confusion matrix, ROC curve, learning curve (no overfitting), MLflow logging |
| Explainability & ROI | SHAP global/local explanations + Cost-Sensitive Retention Decision System & sensitivity analysis |

## Results

* **Final Calibrated Pipeline (Test Set, 1,409 customers, threshold = 0.31):**
  * **ROC-AUC:** `0.841` | **PR-AUC:** `0.629`
  * **Recall:** `0.735` | **Precision:** `0.535` | **F1:** `0.619` | **Accuracy:** `0.760`
  * **Brier Score:** `0.139` (mean predicted probability `0.267` vs. actual churn rate `0.265`)
* **Step-by-step Tuned Balanced LR (Section 12 comparison):** Recall `0.78`, Precision `0.52`, F1 `0.62`, ROC-AUC `0.839` (Train F1 `0.635` vs. CV F1 `0.634`).
* **Risk Bands (Test Set):** Low (`0.00–0.25`, actual churn `8.7%`), Medium (`0.25–0.50`, actual churn `36.7%`), High (`0.50–1.00`, actual churn `66.1%`).

Main churn drivers: month-to-month contract, short tenure, higher monthly charges, fiber optic, and electronic check. Lower risk: two-year contract, long tenure, and online security. These are associations in the historical dataset, not proven causes.

## Using the Pipeline Programmatically

```python
import joblib
import pandas as pd
import churn_features  # required for unpickling FeatureEngineer

pipe = joblib.load("models/churn_pipeline.pkl")
proba = pipe.predict_proba(new_customers_df)[:, 1]
```
