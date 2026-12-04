# Customer Churn Prediction & Retention Intelligence

End-to-end binary classification on the Telco Customer Churn dataset (7,043 customers, 20 features). The model ranks customers by churn risk so the retention team can contact the riskiest ones first.
## live Demo:
🔗 **[Open the Streamlit App](https://customer-churn-prediction-app-ewsbmnjp64ihcztr45rpfh.streamlit.app/)**

![Workflow](docs/workflow.png)

## Project structure

```
churn_project.ipynb     main notebook (EDA -> models -> MLflow -> final pipeline)
churn_features.py       feature engineering + preprocessing used by the saved pipeline
predict.py              score a CSV of customers with the saved pipeline
requirements.txt
data/                   put WA_Fn-UseC_-Telco-Customer-Churn.csv here
models/                 created by the notebook (churn_pipeline.pkl, ...)
docs/workflow.png       workflow diagram
mlruns/                 created by MLflow when the notebook runs
```

## How to run

```bash
pip install -r requirements.txt
# place the CSV in data/, then run all cells of churn_project.ipynb
mlflow ui                          # compare experiment runs at http://127.0.0.1:5000
python predict.py data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## What the notebook does

| Step | Summary |
|---|---|
| EDA | Distributions, churn rate per feature, chi-square ranking, correlations, written EDA report |
| Cleaning | 11 blank `TotalCharges` (tenure = 0) set to 0; "No internet/phone service" merged into "No" |
| Feature engineering | `tenure_group`, `num_services`, `avg_monthly_spend`, `charge_diff`, risk flags, `has_protection`, `has_family` |
| Encoding / scaling | 0/1 mapping, ordinal tenure group, one-hot for multi-class columns, `StandardScaler` fit on train only |
| Class imbalance | ~73:27; `class_weight='balanced'` raises churn recall from 0.52 to 0.79 |
| Models | Logistic Regression, Decision Tree, KNN, SVM, Gradient Boosting (5-fold stratified CV; precision, recall, F1, accuracy, ROC-AUC) |
| Feature selection | SelectKBest, RFE and Random Forest importance compared inside a Pipeline |
| PCA | Explained-variance curve and all models re-run on PCA (95% variance) |
| Tuning | GridSearchCV on `C` of Logistic Regression, scored by F1 |
| Evaluation | Confusion matrix, ROC curve, learning curve (overfitting check) |
| Tracking | Every model logged to MLflow (params, metrics, fitted model) |
| Final model | One `sklearn` Pipeline: raw columns in, churn probability out |

## Results

Test-set results of the tuned Logistic Regression: recall 0.78, precision 0.52, F1 0.62, ROC-AUC 0.839. Cross-validated F1 (0.634) and train F1 (0.635) are almost identical, so there is no overfitting. See the notebook for the feature-selection and PCA comparison tables produced on your run.

Main churn drivers: month-to-month contract, short tenure, higher monthly charges, fiber optic and electronic check. Lower risk: two-year contract, long tenure, online security. These are associations, not proven causes.

## Using the model

```python
import joblib, pandas as pd
import churn_features              # required for unpickling
pipe = joblib.load('models/churn_pipeline.pkl')
proba = pipe.predict_proba(new_customers_df)[:, 1]
```

## Optional extension

Deploying the pipeline as an Azure Machine Learning endpoint is not included.
