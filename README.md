# Customer Churn Prediction & Retention Intelligence

An end-to-end machine learning project that predicts telecom customer churn and turns model outputs into explainable, cost-aware retention decisions.

The project combines a calibrated classification pipeline, customer analytics, SHAP explanations, an economic prioritization layer, and a Gemini-powered AI analyst that can query customer data and generate validated retention strategies.

<p align="center">
  <a href="https://x58kpqpcceaqybvtwlxr44.streamlit.app/"><strong>Live Streamlit Application</strong></a>
</p>

![Project Workflow](docs/workflow.png)

---

## Overview

Customer churn is more than a prediction problem: businesses need to understand which customers are at risk, why they may leave, and whether an intervention is worth its cost.

This project addresses that workflow using the IBM Telco Customer Churn dataset:

- **7,043 customers**
- **18 raw input features** plus the churn target and customer identifier
- A calibrated Logistic Regression pipeline
- A decision threshold selected through cross-validation
- Explainability and retention decision-support tools

## Application Features

### 1. Customer Churn Dashboard
Explore the overall customer base and historical churn patterns through:
- Total, churned, and retained customer counts
- Churn and retention rates
- Churn distribution by contract and payment method
- Monthly charge and tenure distributions
- Interactive contract and payment-method filters

### 2. Churn Prediction
Enter a customer's service and account details to receive:
- Estimated churn probability
- Predicted churn outcome using the configured decision threshold
- Low, Medium, or High risk classification

The prediction interface accepts the raw customer features expected by the saved preprocessing and classification pipeline.

### 3. SHAP Explainability
Inspect how individual transformed features contribute to a prediction:
- Positive SHAP values push the prediction toward churn.
- Negative SHAP values push the prediction toward retention.
- Feature contributions are ranked by absolute impact.

### 4. Cost-Sensitive Retention Intelligence
Prioritize retention interventions using more than churn probability alone.

The decision layer estimates:
- 12-month revenue at risk
- Expected retained gross value
- Expected net benefit after intervention cost

Users can adjust the assumed intervention success rate, gross margin, and intervention cost, analyze the built-in dataset or upload a customer CSV, inspect priority customers, and export the results.

> The success rate, gross margin, and intervention cost are user-defined business assumptions. The resulting financial values are estimates for decision support, not guaranteed revenue.

### 5. Customer Insights
Explore historical customer behavior through comparisons such as:
- Churn by internet service
- Churn by technical support availability
- Average monthly charges by churn status
- Average tenure by churn status
- A preview of the customer dataset

### 6. Gemini-Powered AI Analyst Chat
Ask questions about customers and churn patterns in natural language.

The analyst uses **Gemini API + Function Calling** to decide when to call project functions instead of inventing answers. Its available tools include:

| Tool | Purpose |
|---|---|
| `get_churn_risk` | Retrieve a customer's churn probability, risk level, and key account details |
| `explain_customer` | Identify the main factors increasing or decreasing an individual customer's risk |
| `top_risk_customers` | Retrieve a ranked list of high-risk customers |
| `segment_summary` | Summarize churn and risk across supported customer segments |
| `generate_strategy` | Generate a retention plan using the approved offer catalogue |

The analyst is instructed to use tool outputs for customer-specific numbers and explanations rather than guessing.

### 7. AI-Assisted Retention Strategy Generation
The retention strategy module combines deterministic business rules with Gemini-generated recommendations.

**How it works:**

1. The customer's risk and profile are retrieved from the ML pipeline.
2. Rule-based eligibility checks determine which offers are allowed for that customer.
3. Gemini receives the customer facts, model explanations, and eligible offer catalogue.
4. The response is parsed and validated before it can be used.
5. If the generated response is invalid or the LLM request fails, the system falls back to a deterministic rule-based plan.

The validation layer checks offer eligibility, duplicate offers, supported channels, required fields, and permitted discount or credit amounts. This keeps the LLM within the boundaries of the configured business rules.

---

## Machine Learning Workflow

The training and experimentation workflow is documented in `Customer_Churn_Prediction.ipynb`.

| Stage | Work performed |
|---|---|
| Exploratory Data Analysis | Feature distributions, churn rates, chi-square analysis, and correlations |
| Data Cleaning | Handle blank `TotalCharges` values and normalize service-related categories |
| Feature Engineering | Create customer and service indicators such as tenure groups, service counts, average monthly spend, and customer relationship flags |
| Preprocessing | Scale numeric features, pass through binary features, and one-hot encode categorical features |
| Model Comparison | Compare Logistic Regression, Decision Tree, KNN, SVM, and Gradient Boosting using stratified cross-validation |
| Feature Selection & PCA | Evaluate SelectKBest, RFE, Random Forest importance, and PCA within pipeline-based experiments |
| Tuning & Calibration | Tune Logistic Regression, select a decision threshold using out-of-fold predictions, and assess probability calibration |
| Evaluation & Tracking | Evaluate on a held-out test set and track experiments with MLflow |
| Explainability & Retention | Inspect model behavior and connect churn risk to cost-sensitive retention decisions |

Preprocessing is encapsulated in the scikit-learn pipeline so that transformations are applied consistently during training and inference.

## Model Performance

**Final calibrated Logistic Regression pipeline — held-out test set**

| Metric | Result |
|---|---:|
| ROC-AUC | **0.841** |
| PR-AUC | **0.629** |
| Recall | **0.735** |
| Precision | **0.535** |
| F1-score | **0.619** |
| Accuracy | **0.760** |
| Brier Score | **0.139** |
| Decision Threshold | **0.31** |

Test set size: **1,409 customers**. The threshold is lower than the default 0.50 to reflect the project's recall-oriented churn detection objective.

### Observed Churn by Risk Band

| Risk band | Probability range | Actual churn rate in test set |
|---|---:|---:|
| Low | 0.00–0.25 | 8.7% |
| Medium | 0.25–0.50 | 36.7% |
| High | 0.50–1.00 | 66.1% |

These figures describe performance on the held-out dataset; they should not be interpreted as guarantees for future customers.

### Important Predictive Signals

The analysis highlights patterns associated with churn, including:
- Month-to-month contracts
- Short customer tenure
- Higher monthly charges
- Fiber-optic internet service
- Electronic-check payments

Longer contracts, longer tenure, and online security are associated with lower churn in this dataset. These are predictive associations, not proof of causation.

---

## Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, SciPy
- **Explainability:** SHAP
- **Experiment Tracking:** MLflow
- **AI Integration:** Google Gemini API, Function Calling
- **Application:** Streamlit
- **Visualization:** Matplotlib, Seaborn, Streamlit charts

## Repository Structure

```text
Customer-Churn-Prediction/
├── application/
│   ├── app.py                         # Streamlit application
│   ├── churn_features.py              # Feature engineering module
│   ├── churn_pipeline.pkl              # Deployable trained pipeline
│   ├── model_metadata.json             # Metrics, threshold, risk bands
│   ├── requirements.txt                # Application dependencies
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── docs/
│   ├── workflow.mmd                    # Workflow source
│   └── workflow.png                    # Workflow diagram
├── models/
│   ├── churn_pipeline.pkl
│   └── model_metadata.json
├── outputs/
├── mlruns/                             # MLflow experiment artifacts
├── Customer_Churn_Prediction.ipynb     # Training and experimentation
├── analyst.py                          # Gemini analyst and function tools
├── retention.py                        # Offer rules and LLM output validation
├── churn_features.py                    # Shared preprocessing pipeline
├── predict.py                           # Batch prediction CLI
├── requirements.txt
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/abdallah-gith/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

### 2. Install application dependencies

```bash
pip install -r application/requirements.txt
```

### 3. Launch the Streamlit application

```bash
streamlit run application/app.py
```

### 4. Enable AI Analyst Chat

The AI Analyst requires a Gemini API key and the `google-genai` package.

Install the package if it is not already available:

```bash
pip install google-genai
```

Set the API key as an environment variable:

**Windows PowerShell**
```powershell
$env:GEMINI_API_KEY="your_api_key"
```

**macOS / Linux**
```bash
export GEMINI_API_KEY="your_api_key"
```

Alternatively, configure it through Streamlit secrets:

```toml
# .streamlit/secrets.toml
GEMINI_API_KEY = "your_api_key"
```

Keep API keys private. Do not commit them to the repository.

## Run Batch Predictions

Install the root project dependencies:

```bash
pip install -r requirements.txt
```

Run the CLI prediction script against a customer CSV:

```bash
python predict.py data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## Reproduce Experiments

Open and run the cells in `Customer_Churn_Prediction.ipynb` from the repository root.

To inspect MLflow experiments locally:

```bash
mlflow ui
```

Then open `http://127.0.0.1:5000`.

## Dataset

The project uses the Telco Customer Churn dataset, containing customer account information, subscribed services, and churn labels.

The dataset is used for educational and analytical purposes. Historical patterns may not represent the behavior of a different telecom provider or a future customer population.

## Limitations

- Model performance is measured on a held-out split of the available dataset; external validation is not included.
- Risk probabilities and risk bands are model estimates, not certainties.
- Retention ROI depends on assumptions supplied by the user.
- Gemini-generated retention content is constrained by application-side eligibility and validation rules, but should still be reviewed before real-world use.
- The project is a decision-support prototype, not a production-validated telecom retention system.

## License

This project is licensed under the [MIT License](LICENSE).
