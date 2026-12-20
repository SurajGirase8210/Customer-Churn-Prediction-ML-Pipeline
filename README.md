# ChurnIQ — Customer Churn Prediction & Intelligence

[![ChurnIQ CI](https://github.com/SurajGirase8210/Customer-Churn-Prediction-ML-Pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/SurajGirase8210/Customer-Churn-Prediction-ML-Pipeline/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-1.7.2-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)
![Tests](https://img.shields.io/badge/Tests-11%20passed-success)
![Coverage](https://img.shields.io/badge/Backend%20Coverage-100%25-brightgreen)

**An end-to-end machine learning application for predicting customer churn, explaining model decisions, and identifying customers who may need retention attention.**

ChurnIQ combines a Scikit-learn machine learning pipeline, SHAP explainability, a FastAPI prediction service, and an interactive Streamlit dashboard into a production-style customer intelligence application.

---

## Project Overview

Customer churn is an important business challenge for subscription-based companies. Identifying customers who are likely to leave can help businesses prioritize retention efforts and understand customer behavior.

ChurnIQ uses the Telco Customer Churn dataset to:

- Predict whether a customer is likely to churn.
- Estimate individual customer churn probabilities.
- Explain predictions using SHAP.
- Identify influential customer characteristics.
- Categorize customers into Low, Medium, and High risk levels.
- Analyze individual customers and bulk customer records through CSV uploads.
- Expose predictions through REST API endpoints.

## Application Architecture

```mermaid
flowchart TD
    A[Telco Customer Churn Dataset] --> B[Data Cleaning and EDA]
    B --> C[Feature Engineering and Preprocessing]
    C --> D[Scikit-learn ML Pipeline]

    D --> E[Logistic Regression]
    D --> F[Random Forest]

    E --> G[Model Evaluation and Selection]
    F --> G

    G --> H[Saved Model Pipeline]
    H --> I[FastAPI Backend]

    I --> J[Prediction Service]
    I --> K[SHAP Explainability]
    I --> L[Batch Prediction API]

    J --> M[Streamlit Dashboard]
    K --> M
    L --> M
```

## Application Features

### 1. Customer Churn Prediction
- Predict customer churn using a trained Logistic Regression pipeline.
- Calculate churn probability.
- Apply a configurable classification threshold.
- Display individual customer risk levels.

### 2. Explainable AI
- SHAP-based feature contribution analysis.
- Identify factors increasing or decreasing predicted churn.
- Display customer-level explanations.
- Support more transparent model interpretation.

### 3. Customer Risk Assessment

The application uses the following probability-based risk categories:

| Risk Level | Churn Probability |
|---|---|
| Low | Below 35% |
| Medium | 35% to below 70% |
| High | 70% or above |

These are application-defined risk categories, separate from the model's underlying probability output.

### 4. Batch Customer Analysis
- Upload customer records using CSV.
- Validate uploaded customer data.
- Process large batches through the API.
- View aggregate churn predictions and risk distribution.
- Filter and download prediction results.

### 5. REST API
- FastAPI backend.
- Interactive Swagger documentation.
- Individual prediction endpoint.
- SHAP explanation endpoint.
- Batch prediction endpoint.
- Input validation through Pydantic schemas.

---

## Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

| Property | Value |
|---|---|
| Records | 7,043 |
| Original Features | 20 |
| Target Variable | Churn |
| Classification Type | Binary Classification |
| Positive Class | Yes |
| Negative Class | No |

The dataset contains customer demographics, account information, subscribed services, billing details, and churn labels.

### Target Variable

`Churn`

- `Yes` — Customer left the service.
- `No` — Customer remained with the service.

The dataset CSV is not included in the repository. Download it from Kaggle and place it in the project root if you need it for notebook exploration or model retraining.

---

## Machine Learning Workflow

1. Dataset loading and exploratory data analysis.
2. Data quality checks and missing-value analysis.
3. Numerical and categorical feature separation.
4. Missing-value imputation.
5. Numerical feature scaling using StandardScaler.
6. Categorical feature encoding using OneHotEncoder.
7. ColumnTransformer-based preprocessing.
8. Scikit-learn Pipeline construction.
9. Hyperparameter tuning and model comparison.
10. Classification evaluation.
11. Decision threshold analysis.
12. Final model export using Joblib.
13. Model integration with the FastAPI backend.

### Models Evaluated

**Logistic Regression**
- Scikit-learn Pipeline.
- StandardScaler.
- OneHotEncoder.
- GridSearchCV-based hyperparameter tuning.
- Classification probability estimation.

**Random Forest Classifier**
- Scikit-learn Pipeline.
- Categorical feature encoding.
- GridSearchCV-based hyperparameter tuning.
- Ensemble-based classification.

Logistic Regression was selected as the final deployed model based on the evaluation results.

---

## Model Performance

The following results are from the held-out test set.

### Logistic Regression

| Metric | Score |
|---|---:|
| Accuracy | 80.55% |
| Precision | 65.72% |
| Recall | 55.88% |
| F1-Score | 60.40% |
| ROC-AUC | 0.8412 |
| PR-AUC | 0.6282 |

### Random Forest

| Metric | Score |
|---|---:|
| Accuracy | 79.99% |
| Precision | 65.65% |
| Recall | 51.60% |
| F1-Score | 57.78% |
| ROC-AUC | 0.8385 |
| PR-AUC | 0.6516 |

### Decision Threshold Optimization

The default classification threshold of 0.50 was compared with alternative thresholds.

A threshold of **0.35** was selected for the deployed Logistic Regression model to improve churn detection recall.

| Metric | Threshold 0.50 | Threshold 0.35 |
|---|---:|---:|
| Accuracy | 80.55% | 76.58% |
| Precision | 65.72% | Approximately 54.5% |
| Recall | 55.88% | Approximately 71.1% |
| F1-Score | 60.40% | Approximately 61.7% |

At the 0.35 threshold, the model identifies more potential churners but also generates more false positives.

**Business interpretation:** A lower threshold can help a retention team identify more at-risk customers, although it may increase the number of customers receiving unnecessary retention attention.

The threshold should ultimately be selected based on business costs and retention capacity.

---

## Explainability and Feature Importance

ChurnIQ uses SHAP (SHapley Additive exPlanations) to explain individual model predictions.

The application presents feature contributions that indicate which customer characteristics push the model's output higher or lower.

Permutation importance was also used to evaluate the influence of features on model performance.

### Important Features Identified

The analysis highlighted features such as:

- Customer tenure.
- Internet service type.
- Contract type.
- Monthly charges.
- Streaming services.
- Online security.
- Technical support.
- Online backup.

**Important:** Feature importance and SHAP contributions describe model behavior and associations. They do not establish that a feature causes customer churn.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Model Persistence | Joblib |
| Backend | FastAPI |
| API Server | Uvicorn |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| Testing | Pytest, Pytest-Cov |
| API Testing | HTTPX |
| CI | GitHub Actions |
| Version Control | Git, GitHub |

---

## Project Structure

```text
Customer-Churn-Prediction-ML-Pipeline/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── backend/
│   ├── __init__.py
│   └── app/
│       ├── __init__.py
│       ├── main.py
│       ├── schemas.py
│       └── services/
│           ├── __init__.py
│           └── prediction_service.py
│
├── frontend/
│   └── app.py
│
├── models/
│   ├── customer_churn_pipeline.pkl
│   ├── model_config.json
│   └── shap_background.pkl
│
├── tests/
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_batch_prediction.py
│   └── test_prediction_service.py
│
├── telco-customer-churn.ipynb
├── requirement.txt
├── .gitignore
└── README.md
```

---

## Installation and Setup

### Prerequisites

- Python 3.10
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/SurajGirase8210/Customer-Churn-Prediction-ML-Pipeline.git
```

### 2. Navigate to the Project

```bash
cd Customer-Churn-Prediction-ML-Pipeline
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install -r requirement.txt
```

---

## Running the Application

Run the backend and frontend in separate terminals from the project root.

### Terminal 1 — Start FastAPI Backend

```bash
python -m uvicorn backend.app.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

Swagger API documentation:

`http://127.0.0.1:8000/docs`

### Terminal 2 — Start Streamlit Frontend

Activate the virtual environment if necessary, then run:

```bash
streamlit run frontend/app.py
```

The dashboard will be available at:

`http://localhost:8501`

Make sure the FastAPI backend is running before using the dashboard.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API root information |
| GET | `/health` | Backend health check |
| POST | `/predict` | Predict individual customer churn |
| POST | `/explain` | Explain an individual prediction |
| POST | `/predict/batch` | Predict churn for multiple customers |

For request schemas and interactive API testing, visit:

`http://127.0.0.1:8000/docs`

Batch prediction supports up to 5,000 customer records per request.

---

## Testing and Code Coverage

Automated tests are implemented using Pytest and FastAPI TestClient.

Run the complete backend test suite:

```bash
python -m pytest --cov=backend --cov-branch --cov-report=term-missing -v
```

### Latest Local Test Results

| Test Metric | Result |
|---|---:|
| Tests Passed | 11 |
| Tests Failed | 0 |
| Statement Coverage | 100% |
| Branch Coverage | 100% |

### Continuous Integration

GitHub Actions automatically runs the backend test suite on pushes and pull requests targeting the main or master branches.

[View GitHub Actions](https://github.com/SurajGirase8210/Customer-Churn-Prediction-ML-Pipeline/actions)

---

## Model Artifacts

The `models/` directory contains:

| File | Purpose |
|---|---|
| `customer_churn_pipeline.pkl` | Trained preprocessing and classification pipeline |
| `model_config.json` | Model configuration and classification threshold |
| `shap_background.pkl` | Background data used for SHAP explanations |

The saved pipeline includes preprocessing and the trained classifier, allowing new customer records to be processed consistently.

Only load trusted model pickle files.

---

## Skills Demonstrated

- End-to-End Machine Learning Development
- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Feature Engineering
- Scikit-learn Pipeline API
- ColumnTransformer
- Logistic Regression
- Random Forest Classification
- Hyperparameter Tuning
- Model Evaluation and Comparison
- Classification Threshold Optimization
- SHAP Explainable AI
- Permutation Feature Importance
- FastAPI REST API Development
- Streamlit Application Development
- Batch Prediction
- Automated Testing
- Code Coverage
- Git and GitHub
- GitHub Actions CI

---

## Future Improvements

- Docker containerization.
- Cloud deployment.
- Model monitoring and drift detection.
- Experiment tracking using MLflow.
- Additional gradient-boosting model comparisons.
- Business cost-based threshold optimization.
- Database integration for customer prediction history.
- Authentication and role-based dashboard access.

---

## Author

**GitHub:** [SurajGirase8210](https://github.com/SurajGirase8210)

**Project Repository:** [Customer-Churn-Prediction-ML-Pipeline](https://github.com/SurajGirase8210/Customer-Churn-Prediction-ML-Pipeline)