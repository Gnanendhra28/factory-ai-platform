# 🚀 SmartFactory AI Platform

### Enterprise End-to-End MLOps Platform for Predictive Maintenance

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Production-green)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)
![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter%20Optimization-red)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-purple)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

# 📌 Project Overview

SmartFactory AI Platform is an enterprise-grade Machine Learning and MLOps platform built for predictive maintenance using the AI4I 2020 Predictive Maintenance dataset.

The platform predicts machine failures, explains predictions using Explainable AI (SHAP), tracks experiments with MLflow, optimizes models using Optuna, serves predictions through FastAPI, and provides a production-ready modular architecture following software engineering best practices.

---

# 🎯 Objectives

- Predict machine failures before breakdown.
- Reduce unplanned maintenance.
- Improve manufacturing efficiency.
- Build a production-ready MLOps pipeline.
- Demonstrate enterprise software engineering practices.

---

# ✨ Features

## Data Engineering

- Automated dataset loading
- Data validation
- Missing value handling
- Feature preprocessing
- Pipeline-based transformations

---

## Feature Engineering

Custom engineered features including:

- Temperature Difference
- Power Estimate
- Wear Rate
- Temperature Stress
- Health Score

---

## Machine Learning

Implemented models:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Balanced Accuracy

Cross Validation

- Stratified K-Fold Cross Validation

---

## Hyperparameter Optimization

Powered by Optuna

Features:

- Bayesian Optimization
- Persistent Studies
- Best Trial Selection
- Automatic Report Generation

Generated Reports

- Optimization History
- Parameter Importance
- Parallel Coordinate Plot
- Contour Plot
- Slice Plot
- Dashboard Summary

---

## Explainable AI (SHAP)

Global Explanations

- Summary Plot
- Beeswarm Plot
- Feature Importance
- Bar Plot

Local Explanations

- Waterfall Plot
- Force Plot
- Decision Plot

Generated Reports

- CSV
- PNG
- HTML

---

## MLflow Experiment Tracking

Tracks

- Parameters
- Metrics
- Models
- Artifacts
- Reports

Includes

- Experiment Tracking
- Model Registry
- SQLite Backend
- Artifact Logging

---

## FastAPI Model Serving

REST API

Endpoints

```
GET /
GET /health
POST /predict
```

Swagger Documentation

```
http://localhost:8000/docs
```

---

## Docker Support

- Dockerfile
- Docker Compose
- Production-ready deployment

---

## Automated Testing

Implemented using pytest.

Test Coverage

- API
- Health Endpoint
- Prediction Endpoint
- Model Loading

Current Status

```
25 Tests Passed
0 Failed
```

---

# 🏗 Project Architecture

```
factory-ai-platform/

│
├── app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── models/
│
├── database/
│
├── reports/
│
├── tests/
│
├── src/
│
│   ├── api/
│   ├── config/
│   ├── data/
│   ├── evaluation/
│   ├── explainability/
│   ├── features/
│   ├── models/
│   ├── optimization/
│   ├── pipeline/
│   ├── tracking/
│   ├── serving/
│   └── utils/
│
└── README.md
```

---

# ⚙ Technology Stack

## Languages

- Python 3.11

## Machine Learning

- Scikit-Learn
- XGBoost
- LightGBM
- Optuna
- SHAP

## API

- FastAPI
- Uvicorn

## Tracking

- MLflow

## Data

- Pandas
- NumPy

## Database

- PostgreSQL
- SQLite (MLflow Backend)

## Deployment

- Docker
- Docker Compose

## Visualization

- Plotly
- Matplotlib

---

# 🚀 Installation

Clone repository

```bash
git clone https://github.com/YOUR_USERNAME/factory-ai-platform.git

cd factory-ai-platform
```

Create virtual environment

```bash
python -m venv .venv
```

Activate environment

Windows

```bash
.venv\Scripts\activate
```

Mac/Linux

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶ Running the Project

## Training Pipeline

```bash
python -m src.pipeline.train_pipeline
```

---

## Hyperparameter Optimization

```bash
python -m src.optimization.optuna_pipeline
```

---

## Explainability Pipeline

```bash
python -m src.explainability.xai_pipeline
```

---

## MLflow Pipeline

```bash
python -m src.tracking.mlflow_pipeline
```

---

## FastAPI

```bash
uvicorn app:app --reload
```

Swagger UI

```
http://127.0.0.1:8000/docs
```

---

## MLflow UI

```bash
mlflow ui
```

Open

```
http://127.0.0.1:5000
```

---

## Run Tests

```bash
python -m pytest -v
```

Current Result

```
============================

25 Passed
0 Failed

============================
```

---

# 📊 Model Performance

| Model               | Status                  |
| ------------------- | ----------------------- |
| Logistic Regression | ✅                      |
| Random Forest       | ✅ Best Optimized Model |
| XGBoost             | ✅                      |
| LightGBM            | ✅                      |

Best Optimized Model

```
Random Forest
```

Best Optimization Score

```
F1 Score ≈ 0.846
```

---

# 📁 Generated Reports

## Optuna

- Optimization History
- Parameter Importance
- Contour Plot
- Parallel Coordinate Plot
- Dashboard JSON

---

## Explainability

- Feature Importance CSV
- Summary Plot
- Beeswarm Plot
- Waterfall Plot
- Decision Plot
- Force Plot

---

## MLflow

- Experiment Summary CSV
- JSON Report
- Markdown Report

---

# 📈 Future Enhancements

- Kubernetes Deployment
- Kafka Streaming
- CI/CD with GitHub Actions
- Monitoring with Prometheus & Grafana
- Drift Detection
- Model Retraining Pipeline
- Cloud Deployment (AWS/Azure/GCP)

---

# 👨‍💻 Author

**Matta Gnanendhra**

Final Year B.Tech – Electrical Engineering

Indian Institute of Technology Bhilai

GitHub:
https://github.com/Gnanendhra28

LinkedIn:
https://www.linkedin.com/in/matta-gnanendhra-559a3b365/

---

# 📜 License

This project is licensed under the MIT License.
![alt text](<Architecture diagrams (system and pipeline).png>)
