# Project Documentation

## 1. Project Overview
The Real Estate Price Prediction System is an end-to-end machine-learning application that estimates a property's price from its area, number of bedrooms and bathrooms, age, location, and property type. It combines a reusable ML pipeline, REST API, interactive web interface, analytics, monitoring, and containerized deployment.

## 2. Business Problem Statement
Property buyers, sellers, and real-estate professionals need a consistent starting estimate when comparing properties. Manual estimates can vary between individuals and may take time. This project uses historical property records to learn relationships between property attributes and recorded prices, then provides an estimated price through a simple application. The result is decision support, not a formal valuation.

## 3. Project Objectives
- Validate and prepare the supplied property dataset.
- Build repeatable preprocessing and feature transformation.
- Train and compare multiple regression algorithms.
- Select a model using held-out Mean Absolute Error.
- Expose predictions through FastAPI.
- Provide an interactive Streamlit application and analytics.
- Track experiments and model metadata.
- Package services with Docker Compose.
- Expose operational metrics and automated tests.
- Document setup, use, limitations, and future improvements.

## 4. Dataset Description
The supplied `house_prices.csv` contains 300 records and eight columns: `Property_ID`, `Area`, `Bedrooms`, `Bathrooms`, `Age`, `Location`, `Property_Type`, and `Price`. `Price` is the regression target. `Property_ID` is an identifier and is not used as a predictive feature. Numeric inputs are Area, Bedrooms, Bathrooms, and Age. Categorical inputs are Location and Property_Type. The dataset is small, so results should be treated as a prototype baseline.

## 5. Methodology
The pipeline validates required fields, converts numeric columns, removes rows with missing targets, and rejects non-positive area or price. Numeric values are median-imputed and scaled. Categorical values are mode-imputed and one-hot encoded. A reproducible 80/20 train/test split is used with a fixed random seed.

## 6. Algorithms
The system compares Random Forest Regressor, Extra Trees Regressor, and HistGradientBoosting Regressor. The model with the lowest test MAE is selected. MLflow records model name, row count, and evaluation metrics.

## 7. Evaluation
The pipeline reports MAE, RMSE, and R² on the held-out test data. MAE and RMSE are in the same currency units as the Price column. R² describes explained variance and can be negative on a weak model. Actual results are written to `artifacts/metrics.json` after training.

## 8. System Architecture
Streamlit collects property attributes and sends JSON to FastAPI. FastAPI validates inputs with Pydantic, calls the saved scikit-learn pipeline, and returns the estimated price. Prometheus-format counters and latency histograms are exposed at `/api/v1/metrics`. Prometheus scrapes these metrics. Docker Compose starts the API, frontend, and Prometheus.

## 9. API Reference
- `GET /api/v1/health`: service health.
- `POST /api/v1/predict`: accepts area, bedrooms, bathrooms, age, location, and property_type; returns predicted_price, currency, model_version, and disclaimer.
- `GET /api/v1/metrics`: Prometheus metrics.
- `GET /docs`: interactive OpenAPI documentation.

## 10. Setup and Deployment
Install Python 3.11+, create a virtual environment, install `requirements.txt`, and place `house_prices.csv` under `data/raw/`. Run `python scripts/validate_data.py`, then `python -m ml_pipeline.train`. Start the API with Uvicorn and the UI with Streamlit. Alternatively run `docker compose up --build`.

## 11. Testing
Run `pytest -q`. Tests cover data feature/target separation, API health, and request validation. Extend with training integration tests, load tests, and monitoring alert tests before production use.

## 12. Monitoring and Maintenance
Review prediction counts, latency, API logs, data freshness, and model evaluation on newly labelled records. Retrain when enough representative new data is available and when measured performance degrades. A production drift detector requires incoming feature distributions and later-arriving true prices; it is not automatically inferred from prediction volume alone.

## 13. Security and Privacy
The prototype does not implement user authentication. Do not expose it publicly with sensitive data. For production, add authentication, HTTPS, secrets management, request rate limiting, access controls, data retention rules, and audit logging.

## 14. Limitations and Future Scope
The sample has only 300 rows and may not represent all markets. Add verified property records, richer location features, amenities, transaction dates, robust geographic validation, model explainability, authentication, database-backed prediction history, calibrated uncertainty estimates, and a full retraining/approval workflow.

## 15. Business Impact
The application can reduce repetitive manual calculations and provide a consistent initial estimate. Quantified financial ROI, user satisfaction, prediction accuracy claims, and service uptime must only be reported after a real deployment and measured evaluation. No simulated assignment sample figures are claimed as achieved results.
