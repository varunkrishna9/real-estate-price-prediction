# Real Estate Price Prediction System

An end-to-end machine-learning capstone that predicts property prices from property characteristics. It includes data validation, preprocessing, model comparison, experiment tracking, a FastAPI prediction service, a Streamlit interface, monitoring metrics, Docker Compose, tests, and GitHub Actions CI.

## Dataset
Place the supplied `house_prices.csv` in `data/raw/`. The supplied file contains 300 rows and these columns:

`Property_ID, Area, Bedrooms, Bathrooms, Age, Location, Property_Type, Price`

`Price` is the target. `Property_ID` is an identifier and is excluded from model features. The supplied `customer_churn.csv` and `supermarket_sales.csv` are not used because they describe different prediction problems.

## Quick start (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/validate_data.py
python -m ml_pipeline.train
uvicorn backend.app.main:app --reload
```
Open API docs at http://127.0.0.1:8000/docs.

In another terminal:
```powershell
streamlit run frontend/streamlit_app.py
```
Open http://localhost:8501.

## Docker
```bash
docker compose up --build
```
- Streamlit: http://localhost:8501
- FastAPI: http://localhost:8000
- API docs: http://localhost:8000/docs
- Prometheus: http://localhost:9090

The first training run is performed when the API container starts if no model exists. For a local run, train explicitly first.

## Train and compare models
```bash
python -m ml_pipeline.train
```
The training pipeline compares Random Forest, Extra Trees, and HistGradientBoosting using a held-out test set. It selects the lowest-MAE model and saves:
- `artifacts/production_model.joblib`
- `artifacts/metrics.json`
- `artifacts/model_metadata.json`

Metrics are calculated from the actual supplied dataset. Do not claim sample accuracy figures from the assignment until your own run produces them.

## API
`POST /api/v1/predict`
```json
{
  "area": 1800,
  "bedrooms": 3,
  "bathrooms": 2,
  "age": 8,
  "location": "Suburb",
  "property_type": "House"
}
```
`GET /api/v1/health` and `GET /api/v1/metrics` are also available. Swagger documentation is at `/docs`.

## Project layout
```text
real-estate-price-prediction/
├── backend/                 # FastAPI service
├── frontend/                # Streamlit UI and analytics
├── ml_pipeline/             # validation, preprocessing, training, inference
├── data/raw/                # supplied CSV dataset
├── artifacts/               # trained model and metrics (generated)
├── tests/                   # automated tests
├── monitoring/              # Prometheus configuration
├── scripts/                 # data checks and utility scripts
├── docs/                    # project and deployment documentation
├── .github/workflows/       # CI workflow
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Important limitations
This is a portfolio prototype trained on a small, supplied dataset (300 rows). Its predictions are educational estimates, not certified valuations or financial advice. Model performance depends on data quality, coverage of locations/property types, and how representative the training data is. The API does not claim a statistically calibrated confidence interval.

## Next improvements
Add more verified local property records, time-based and geographic features, drift monitoring against newly labelled data, authentication, database-backed prediction history, and a hosted deployment.
