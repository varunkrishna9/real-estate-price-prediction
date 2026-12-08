# Deployment Guide

## Local deployment
1. Install Python 3.11 or newer.
2. Create and activate a virtual environment.
3. Install dependencies: `pip install -r requirements.txt`.
4. Copy `house_prices.csv` into `data/raw/`.
5. Validate: `python scripts/validate_data.py`.
6. Train: `python -m ml_pipeline.train`.
7. Start API: `uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`.
8. Start UI in another terminal: `streamlit run frontend/streamlit_app.py`.

## Docker deployment
Run `docker compose up --build`. The API container trains a model if no saved model exists. Confirm the API health endpoint and Streamlit page.

## Production checklist
- Use a managed secrets store and HTTPS.
- Add authentication and authorization.
- Store models in a versioned artifact registry.
- Use persistent storage and backups.
- Pin and scan container dependencies.
- Add load testing, alert routing, and a rollback procedure.
- Deploy to a cloud platform only after validating cost, privacy, and availability requirements.
