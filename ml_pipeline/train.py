import json
import logging
from datetime import datetime, timezone
import joblib
try:
    import mlflow
except ImportError:
    mlflow = None
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from ml_pipeline.config import ARTIFACT_DIR, MODEL_PATH, METRICS_PATH, METADATA_PATH, FEATURES
from ml_pipeline.data import load_data
from ml_pipeline.preprocessing import build_preprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("training")

def train():
    df = load_data()
    X, y = df[FEATURES], df["Price"]
    if len(df) < 20:
        raise ValueError("At least 20 valid rows are required for a train/test split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, l2_regularization=1.0, random_state=42),
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if mlflow is not None:
        mlflow.set_experiment("real_estate_price_prediction")
    results, fitted = {}, {}

    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        metrics = {
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(mean_squared_error(y_test, pred) ** 0.5),
            "r2": float(r2_score(y_test, pred)),
        }
        results[name] = metrics
        fitted[name] = pipeline
        if mlflow is not None:
            with mlflow.start_run(run_name=name):
                mlflow.log_param("model", name)
                mlflow.log_param("rows", len(df))
                mlflow.log_metrics(metrics)
        logger.info("%s metrics: %s", name, metrics)

    best_name = min(results, key=lambda key: results[key]["mae"])
    best_model = fitted[best_name]
    joblib.dump(best_model, MODEL_PATH)
    report = {
        "selected_model": best_name,
        "selection_metric": "lowest test MAE",
        "models": results,
        "dataset_rows": int(len(df)),
        "test_rows": int(len(y_test)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2))
    metadata = {
        "model_version": "1.0.0",
        "model_name": best_name,
        "features": FEATURES,
        "target": "Price",
        "trained_at_utc": report["trained_at_utc"],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    if mlflow is not None:
        try:
            mlflow.sklearn.log_model(best_model, artifact_path="selected_model")
        except Exception as exc:
            logger.warning("MLflow model artifact logging skipped: %s", exc)
    else:
        logger.info("MLflow is not installed; experiment tracking skipped.")
    logger.info("Selected %s; saved model to %s", best_name, MODEL_PATH)
    return report

if __name__ == "__main__":
    train()
