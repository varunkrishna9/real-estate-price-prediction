import logging
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from ml_pipeline.predict import predict_one, ModelNotReadyError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("real-estate-api")
app = FastAPI(title="Real Estate Price Prediction API", version="1.0.0",
              description="Predict estimated property prices from property attributes.")

PREDICTIONS = Counter("real_estate_predictions_total", "Total successful predictions")
PREDICTION_LATENCY = Histogram("real_estate_prediction_latency_seconds", "Prediction latency")

class PropertyRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    area: float = Field(gt=0, le=1_000_000, description="Built-up area in square feet")
    bedrooms: int = Field(ge=0, le=30)
    bathrooms: int = Field(ge=0, le=30)
    age: int = Field(ge=0, le=300, description="Property age in years")
    location: str = Field(min_length=1, max_length=80)
    property_type: str = Field(min_length=1, max_length=80)

@app.get("/api/v1/health")
def health():
    return {"status": "ok", "service": "real-estate-price-prediction"}

@app.post("/api/v1/predict")
def predict(request: PropertyRequest):
    try:
        with PREDICTION_LATENCY.time():
            value = predict_one({
                "Area": request.area, "Bedrooms": request.bedrooms,
                "Bathrooms": request.bathrooms, "Age": request.age,
                "Location": request.location, "Property_Type": request.property_type,
            })
        PREDICTIONS.inc()
        return {"predicted_price": round(value, 2), "currency": "INR",
                "model_version": "1.0.0", "disclaimer": "Estimated value; not a certified property valuation."}
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction could not be completed.")

@app.get("/api/v1/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
