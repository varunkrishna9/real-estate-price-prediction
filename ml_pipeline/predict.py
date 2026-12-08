import joblib
import pandas as pd
from ml_pipeline.config import MODEL_PATH, FEATURES

class ModelNotReadyError(RuntimeError):
    pass

def load_model():
    if not MODEL_PATH.exists():
        raise ModelNotReadyError("Model not found. Run `python -m ml_pipeline.train` first.")
    return joblib.load(MODEL_PATH)

def predict_one(payload, model=None):
    model = model or load_model()
    frame = pd.DataFrame([{key: payload[key] for key in FEATURES}], columns=FEATURES)
    prediction = float(model.predict(frame)[0])
    if prediction <= 0:
        raise ValueError("Model returned a non-positive price.")
    return prediction
