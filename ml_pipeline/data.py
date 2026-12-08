import pandas as pd
from ml_pipeline.config import DATA_PATH, FEATURES, TARGET

REQUIRED_COLUMNS = ["Property_ID", *FEATURES, TARGET]

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty")
    df = df[REQUIRED_COLUMNS].copy()
    for col in ["Area", "Bedrooms", "Bathrooms", "Age", TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[TARGET])
    if df.empty:
        raise ValueError("No usable target values found")
    if (df["Area"].dropna() <= 0).any():
        raise ValueError("Area must be greater than zero")
    if (df[TARGET] <= 0).any():
        raise ValueError("Price must be greater than zero")
    return df

def feature_target_split(df):
    return df[FEATURES].copy(), df[TARGET].copy()
