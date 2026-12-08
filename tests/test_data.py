import pandas as pd
from ml_pipeline.data import feature_target_split

def test_feature_target_split():
    df = pd.DataFrame({
        "Area": [1000], "Bedrooms": [2], "Bathrooms": [1], "Age": [5],
        "Location": ["Urban"], "Property_Type": ["Apartment"], "Price": [5000000]
    })
    X, y = feature_target_split(df)
    assert "Price" not in X.columns
    assert y.iloc[0] == 5000000
