import json
import sys
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml_pipeline.config import DATA_PATH, METRICS_PATH

st.set_page_config(page_title="Real Estate Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 Real Estate Price Prediction")
st.caption("Machine-learning estimates based on property characteristics")

api_url = st.sidebar.text_input("Prediction API URL", "http://localhost:8000")
page = st.sidebar.radio("Navigate", ["Price Prediction", "Market Analytics", "Model Performance"])

if page == "Price Prediction":
    st.subheader("Enter property details")
    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        area = c1.number_input("Area (sq. ft.)", min_value=1.0, value=1500.0, step=50.0)
        bedrooms = c1.number_input("Bedrooms", min_value=0, max_value=30, value=3)
        bathrooms = c1.number_input("Bathrooms", min_value=0, max_value=30, value=2)
        age = c2.number_input("Property age (years)", min_value=0, max_value=300, value=5)
        location = c2.selectbox("Location", ["Urban", "Suburb", "Rural"])
        property_type = c2.selectbox("Property type", ["House", "Apartment", "Villa"])
        submitted = st.form_submit_button("Predict property price", type="primary")
    if submitted:
        try:
            response = requests.post(f"{api_url.rstrip('/')}/api/v1/predict", json={
                "area": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
                "age": age, "location": location, "property_type": property_type
            }, timeout=20)
            response.raise_for_status()
            result = response.json()
            st.success(f"Estimated price: ₹{result['predicted_price']:,.0f}")
            st.caption(result["disclaimer"])
        except requests.RequestException as exc:
            st.error(f"Could not reach prediction API: {exc}")

elif page == "Market Analytics":
    st.subheader("Dataset overview")
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        a, b, c = st.columns(3)
        a.metric("Properties", f"{len(df):,}")
        b.metric("Average price", f"₹{df['Price'].mean():,.0f}")
        c.metric("Average area", f"{df['Area'].mean():,.0f} sq. ft.")
        st.write("Average price by location")
        st.bar_chart(df.groupby("Location")["Price"].mean())
        st.write("Property count by type")
        st.bar_chart(df["Property_Type"].value_counts())
        st.write("Area vs. price")
        st.scatter_chart(df, x="Area", y="Price", color="Location")
        st.dataframe(df.head(20), use_container_width=True)
    else:
        st.warning("Dataset not found. Put house_prices.csv in data/raw/.")

else:
    st.subheader("Model comparison")
    if METRICS_PATH.exists():
        report = json.loads(METRICS_PATH.read_text())
        st.write(f"Selected model: **{report['selected_model']}**")
        st.dataframe(pd.DataFrame(report["models"]).T, use_container_width=True)
        st.caption(f"Training rows: {report['dataset_rows']} | Test rows: {report['test_rows']}")
    else:
        st.info("Train the models first with `python -m ml_pipeline.train`.")
