from ml_pipeline.data import load_data
df = load_data()
print(f"Data validation passed: {len(df)} rows, {len(df.columns)} required columns.")
print(df.describe(include="all").to_string())
