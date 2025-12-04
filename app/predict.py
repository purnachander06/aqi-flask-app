import joblib
import pandas as pd
import os

# File paths
MODEL_PATH = os.path.join("app", "models", "best_aqi_model.joblib")
PREPROCESSOR_PATH = os.path.join("app", "models", "preprocessor.joblib")

# Load model and preprocessor
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Feature list
feature_cols = [
    "Date", "Month", "Year", "Holidays_Count", "Days",
    "PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone"
]

def predict_aqi(data_dict):
    df = pd.DataFrame([data_dict], columns=feature_cols)
    X = preprocessor.transform(df)
    pred = model.predict(X)
    return float(pred[0])
