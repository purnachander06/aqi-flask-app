# TRAINING SCRIPT FOR AQI PREDICTION MODEL

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from scipy.stats import randint, uniform

# Try to import XGBoost
try:
    from xgboost import XGBRegressor
    xgb_available = True
except:
    xgb_available = False


# 1. LOAD DATA

DATA_PATH = os.path.join("training", "dataset.csv")   # adjust path if needed

df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset with shape: {df.shape}")

TARGET = "AQI"
feature_cols = [c for c in df.columns if c != TARGET]

X = df[feature_cols]
y = df[TARGET]


# 2. PREPROCESSING PIPELINE
preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

X_processed = preprocessor.fit_transform(X)



# 3. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42
)

print("Train/Test Split Completed.")
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")



# 4. DEFINE MODELS + HYPERPARAMETERS


models = {
    "GradientBoosting": (
        GradientBoostingRegressor(random_state=42),
        {
            "n_estimators": randint(200, 700),
            "learning_rate": uniform(0.01, 0.2),
            "max_depth": randint(2, 6),
        }
    ),

    "RandomForest": (
        RandomForestRegressor(random_state=42),
        {
            "n_estimators": randint(300, 1000),
            "max_depth": randint(5, 25),
            "min_samples_split": randint(2, 20),
        }
    ),
}

# Add XGBoost only if installed
if xgb_available:
    models["XGBoost"] = (
        XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            tree_method="hist"
        ),
        {
            "n_estimators": randint(300, 900),
            "learning_rate": uniform(0.01, 0.3),
            "max_depth": randint(3, 10),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4)
        }
    )
    print("XGBoost loaded successfully.")
else:
    print("XGBoost NOT installed — skipping.")



# 5. TRAIN EACH MODEL + PICK BEST


best_model = None
best_model_name = None
best_r2 = -999

for name, (model, params) in models.items():
    print(f"\n🔍 Training model: {name}")

    rs = RandomizedSearchCV(
        model,
        params,
        n_iter=25,
        scoring="r2",
        n_jobs=-1,
        cv=4,
        random_state=42,
        verbose=1
    )

    rs.fit(X_train, y_train)
    best_estimator = rs.best_estimator_

    y_pred = best_estimator.predict(X_test)
    model_r2 = r2_score(y_test, y_pred)

    print(f"👉 {name} R² Score: {model_r2:.4f}")
    print(f"Best Params: {rs.best_params_}")

    if model_r2 > best_r2:
        best_r2 = model_r2
        best_model = best_estimator
        best_model_name = name


print("\n=================================================")
print(f"🎉 Best Model Selected: {best_model_name}")
print(f"🏆 Best R² Score: {best_r2:.4f}")
print("=================================================\n")



# 6. SAVE BEST MODEL + PREPROCESSOR


MODEL_DIR = os.path.join("app", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(best_model, os.path.join(MODEL_DIR, "best_aqi_model.joblib"))
joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.joblib"))

print("Model and Preprocessor saved successfully!")
print(f"Saved to: {MODEL_DIR}")
