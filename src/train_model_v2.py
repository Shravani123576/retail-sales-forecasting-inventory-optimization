import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

print("Loading Dataset...")

df = pd.read_csv(
    "../data/processed_store_sales.csv",
    low_memory=False
)

print("Dataset Loaded")
print(df.shape)

# -----------------------------
# Encode StateHoliday
# -----------------------------

df["StateHoliday"] = (
    df["StateHoliday"]
    .astype(str)
)

encoder = LabelEncoder()

df["StateHoliday"] = (
    encoder.fit_transform(
        df["StateHoliday"]
    )
)

print("StateHoliday Encoded")

# -----------------------------
# Features
# -----------------------------

X = df.drop(
    columns=[
        "Sales",
        "Date"
    ]
)

y = df["Sales"]

print("\nFeature Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

# -----------------------------
# Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain Shape:")
print(X_train.shape)

print("\nTest Shape:")
print(X_test.shape)

# -----------------------------
# Model
# -----------------------------

model = RandomForestRegressor(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Started...")

model.fit(
    X_train,
    y_train
)

print("Training Completed")

# -----------------------------
# Predictions
# -----------------------------

predictions = model.predict(
    X_test
)

# -----------------------------
# Metrics
# -----------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

print("\nMODEL PERFORMANCE")

print("MAE :", round(mae,2))
print("RMSE:", round(rmse,2))
print("R2  :", round(r2,4))

# -----------------------------
# Save Predictions
# -----------------------------

results = pd.DataFrame({

    "Actual": y_test,
    "Predicted": predictions

})

results.to_csv(
    "../outputs/store_predictions_v2.csv",
    index=False
)

# -----------------------------
# Save Model
# -----------------------------

joblib.dump(
    model,
    "../models/store_forecast_v2.pkl"
)

print("\nModel Saved")

print(
    "\nstore_predictions_v2.csv Saved"
)