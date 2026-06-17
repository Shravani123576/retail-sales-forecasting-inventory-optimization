from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns



import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

print("Loading Dataset...")

df = pd.read_csv(
    "../data/processed_sales.csv",
    low_memory=False
)

print("Dataset Loaded")
print(df.shape)

# ----------------------------------
# Fix StateHoliday
# ----------------------------------

df["StateHoliday"] = (
    df["StateHoliday"]
    .astype(str)
)

le = LabelEncoder()

df["StateHoliday"] = le.fit_transform(
    df["StateHoliday"]
)

print("StateHoliday Encoded")

# ----------------------------------
# Features and Target
# ----------------------------------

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

# ----------------------------------
# Train Test Split
# ----------------------------------

print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train Shape:", X_train.shape)
print("Test Shape:", X_test.shape)

# ----------------------------------
# Random Forest Model
# ----------------------------------

print("\nCreating Model...")

model = RandomForestRegressor(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

print("Training Started...")

model.fit(
    X_train,
    y_train
)

print("Training Completed")

# ----------------------------------
# Predictions
# ----------------------------------

print("\nGenerating Predictions...")

predictions = model.predict(
    X_test
)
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

print("\nFirst 10 Predictions:")

print(predictions[:10])

# ----------------------------------
# Save Predictions
# ----------------------------------

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions
})

results["Error"] = (
    results["Actual"]
    -
    results["Predicted"]
)

results.to_csv(
    "../outputs/predictions.csv",
    index=False
)

print("Prediction Report Saved")

# ----------------------------------
# Save Model
# ----------------------------------

joblib.dump(
    model,
    "../models/sales_forecast.pkl"
)

print("Model Saved Successfully")

print("\nProject Phase 9 Completed")
with open(
    "../outputs/model_metrics.txt",
    "w"
) as f:

    f.write(
        f"MAE : {mae}\n"
    )

    f.write(
        f"RMSE : {rmse}\n"
    )

    f.write(
        f"R2 : {r2}\n"
    )

print("Metrics Saved")
sample_results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

sample_results = sample_results.head(500)
plt.figure(
    figsize=(12,6)
)

plt.plot(
    sample_results["Actual"],
    label="Actual"
)

plt.plot(
    sample_results["Predicted"],
    label="Predicted"
)

plt.legend()

plt.title(
    "Actual vs Predicted Sales"
)

plt.savefig(
    "../images/10_actual_vs_predicted.png"
)

plt.show()
errors = y_test - predictions
plt.figure(
    figsize=(10,5)
)

sns.histplot(
    errors,
    bins=50
)

plt.title(
    "Prediction Error Distribution"
)

plt.savefig(
    "../images/11_prediction_error_distribution.png"
)

plt.show()