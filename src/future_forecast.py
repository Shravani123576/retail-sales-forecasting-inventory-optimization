import pandas as pd
import joblib
import matplotlib.pyplot as plt

print("Loading Dataset...")

df = pd.read_csv(
    "../data/processed_sales.csv",
    low_memory=False
)

print("Dataset Loaded")
print(df.shape)

# ------------------------------------
# Fix StateHoliday
# ------------------------------------

df["StateHoliday"] = df["StateHoliday"].astype(str)

state_mapping = {
    value: idx
    for idx, value in enumerate(
        sorted(df["StateHoliday"].unique())
    )
}

df["StateHoliday"] = df["StateHoliday"].map(state_mapping)

# ------------------------------------
# Load Model
# ------------------------------------

model = joblib.load(
    "../models/sales_forecast.pkl"
)

print("Model Loaded")

# ------------------------------------
# Take Last 30 Records
# ------------------------------------

forecast_data = df.tail(30).copy()

X_future = forecast_data.drop(
    columns=[
        "Sales",
        "Date"
    ]
)

# ------------------------------------
# Predict
# ------------------------------------

future_predictions = model.predict(
    X_future
)

# ------------------------------------
# Create Forecast Table
# ------------------------------------

forecast_df = pd.DataFrame({
    "Date": forecast_data["Date"].values,
    "Actual_Sales": forecast_data["Sales"].values,
    "Forecasted_Sales": future_predictions
})

print("\nForecast Preview:\n")
print(forecast_df.head())

# ------------------------------------
# Save Forecast
# ------------------------------------

forecast_df.to_csv(
    "../outputs/future_forecast.csv",
    index=False
)

print("\nfuture_forecast.csv Saved")

# ------------------------------------
# Graph
# ------------------------------------

plt.figure(figsize=(12,6))

plt.plot(
    forecast_df["Date"],
    forecast_df["Actual_Sales"],
    label="Actual"
)

plt.plot(
    forecast_df["Date"],
    forecast_df["Forecasted_Sales"],
    label="Forecast"
)

plt.legend()

plt.title(
    "Sales Forecast"
)

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "../images/12_future_forecast.png"
)

plt.show()

print("\nForecast Graph Saved")

# ------------------------------------
# Summary
# ------------------------------------

print("\nForecast Statistics")

print(
    "Average Forecast:",
    round(
        forecast_df[
            "Forecasted_Sales"
        ].mean(),
        2
    )
)

print(
    "Maximum Forecast:",
    round(
        forecast_df[
            "Forecasted_Sales"
        ].max(),
        2
    )
)

print(
    "Minimum Forecast:",
    round(
        forecast_df[
            "Forecasted_Sales"
        ].min(),
        2
    )
)

print("\nPhase 11 Completed")