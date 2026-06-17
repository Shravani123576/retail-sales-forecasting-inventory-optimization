import pandas as pd
import joblib

print("Loading Dataset...")

df = pd.read_csv(
    "../data/processed_store_sales.csv",
    low_memory=False
)

print("Dataset Loaded")

# -----------------------------------
# SELECT STORE
# -----------------------------------

STORE_ID = 1

store_df = df[
    df["Store"] == STORE_ID
].copy()

store_df["Date"] = pd.to_datetime(
    store_df["Date"]
)

store_df = store_df.sort_values(
    "Date"
)

print(
    f"Store Selected: {STORE_ID}"
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

model = joblib.load(
    "../models/store_forecast_v2.pkl"
)

print("Model Loaded")

# -----------------------------------
# LAST RECORD
# -----------------------------------

latest = store_df.iloc[-1].copy()

print("\nLatest Record")

print(
    latest[
        [
            "Date",
            "Sales",
            "Lag_1",
            "Lag_7",
            "Rolling_7"
        ]
    ]
)

# -----------------------------------
# FORECAST LOOP
# -----------------------------------

forecast_days = 7

future_rows = []

current_row = latest.copy()

for day in range(1, 8):

    future_date = (
        current_row["Date"]
        +
        pd.Timedelta(days=1)
    )

    current_row["Date"] = future_date

    current_row["Year"] = future_date.year

    current_row["Month"] = future_date.month

    current_row["Day"] = future_date.day

    current_row["Week"] = (
        future_date.isocalendar().week
    )

    current_row["DayOfWeek"] = (
        future_date.dayofweek
    )

    X_future = pd.DataFrame(
        [current_row]
    ).drop(
        columns=[
            "Sales",
            "Date"
        ]
    )

    predicted_sales = (
        model.predict(
            X_future
        )[0]
    )

    future_rows.append({

        "Store": STORE_ID,

        "Date": future_date,

        "Forecasted_Sales":
        round(
            predicted_sales,
            2
        )

    })

    current_row["Sales"] = (
        predicted_sales
    )

    current_row["Lag_1"] = (
        predicted_sales
    )

print(
    "\nForecast Generation Complete"
)

# -----------------------------------
# SAVE
# -----------------------------------

forecast_df = pd.DataFrame(
    future_rows
)

forecast_df.to_csv(
    f"../outputs/store_{STORE_ID}_next7days.csv",
    index=False
)

print(
    forecast_df
)

print(
    "\nForecast Saved"
)