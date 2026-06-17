import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("Loading Forecast Data...")

forecast_df = pd.read_csv(
    "../outputs/future_forecast.csv"
)

print("Forecast Data Loaded")

# ------------------------------------
# Business Assumptions
# ------------------------------------

CURRENT_STOCK = 50000

LEAD_TIME_DAYS = 7

SERVICE_LEVEL = 0.95

Z_SCORE = 1.65

# ------------------------------------
# Forecast Statistics
# ------------------------------------

avg_forecast = (
    forecast_df["Forecasted_Sales"]
    .mean()
)

forecast_std = (
    forecast_df["Forecasted_Sales"]
    .std()
)

print("\nForecast Statistics")

print(
    "Average Forecast:",
    round(avg_forecast, 2)
)

print(
    "Forecast Standard Deviation:",
    round(forecast_std, 2)
)

# ------------------------------------
# Safety Stock
# ------------------------------------

safety_stock = (
    Z_SCORE
    *
    forecast_std
    *
    np.sqrt(
        LEAD_TIME_DAYS
    )
)

print(
    "\nSafety Stock:",
    round(
        safety_stock,
        2
    )
)

# ------------------------------------
# Reorder Point
# ------------------------------------

reorder_point = (
    avg_forecast
    *
    LEAD_TIME_DAYS
    +
    safety_stock
)

print(
    "Reorder Point:",
    round(
        reorder_point,
        2
    )
)

# ------------------------------------
# Inventory Status
# ------------------------------------

if CURRENT_STOCK < reorder_point:

    status = "REORDER NOW"

else:

    status = "STOCK SUFFICIENT"

print(
    "Inventory Status:",
    status
)

# ------------------------------------
# Recommended Order Quantity
# ------------------------------------

order_quantity = max(
    0,
    reorder_point
    -
    CURRENT_STOCK
)

print(
    "Recommended Order Quantity:",
    round(
        order_quantity,
        0
    )
)

# ------------------------------------
# Create Report
# ------------------------------------

inventory_report = pd.DataFrame({

    "Current_Stock": [
        CURRENT_STOCK
    ],

    "Average_Forecast": [
        round(
            avg_forecast,
            2
        )
    ],

    "Forecast_Std": [
        round(
            forecast_std,
            2
        )
    ],

    "Safety_Stock": [
        round(
            safety_stock,
            2
        )
    ],

    "Reorder_Point": [
        round(
            reorder_point,
            2
        )
    ],

    "Recommended_Order": [
        round(
            order_quantity,
            0
        )
    ],

    "Status": [
        status
    ]
})

# ------------------------------------
# Save CSV
# ------------------------------------

inventory_report.to_csv(
    "../outputs/inventory_recommendations.csv",
    index=False
)

print(
    "\nInventory Report Saved"
)

# ------------------------------------
# Create Chart
# ------------------------------------

plt.figure(
    figsize=(8, 5)
)

plt.bar(
    [
        "Current Stock",
        "Reorder Point"
    ],
    [
        CURRENT_STOCK,
        reorder_point
    ]
)

plt.title(
    "Inventory Status"
)

plt.tight_layout()

plt.savefig(
    "../images/13_inventory_recommendations.png"
)

plt.show()

print(
    "Inventory Chart Saved"
)

print(
    "\nPhase 12 Completed Successfully"
)