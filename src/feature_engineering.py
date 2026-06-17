import pandas as pd

# Load cleaned dataset
df = pd.read_csv("../data/clean_sales.csv")

# Convert Date column to datetime
df["Date"] = pd.to_datetime(df["Date"])

# Sort by date
df = df.sort_values("Date")

# -----------------------------
# Date Features
# -----------------------------

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["Week"] = df["Date"].dt.isocalendar().week
df["DayOfWeek"] = df["Date"].dt.dayofweek

# -----------------------------
# Lag Features
# -----------------------------
df["Lag_1"] = (
    df.groupby("Store")["Sales"]
      .shift(1)
)
df["Lag_7"] = (
    df.groupby("Store")["Sales"]
      .shift(7)
)
df["Lag_14"] = (
    df.groupby("Store")["Sales"]
      .shift(14)
)

# -----------------------------
# Rolling Features
# -----------------------------

df["Rolling_7"] = df["Sales"].rolling(7).mean()
df["Rolling_14"] = df["Sales"].rolling(14).mean()

# Remove null values created by lagging
df.dropna(inplace=True)

# Save processed dataset
df.to_csv("../data/processed_sales.csv", index=False)

print("Feature Engineering Completed Successfully")
print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)