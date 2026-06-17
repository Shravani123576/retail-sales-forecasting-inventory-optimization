import pandas as pd

print("Loading Dataset...")

df = pd.read_csv(
    "../data/processed_sales.csv",
    low_memory=False
)

print("Dataset Loaded")
print(df.shape)

# --------------------------------
# Convert Date
# --------------------------------

df["Date"] = pd.to_datetime(
    df["Date"]
)

# --------------------------------
# Sort Correctly
# --------------------------------

df = df.sort_values(
    by=[
        "Store",
        "Date"
    ]
)

print("Store-Date Sorting Done")

# --------------------------------
# Store-wise Lag Features
# --------------------------------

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

print("Lag Features Created")

# --------------------------------
# Store-wise Rolling Features
# --------------------------------

df["Rolling_7"] = (
    df.groupby("Store")["Sales"]
      .transform(
          lambda x:
          x.shift(1)
           .rolling(7)
           .mean()
      )
)

df["Rolling_14"] = (
    df.groupby("Store")["Sales"]
      .transform(
          lambda x:
          x.shift(1)
           .rolling(14)
           .mean()
      )
)

print("Rolling Features Created")

# --------------------------------
# Fill Missing Values
# --------------------------------

df.fillna(
    0,
    inplace=True
)

print("Missing Values Filled")

# --------------------------------
# Save New Dataset
# --------------------------------

df.to_csv(
    "../data/processed_store_sales.csv",
    index=False
)

print("Saved Successfully")

print(df.head())
print(df.shape)