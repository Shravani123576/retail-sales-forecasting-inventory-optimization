import pandas as pd

df = pd.read_csv("../data/train.csv")

df["Date"] = pd.to_datetime(df["Date"])

print(df.info())
df.to_csv(
    "../data/clean_sales.csv",
    index=False
)

print("Saved Successfully")
df.to_csv(
    "../data/clean_sales.csv",
    index=False
)

print("Saved Successfully")