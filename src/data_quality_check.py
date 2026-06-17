import pandas as pd

df = pd.read_csv("../data/train.csv")

print("Dataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nData Types:")
print(df.dtypes)
print("\nMissing Percentage")

missing_percent = (
    df.isnull().sum() /
    len(df)
) * 100

print(missing_percent)
print(df.describe())
print("\nNegative Sales:")

print((df["Sales"] < 0).sum())