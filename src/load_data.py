import pandas as pd

df = pd.read_csv("../data/train.csv")

print(df.head())

print("\n")

print(df.shape)

print("\n")

print(df.info())