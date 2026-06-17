import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("../data/clean_sales.csv")

df["Date"] = pd.to_datetime(df["Date"])

print(df.head())
plt.figure(figsize=(10,5))

sns.histplot(df["Sales"], bins=50)

plt.title("Sales Distribution")

plt.savefig("../images/03_sales_distribution.png")

plt.show()
#Are sales increasing or decreasing?
daily_sales = (
    df.groupby("Date")["Sales"]
    .sum()
    .reset_index()
)

plt.figure(figsize=(15,6))

plt.plot(
    daily_sales["Date"],
    daily_sales["Sales"]
)

plt.title("Daily Sales Trend")

plt.savefig("../images/04_sales_trend.png")

plt.show()
#Which stores contribute most sales?
store_sales = (
    df.groupby("Store")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12,5))

store_sales.plot(kind="bar")

plt.title("Top 10 Stores By Sales")

plt.savefig("../images/05_store_sales.png")

plt.show()
#Which months generate most revenue?
df["Month"] = df["Date"].dt.month

monthly_sales = (
    df.groupby("Month")["Sales"]
    .sum()
)

plt.figure(figsize=(10,5))

monthly_sales.plot(kind="bar")

plt.title("Monthly Sales")

plt.savefig("../images/06_monthly_sales.png")

plt.show()
#Do promotions actually work?
promo_sales = (
    df.groupby("Promo")["Sales"]
    .mean()
)

print(promo_sales)
sns.barplot(
    x="Promo",
    y="Sales",
    data=df
)

plt.title("Promotion Impact")

plt.savefig("../images/07_promo_impact.png")

plt.show()
#Do more customers generate more sales?
plt.figure(figsize=(8,5))

sns.scatterplot(
    x="Customers",
    y="Sales",
    data=df.sample(5000)
)

plt.title("Customers vs Sales")

plt.savefig("../images/08_customer_sales_relation.png")

plt.show()
#Which day performs best?
df["Weekday"] = (
    df["Date"]
    .dt.day_name()
)

weekday_sales = (
    df.groupby("Weekday")["Sales"]
    .mean()
)

weekday_sales.plot(kind="bar")

plt.title("Average Sales By Weekday")

plt.savefig("../images/09_weekday_sales.png")

plt.show()