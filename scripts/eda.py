"""
Exploratory analysis mirroring the Medium article's narrative:
- Does discount actually drive profit/sales?
- Which shipping modes and payment methods create logistics friction?
- Where are the profit leaks by category/region?

Run: python3 scripts/eda.py
Outputs summary tables to stdout and PNG charts to tableau/eda_charts/.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/supply_chain_data.csv", parse_dates=["Order Date", "Ship Date"])
out_dir = "tableau/eda_charts"
os.makedirs(out_dir, exist_ok=True)

print("=== 1. Discount vs Profit correlation ===")
print(df[["Discount", "Profit", "Profit Margin"]].corr(), "\n")

df["Discount Band"] = pd.cut(df["Discount"], [0, 0.1, 0.2, 0.3, 0.4, 1.0],
                              labels=["0-10%", "10-20%", "20-30%", "30-40%", "40%+"])
band = df.groupby("Discount Band", observed=True).agg(
    avg_sales=("Sales", "mean"), avg_profit=("Profit", "mean"),
    avg_margin=("Profit Margin", "mean"), orders=("Order ID", "count")
).round(2)
print("=== 2. Sales & Profit by Discount Band ===")
print(band, "\n")

fig, ax1 = plt.subplots(figsize=(7, 4))
band["avg_margin"].plot(kind="bar", ax=ax1, color="#4C72B0")
ax1.set_ylabel("Avg Profit Margin")
ax1.set_title("Profit Margin Erodes Past ~20-30% Discount")
plt.tight_layout()
plt.savefig(f"{out_dir}/discount_vs_margin.png", dpi=120)
plt.close()

print("=== 3. Logistics: Late Delivery Rate by Ship Mode ===")
ship = df.groupby("Ship Mode").agg(
    avg_delivery_days=("Delivery Days", "mean"),
    late_rate=("Late Delivery", "mean"),
    orders=("Order ID", "count")
).round(3)
print(ship, "\n")

print("=== 4. Payment Method vs Late Delivery ===")
pay = df.groupby("Payment Method").agg(
    late_rate=("Late Delivery", "mean"),
    avg_delivery_days=("Delivery Days", "mean"),
    avg_sales=("Sales", "mean")
).round(3)
print(pay, "\n")

fig, ax = plt.subplots(figsize=(7, 4))
pay["late_rate"].sort_values().plot(kind="barh", ax=ax, color="#DD8452")
ax.set_xlabel("Late Delivery Rate")
ax.set_title("Cash on Delivery Correlates With More Late Shipments")
plt.tight_layout()
plt.savefig(f"{out_dir}/payment_vs_late.png", dpi=120)
plt.close()

print("=== 5. Profit by Category / Region ===")
cat_region = df.pivot_table(index="Category", columns="Region", values="Profit", aggfunc="sum").round(0)
print(cat_region, "\n")

print("=== 6. Top / Bottom Sub-Categories by Profit Margin ===")
sub = df.groupby("Sub-Category").agg(avg_margin=("Profit Margin", "mean"),
                                      total_profit=("Profit", "sum")).round(3)
print(sub.sort_values("avg_margin", ascending=False), "\n")

print(f"Charts written to {out_dir}/")
