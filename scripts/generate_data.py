"""
Generates a synthetic supply chain transactions dataset shaped like the
public Kaggle "Supply Chain" datasets referenced in the Medium article
(order/ship dates, region, category, discount, profit, payment method,
shipping mode). Use this as a stand-in for the real Kaggle CSV, or drop
your own Kaggle export into data/supply_chain_raw.csv with the same
column names and skip this script.

The generation deliberately encodes the article's core finding: higher
discounts do NOT reliably drive higher profit, and shipping mode /
payment method have a measurable effect on delivery performance.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 5000  # pass a different N below (or edit here) to regenerate a larger dataset

REGIONS = ["North", "South", "East", "West", "Central"]
CATEGORIES = {
    "Furniture": ["Chairs", "Tables", "Bookcases", "Furnishings"],
    "Office Supplies": ["Binders", "Paper", "Storage", "Art", "Labels"],
    "Technology": ["Phones", "Machines", "Accessories", "Copiers"],
}
SHIP_MODES = ["Standard Class", "Second Class", "First Class", "Same Day"]
SHIP_MODE_DAYS = {"Standard Class": (4, 7), "Second Class": (2, 4), "First Class": (1, 2), "Same Day": (0, 1)}
PAYMENT_METHODS = ["Credit Card", "Debit Card", "UPI", "Cash on Delivery", "Net Banking"]
SEGMENTS = ["Consumer", "Corporate", "Home Office"]

def gen():
    category = RNG.choice(list(CATEGORIES.keys()), size=N, p=[0.25, 0.45, 0.30])
    sub_category = [RNG.choice(CATEGORIES[c]) for c in category]
    region = RNG.choice(REGIONS, size=N)
    segment = RNG.choice(SEGMENTS, size=N, p=[0.5, 0.3, 0.2])
    ship_mode = RNG.choice(SHIP_MODES, size=N, p=[0.55, 0.2, 0.15, 0.1])
    payment_method = RNG.choice(PAYMENT_METHODS, size=N, p=[0.35, 0.2, 0.2, 0.15, 0.1])

    order_dates = pd.to_datetime("2021-01-01") + pd.to_timedelta(
        RNG.integers(0, 365 * 3, size=N), unit="D"
    )
    delivery_days = np.array(
        [RNG.integers(lo, hi + 1) for lo, hi in (SHIP_MODE_DAYS[m] for m in ship_mode)]
    )
    # payment method adds friction/delay noise (COD tends to run slower)
    delay_noise = np.where(payment_method == "Cash on Delivery", RNG.integers(0, 3, N), 0)
    ship_dates = order_dates + pd.to_timedelta(delivery_days + delay_noise, unit="D")

    quantity = RNG.integers(1, 15, size=N)
    base_price = RNG.uniform(10, 500, size=N)
    sales = np.round(base_price * quantity, 2)

    # Discount: skewed toward 0-30%, occasional deep discounts
    discount = np.round(RNG.beta(1.5, 5, size=N) * 0.8, 2)

    # Core finding baked in: profit margin peaks at low/moderate discount,
    # then erodes sharply past ~25-30% -- discount alone doesn't drive profit.
    base_margin = RNG.normal(0.30, 0.08, size=N)
    margin = base_margin - (discount ** 1.8) * 1.1
    profit = np.round(sales * margin, 2)

    late_flag = (delivery_days + delay_noise) > np.vectorize(lambda m: SHIP_MODE_DAYS[m][1])(ship_mode)

    df = pd.DataFrame({
        "Order ID": [f"ORD-{100000+i}" for i in range(N)],
        "Order Date": order_dates,
        "Ship Date": ship_dates,
        "Ship Mode": ship_mode,
        "Delivery Days": delivery_days + delay_noise,
        "Late Delivery": late_flag,
        "Segment": segment,
        "Region": region,
        "Category": category,
        "Sub-Category": sub_category,
        "Payment Method": payment_method,
        "Quantity": quantity,
        "Discount": discount,
        "Sales": sales,
        "Profit": profit,
    })
    df["Profit Margin"] = np.round(df["Profit"] / df["Sales"], 4)
    return df

if __name__ == "__main__":
    df = gen()
    df.to_csv("data/supply_chain_data.csv", index=False)
    print(f"Wrote data/supply_chain_data.csv with {len(df)} rows")
    print(df.head())
