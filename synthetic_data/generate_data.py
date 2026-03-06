"""
Generates realistic synthetic banking data seeded by distributions from Kaggle datasets.

Run:  python -m synthetic_data.generate_data
"""

import os
import sys
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

# ---------------------------------------------------------------------------
# Merchant / product reference data
# ---------------------------------------------------------------------------

MERCHANT_CATEGORIES = {
    "travel": [
        "SkyWay Airlines", "Global Hotels", "Wanderlust Tours", "JetSet Flights",
        "Nomad Stays", "Horizon Cruises", "Atlas Car Rentals", "Voyager Resorts",
    ],
    "dining": [
        "The Golden Fork", "Spice Route", "Blue Plate Bistro", "Urban Bites",
        "Sakura Sushi", "Bella Italia", "The Grill House", "Cafe Mocha",
    ],
    "shopping": [
        "MegaMart", "StyleHub", "TrendZone", "QuickBuy", "Urban Outfitters",
        "The Fashion Store", "GadgetWorld", "HomeDecor Plus",
    ],
    "electronics": [
        "TechBazaar", "CircuitCity", "DigiStore", "ByteShop",
        "SmartGear", "ChipMasters", "PixelPoint", "NanoTech",
    ],
    "groceries": [
        "FreshBasket", "GreenGrocer", "DailyNeeds", "OrganicMart",
        "SuperFoods", "FarmFresh", "Nature's Best", "Harvest Home",
    ],
    "utilities": [
        "PowerGrid Co", "AquaFlow Water", "TeleConnect", "NetStream ISP",
        "GasLine Services", "CityWaste Mgmt", "SolarEdge Energy", "CleanAir HVAC",
    ],
    "rent": [
        "MetroRealty", "UrbanNest Properties", "SafeHome Rentals", "CityLiving Inc",
    ],
}

PRODUCT_CATALOG = [
    {"product_id": "P001", "product_name": "credit_card"},
    {"product_id": "P002", "product_name": "home_loan"},
    {"product_id": "P003", "product_name": "personal_loan"},
    {"product_id": "P004", "product_name": "insurance"},
    {"product_id": "P005", "product_name": "mutual_fund"},
    {"product_id": "P006", "product_name": "fixed_deposit"},
]

ACCOUNT_TYPES = ["savings", "credit_card", "personal_loan", "investment"]

LOCATIONS = [
    "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
    "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
    "Chandigarh", "Kochi", "Indore", "Nagpur", "Vizag",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_kaggle_churn() -> pd.DataFrame | None:
    """Try to load the Kaggle churn dataset for seeding distributions."""
    path = os.path.join(
        config.DATA_RAW_DIR, "bank_customer_churn", "Customer-Churn-Records.csv"
    )
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def _age_distribution(n: int, seed_df: pd.DataFrame | None) -> np.ndarray:
    if seed_df is not None and "Age" in seed_df.columns:
        mu, sigma = seed_df["Age"].mean(), seed_df["Age"].std()
    else:
        mu, sigma = 38, 12
    ages = np.random.normal(mu, sigma, n).astype(int)
    return np.clip(ages, 18, 70)


def _credit_score_distribution(n: int, seed_df: pd.DataFrame | None) -> np.ndarray:
    if seed_df is not None and "CreditScore" in seed_df.columns:
        mu, sigma = seed_df["CreditScore"].mean(), seed_df["CreditScore"].std()
    else:
        mu, sigma = 650, 90
    scores = np.random.normal(mu, sigma, n).astype(int)
    return np.clip(scores, 300, 900)


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def generate_merchants(num: int = config.NUM_MERCHANTS) -> pd.DataFrame:
    rows = []
    mid = 1
    all_names = []
    for category, names in MERCHANT_CATEGORIES.items():
        all_names.extend([(name, category) for name in names])

    for name, category in all_names:
        rows.append({"merchant_id": f"M{mid:04d}", "merchant_name": name, "category": category})
        mid += 1

    while len(rows) < num:
        category = random.choice(list(MERCHANT_CATEGORIES.keys()))
        name = f"{fake.company()} {category.title()}"
        rows.append({"merchant_id": f"M{mid:04d}", "merchant_name": name, "category": category})
        mid += 1

    return pd.DataFrame(rows[:num])


def generate_customers(num: int = config.NUM_CUSTOMERS) -> pd.DataFrame:
    seed_df = _read_kaggle_churn()
    ages = _age_distribution(num, seed_df)
    credit_scores = _credit_score_distribution(num, seed_df)

    rows = []
    for i in range(num):
        income = int(np.random.lognormal(mean=13.5, sigma=0.7))
        income = max(300_000, min(income, 5_000_000))
        tenure = max(0, min(int(np.random.exponential(5)), 20))

        rows.append({
            "customer_id": f"C{i+1:05d}",
            "name": fake.name(),
            "age": int(ages[i]),
            "gender": random.choice(["Male", "Female"]),
            "income": income,
            "location": random.choice(LOCATIONS),
            "tenure": tenure,
            "credit_score": int(credit_scores[i]),
        })

    return pd.DataFrame(rows)


def generate_accounts(customers_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    aid = 1
    for _, cust in customers_df.iterrows():
        num_accounts = random.choices([1, 2, 3], weights=[0.5, 0.35, 0.15])[0]
        types_chosen = random.sample(ACCOUNT_TYPES, k=num_accounts)
        for acc_type in types_chosen:
            balance = round(np.random.lognormal(mean=10, sigma=1.5), 2)
            balance = max(0, min(balance, 10_000_000))
            years_ago = random.randint(0, cust["tenure"])
            open_date = datetime.now() - timedelta(days=years_ago * 365 + random.randint(0, 364))

            rows.append({
                "account_id": f"A{aid:06d}",
                "customer_id": cust["customer_id"],
                "account_type": acc_type,
                "balance": balance,
                "open_date": open_date.strftime("%Y-%m-%d"),
            })
            aid += 1

    return pd.DataFrame(rows)


def generate_transactions(
    accounts_df: pd.DataFrame,
    merchants_df: pd.DataFrame,
) -> pd.DataFrame:
    merchant_ids = merchants_df["merchant_id"].tolist()
    merchant_categories = dict(zip(merchants_df["merchant_id"], merchants_df["category"]))

    category_amount_ranges = {
        "travel": (5_000, 150_000),
        "dining": (200, 8_000),
        "shopping": (500, 50_000),
        "electronics": (1_000, 200_000),
        "groceries": (100, 5_000),
        "utilities": (500, 15_000),
        "rent": (5_000, 100_000),
    }

    rows = []
    tid = 1
    total_accounts = len(accounts_df)

    for idx, (_, acc) in enumerate(accounts_df.iterrows()):
        num_txns = random.randint(config.MIN_TXN_PER_ACCOUNT, config.MAX_TXN_PER_ACCOUNT)
        open_date = datetime.strptime(acc["open_date"], "%Y-%m-%d")
        days_active = (datetime.now() - open_date).days
        if days_active < 1:
            days_active = 1

        for _ in range(num_txns):
            merchant_id = random.choice(merchant_ids)
            category = merchant_categories[merchant_id]
            lo, hi = category_amount_ranges.get(category, (100, 50_000))
            amount = round(np.random.lognormal(
                mean=np.log((lo + hi) / 4), sigma=0.8
            ), 2)
            amount = max(lo, min(amount, hi * 2))
            txn_date = open_date + timedelta(days=random.randint(0, days_active))

            rows.append({
                "transaction_id": f"T{tid:08d}",
                "account_id": acc["account_id"],
                "amount": amount,
                "timestamp": txn_date.strftime("%Y-%m-%d %H:%M:%S"),
                "category": category,
                "merchant_id": merchant_id,
            })
            tid += 1

        if (idx + 1) % 5000 == 0:
            print(f"  Transactions: processed {idx+1}/{total_accounts} accounts ...")

    return pd.DataFrame(rows)


def generate_product_ownership(customers_df: pd.DataFrame) -> pd.DataFrame:
    product_ids = [p["product_id"] for p in PRODUCT_CATALOG]
    rows = []
    for _, cust in customers_df.iterrows():
        num_products = random.choices([1, 2, 3, 4], weights=[0.3, 0.35, 0.25, 0.1])[0]
        chosen = random.sample(product_ids, k=num_products)
        for pid in chosen:
            rows.append({
                "customer_id": cust["customer_id"],
                "product_id": pid,
            })
    return pd.DataFrame(rows)


def generate_products() -> pd.DataFrame:
    return pd.DataFrame(PRODUCT_CATALOG)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(config.SYNTHETIC_DATA_DIR, exist_ok=True)

    print("=== Generating Merchants ===")
    merchants_df = generate_merchants()
    merchants_df.to_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "merchants.csv"), index=False)
    print(f"  {len(merchants_df)} merchants saved.")

    print("=== Generating Products Catalog ===")
    products_df = generate_products()
    products_df.to_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "products.csv"), index=False)
    print(f"  {len(products_df)} products saved.")

    print("=== Generating Customers ===")
    customers_df = generate_customers()
    customers_df.to_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "customers.csv"), index=False)
    print(f"  {len(customers_df)} customers saved.")

    print("=== Generating Accounts ===")
    accounts_df = generate_accounts(customers_df)
    accounts_df.to_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "accounts.csv"), index=False)
    print(f"  {len(accounts_df)} accounts saved.")

    print("=== Generating Transactions (this may take a minute) ===")
    txn_df = generate_transactions(accounts_df, merchants_df)
    txn_df.to_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "transactions.csv"), index=False)
    print(f"  {len(txn_df)} transactions saved.")

    print("=== Generating Product Ownership ===")
    ownership_df = generate_product_ownership(customers_df)
    ownership_df.to_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "product_ownership.csv"), index=False)
    print(f"  {len(ownership_df)} ownership records saved.")

    print("\n=== Summary ===")
    print(f"  Customers:    {len(customers_df):,}")
    print(f"  Accounts:     {len(accounts_df):,}")
    print(f"  Transactions: {len(txn_df):,}")
    print(f"  Merchants:    {len(merchants_df):,}")
    print(f"  Products:     {len(products_df):,}")
    print(f"  Ownership:    {len(ownership_df):,}")
    print(f"\nAll files saved to: {config.SYNTHETIC_DATA_DIR}")


if __name__ == "__main__":
    main()
