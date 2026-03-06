"""
Creates per-customer ML features from synthetic CSV data for CLV prediction.

Run:  python -m ml_models.feature_engineering
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def build_features() -> pd.DataFrame:
    customers = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "customers.csv"))
    accounts = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "accounts.csv"))
    transactions = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "transactions.csv"))
    ownership = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "product_ownership.csv"))

    transactions["timestamp"] = pd.to_datetime(transactions["timestamp"])

    # --- Account-level aggregates -> customer level ---
    acct_agg = accounts.groupby("customer_id").agg(
        num_accounts=("account_id", "count"),
        total_balance=("balance", "sum"),
        avg_balance=("balance", "mean"),
    ).reset_index()

    # --- Transaction-level aggregates (via account -> customer mapping) ---
    txn = transactions.merge(
        accounts[["account_id", "customer_id"]], on="account_id", how="left"
    )

    txn_agg = txn.groupby("customer_id").agg(
        total_transactions=("transaction_id", "count"),
        total_spend=("amount", "sum"),
        avg_transaction=("amount", "mean"),
        max_transaction=("amount", "max"),
        merchant_diversity=("merchant_id", "nunique"),
    ).reset_index()

    # Monthly spend: approximate from total spend / tenure (min 1 year)
    tenure_map = customers.set_index("customer_id")["tenure"]
    txn_agg["months_active"] = txn_agg["customer_id"].map(tenure_map).clip(lower=1) * 12
    txn_agg["avg_monthly_spend"] = txn_agg["total_spend"] / txn_agg["months_active"]
    txn_agg["txn_frequency_monthly"] = txn_agg["total_transactions"] / txn_agg["months_active"]

    # --- Top spending category per customer ---
    cat_spend = txn.groupby(["customer_id", "category"])["amount"].sum().reset_index()
    top_cat = cat_spend.loc[cat_spend.groupby("customer_id")["amount"].idxmax()]
    top_cat = top_cat.rename(columns={"category": "top_category"}).drop(columns=["amount"])

    # --- Product count ---
    prod_count = ownership.groupby("customer_id").size().reset_index(name="product_count")

    # --- Merge everything ---
    features = customers[["customer_id", "age", "income", "tenure", "credit_score"]].copy()
    features = features.merge(acct_agg, on="customer_id", how="left")
    features = features.merge(txn_agg, on="customer_id", how="left")
    features = features.merge(top_cat, on="customer_id", how="left")
    features = features.merge(prod_count, on="customer_id", how="left")

    features = features.fillna(0)

    # --- Target variable: total_spend serves as proxy for lifetime value ---
    # In production you'd use actual revenue; here total_spend is a reasonable proxy.
    features["clv_target"] = features["total_spend"]

    return features


def main():
    print("Building CLV feature matrix ...")
    features = build_features()
    out_path = os.path.join(config.ML_MODELS_DIR, "clv_features.csv")
    features.to_csv(out_path, index=False)
    print(f"Feature matrix saved: {out_path}")
    print(f"Shape: {features.shape}")
    print(f"\nColumns:\n  {list(features.columns)}")
    print(f"\nSample (first 3 rows):")
    print(features.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
