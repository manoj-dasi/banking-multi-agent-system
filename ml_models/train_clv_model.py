"""
Trains CLV regression models (Linear, RandomForest, XGBoost), evaluates them,
and saves the best model.

Run:  python -m ml_models.train_clv_model
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

FEATURE_COLS = [
    "age", "income", "tenure", "credit_score",
    "num_accounts", "total_balance", "avg_balance",
    "total_transactions", "total_spend", "avg_transaction",
    "max_transaction", "merchant_diversity",
    "avg_monthly_spend", "txn_frequency_monthly",
    "product_count", "top_category_encoded",
]


def load_and_prepare() -> tuple[pd.DataFrame, pd.Series]:
    path = os.path.join(config.ML_MODELS_DIR, "clv_features.csv")
    df = pd.read_csv(path)

    le = LabelEncoder()
    df["top_category_encoded"] = le.fit_transform(df["top_category"].astype(str))

    le_path = os.path.join(config.ML_MODELS_DIR, "label_encoder_category.pkl")
    joblib.dump(le, le_path)

    X = df[FEATURE_COLS].copy()
    y = df["clv_target"].copy()
    return X, y


def evaluate(name: str, model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"  {name:25s}  RMSE={rmse:>12,.0f}   MAE={mae:>12,.0f}   R²={r2:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2}


def main():
    print("Loading features ...")
    X, y = load_and_prepare()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = evaluate(name, model, X_test, y_test)
        results[name]["model"] = model

    best_name = max(results, key=lambda k: results[k]["r2"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name} (R²={results[best_name]['r2']:.4f})")

    model_path = os.path.join(config.ML_MODELS_DIR, "clv_model.pkl")
    joblib.dump(best_model, model_path)
    print(f"Model saved: {model_path}")

    if hasattr(best_model, "feature_importances_"):
        importances = sorted(
            zip(FEATURE_COLS, best_model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
        print("\nTop feature importances:")
        for feat, imp in importances[:10]:
            print(f"  {feat:30s}  {imp:.4f}")


if __name__ == "__main__":
    main()
