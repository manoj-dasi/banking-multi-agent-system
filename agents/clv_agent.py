"""
CLV Prediction Agent -- loads the trained model and predicts
Customer Lifetime Value for a given customer.
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd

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


class CLVPredictionAgent:
    def __init__(self):
        model_path = os.path.join(config.ML_MODELS_DIR, "clv_model.pkl")
        le_path = os.path.join(config.ML_MODELS_DIR, "label_encoder_category.pkl")
        self.model = joblib.load(model_path)
        self.label_encoder = joblib.load(le_path)
        self._features_df = pd.read_csv(
            os.path.join(config.ML_MODELS_DIR, "clv_features.csv")
        )

    def predict(self, customer_id: str) -> dict:
        """Predict CLV for a single customer using pre-computed features."""
        row = self._features_df[self._features_df["customer_id"] == customer_id]
        if row.empty:
            return {"error": f"Customer {customer_id} not found in feature store"}

        row = row.copy()
        row["top_category_encoded"] = self.label_encoder.transform(
            row["top_category"].astype(str)
        )
        X = row[FEATURE_COLS]
        prediction = float(self.model.predict(X)[0])

        if prediction > 2_000_000:
            segment = "platinum"
        elif prediction > 1_000_000:
            segment = "gold"
        elif prediction > 500_000:
            segment = "silver"
        else:
            segment = "bronze"

        return {
            "customer_id": customer_id,
            "predicted_clv": round(prediction, 2),
            "segment": segment,
            "avg_monthly_spend": round(float(row["avg_monthly_spend"].iloc[0]), 2),
            "total_spend": round(float(row["total_spend"].iloc[0]), 2),
            "tenure_years": int(row["tenure"].iloc[0]),
        }


# ---------------------------------------------------------------------------
# LangGraph node function
# ---------------------------------------------------------------------------

def clv_agent_node(state: dict) -> dict:
    """LangGraph node: reads customer_id from state, returns CLV prediction."""
    customer_id = state.get("customer_id")
    if not customer_id:
        return {"clv_score": 0.0, "customer_segment": "unknown"}

    agent = CLVPredictionAgent()
    result = agent.predict(customer_id)

    if "error" in result:
        return {"clv_score": 0.0, "customer_segment": "unknown"}

    return {
        "clv_score": result["predicted_clv"],
        "customer_segment": result["segment"],
        "clv_details": result,
    }


if __name__ == "__main__":
    import json

    agent = CLVPredictionAgent()
    result = agent.predict("C00001")
    print(json.dumps(result, indent=2))
