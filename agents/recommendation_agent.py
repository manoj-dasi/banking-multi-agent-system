"""
Recommendation Agent -- uses graph insights and CLV score to suggest
banking products with reasoning.
"""


PRODUCT_RULES = [
    {
        "condition": lambda ctx: ctx["top_category"] == "travel" and ctx["travel_pct"] > 25,
        "product": "Premium Travel Credit Card",
        "reason": "Customer spends {travel_pct:.0f}% on travel -- a travel card offers cashback and lounge access.",
    },
    {
        "condition": lambda ctx: ctx["top_category"] == "travel" and ctx["total_spend"] > 500_000,
        "product": "Forex Card",
        "reason": "High travel spending (₹{total_spend:,.0f}) suggests international transactions.",
    },
    {
        "condition": lambda ctx: ctx["segment"] in ("platinum", "gold") and ctx["income"] > 1_500_000,
        "product": "Wealth Management Portfolio",
        "reason": "High CLV ({segment}) with income ₹{income:,.0f} qualifies for wealth management.",
    },
    {
        "condition": lambda ctx: ctx["total_balance"] > 500_000 and "fixed_deposit" not in ctx["owned_products"],
        "product": "Fixed Deposit",
        "reason": "High account balance (₹{total_balance:,.0f}) but no FD -- FD offers better returns.",
    },
    {
        "condition": lambda ctx: ctx["total_balance"] > 300_000 and "mutual_fund" not in ctx["owned_products"],
        "product": "Mutual Fund SIP",
        "reason": "Significant balance with no mutual fund -- SIP offers long-term growth.",
    },
    {
        "condition": lambda ctx: ctx["top_category"] == "shopping" and "credit_card" not in ctx["owned_products"],
        "product": "Cashback Credit Card",
        "reason": "Top spending is shopping -- a cashback card saves money on frequent purchases.",
    },
    {
        "condition": lambda ctx: ctx["credit_score"] > 750 and "personal_loan" not in ctx["owned_products"],
        "product": "Pre-approved Personal Loan",
        "reason": "Excellent credit score ({credit_score}) makes customer eligible for pre-approved loans.",
    },
    {
        "condition": lambda ctx: ctx["segment"] in ("platinum", "gold") and "insurance" not in ctx["owned_products"],
        "product": "Life Insurance Plan",
        "reason": "High-value customer ({segment}) without insurance -- important for financial planning.",
    },
    {
        "condition": lambda ctx: ctx["product_count"] <= 1 and ctx["segment"] in ("gold", "silver"),
        "product": "Banking Bundle (Card + Insurance + FD)",
        "reason": "Customer has only {product_count} product(s) despite being {segment} tier -- cross-sell opportunity.",
    },
]


def _build_context(state: dict) -> dict:
    """Build a flat context dictionary from LangGraph state for rule evaluation."""
    graph = state.get("graph_results", {})
    profile = graph.get("profile", {})
    txn_summary = graph.get("transaction_summary", {})
    categories = graph.get("spending_by_category", [])
    products = graph.get("products_owned", [])

    owned_names = {p["product_name"] for p in products}
    total_spend = txn_summary.get("total_spend", 0) or 0

    travel_spend = sum(c["total_spend"] for c in categories if c["category"] == "travel")
    travel_pct = (travel_spend / total_spend * 100) if total_spend > 0 else 0

    top_category = categories[0]["category"] if categories else "unknown"

    return {
        "top_category": top_category,
        "travel_pct": travel_pct,
        "total_spend": total_spend,
        "segment": state.get("customer_segment", "unknown"),
        "income": profile.get("income", 0),
        "credit_score": profile.get("credit_score", 0),
        "total_balance": profile.get("total_balance", 0),
        "product_count": len(products),
        "owned_products": owned_names,
    }


def recommend(state: dict) -> list[dict]:
    """Evaluate all rules and return matching product recommendations."""
    ctx = _build_context(state)
    recommendations = []

    for rule in PRODUCT_RULES:
        try:
            if rule["condition"](ctx):
                reason = rule["reason"].format(**ctx)
                recommendations.append({
                    "product": rule["product"],
                    "reason": reason,
                })
        except Exception:
            continue

    if not recommendations:
        recommendations.append({
            "product": "Savings Account Upgrade",
            "reason": "No specific product match -- consider upgrading to a premium savings account.",
        })

    return recommendations


# ---------------------------------------------------------------------------
# LangGraph node function
# ---------------------------------------------------------------------------

def recommendation_agent_node(state: dict) -> dict:
    """LangGraph node: reads graph_results + clv + segment, returns recommendations."""
    recs = recommend(state)
    return {"recommendations": recs}


if __name__ == "__main__":
    import json

    sample_state = {
        "customer_id": "C00001",
        "customer_segment": "gold",
        "clv_score": 1_500_000,
        "graph_results": {
            "profile": {
                "income": 2_000_000,
                "credit_score": 780,
                "total_balance": 800_000,
            },
            "transaction_summary": {"total_spend": 1_200_000},
            "spending_by_category": [
                {"category": "travel", "total_spend": 500_000, "txn_count": 20},
                {"category": "shopping", "total_spend": 400_000, "txn_count": 50},
                {"category": "dining", "total_spend": 300_000, "txn_count": 80},
            ],
            "products_owned": [
                {"product_id": "P001", "product_name": "credit_card"},
            ],
        },
    }
    recs = recommend(sample_state)
    print(json.dumps(recs, indent=2))
