"""
LangGraph multi-agent workflow definition.

Defines the StateGraph with five agent nodes, conditional routing,
and a report-generation step.

Run:  python -m langgraph_workflow.workflow
"""

import os
import sys
import json
from typing import Literal

from langgraph.graph import StateGraph, START, END

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph_workflow.state import BankingAgentState
from agents.intent_agent import intent_agent_node
from agents.graph_agent import graph_agent_node
from agents.clv_agent import clv_agent_node
from agents.recommendation_agent import recommendation_agent_node


# ---------------------------------------------------------------------------
# Report generation node
# ---------------------------------------------------------------------------

def report_generator_node(state: BankingAgentState) -> dict:
    """Compile all agent outputs into a human-readable final report."""
    profile = state.get("graph_results", {}).get("profile", {})
    txn = state.get("graph_results", {}).get("transaction_summary", {})
    categories = state.get("graph_results", {}).get("spending_by_category", [])
    similar = state.get("graph_results", {}).get("similar_customers", [])
    products = state.get("graph_results", {}).get("products_owned", [])
    recs = state.get("recommendations", [])

    lines = []
    lines.append("=" * 60)
    lines.append("       CUSTOMER ANALYSIS REPORT")
    lines.append("=" * 60)

    if profile:
        lines.append(f"\n--- Profile ---")
        lines.append(f"  Customer ID  : {profile.get('customer_id', 'N/A')}")
        lines.append(f"  Name         : {profile.get('name', 'N/A')}")
        lines.append(f"  Age          : {profile.get('age', 'N/A')}")
        lines.append(f"  Gender       : {profile.get('gender', 'N/A')}")
        lines.append(f"  Income       : ₹{profile.get('income', 0):,}")
        lines.append(f"  Location     : {profile.get('location', 'N/A')}")
        lines.append(f"  Tenure       : {profile.get('tenure', 0)} years")
        lines.append(f"  Credit Score : {profile.get('credit_score', 0)}")
        lines.append(f"  Accounts     : {profile.get('num_accounts', 0)} ({', '.join(profile.get('account_types', []))})")
        lines.append(f"  Total Balance: ₹{profile.get('total_balance', 0):,.2f}")

    if txn:
        lines.append(f"\n--- Transaction Behavior ---")
        lines.append(f"  Total Transactions : {txn.get('total_transactions', 0):,}")
        lines.append(f"  Total Spend        : ₹{txn.get('total_spend', 0):,.2f}")
        lines.append(f"  Avg Transaction    : ₹{txn.get('avg_transaction', 0):,.2f}")
        lines.append(f"  Max Transaction    : ₹{txn.get('max_transaction', 0):,.2f}")

    if categories:
        lines.append(f"\n--- Spending by Category ---")
        for cat in categories[:7]:
            lines.append(
                f"  {cat['category']:12s}  {cat['txn_count']:>5} txns  ₹{cat['total_spend']:>12,.2f}"
            )

    clv = state.get("clv_score", 0)
    seg = state.get("customer_segment", "unknown")
    lines.append(f"\n--- Customer Lifetime Value ---")
    lines.append(f"  Predicted CLV : ₹{clv:,.2f}")
    lines.append(f"  Segment       : {seg.upper()}")

    if products:
        lines.append(f"\n--- Products Owned ---")
        for p in products:
            lines.append(f"  • {p['product_name']}")

    if recs:
        lines.append(f"\n--- Recommended Products ---")
        for i, r in enumerate(recs, 1):
            lines.append(f"  {i}. {r['product']}")
            lines.append(f"     Reason: {r['reason']}")

    if similar:
        lines.append(f"\n--- Similar Customers (shared merchants) ---")
        for s in similar[:5]:
            lines.append(
                f"  {s['customer_id']} ({s['name']}) — {s['shared_merchants']} shared merchants"
            )

    lines.append("\n" + "=" * 60)
    report = "\n".join(lines)
    return {"final_report": report}


# ---------------------------------------------------------------------------
# Conditional routing after intent agent
# ---------------------------------------------------------------------------

def route_after_intent(state: BankingAgentState) -> str:
    """Always route through graph agent when we have a customer_id.
    Graph data enriches CLV features and recommendation context."""
    customer_id = state.get("customer_id")
    if not customer_id:
        return "report_generator"
    return "graph_agent"


def route_after_graph(state: BankingAgentState) -> str:
    """Decide whether to run CLV agent after graph agent."""
    tasks = state.get("tasks", [])
    if "clv_prediction" in tasks or "product_recommendation" in tasks:
        return "clv_agent"
    return "recommendation_agent"


def route_after_clv(state: BankingAgentState) -> str:
    """Always proceed to recommendations after CLV."""
    return "recommendation_agent"


# ---------------------------------------------------------------------------
# Build the workflow graph
# ---------------------------------------------------------------------------

def build_workflow() -> StateGraph:
    builder = StateGraph(BankingAgentState)

    builder.add_node("intent_agent", intent_agent_node)
    builder.add_node("graph_agent", graph_agent_node)
    builder.add_node("clv_agent", clv_agent_node)
    builder.add_node("recommendation_agent", recommendation_agent_node)
    builder.add_node("report_generator", report_generator_node)

    builder.add_edge(START, "intent_agent")

    builder.add_conditional_edges(
        "intent_agent",
        route_after_intent,
        {
            "graph_agent": "graph_agent",
            "clv_agent": "clv_agent",
            "report_generator": "report_generator",
        },
    )

    builder.add_conditional_edges(
        "graph_agent",
        route_after_graph,
        {
            "clv_agent": "clv_agent",
            "recommendation_agent": "recommendation_agent",
        },
    )

    builder.add_edge("clv_agent", "recommendation_agent")
    builder.add_edge("recommendation_agent", "report_generator")
    builder.add_edge("report_generator", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Main -- run the workflow
# ---------------------------------------------------------------------------

def run_query(query: str) -> str:
    """Execute the full multi-agent workflow for a user query."""
    workflow = build_workflow()
    result = workflow.invoke({"user_query": query})
    return result.get("final_report", "No report generated.")


if __name__ == "__main__":
    test_query = "Analyze customer 1 and tell me their lifetime value and recommended products."
    print(f"Query: {test_query}\n")
    report = run_query(test_query)
    print(report)
