"""
Shared state schema for the LangGraph multi-agent workflow.

All agents read from and write to this typed dictionary.
LangGraph passes this state object through every node in the graph.
"""

from typing import Any
from typing_extensions import TypedDict


class BankingAgentState(TypedDict, total=False):
    # --- Input ---
    user_query: str

    # --- Intent Agent output ---
    customer_id: str | None
    tasks: list[str]

    # --- Graph Agent output ---
    graph_results: dict[str, Any]

    # --- CLV Agent output ---
    clv_score: float
    customer_segment: str
    clv_details: dict[str, Any]

    # --- Recommendation Agent output ---
    recommendations: list[dict[str, str]]

    # --- Final output ---
    final_report: str
