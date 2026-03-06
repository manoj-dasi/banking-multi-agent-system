"""
Intent Agent -- parses the user query to extract customer_id and
determine which tasks (analysis, CLV, recommendation, network) are requested.

Uses AWS Bedrock (Claude) for understanding, with regex fallback.
"""

import os
import re
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

ALL_TASKS = ["profile_analysis", "clv_prediction", "product_recommendation", "network_analysis"]


def _extract_customer_id_regex(query: str) -> str | None:
    """Try to pull a customer ID from the query text via patterns."""
    patterns = [
        r"(C\d{4,6})",
        r"customer\s*(?:id\s*)?[:#]?\s*(C?\d{1,6})",
        r"#\s*(\d{1,6})",
    ]
    for pat in patterns:
        match = re.search(pat, query, re.IGNORECASE)
        if match:
            cid = match.group(1)
            if not cid.upper().startswith("C"):
                cid = f"C{int(cid):05d}"
            elif cid.startswith("C") and cid[1:].isdigit():
                cid = f"C{int(cid[1:]):05d}"
            return cid
    return None


def _determine_tasks_regex(query: str) -> list[str]:
    """Rule-based task detection from query keywords."""
    q = query.lower()
    tasks = []

    if any(w in q for w in ["analyze", "profile", "summary", "about", "tell me", "who is"]):
        tasks.append("profile_analysis")
    if any(w in q for w in ["lifetime value", "clv", "ltv", "value", "worth", "revenue"]):
        tasks.append("clv_prediction")
    if any(w in q for w in ["recommend", "suggest", "product", "cross-sell", "offer"]):
        tasks.append("product_recommendation")
    if any(w in q for w in ["similar", "network", "connected", "relationship", "community"]):
        tasks.append("network_analysis")

    return tasks if tasks else ALL_TASKS


def parse_intent_regex(query: str) -> dict:
    """Regex-only fallback (no LLM needed)."""
    return {
        "customer_id": _extract_customer_id_regex(query),
        "tasks": _determine_tasks_regex(query),
    }


def parse_intent_llm(query: str) -> dict:
    """
    Use AWS Bedrock Claude to understand the query.
    Falls back to regex if Bedrock is unavailable.
    """
    try:
        from langchain_aws import ChatBedrockConverse

        llm = ChatBedrockConverse(
            model=config.BEDROCK_MODEL_ID,
            region_name=config.AWS_REGION,
            temperature=0,
        )

        system_prompt = """You are a banking AI assistant parser. Given a user query, extract:
1. customer_id: the customer identifier (format: C followed by 5 digits like C00001). Return null if not found.
2. tasks: a list from these options: ["profile_analysis", "clv_prediction", "product_recommendation", "network_analysis"]

Return ONLY valid JSON with keys "customer_id" and "tasks". No explanation."""

        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ])

        text = response.content.strip()
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if not json_match:
            raise ValueError(f"No JSON found in LLM response: {text[:200]}")
        parsed = json.loads(json_match.group())
        if parsed.get("customer_id") and not parsed["customer_id"].startswith("C"):
            parsed["customer_id"] = f"C{int(parsed['customer_id']):05d}"
        if not parsed.get("tasks"):
            parsed["tasks"] = ALL_TASKS
        return parsed

    except Exception as e:
        print(f"  LLM parsing failed ({e}), using regex fallback.")
        return parse_intent_regex(query)


# ---------------------------------------------------------------------------
# LangGraph node function
# ---------------------------------------------------------------------------

def intent_agent_node(state: dict) -> dict:
    """LangGraph node: reads user_query from state, returns customer_id + tasks."""
    query = state.get("user_query", "")
    if not query:
        return {"customer_id": None, "tasks": ALL_TASKS}

    parsed = parse_intent_llm(query)
    return {
        "customer_id": parsed.get("customer_id"),
        "tasks": parsed.get("tasks", ALL_TASKS),
    }


if __name__ == "__main__":
    test_queries = [
        "Analyze customer 1023 and tell me their lifetime value and recommended products.",
        "What products should I recommend to C00500?",
        "Find customers similar to customer 10",
        "Which customers have highest lifetime value?",
    ]
    for q in test_queries:
        print(f"\nQuery: {q}")
        result = parse_intent_regex(q)
        print(f"  Regex: {result}")
