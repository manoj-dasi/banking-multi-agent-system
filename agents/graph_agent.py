"""
Graph Intelligence Agent -- queries Neo4j knowledge graph for customer
relationship analysis, spending patterns, and network insights.
"""

import os
import sys
from neo4j import GraphDatabase

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class GraphIntelligenceAgent:
    """Wraps parameterized Cypher queries against the banking knowledge graph."""

    def __init__(self):
        self.driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
        )

    def close(self):
        self.driver.close()

    def _query(self, cypher: str, params: dict = None) -> list[dict]:
        with self.driver.session() as session:
            result = session.run(cypher, params or {})
            return [record.data() for record in result]

    # ------------------------------------------------------------------
    # Query 1: Customer profile
    # ------------------------------------------------------------------

    def get_customer_profile(self, customer_id: str) -> dict:
        """Return customer demographic data and account summary."""
        records = self._query(
            """
            MATCH (c:Customer {customer_id: $cid})
            OPTIONAL MATCH (c)-[:OWNS]->(a:Account)
            RETURN c.customer_id AS customer_id,
                   c.name AS name,
                   c.age AS age,
                   c.gender AS gender,
                   c.income AS income,
                   c.location AS location,
                   c.tenure AS tenure,
                   c.credit_score AS credit_score,
                   count(a) AS num_accounts,
                   coalesce(sum(a.balance), 0) AS total_balance,
                   collect(DISTINCT a.account_type) AS account_types
            """,
            {"cid": customer_id},
        )
        return records[0] if records else {}

    # ------------------------------------------------------------------
    # Query 2: Transaction summary
    # ------------------------------------------------------------------

    def get_transaction_summary(self, customer_id: str) -> dict:
        """Aggregate spending metrics for a customer."""
        records = self._query(
            """
            MATCH (c:Customer {customer_id: $cid})-[:OWNS]->(a:Account)-[:MADE]->(t:Transaction)
            RETURN count(t) AS total_transactions,
                   round(sum(t.amount), 2) AS total_spend,
                   round(avg(t.amount), 2) AS avg_transaction,
                   round(max(t.amount), 2) AS max_transaction,
                   round(min(t.amount), 2) AS min_transaction
            """,
            {"cid": customer_id},
        )
        return records[0] if records else {}

    # ------------------------------------------------------------------
    # Query 3: Spending by category
    # ------------------------------------------------------------------

    def get_spending_by_category(self, customer_id: str) -> list[dict]:
        """Break down spending per merchant category."""
        return self._query(
            """
            MATCH (c:Customer {customer_id: $cid})-[:OWNS]->(a:Account)
                  -[:MADE]->(t:Transaction)
            RETURN t.category AS category,
                   count(t) AS txn_count,
                   round(sum(t.amount), 2) AS total_spend,
                   round(avg(t.amount), 2) AS avg_spend
            ORDER BY total_spend DESC
            """,
            {"cid": customer_id},
        )

    # ------------------------------------------------------------------
    # Query 4: Top merchants
    # ------------------------------------------------------------------

    def get_top_merchants(self, customer_id: str, limit: int = 10) -> list[dict]:
        """Find the merchants this customer transacts with most."""
        return self._query(
            """
            MATCH (c:Customer {customer_id: $cid})-[:OWNS]->(a:Account)
                  -[:MADE]->(t:Transaction)-[:AT]->(m:Merchant)
            RETURN m.merchant_name AS merchant,
                   m.category AS category,
                   count(t) AS txn_count,
                   round(sum(t.amount), 2) AS total_spend
            ORDER BY total_spend DESC
            LIMIT $lim
            """,
            {"cid": customer_id, "lim": limit},
        )

    # ------------------------------------------------------------------
    # Query 5: Shared-merchant network (2-hop)
    # ------------------------------------------------------------------

    def get_similar_customers(self, customer_id: str, limit: int = 10) -> list[dict]:
        """
        Find other customers who share the same merchants (2-hop traversal).
        This is the relationship query that graph DB excels at.
        """
        return self._query(
            """
            MATCH (c1:Customer {customer_id: $cid})-[:OWNS]->(:Account)
                  -[:MADE]->(:Transaction)-[:AT]->(m:Merchant)
                  <-[:AT]-(:Transaction)<-[:MADE]-(:Account)<-[:OWNS]-(c2:Customer)
            WHERE c1 <> c2
            RETURN c2.customer_id AS customer_id,
                   c2.name AS name,
                   count(DISTINCT m) AS shared_merchants,
                   collect(DISTINCT m.merchant_name)[..5] AS sample_merchants
            ORDER BY shared_merchants DESC
            LIMIT $lim
            """,
            {"cid": customer_id, "lim": limit},
        )

    # ------------------------------------------------------------------
    # Query 6: Product ownership
    # ------------------------------------------------------------------

    def get_product_ownership(self, customer_id: str) -> list[dict]:
        """List the banking products this customer owns."""
        return self._query(
            """
            MATCH (c:Customer {customer_id: $cid})-[:BOUGHT]->(p:Product)
            RETURN p.product_id AS product_id,
                   p.product_name AS product_name
            """,
            {"cid": customer_id},
        )

    # ------------------------------------------------------------------
    # Query 7: Customer network degree (graph feature for ML)
    # ------------------------------------------------------------------

    def get_network_degree(self, customer_id: str) -> int:
        """Count distinct customers sharing at least one merchant with this customer."""
        records = self._query(
            """
            MATCH (c1:Customer {customer_id: $cid})-[:OWNS]->(:Account)
                  -[:MADE]->(:Transaction)-[:AT]->(m:Merchant)
                  <-[:AT]-(:Transaction)<-[:MADE]-(:Account)<-[:OWNS]-(c2:Customer)
            WHERE c1 <> c2
            RETURN count(DISTINCT c2) AS network_degree
            """,
            {"cid": customer_id},
        )
        return records[0]["network_degree"] if records else 0

    # ------------------------------------------------------------------
    # Combined: full customer analysis
    # ------------------------------------------------------------------

    def analyze_customer(self, customer_id: str) -> dict:
        """Run all queries and return a combined analysis dictionary."""
        profile = self.get_customer_profile(customer_id)
        if not profile:
            return {"error": f"Customer {customer_id} not found"}

        return {
            "profile": profile,
            "transaction_summary": self.get_transaction_summary(customer_id),
            "spending_by_category": self.get_spending_by_category(customer_id),
            "top_merchants": self.get_top_merchants(customer_id),
            "similar_customers": self.get_similar_customers(customer_id, limit=5),
            "products_owned": self.get_product_ownership(customer_id),
            "network_degree": self.get_network_degree(customer_id),
        }


# ---------------------------------------------------------------------------
# LangGraph node function
# ---------------------------------------------------------------------------

def graph_agent_node(state: dict) -> dict:
    """LangGraph node: reads customer_id from state, returns graph_results."""
    customer_id = state.get("customer_id")
    if not customer_id:
        return {"graph_results": {"error": "No customer_id in state"}}

    agent = GraphIntelligenceAgent()
    try:
        results = agent.analyze_customer(customer_id)
        return {"graph_results": results}
    finally:
        agent.close()


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    agent = GraphIntelligenceAgent()
    try:
        result = agent.analyze_customer("C00001")
        print(json.dumps(result, indent=2, default=str))
    finally:
        agent.close()
