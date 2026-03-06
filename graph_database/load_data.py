"""
Loads synthetic CSV data into Neo4j and creates relationships.

Prerequisites:
  1. Neo4j running locally (bolt://localhost:7687)
  2. Synthetic data CSVs generated in synthetic_data/

Run:  python -m graph_database.load_data
"""

import os
import sys
import time

import pandas as pd
from neo4j import GraphDatabase

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class Neo4jLoader:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
        )

    def close(self):
        self.driver.close()

    def _run(self, query: str, parameters: dict = None):
        with self.driver.session() as session:
            result = session.run(query, parameters or {})
            return result.consume()

    def _run_batch(self, query: str, data: list[dict], batch_size: int = 1000):
        """Execute a parameterized query in batches for large datasets."""
        with self.driver.session() as session:
            for i in range(0, len(data), batch_size):
                batch = data[i : i + batch_size]
                session.run(query, {"batch": batch})
                if (i + batch_size) % 10000 == 0:
                    print(f"    Loaded {min(i + batch_size, len(data)):,}/{len(data):,}")

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def create_constraints_and_indexes(self):
        print("Creating constraints and indexes ...")
        schema_path = os.path.join(
            config.PROJECT_ROOT, "graph_database", "neo4j_schema", "schema.cypher"
        )
        with open(schema_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("//"):
                    try:
                        self._run(line)
                    except Exception as e:
                        if "already exists" not in str(e).lower():
                            print(f"  Warning: {e}")

    def clear_database(self):
        print("Clearing existing data (in batches) ...")
        while True:
            with self.driver.session() as session:
                result = session.run(
                    "MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(*) AS deleted"
                )
                record = result.single()
                deleted = record["deleted"] if record else 0
                if deleted == 0:
                    break
                print(f"    Deleted {deleted:,} nodes ...")
        print("    Database cleared.")

    # ------------------------------------------------------------------
    # Node loading
    # ------------------------------------------------------------------

    def load_customers(self):
        df = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "customers.csv"))
        print(f"Loading {len(df):,} Customer nodes ...")
        data = df.to_dict("records")
        query = """
        UNWIND $batch AS row
        CREATE (c:Customer {
            customer_id: row.customer_id,
            name: row.name,
            age: toInteger(row.age),
            gender: row.gender,
            income: toInteger(row.income),
            location: row.location,
            tenure: toInteger(row.tenure),
            credit_score: toInteger(row.credit_score)
        })
        """
        self._run_batch(query, data)

    def load_accounts(self):
        df = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "accounts.csv"))
        print(f"Loading {len(df):,} Account nodes ...")
        data = df.to_dict("records")
        query = """
        UNWIND $batch AS row
        CREATE (a:Account {
            account_id: row.account_id,
            customer_id: row.customer_id,
            account_type: row.account_type,
            balance: toFloat(row.balance),
            open_date: row.open_date
        })
        """
        self._run_batch(query, data)

    def load_merchants(self):
        df = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "merchants.csv"))
        print(f"Loading {len(df):,} Merchant nodes ...")
        data = df.to_dict("records")
        query = """
        UNWIND $batch AS row
        CREATE (m:Merchant {
            merchant_id: row.merchant_id,
            merchant_name: row.merchant_name,
            category: row.category
        })
        """
        self._run_batch(query, data)

    def load_products(self):
        df = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "products.csv"))
        print(f"Loading {len(df):,} Product nodes ...")
        data = df.to_dict("records")
        query = """
        UNWIND $batch AS row
        CREATE (p:Product {
            product_id: row.product_id,
            product_name: row.product_name
        })
        """
        self._run_batch(query, data)

    def load_transactions(self):
        df = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "transactions.csv"))
        print(f"Loading {len(df):,} Transaction nodes (may take a few minutes) ...")
        data = df.to_dict("records")
        query = """
        UNWIND $batch AS row
        CREATE (t:Transaction {
            transaction_id: row.transaction_id,
            account_id: row.account_id,
            amount: toFloat(row.amount),
            timestamp: row.timestamp,
            category: row.category,
            merchant_id: row.merchant_id
        })
        """
        self._run_batch(query, data, batch_size=5000)

    # ------------------------------------------------------------------
    # Relationship creation
    # ------------------------------------------------------------------

    def create_customer_owns_account(self):
        print("Creating Customer -[:OWNS]-> Account relationships ...")
        df = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "accounts.csv"))
        data = df[["account_id", "customer_id"]].to_dict("records")
        query = """
        UNWIND $batch AS row
        MATCH (c:Customer {customer_id: row.customer_id})
        MATCH (a:Account {account_id: row.account_id})
        CREATE (c)-[:OWNS]->(a)
        """
        self._run_batch(query, data)

    def create_account_made_transaction(self):
        print("Creating Account -[:MADE]-> Transaction relationships ...")
        df = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "transactions.csv"))
        data = df[["transaction_id", "account_id"]].to_dict("records")
        query = """
        UNWIND $batch AS row
        MATCH (a:Account {account_id: row.account_id})
        MATCH (t:Transaction {transaction_id: row.transaction_id})
        CREATE (a)-[:MADE]->(t)
        """
        self._run_batch(query, data, batch_size=2000)

    def create_transaction_at_merchant(self):
        print("Creating Transaction -[:AT]-> Merchant relationships ...")
        df = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "transactions.csv"))
        data = df[["transaction_id", "merchant_id"]].to_dict("records")
        query = """
        UNWIND $batch AS row
        MATCH (t:Transaction {transaction_id: row.transaction_id})
        MATCH (m:Merchant {merchant_id: row.merchant_id})
        CREATE (t)-[:AT]->(m)
        """
        self._run_batch(query, data, batch_size=2000)

    def create_customer_bought_product(self):
        print("Creating Customer -[:BOUGHT]-> Product relationships ...")
        df = pd.read_csv(os.path.join(config.SYNTHETIC_DATA_DIR, "product_ownership.csv"))
        data = df.to_dict("records")
        query = """
        UNWIND $batch AS row
        MATCH (c:Customer {customer_id: row.customer_id})
        MATCH (p:Product {product_id: row.product_id})
        CREATE (c)-[:BOUGHT]->(p)
        """
        self._run_batch(query, data)

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify(self):
        print("\n=== Verification ===")
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS cnt ORDER BY label"
            )
            for record in result:
                print(f"  {record['label']:15s} : {record['cnt']:>10,}")

            result = session.run(
                "MATCH ()-[r]->() RETURN type(r) AS rel_type, count(r) AS cnt ORDER BY rel_type"
            )
            for record in result:
                print(f"  {record['rel_type']:15s} : {record['cnt']:>10,}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    loader = Neo4jLoader()
    try:
        start = time.time()

        loader.clear_database()
        loader.create_constraints_and_indexes()

        loader.load_customers()
        loader.load_accounts()
        loader.load_merchants()
        loader.load_products()
        loader.load_transactions()

        loader.create_customer_owns_account()
        loader.create_account_made_transaction()
        loader.create_transaction_at_merchant()
        loader.create_customer_bought_product()

        loader.verify()

        elapsed = time.time() - start
        print(f"\nDone in {elapsed:.1f}s")
    finally:
        loader.close()


if __name__ == "__main__":
    main()
