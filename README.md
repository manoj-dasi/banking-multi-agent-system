# Banking Intelligence Multi-Agent System

A **LangGraph-based multi-agent AI system** for banking analytics that combines a **Knowledge Graph** (Neo4j), **Customer Lifetime Value prediction** (XGBoost), and **product recommendations** -- all orchestrated by specialized agents collaborating through shared state.

## Problem Statement

Banks need to answer complex questions like:

> "Analyze customer 1023 and tell me their lifetime value and recommended products."

Traditional dashboards handle simple aggregations. This system combines **relationship analysis** (graph DB), **predictive modeling** (ML), and **AI reasoning** (LLM agents) into one coherent workflow.

## Architecture

```
User Query
   │
   ▼
┌─────────────────┐
│  Intent Agent    │  ← AWS Bedrock Claude (parses query)
│  (LLM-powered)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Graph Agent     │  ← Neo4j (customer relationships, spending, network)
│  (Knowledge DB)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  CLV Agent       │  ← XGBoost (predicts customer lifetime value)
│  (ML Model)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Recommendation  │  ← Rule-based (suggests banking products)
│  Agent           │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Report          │  ← Compiles all insights into final output
│  Generator       │
└─────────────────┘
```

LangGraph orchestrates these agents using a **StateGraph** with conditional routing -- agents only run when needed based on the user's intent.

## Tech Stack

| Component | Tool |
|---|---|
| Agent Orchestration | LangGraph |
| LLM (Intent Parsing) | AWS Bedrock (Claude) |
| Graph Database | Neo4j Community Edition |
| ML Model | XGBoost (scikit-learn) |
| Synthetic Data | Faker + NumPy |
| Dashboard | Streamlit |

## Knowledge Graph Schema

```
(Customer) ─[:OWNS]─> (Account) ─[:MADE]─> (Transaction) ─[:AT]─> (Merchant)
     │
     └──[:BOUGHT]──> (Product)
```

**Why Graph DB instead of SQL?** Banking data is relationship-heavy. Finding "customers who share merchants" requires expensive multi-table JOINs in SQL but is a simple 2-hop traversal in Neo4j (O(1) per hop).

## Setup

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd banking-multi-agent-system
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Install and start Neo4j

**Option A: Docker (recommended)**
```bash
docker run -d \
  --name neo4j-banking \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password_here \
  neo4j:latest
```

**Option B: Homebrew (macOS)**
```bash
brew install neo4j
neo4j start
```

Open Neo4j Browser at http://localhost:7474 to verify.

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env with your Neo4j password and AWS credentials
```

### 4. Generate synthetic data

```bash
python -m synthetic_data.generate_data
```

This creates ~10,000 customers, ~18,000 accounts, ~500,000 transactions, 500 merchants, and product ownership records.

### 5. Build ML features and train CLV model

```bash
python -m ml_models.feature_engineering
python -m ml_models.train_clv_model
```

### 6. Load data into Neo4j

```bash
python -m graph_database.load_data
```

### 7. Run the system

**CLI mode:**
```bash
python main.py "Analyze customer 1023 and tell me their lifetime value and recommended products."
```

**Interactive mode:**
```bash
python main.py --interactive
```

**Dashboard:**
```bash
streamlit run dashboard/app.py
```

## Example Output

```
============================================================
       CUSTOMER ANALYSIS REPORT
============================================================

--- Profile ---
  Customer ID  : C01023
  Name         : John Smith
  Age          : 36
  Income       : ₹1,800,000
  Tenure       : 6 years
  Credit Score : 760

--- Transaction Behavior ---
  Total Transactions : 142
  Total Spend        : ₹1,250,000
  Avg Transaction    : ₹8,802

--- Customer Lifetime Value ---
  Predicted CLV : ₹12,50,000
  Segment       : GOLD

--- Recommended Products ---
  1. Premium Travel Credit Card
     Reason: Customer spends 35% on travel
  2. Mutual Fund SIP
     Reason: Significant balance with no mutual fund
```

## Project Structure

```
├── agents/
│   ├── intent_agent.py          # Parses user queries (LLM + regex)
│   ├── graph_agent.py           # Neo4j knowledge graph queries
│   ├── clv_agent.py             # ML-based CLV prediction
│   └── recommendation_agent.py  # Rule-based product suggestions
├── langgraph_workflow/
│   ├── state.py                 # TypedDict shared state schema
│   └── workflow.py              # StateGraph definition + routing
├── ml_models/
│   ├── feature_engineering.py   # Per-customer feature computation
│   └── train_clv_model.py       # Model training + evaluation
├── graph_database/
│   ├── neo4j_schema/schema.cypher
│   └── load_data.py             # CSV to Neo4j loader
├── synthetic_data/
│   └── generate_data.py         # Faker-based data generation
├── dashboard/
│   └── app.py                   # Streamlit UI
├── evaluation/
│   └── test_workflow.py         # End-to-end test scenarios
├── main.py                      # CLI entry point
├── config.py                    # Central configuration
└── requirements.txt
```

## Future Work

- **Fraud Detection Agent**: Graph algorithms (PageRank, community detection) via Neo4j GDS
- **RAG Agent**: Embed banking policy docs into FAISS for recommendation explanations
- **Graph Neural Networks**: PyTorch Geometric for churn/fraud prediction
- **Streaming Transactions**: Real-time event processing
- **Agent Memory**: Multi-turn conversation support with LangGraph checkpointing
