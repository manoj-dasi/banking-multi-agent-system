import os
from dotenv import load_dotenv

load_dotenv()

# --- AWS Bedrock ---
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
BEDROCK_MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID", "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
)

# --- Neo4j ---
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

# --- Data generation ---
NUM_CUSTOMERS = int(os.getenv("NUM_CUSTOMERS", "10000"))
NUM_MERCHANTS = int(os.getenv("NUM_MERCHANTS", "500"))
MIN_TXN_PER_ACCOUNT = int(os.getenv("MIN_TRANSACTIONS_PER_ACCOUNT", "20"))
MAX_TXN_PER_ACCOUNT = int(os.getenv("MAX_TRANSACTIONS_PER_ACCOUNT", "80"))

# --- Paths ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
SYNTHETIC_DATA_DIR = os.path.join(PROJECT_ROOT, "synthetic_data")
ML_MODELS_DIR = os.path.join(PROJECT_ROOT, "ml_models")
