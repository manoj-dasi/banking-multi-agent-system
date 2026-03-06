// Neo4j Schema: Banking Intelligence Knowledge Graph
// Each statement must be on a single line (loader executes line by line)

// Constraints
CREATE CONSTRAINT customer_id_unique IF NOT EXISTS FOR (c:Customer) REQUIRE c.customer_id IS UNIQUE;
CREATE CONSTRAINT account_id_unique IF NOT EXISTS FOR (a:Account) REQUIRE a.account_id IS UNIQUE;
CREATE CONSTRAINT transaction_id_unique IF NOT EXISTS FOR (t:Transaction) REQUIRE t.transaction_id IS UNIQUE;
CREATE CONSTRAINT merchant_id_unique IF NOT EXISTS FOR (m:Merchant) REQUIRE m.merchant_id IS UNIQUE;
CREATE CONSTRAINT product_id_unique IF NOT EXISTS FOR (p:Product) REQUIRE p.product_id IS UNIQUE;

// Indexes
CREATE INDEX customer_income_idx IF NOT EXISTS FOR (c:Customer) ON (c.income);
CREATE INDEX customer_credit_score_idx IF NOT EXISTS FOR (c:Customer) ON (c.credit_score);
CREATE INDEX transaction_amount_idx IF NOT EXISTS FOR (t:Transaction) ON (t.amount);
CREATE INDEX merchant_category_idx IF NOT EXISTS FOR (m:Merchant) ON (m.category);
