"""
Streamlit dashboard for the Banking Intelligence Multi-Agent System.

Run:  streamlit run dashboard/app.py
"""

import os
import sys
import json

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph_workflow.workflow import build_workflow


st.set_page_config(
    page_title="Banking Intelligence Agent",
    page_icon="🏦",
    layout="wide",
)

st.title("Banking Intelligence Multi-Agent System")
st.caption("Powered by LangGraph | Neo4j | XGBoost | AWS Bedrock")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Query Input")
    user_query = st.text_area(
        "Enter your query:",
        value="Analyze customer 1 and tell me their lifetime value and recommended products.",
        height=100,
    )
    run_button = st.button("Run Analysis", type="primary", use_container_width=True)

    st.divider()
    st.subheader("Quick Queries")
    if st.button("Customer 100 Full Analysis"):
        user_query = "Analyze customer 100 and tell me their lifetime value and recommended products."
        run_button = True
    if st.button("Top CLV Customer 500"):
        user_query = "What is the lifetime value of customer 500?"
        run_button = True
    if st.button("Similar to Customer 50"):
        user_query = "Find customers similar to customer 50"
        run_button = True


# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

if run_button and user_query:
    with st.spinner("Running multi-agent workflow ..."):
        try:
            workflow = build_workflow()
            result = workflow.invoke({"user_query": user_query})
        except Exception as e:
            st.error(f"Workflow error: {e}")
            st.stop()

    # --- Tabs for organized output ---
    tab_report, tab_profile, tab_spending, tab_clv, tab_recs, tab_network, tab_raw = st.tabs([
        "Full Report", "Profile", "Spending", "CLV", "Recommendations", "Network", "Raw State",
    ])

    graph_results = result.get("graph_results", {})
    profile = graph_results.get("profile", {})
    txn = graph_results.get("transaction_summary", {})
    categories = graph_results.get("spending_by_category", [])
    similar = graph_results.get("similar_customers", [])
    products = graph_results.get("products_owned", [])
    recs = result.get("recommendations", [])

    with tab_report:
        st.code(result.get("final_report", "No report generated."))

    with tab_profile:
        if profile:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Age", profile.get("age", "N/A"))
            col2.metric("Income", f"₹{profile.get('income', 0):,}")
            col3.metric("Credit Score", profile.get("credit_score", 0))
            col4.metric("Tenure", f"{profile.get('tenure', 0)} yrs")

            col1, col2, col3 = st.columns(3)
            col1.metric("Accounts", profile.get("num_accounts", 0))
            col2.metric("Total Balance", f"₹{profile.get('total_balance', 0):,.0f}")
            col3.metric("Location", profile.get("location", "N/A"))

            st.write(f"**Account Types:** {', '.join(profile.get('account_types', []))}")
        else:
            st.warning("No profile data available.")

    with tab_spending:
        if txn:
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Transactions", f"{txn.get('total_transactions', 0):,}")
            col2.metric("Total Spend", f"₹{txn.get('total_spend', 0):,.0f}")
            col3.metric("Avg Transaction", f"₹{txn.get('avg_transaction', 0):,.0f}")

        if categories:
            import pandas as pd

            cat_df = pd.DataFrame(categories)
            st.bar_chart(cat_df.set_index("category")["total_spend"])
            st.dataframe(cat_df, use_container_width=True)

    with tab_clv:
        clv_score = result.get("clv_score", 0)
        segment = result.get("customer_segment", "unknown")

        col1, col2 = st.columns(2)
        col1.metric("Predicted CLV", f"₹{clv_score:,.0f}")
        col2.metric("Customer Segment", segment.upper())

        clv_details = result.get("clv_details", {})
        if clv_details:
            st.json(clv_details)

    with tab_recs:
        if recs:
            for i, r in enumerate(recs, 1):
                with st.expander(f"{i}. {r['product']}", expanded=True):
                    st.write(r["reason"])
        else:
            st.info("No recommendations generated.")

    with tab_network:
        if similar:
            st.subheader("Customers with Similar Spending Patterns")
            import pandas as pd

            sim_df = pd.DataFrame(similar)
            st.dataframe(sim_df, use_container_width=True)

            network_degree = graph_results.get("network_degree", 0)
            st.metric("Network Degree", f"{network_degree:,} connected customers")
        else:
            st.info("No network data available.")

        if products:
            st.subheader("Products Owned")
            for p in products:
                st.write(f"• {p['product_name']}")

    with tab_raw:
        st.json(json.loads(json.dumps(result, default=str)))

else:
    st.info("Enter a query in the sidebar and click **Run Analysis** to start.")

    st.divider()
    st.subheader("System Architecture")
    st.markdown("""
    ```
    User Query
       ↓
    Intent Agent (AWS Bedrock Claude)
       ↓
    Graph Intelligence Agent (Neo4j)
       ↓
    CLV Prediction Agent (XGBoost)
       ↓
    Recommendation Agent (Rule-based)
       ↓
    Report Generator
       ↓
    Final Report
    ```
    """)
