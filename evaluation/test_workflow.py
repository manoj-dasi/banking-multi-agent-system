"""
End-to-end test scenarios for the multi-agent workflow.

Run:  python -m evaluation.test_workflow
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph_workflow.workflow import build_workflow


TEST_QUERIES = [
    {
        "name": "Full customer analysis",
        "query": "Analyze customer 1 and tell me their lifetime value and recommended products.",
        "expect_keys": ["graph_results", "clv_score", "recommendations", "final_report"],
    },
    {
        "name": "CLV-only query",
        "query": "What is the lifetime value of customer 500?",
        "expect_keys": ["clv_score", "customer_segment"],
    },
    {
        "name": "Network/similarity query",
        "query": "Find customers similar to customer 50",
        "expect_keys": ["graph_results"],
    },
    {
        "name": "Product recommendation",
        "query": "What products should I recommend to customer 300?",
        "expect_keys": ["recommendations"],
    },
    {
        "name": "Customer by ID format C00100",
        "query": "Analyze C00100",
        "expect_keys": ["graph_results", "final_report"],
    },
]


def run_tests():
    workflow = build_workflow()
    results = []

    for i, tc in enumerate(TEST_QUERIES, 1):
        print(f"\n{'='*60}")
        print(f"Test {i}: {tc['name']}")
        print(f"Query: {tc['query']}")
        print("-" * 60)

        start = time.time()
        try:
            state = workflow.invoke({"user_query": tc["query"]})
            elapsed = time.time() - start

            missing_keys = [k for k in tc["expect_keys"] if k not in state or not state[k]]
            passed = len(missing_keys) == 0

            if passed:
                print(f"  PASSED  ({elapsed:.1f}s)")
            else:
                print(f"  FAILED  ({elapsed:.1f}s)  Missing/empty: {missing_keys}")

            if "final_report" in state and state["final_report"]:
                print(f"\n{state['final_report'][:500]}...")

            results.append({"name": tc["name"], "passed": passed, "time": elapsed})

        except Exception as e:
            elapsed = time.time() - start
            print(f"  ERROR   ({elapsed:.1f}s)  {e}")
            results.append({"name": tc["name"], "passed": False, "time": elapsed, "error": str(e)})

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['name']} ({r['time']:.1f}s)")
    print(f"\n  {passed_count}/{total} tests passed")


if __name__ == "__main__":
    run_tests()
