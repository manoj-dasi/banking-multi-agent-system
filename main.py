"""
CLI entry point for the Banking Intelligence Multi-Agent System.

Usage:
  python main.py "Analyze customer 1023 and tell me their lifetime value"
  python main.py --interactive
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langgraph_workflow.workflow import run_query


def interactive_mode():
    print("=" * 60)
    print("  Banking Intelligence Multi-Agent System")
    print("  Type 'quit' to exit")
    print("=" * 60)

    while True:
        query = input("\nYou: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not query:
            continue

        print("\nProcessing ...\n")
        try:
            report = run_query(query)
            print(report)
        except Exception as e:
            print(f"Error: {e}")


def main():
    if len(sys.argv) > 1:
        if sys.argv[1] == "--interactive":
            interactive_mode()
        else:
            query = " ".join(sys.argv[1:])
            report = run_query(query)
            print(report)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
