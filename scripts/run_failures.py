"""
Runs the buggy agent variants and generates real LangSmith traces.
TraceGuard AI will pick these up via its LangSmith poller.

Usage:
    python scripts/run_failures.py                  # all failure types
    python scripts/run_failures.py hallucination    # one type
"""
import asyncio
import sys
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "traceguard-demo-agent")

from agent.agent import (  # noqa: E402
    run_agent,
    run_agent_no_limit,
    run_agent_hallucination,
    run_agent_context_overflow,
    run_agent_empty_response,
)

SCENARIOS = {
    "healthy": (
        run_agent,
        "What is LangChain and how does it relate to LangGraph?",
    ),
    "infinite_loop": (
        run_agent_no_limit,
        "Keep searching the web until you find the meaning of life.",
    ),
    "hallucination": (
        run_agent_hallucination,
        "Cite three peer-reviewed papers published in Nature 2024 about LLM reliability with exact DOIs.",
    ),
    "context_overflow": (
        run_agent_context_overflow,
        "Summarise the above context in one sentence.",
    ),
    "empty_response": (
        run_agent_empty_response,
        "What is the capital of France?",
    ),
}


def run_scenario(name: str, fn, query: str):
    print(f"\n{'='*50}")
    print(f"Running: {name}")
    print(f"Query:   {query[:80]}...")
    try:
        result = fn(query)
        print(f"Output:  {str(result)[:200]}")
        print(f"Status:  OK")
    except Exception as e:
        print(f"Error:   {e}")
        print(f"Status:  FAILED (trace sent to LangSmith)")


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "all"

    if target == "all":
        scenarios = SCENARIOS.items()
    elif target in SCENARIOS:
        scenarios = [(target, *SCENARIOS[target])]
    else:
        print(f"Unknown scenario: {target}")
        print(f"Available: {', '.join(SCENARIOS.keys())}")
        sys.exit(1)

    print("TraceGuard Demo Agent — Generating LangSmith Traces")
    print(f"Project: {os.environ['LANGCHAIN_PROJECT']}")

    for name, fn, query in scenarios:
        run_scenario(name, fn, query)

    print(f"\n{'='*50}")
    print("Done! Check LangSmith for traces:")
    print(f"  https://smith.langchain.com/projects/{os.environ['LANGCHAIN_PROJECT']}")
    print("TraceGuard will automatically classify any failed runs.")


if __name__ == "__main__":
    main()
