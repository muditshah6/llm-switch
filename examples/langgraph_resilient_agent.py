"""
examples/langgraph_resilient_agent.py
======================================

A complete, runnable LangGraph agent that uses ``switch.py`` for all LLM
calls.

What this demonstrates
----------------------

LangGraph pain points solved by switch.py:

1.  **Unmanaged cycles → infinite loops** (documented LangGraph criticism).
    Fixed here by ``max_iterations`` guard in routing logic + switch.py's
    ``max_vendor_fallbacks`` preventing indefinite vendor escalation.

2.  **LLM calls inside nodes have no resilience**.
    Each node uses ``UnifiedLLM`` with VendorConfig:
    Sonnet → Haiku (Anthropic) before crossing to OpenAI → gpt-4o-mini,
    then OpenRouter as a last resort.

3.  **Token usage and cost not captured in graph state**.
    ``AgentState`` carries ``total_cost_usd``, ``total_tokens``, and
    ``llm_call_log`` that accumulate across every node execution.

4.  **Errors are opaque chain exceptions**.
    ``SwitchLangGraphCallbacks`` writes typed error events
    (``AuthenticationError``, ``RateLimitError``, …) into ``state["errors"]``
    so graph code can inspect them.

5.  **No per-vendor fallback limit → unbounded latency**.
    ``max_vendor_fallbacks=2`` gives a deterministic worst-case bound.

Graph topology
--------------

    START → [agent node] ──── no tool calls ──→ END
                  ↑                                │
                  └──── [tool node] ←── yes ──────┘

The agent node:
  • Calls switch.py UnifiedLLM with tool definitions
  • Accumulates cost + tokens in state
  • Writes audit log to state["llm_call_log"]

The tool node:
  • Executes whichever tools the LLM requested
  • Returns ToolMessage results back into state

Run
---
    pip install langgraph langchain-core openai anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    export OPENAI_API_KEY=sk-...          # optional fallback
    export OPENROUTER_API_KEY=sk-or-...   # optional last-resort
    python examples/langgraph_resilient_agent.py
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from switch import UnifiedLLM, VendorConfig
from switch_langgraph import (
    AgentState,
    SwitchLangGraphCallbacks,
    build_resilient_agent,
    create_default_llm,
)

try:
    from langchain_core.messages import HumanMessage
except ImportError:
    sys.exit("Install langchain-core: pip install langchain-core")

try:
    from langgraph.graph import END, START, StateGraph
except ImportError:
    sys.exit("Install langgraph: pip install langgraph")


# ============================================================================
# Tool implementations
# ============================================================================

def get_weather(city: str) -> str:
    """Return current weather for a city (mock implementation)."""
    mock_data = {
        "Paris": "Partly cloudy, 18°C, humidity 65%",
        "New York": "Sunny, 24°C, humidity 40%",
        "Tokyo": "Rainy, 15°C, humidity 80%",
        "London": "Overcast, 12°C, humidity 75%",
    }
    return mock_data.get(city, f"Weather data unavailable for {city}")


def calculate(expression: str) -> str:
    """Safely evaluate a simple arithmetic expression and return the result."""
    # Restrict to safe characters only
    allowed = set("0123456789+-*/().% ")
    if not all(c in allowed for c in expression):
        return "Error: expression contains unsupported characters"
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


def search_docs(query: str) -> str:
    """Search internal knowledge base (mock)."""
    knowledge = {
        "switch.py": "A unified LLM client with multi-vendor fallback and per-model retry.",
        "langgraph": "A library for building stateful, multi-actor LLM applications as graphs.",
        "langchain": "A framework for developing applications powered by language models.",
        "openrouter": "A unified API that provides access to 200+ LLMs from multiple providers.",
    }
    results = [f"• {k}: {v}" for k, v in knowledge.items() if query.lower() in k.lower()]
    return "\n".join(results) if results else f"No results found for '{query}'"


TOOLS = {
    "get_weather": get_weather,
    "calculate": calculate,
    "search_docs": search_docs,
}


# ============================================================================
# Demo 1 — Build and run a resilient ReAct agent
# ============================================================================

def demo_resilient_react_agent():
    """Full ReAct agent with multi-vendor LLM fallback and cost tracking."""
    print("\n" + "=" * 60)
    print("DEMO — Resilient ReAct LangGraph agent with switch.py")
    print("=" * 60)

    api_keys: Dict[str, str] = {}
    if k := os.getenv("ANTHROPIC_API_KEY"):
        api_keys["anthropic"] = k
    if k := os.getenv("OPENAI_API_KEY"):
        api_keys["openai"] = k
    if k := os.getenv("OPENROUTER_API_KEY"):
        api_keys["openrouter"] = k

    if not api_keys:
        print("No API keys found. Set ANTHROPIC_API_KEY and/or OPENAI_API_KEY.")
        return

    # ── LLM configuration ──────────────────────────────────────────────────
    vendor_cfgs = {}
    primary = None

    if "anthropic" in api_keys:
        primary = "claude-3-5-haiku-20241022"
        vendor_cfgs["anthropic"] = VendorConfig(
            models=["claude-3-5-haiku-20241022"],
            retries_per_model=2,
        )
    if "openai" in api_keys:
        if primary is None:
            primary = "gpt-4o-mini"
        vendor_cfgs["openai"] = VendorConfig(
            models=["gpt-4o-mini"],
            retries_per_model=3,
            initial_delay=0.5,
        )
    if "openrouter" in api_keys:
        vendor_cfgs["openrouter"] = VendorConfig(
            models=["openrouter/openai/gpt-4o-mini"],
            retries_per_model=1,
        )

    fallback_models: List[str] = []
    if "openai" in api_keys and primary != "gpt-4o-mini":
        fallback_models.append("gpt-4o-mini")
    if "openrouter" in api_keys:
        fallback_models.append("openrouter/openai/gpt-4o-mini")

    llm = UnifiedLLM(
        primary=primary,
        fallback=fallback_models,
        api_keys=api_keys,
        vendor_configs=vendor_cfgs,
        max_vendor_fallbacks=2,   # try at most 2 extra vendors after primary fails
    )

    print(f"\nPrimary model : {llm.primary_model}")
    print(f"Fallback chain: {llm.fallback_models}")
    print(f"Vendor configs: {list(llm.vendor_configs.keys())}")

    # Show the execution plan switch.py built
    plan = llm._build_execution_plan([llm.primary_model] + llm.fallback_models)
    print("\nExecution plan (model → vendor → retries):")
    for model, vendor, retries, *_ in plan:
        print(f"  {vendor:12s}  {model:50s}  retries={retries}")

    # ── Build agent ────────────────────────────────────────────────────────
    agent = build_resilient_agent(
        llm=llm,
        tools=TOOLS,
        system_prompt=(
            "You are a helpful assistant with access to weather data, "
            "a calculator, and a documentation search tool. "
            "Use tools when needed. Be concise."
        ),
        max_iterations=5,  # hard cycle limit — prevents LangGraph infinite loops
    )

    # ── Run agent ──────────────────────────────────────────────────────────
    queries = [
        "What is the weather in Paris and Tokyo?",
        "What is 1234 * 5678?",
        "What is switch.py used for?",
    ]

    for query in queries:
        print(f"\n{'─' * 50}")
        print(f"User: {query}")

        initial_state: AgentState = {
            "messages": [HumanMessage(content=query)],
            "total_cost_usd": 0.0,
            "total_tokens": 0,
            "llm_call_log": [],
            "errors": [],
        }

        result = agent.invoke(initial_state)

        # Find the final AI response
        from langchain_core.messages import AIMessage
        last_ai = next(
            (m for m in reversed(result["messages"]) if isinstance(m, AIMessage)),
            None,
        )
        print(f"Agent: {last_ai.content if last_ai else '(no response)'}")

        # ── Cost and audit ─────────────────────────────────────────────────
        print(f"\nCost this turn : ${result['total_cost_usd']:.6f}")
        print(f"Tokens         : {result['total_tokens']}")

        if result["llm_call_log"]:
            print("LLM call log   :")
            for entry in result["llm_call_log"]:
                print(
                    f"  [{entry.get('provider')}] {entry.get('model')}  "
                    f"cost=${entry.get('cost_usd', 0):.6f}  "
                    f"latency={entry.get('latency_ms', 0):.0f}ms  "
                    f"tokens={entry.get('prompt_tokens', 0)}+{entry.get('completion_tokens', 0)}"
                )

        if result["errors"]:
            print("Errors (switch.py typed exceptions):")
            for err in result["errors"]:
                print(f"  {err.get('error_type')}: {err.get('message', '')[:80]}")


# ============================================================================
# Demo 2 — Manual node construction (lower-level)
# ============================================================================

def demo_manual_nodes():
    """
    Show the lower-level ``make_llm_node`` API for custom graph topologies.
    """
    print("\n" + "=" * 60)
    print("DEMO — Manual node construction with make_llm_node")
    print("=" * 60)

    from switch_langgraph import make_llm_node, make_tool_node
    from langgraph.graph import StateGraph, END, START

    api_keys: Dict[str, str] = {}
    if k := os.getenv("ANTHROPIC_API_KEY"):
        api_keys["anthropic"] = k
    if k := os.getenv("OPENAI_API_KEY"):
        api_keys["openai"] = k
    if not api_keys:
        print("Skipping — no API keys found.")
        return

    primary = next(
        (m for m, k in [("claude-3-5-haiku-20241022", "anthropic"), ("gpt-4o-mini", "openai")]
         if k in api_keys),
        None,
    )

    llm = UnifiedLLM(primary=primary, api_keys=api_keys)

    # Build a simple two-node graph manually
    classify_node = make_llm_node(
        llm,
        system_prompt="Classify the user's request as: WEATHER, MATH, or OTHER. Reply with the single word.",
    )
    answer_node = make_llm_node(
        llm,
        system_prompt="You are a helpful assistant. Give a concise answer.",
    )

    def route(state: AgentState):
        from langchain_core.messages import AIMessage
        last = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        if last and "WEATHER" in last.content.upper():
            return "answer"
        return "answer"  # always answer for this demo

    graph = StateGraph(AgentState)
    graph.add_node("classify", classify_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route)
    graph.add_edge("answer", END)
    compiled = graph.compile()

    result = compiled.invoke({
        "messages": [HumanMessage(content="What is 99 * 99?")],
        "total_cost_usd": 0.0,
        "total_tokens": 0,
        "llm_call_log": [],
        "errors": [],
    })

    from langchain_core.messages import AIMessage
    last_ai = next((m for m in reversed(result["messages"]) if isinstance(m, AIMessage)), None)
    print(f"Answer : {last_ai.content if last_ai else '(no response)'}")
    print(f"Cost   : ${result['total_cost_usd']:.6f}")
    print(f"Tokens : {result['total_tokens']}")
    print(f"Calls  : {len(result['llm_call_log'])}")


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    demo_resilient_react_agent()
    demo_manual_nodes()
    print("\n✓ Done.")
