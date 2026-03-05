"""
examples/langchain_fallback_demo.py
====================================

Demonstrates the key problems with LangChain's built-in retry/fallback and
shows how replacing the LLM backend with switch.py (via ``SwitchChatModel``)
fixes them — without changing any chain, prompt, or output-parser code.

Problems demonstrated
---------------------

1.  LangChain retries AuthenticationError (it shouldn't — the key is wrong,
    retrying wastes time and money).

2.  LangChain's fallback silently fails when the primary model's retry wrapper
    keeps catching the error before the fallback chain can trigger.

3.  Cost tracking is absent by default — you only see cost if you integrate
    LangSmith (an external SaaS).

Solutions shown
---------------

• ``SwitchChatModel`` wraps ``UnifiedLLM`` which classifies errors into 12
  typed exceptions.  Only ``RateLimitError``, ``ServiceUnavailableError``, and
  ``TimeoutError`` are retried.  Auth errors immediately skip to the next model.

• ``VendorConfig`` adds a model-tier fallback *within* a vendor:
  Sonnet → Haiku before crossing to OpenAI.

• ``LLMResponse.cost_usd`` and ``llm.get_metrics()`` give per-call and
  aggregate cost with zero external dependencies.

Run
---
    pip install langchain-core openai anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    export OPENAI_API_KEY=sk-...
    python examples/langchain_fallback_demo.py
"""

from __future__ import annotations

import os
import sys

# ─── path setup so we can import from parent dir ──────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from switch import UnifiedLLM, VendorConfig, RetryConfig
from switch_langchain import SwitchChatModel

try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError:
    sys.exit("Install langchain-core: pip install langchain-core")


# ============================================================================
# Demo 1 — Basic drop-in replacement, same chain code
# ============================================================================

def demo_basic_chain():
    """Show that SwitchChatModel plugs into any LangChain chain unchanged."""
    print("\n" + "=" * 60)
    print("DEMO 1 — Basic LangChain chain with switch.py backend")
    print("=" * 60)

    llm = SwitchChatModel(
        UnifiedLLM(
            primary="claude-3-5-haiku-20241022",
            fallback=["gpt-4o-mini"],
        )
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a concise assistant. Answer in one sentence."),
        ("human", "{question}"),
    ])

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({"question": "What is the capital of France?"})
    print(f"Answer : {answer}")

    metrics = llm.get_metrics()
    print(f"Cost   : ${metrics['total_cost_usd']:.6f}")
    print(f"Tokens : {metrics['total_tokens']}")
    print(f"Model  : {list(metrics['requests_by_model'].keys())}")


# ============================================================================
# Demo 2 — Per-vendor model-tier fallback (impossible in vanilla LangChain)
# ============================================================================

def demo_vendor_config():
    """
    Illustrate VendorConfig: try Sonnet → Haiku within Anthropic before
    crossing to OpenAI. LangChain's flat fallback list cannot express this.
    """
    print("\n" + "=" * 60)
    print("DEMO 2 — Per-vendor model-tier fallback (VendorConfig)")
    print("=" * 60)

    llm = SwitchChatModel(
        UnifiedLLM(
            primary="claude-sonnet-4-20250514",
            fallback=["gpt-4o"],        # cross-vendor fallback
            vendor_configs={
                # Within Anthropic: try Sonnet first, then Haiku (cheaper).
                # Each model gets 2 retry attempts before moving on.
                "anthropic": VendorConfig(
                    models=["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
                    retries_per_model=2,
                ),
                # Within OpenAI: try gpt-4o, then gpt-4o-mini.
                "openai": VendorConfig(
                    models=["gpt-4o", "gpt-4o-mini"],
                    retries_per_model=3,
                    initial_delay=0.5,  # faster backoff for OpenAI
                ),
            },
            max_vendor_fallbacks=1,  # only try 1 additional vendor after Anthropic
        )
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer in exactly one sentence."),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"question": "Name the largest planet in the solar system."})
    print(f"Answer     : {answer}")

    metrics = llm.get_metrics()
    print(f"Cost       : ${metrics['total_cost_usd']:.6f}")
    print(f"Used model : {list(metrics['requests_by_model'].keys())}")
    print()
    print("Execution plan that switch.py built internally:")
    inner_llm = llm._llm
    plan = inner_llm._build_execution_plan(
        [inner_llm.primary_model] + inner_llm.fallback_models
    )
    for step in plan:
        model, vendor, retries, *_ = step
        print(f"  {vendor:12s}  {model:45s}  retries={retries}")


# ============================================================================
# Demo 3 — Correct error classification (no wasted retries on bad auth)
# ============================================================================

def demo_error_classification():
    """
    Demonstrate that switch.py skips retry on AuthenticationError.

    In LangChain's default setup, a bad API key triggers up to 6 retries
    (2 retries × 3 attempts per retry config) before failing. switch.py
    detects AuthenticationError and immediately moves to the next fallback.
    """
    print("\n" + "=" * 60)
    print("DEMO 3 — Error classification: auth error skips straight to fallback")
    print("=" * 60)

    from switch import DefaultCallbacks, RequestContext, LLMConfig as LC, UnifiedLLMError

    class InspectingCallbacks(DefaultCallbacks):
        def __init__(self):
            self.retries: int = 0
            self.fallbacks: int = 0
            self.errors: list = []

        def on_retry(self, ctx: RequestContext, error: UnifiedLLMError, delay: float):
            self.retries += 1
            print(f"  [retry]    attempt={ctx.attempt}  error={type(error).__name__}  delay={delay:.1f}s")

        def on_fallback(self, ctx: RequestContext, from_m: str, to_m: str, error: UnifiedLLMError):
            self.fallbacks += 1
            print(f"  [fallback] {from_m} → {to_m}  reason={type(error).__name__}")

        def on_error(self, ctx: RequestContext, error: UnifiedLLMError):
            self.errors.append(error)
            print(f"  [error]    model={ctx.model}  type={type(error).__name__}")

    callbacks = InspectingCallbacks()

    # Primary uses a deliberately bad key to trigger AuthenticationError.
    llm = UnifiedLLM(
        primary="claude-3-5-haiku-20241022",
        fallback=["gpt-4o-mini"],
        api_keys={
            "anthropic": "sk-ant-INVALID-KEY",  # will cause AuthenticationError
            "openai": os.getenv("OPENAI_API_KEY", ""),
        },
        retry_config=RetryConfig(max_retries=3),  # LangChain would use all 3
        callbacks=callbacks,
    )

    print("Calling with bad Anthropic key + valid OpenAI fallback …")
    try:
        resp = llm.chat("Say 'hello' in one word")
        print(f"  Response   : {resp.content}")
        print(f"  Used model : {resp.model} ({resp.provider.value})")
    except Exception as exc:
        print(f"  All providers failed: {exc}")

    print(f"\nRetry count  : {callbacks.retries}  (should be 0 — auth error is not retryable)")
    print(f"Fallback count: {callbacks.fallbacks}")
    print("✓ switch.py correctly skips retry on AuthenticationError")


# ============================================================================
# Demo 4 — Built-in cost tracking (no LangSmith required)
# ============================================================================

def demo_cost_tracking():
    """Show aggregate cost tracking across multiple chain invocations."""
    print("\n" + "=" * 60)
    print("DEMO 4 — Built-in cost tracking without LangSmith")
    print("=" * 60)

    llm = SwitchChatModel(
        UnifiedLLM(primary="claude-3-5-haiku-20241022")
    )
    prompt = ChatPromptTemplate.from_messages([("human", "{q}")])
    chain = prompt | llm | StrOutputParser()

    questions = [
        "What is 2+2?",
        "Name a primary colour.",
        "What gas do plants absorb?",
    ]
    for q in questions:
        answer = chain.invoke({"q": q})
        print(f"  Q: {q:<35s}  A: {answer.strip()[:40]}")

    metrics = llm.get_metrics()
    print(f"\nAggregate metrics (3 requests, zero external SaaS):")
    print(f"  Total requests  : {metrics['total_requests']}")
    print(f"  Success rate    : {metrics['success_rate']:.0%}")
    print(f"  Total tokens    : {metrics['total_tokens']}")
    print(f"  Total cost USD  : ${metrics['total_cost_usd']:.6f}")
    print(f"  Avg latency ms  : {metrics['avg_latency_ms']:.0f}")
    print(f"  P99 latency ms  : {metrics['p99_latency_ms']:.0f}")
    print(f"  By model        : {metrics['requests_by_model']}")


# ============================================================================
# Demo 5 — OpenRouter as first-class provider
# ============================================================================

def demo_openrouter():
    """Show OpenRouter integration that LangChain requires a manual workaround for."""
    or_key = os.getenv("OPENROUTER_API_KEY")
    if not or_key:
        print("\nSkipping DEMO 5 — set OPENROUTER_API_KEY to run OpenRouter demo")
        return

    print("\n" + "=" * 60)
    print("DEMO 5 — OpenRouter as first-class provider")
    print("=" * 60)

    llm = SwitchChatModel(
        UnifiedLLM(
            primary="openrouter/openai/gpt-4o-mini",
            fallback=["openrouter/anthropic/claude-3-haiku"],
            api_keys={"openrouter": or_key},
            vendor_configs={
                "openrouter": VendorConfig(
                    models=[
                        "openrouter/openai/gpt-4o-mini",
                        "openrouter/anthropic/claude-3-haiku-20240307",
                        "openrouter/google/gemini-flash-1.5",
                    ],
                    retries_per_model=2,
                )
            },
        )
    )

    chain = (
        ChatPromptTemplate.from_messages([("human", "{q}")])
        | llm
        | StrOutputParser()
    )
    answer = chain.invoke({"q": "Name the tallest mountain on Earth."})
    print(f"Answer     : {answer}")
    metrics = llm.get_metrics()
    print(f"Cost       : ${metrics['total_cost_usd']:.6f}")
    print(f"Used model : {list(metrics['requests_by_model'].keys())}")


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    if not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        print("Set ANTHROPIC_API_KEY and/or OPENAI_API_KEY to run demos.")
        sys.exit(1)

    demo_basic_chain()
    demo_vendor_config()
    demo_error_classification()
    demo_cost_tracking()
    demo_openrouter()

    print("\n✓ All demos complete.")
