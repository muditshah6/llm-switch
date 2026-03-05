"""
switch_langgraph.py
===================

Patterns for integrating ``switch.py``'s ``UnifiedLLM`` inside LangGraph
nodes.

Why this matters
----------------

LangGraph nodes make LLM calls using vanilla LangChain wrappers
(``ChatOpenAI``, ``ChatAnthropic``, …).  Those wrappers suffer from:

  ❌  Retry fires on ALL exceptions — including auth failures and bad requests
      that can never succeed.
  ❌  Fallback models configured at the chain level often silently don't trigger
      when both retry and fallback are active.
  ❌  No per-vendor, per-model-tier fallback (try Sonnet → Haiku *within*
      Anthropic before switching vendors).
  ❌  Token usage and cost aren't automatically written into graph state.
  ❌  Errors surface as opaque chain exceptions, not typed LLM errors.

Using ``UnifiedLLM`` directly inside nodes solves every item above while
preserving the LangGraph state machine, edge conditions, and tool execution
exactly as before.

Patterns provided
-----------------

1. ``make_llm_node``              — factory for a minimal LLM node
2. ``make_tool_node``             — factory for a tool-execution node
3. ``build_resilient_agent``      — full ReAct-style graph with cost tracking
4. ``SwitchLangGraphCallbacks``   — LangGraph-aware switch.py callback adapter
   (writes per-call events into the graph state log for later inspection)

Requirements
------------
    pip install langgraph langchain-core switch
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence

# ── switch.py ───────────────────────────────────────────────────────────────
from switch import (
    LLMConfig,
    LLMCallbacks,
    LLMResponse,
    Message,
    RequestContext,
    Role,
    ToolDefinition,
    UnifiedLLM,
    UnifiedLLMError,
    VendorConfig,
)

try:
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from typing_extensions import TypedDict
except ImportError as exc:
    raise ImportError("langgraph is required: pip install langgraph") from exc

try:
    from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, ToolMessage
except ImportError as exc:
    raise ImportError("langchain-core is required: pip install langchain-core") from exc


# ============================================================================
# Shared state schema
# ============================================================================

class AgentState(TypedDict):
    """
    LangGraph state for a resilient ReAct agent.

    Fields added by switch.py integration:
      total_cost_usd   — running sum of LLM call costs
      total_tokens     — running sum of tokens consumed
      llm_call_log     — per-call audit trail (model, provider, cost, latency)
      errors           — list of error dicts from failed attempts
    """
    messages: Annotated[List[BaseMessage], add_messages]
    total_cost_usd: float
    total_tokens: int
    llm_call_log: List[Dict[str, Any]]
    errors: List[Dict[str, Any]]


# ============================================================================
# Callback adapter: writes switch.py events into graph state
# ============================================================================

class SwitchLangGraphCallbacks(LLMCallbacks):
    """
    switch.py callback implementation that accumulates observability events
    into a mutable log list so graph nodes can read them.

    Usage inside a node::

        log: List[Dict] = []
        error_log: List[Dict] = []
        callbacks = SwitchLangGraphCallbacks(log, error_log)
        llm = UnifiedLLM(..., callbacks=callbacks)
        resp = llm.chat(messages)
        state["llm_call_log"].extend(log)
        state["errors"].extend(error_log)
    """

    def __init__(self, call_log: List[Dict], error_log: List[Dict]) -> None:
        self._call_log = call_log
        self._error_log = error_log

    def on_request_start(self, ctx: RequestContext, messages: List[Message], config: LLMConfig) -> None:
        pass  # recorded on completion

    def on_request_end(self, ctx: RequestContext, response: LLMResponse) -> None:
        self._call_log.append({
            "request_id": ctx.request_id,
            "model": response.model,
            "provider": response.provider.value,
            "attempt": ctx.attempt,
            "cost_usd": response.cost_usd,
            "latency_ms": response.latency_ms,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        })

    def on_error(self, ctx: RequestContext, error: UnifiedLLMError) -> None:
        self._error_log.append({
            "request_id": ctx.request_id,
            "model": ctx.model,
            "provider": ctx.provider,
            "attempt": ctx.attempt,
            "error_type": type(error).__name__,
            "message": error.message,
            "status_code": error.status_code,
        })

    def on_retry(self, ctx: RequestContext, error: UnifiedLLMError, delay: float) -> None:
        self._error_log[-1]["retry_delay_s"] = delay  # annotate last error

    def on_fallback(self, ctx: RequestContext, from_model: str, to_model: str, error: UnifiedLLMError) -> None:
        self._error_log.append({
            "request_id": ctx.request_id,
            "event": "fallback",
            "from_model": from_model,
            "to_model": to_model,
            "error_type": type(error).__name__,
        })


# ============================================================================
# Helper: convert LangChain messages ↔ switch.py messages
# ============================================================================

_LC_ROLE_MAP = {
    "system": Role.SYSTEM,
    "human": Role.USER,
    "user": Role.USER,
    "ai": Role.ASSISTANT,
    "assistant": Role.ASSISTANT,
    "tool": Role.TOOL,
}


def _lc_to_switch(messages: List[BaseMessage]) -> List[Message]:
    out = []
    for m in messages:
        role = _LC_ROLE_MAP.get(m.type, Role.USER)
        content = m.content if isinstance(m.content, str) else str(m.content)
        tool_call_id: Optional[str] = None
        if isinstance(m, ToolMessage):
            tool_call_id = m.tool_call_id
        out.append(Message(role=role, content=content, tool_call_id=tool_call_id))
    return out


def _switch_tool_calls_to_lc(tool_calls: Optional[List[Dict]]) -> List[Dict]:
    """Reformat switch.py tool_calls into LangChain's expected structure."""
    if not tool_calls:
        return []
    return [
        {
            "id": tc["id"],
            "name": tc["function"]["name"],
            "args": json.loads(tc["function"]["arguments"]),
            "type": "tool_call",
        }
        for tc in tool_calls
    ]


# ============================================================================
# Node factories
# ============================================================================

def make_llm_node(
    llm: UnifiedLLM,
    system_prompt: Optional[str] = None,
) -> Callable[[AgentState], AgentState]:
    """
    Return a LangGraph node function that calls ``llm.chat``.

    The node:
      - Prepends a system message if ``system_prompt`` is given.
      - Appends the AI response to ``state["messages"]``.
      - Accumulates cost and tokens into ``state["total_cost_usd"]`` and
        ``state["total_tokens"]``.
      - Records per-call audit info in ``state["llm_call_log"]``.

    Parameters
    ----------
    llm:
        A configured ``UnifiedLLM`` instance.
    system_prompt:
        Optional system message prepended to every call.

    Example
    -------
    ::

        llm = UnifiedLLM(
            primary="claude-sonnet-4-20250514",
            fallback=["gpt-4o"],
            vendor_configs={
                "anthropic": VendorConfig(
                    models=["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
                    retries_per_model=2,
                ),
            },
        )
        agent = make_llm_node(llm, system_prompt="You are a helpful assistant.")
    """
    def _node(state: AgentState) -> AgentState:
        call_log: List[Dict] = []
        error_log: List[Dict] = []
        node_llm = UnifiedLLM(
            primary=llm.primary_model,
            fallback=llm.fallback_models,
            api_keys=llm.api_keys,
            retry_config=llm.retry_config,
            vendor_configs=llm.vendor_configs,
            max_vendor_fallbacks=llm.max_vendor_fallbacks,
            default_config=llm.default_config,
            callbacks=SwitchLangGraphCallbacks(call_log, error_log),
        )

        messages = _lc_to_switch(state["messages"])

        resp = node_llm.chat(messages, system=system_prompt)

        # Build LangChain AIMessage, preserving tool_calls if present.
        ai_kwargs: Dict[str, Any] = {}
        if resp.has_tool_calls:
            ai_kwargs["tool_calls"] = _switch_tool_calls_to_lc(resp.tool_calls)

        ai_msg = AIMessage(
            content=resp.content,
            additional_kwargs={"cost_usd": resp.cost_usd, "model": resp.model},
            **ai_kwargs,
        )

        return {
            "messages": [ai_msg],
            "total_cost_usd": state["total_cost_usd"] + resp.cost_usd,
            "total_tokens": state["total_tokens"] + resp.usage.total_tokens,
            "llm_call_log": state["llm_call_log"] + call_log,
            "errors": state["errors"] + error_log,
        }

    return _node


def make_tool_node(
    tools: Dict[str, Callable],
) -> Callable[[AgentState], AgentState]:
    """
    Return a LangGraph node that executes tool calls found in the last AI message.

    Parameters
    ----------
    tools:
        Mapping of tool name → callable.  The callable receives keyword
        arguments from the tool call's ``args`` dict.

    Example
    -------
    ::

        def get_weather(city: str) -> str:
            return f"Sunny in {city}, 22°C"

        tool_node = make_tool_node({"get_weather": get_weather})
    """
    def _node(state: AgentState) -> AgentState:
        last_ai: Optional[AIMessage] = None
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage):
                last_ai = msg
                break

        if last_ai is None or not getattr(last_ai, "tool_calls", None):
            return state  # nothing to execute

        tool_messages: List[ToolMessage] = []
        for tc in last_ai.tool_calls:
            fn = tools.get(tc["name"])
            if fn is None:
                result = f"Error: tool '{tc['name']}' not found"
            else:
                try:
                    result = fn(**tc["args"])
                except Exception as exc:
                    result = f"Error: {exc}"
            tool_messages.append(
                ToolMessage(content=str(result), tool_call_id=tc["id"])
            )

        return {"messages": tool_messages}

    return _node


# ============================================================================
# Full ReAct agent builder
# ============================================================================

def build_resilient_agent(
    llm: UnifiedLLM,
    tools: Optional[Dict[str, Callable]] = None,
    system_prompt: str = "You are a helpful assistant.",
    max_iterations: int = 10,
) -> Any:
    """
    Build a complete ReAct-style LangGraph agent using switch.py for all
    LLM calls.

    The agent graph:

        START → agent_node → (has tool calls?) → tool_node → agent_node
                           ↓ (no tool calls)
                          END

    Cost, token usage, and per-call audit logs accumulate in graph state
    throughout the conversation.

    Parameters
    ----------
    llm:
        Configured ``UnifiedLLM`` instance.
    tools:
        Optional mapping of tool name → callable.
        When provided, tool definitions are described to the model, and the
        agent loops until no tool calls remain.
    system_prompt:
        System message sent with every LLM call.
    max_iterations:
        Hard limit on tool-call cycles to prevent infinite loops
        (a key LangGraph criticism — unmanaged cycles can run forever).

    Returns
    -------
    A compiled ``StateGraph`` (``CompiledGraph``) ready for ``.invoke()`` or
    ``.stream()``.

    Example
    -------
    ::

        from switch import UnifiedLLM, VendorConfig

        llm = UnifiedLLM(
            primary="claude-sonnet-4-20250514",
            fallback=["gpt-4o", "openrouter/google/gemini-pro-1.5"],
            vendor_configs={
                "anthropic": VendorConfig(
                    models=["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
                    retries_per_model=2,
                ),
                "openai": VendorConfig(
                    models=["gpt-4o", "gpt-4o-mini"],
                    retries_per_model=3,
                ),
                "openrouter": VendorConfig(
                    models=["openrouter/google/gemini-pro-1.5"],
                    retries_per_model=1,
                ),
            },
            max_vendor_fallbacks=2,
        )

        def get_weather(city: str) -> str:
            return f"Sunny in {city}, 22°C"

        agent = build_resilient_agent(
            llm=llm,
            tools={"get_weather": get_weather},
            system_prompt="You are a helpful assistant with weather access.",
        )

        result = agent.invoke({
            "messages": [HumanMessage(content="What is the weather in Paris?")],
            "total_cost_usd": 0.0,
            "total_tokens": 0,
            "llm_call_log": [],
            "errors": [],
        })

        print(result["messages"][-1].content)
        print(f"Total cost: ${result['total_cost_usd']:.6f}")
        print(f"Total tokens: {result['total_tokens']}")
    """
    # ------------------------------------------------------------------
    # Build switch.py ToolDefinition list from the tools dict.
    # ------------------------------------------------------------------
    tool_defs: Optional[List[ToolDefinition]] = None
    if tools:
        import inspect
        tool_defs = []
        for name, fn in tools.items():
            sig = inspect.signature(fn)
            props: Dict[str, Any] = {}
            required: List[str] = []
            for pname, param in sig.parameters.items():
                annotation = param.annotation
                if annotation == inspect.Parameter.empty:
                    ptype = "string"
                elif annotation == int:
                    ptype = "integer"
                elif annotation == float:
                    ptype = "number"
                elif annotation == bool:
                    ptype = "boolean"
                else:
                    ptype = "string"
                props[pname] = {"type": ptype}
                if param.default == inspect.Parameter.empty:
                    required.append(pname)
            tool_defs.append(ToolDefinition(
                name=name,
                description=fn.__doc__ or f"Tool: {name}",
                parameters={"type": "object", "properties": props, "required": required},
            ))

    llm_node = make_llm_node(llm, system_prompt=system_prompt)
    iteration_counter: Dict[str, int] = {"n": 0}

    # Wrap llm_node to forward tool definitions
    def agent_node(state: AgentState) -> AgentState:
        call_log: List[Dict] = []
        error_log: List[Dict] = []
        node_llm = UnifiedLLM(
            primary=llm.primary_model,
            fallback=llm.fallback_models,
            api_keys=llm.api_keys,
            retry_config=llm.retry_config,
            vendor_configs=llm.vendor_configs,
            max_vendor_fallbacks=llm.max_vendor_fallbacks,
            default_config=llm.default_config,
            callbacks=SwitchLangGraphCallbacks(call_log, error_log),
        )
        messages = _lc_to_switch(state["messages"])
        resp = node_llm.chat(messages, tools=tool_defs, system=system_prompt)
        ai_kwargs: Dict[str, Any] = {}
        if resp.has_tool_calls:
            ai_kwargs["tool_calls"] = _switch_tool_calls_to_lc(resp.tool_calls)
        ai_msg = AIMessage(
            content=resp.content,
            additional_kwargs={"cost_usd": resp.cost_usd, "model": resp.model},
            **ai_kwargs,
        )
        iteration_counter["n"] += 1
        return {
            "messages": [ai_msg],
            "total_cost_usd": state["total_cost_usd"] + resp.cost_usd,
            "total_tokens": state["total_tokens"] + resp.usage.total_tokens,
            "llm_call_log": state["llm_call_log"] + call_log,
            "errors": state["errors"] + error_log,
        }

    # ------------------------------------------------------------------
    # Routing logic
    # ------------------------------------------------------------------
    def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
        last_ai = next(
            (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)),
            None,
        )
        if (
            last_ai is None
            or not getattr(last_ai, "tool_calls", None)
            or iteration_counter["n"] >= max_iterations
        ):
            return END
        return "tools"

    # ------------------------------------------------------------------
    # Build graph
    # ------------------------------------------------------------------
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)

    if tools:
        tool_node = make_tool_node(tools)
        graph.add_node("tools", tool_node)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route_after_agent)
        graph.add_edge("tools", "agent")
    else:
        graph.add_edge(START, "agent")
        graph.add_edge("agent", END)

    return graph.compile()


# ============================================================================
# Quick-start helper
# ============================================================================

def create_default_llm(**api_keys: str) -> UnifiedLLM:
    """
    Create a production-ready ``UnifiedLLM`` with sensible defaults:

    - Primary: Claude Sonnet (Anthropic)
    - Model-tier fallback within Anthropic: Haiku
    - Vendor fallback 1: GPT-4o then GPT-4o-mini (OpenAI)
    - Vendor fallback 2: OpenRouter (if key provided)
    - Max 2 additional vendors tried after primary fails

    Pass API keys as keyword arguments::

        llm = create_default_llm(
            anthropic="sk-ant-...",
            openai="sk-...",
            openrouter="sk-or-...",   # optional
        )
    """
    vendor_cfgs: Dict[str, VendorConfig] = {
        "anthropic": VendorConfig(
            models=["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
            retries_per_model=2,
        ),
        "openai": VendorConfig(
            models=["gpt-4o", "gpt-4o-mini"],
            retries_per_model=3,
            initial_delay=0.5,
        ),
    }
    fallback_models = ["gpt-4o"]

    if "openrouter" in api_keys:
        vendor_cfgs["openrouter"] = VendorConfig(
            models=[
                "openrouter/anthropic/claude-3.5-sonnet",
                "openrouter/openai/gpt-4o",
                "openrouter/google/gemini-pro-1.5",
            ],
            retries_per_model=1,
        )
        fallback_models.append("openrouter/anthropic/claude-3.5-sonnet")

    return UnifiedLLM(
        primary="claude-sonnet-4-20250514",
        fallback=fallback_models,
        api_keys=api_keys,
        vendor_configs=vendor_cfgs,
        max_vendor_fallbacks=2,
    )
