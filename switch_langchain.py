"""
switch_langchain.py
===================

LangChain ``BaseChatModel`` adapter that routes all LLM calls through
``switch.py``'s ``UnifiedLLM``.

Replaces ``ChatOpenAI`` / ``ChatAnthropic`` / ``ChatGoogleGenerativeAI`` etc.
with a single class that brings:

  • Deterministic retry — only retries RateLimitError, ServiceUnavailableError,
    TimeoutError. Auth / bad-request errors skip immediately to the next model.
    (Fixes LangChain's known bug where retry swallows fallbacks.)

  • Per-vendor model-tier fallback — try claude-sonnet first, fall back to
    claude-haiku *within Anthropic* before crossing to a different vendor.
    (VendorConfig — a capability that doesn't exist in LangChain at all.)

  • Built-in cost tracking — every generation records cost_usd in
    generation_info. No LangSmith required.

  • OpenRouter as a first-class provider — specify model as
    ``openrouter/<vendor>/<model>`` and set ``OPENROUTER_API_KEY``.

  • Rich error taxonomy — 12 specific exception types instead of opaque chain
    errors, each carrying provider / model / status_code / request_id.

  • Streaming passthrough — yields ChatGenerationChunk tokens from switch.py's
    streaming iterators.

Drop-in usage
-------------

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from switch import UnifiedLLM, VendorConfig
    from switch_langchain import SwitchChatModel

    llm = SwitchChatModel(UnifiedLLM(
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
        },
        max_vendor_fallbacks=2,
    ))

    chain = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("human", "{question}"),
    ]) | llm | StrOutputParser()

    answer = chain.invoke({"question": "What is the capital of France?"})

Requirements
------------
    pip install langchain-core switch   # switch has no extra dependencies
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional

from pydantic import PrivateAttr

try:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import (
        AIMessage,
        AIMessageChunk,
        BaseMessage,
        FunctionMessage,
        HumanMessage,
        SystemMessage,
        ToolMessage,
    )
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
except ImportError as exc:
    raise ImportError(
        "langchain-core is required: pip install langchain-core"
    ) from exc

from switch import (
    LLMConfig,
    LLMResponse,
    Message,
    ResponseFormat,
    Role,
    StructuredOutput,
    UnifiedLLM,
)


# ---------------------------------------------------------------------------
# Message conversion helpers
# ---------------------------------------------------------------------------

_LANGCHAIN_ROLE_MAP: Dict[str, Role] = {
    "system": Role.SYSTEM,
    "human": Role.USER,
    "user": Role.USER,
    "ai": Role.ASSISTANT,
    "assistant": Role.ASSISTANT,
    "tool": Role.TOOL,
    "function": Role.FUNCTION,
}


def _to_switch_messages(messages: List[BaseMessage]) -> List[Message]:
    """Convert LangChain ``BaseMessage`` list to switch.py ``Message`` list."""
    result: List[Message] = []
    for msg in messages:
        role = _LANGCHAIN_ROLE_MAP.get(msg.type, Role.USER)

        # Content can be a string or a list of content blocks (multimodal).
        # For simplicity we pass the text representation; callers that need
        # vision should use ``UnifiedLLM.with_vision`` directly.
        if isinstance(msg.content, str):
            content: Any = msg.content
        elif isinstance(msg.content, list):
            # Flatten to text — multimodal blocks are preserved as best-effort.
            parts = []
            for block in msg.content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    elif block.get("type") == "image_url":
                        parts.append(f"[image: {block.get('image_url', {}).get('url', '')}]")
                else:
                    parts.append(str(block))
            content = " ".join(parts)
        else:
            content = str(msg.content)

        # Tool call IDs for ToolMessage / FunctionMessage
        tool_call_id: Optional[str] = None
        if isinstance(msg, ToolMessage):
            tool_call_id = msg.tool_call_id
        elif isinstance(msg, FunctionMessage):
            tool_call_id = None  # FunctionMessage carries name only

        name: Optional[str] = getattr(msg, "name", None)

        result.append(
            Message(
                role=role,
                content=content,
                name=name,
                tool_call_id=tool_call_id,
            )
        )
    return result


def _build_gen_info(resp: LLMResponse) -> Dict[str, Any]:
    """Extract generation metadata from a switch.py LLMResponse."""
    return {
        "model": resp.model,
        "provider": resp.provider.value,
        "finish_reason": resp.finish_reason,
        "cost_usd": resp.cost_usd,
        "latency_ms": resp.latency_ms,
        "request_id": resp.request_id,
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
            "cache_read_tokens": resp.usage.cache_read_tokens,
            "cache_write_tokens": resp.usage.cache_write_tokens,
        },
    }


# ---------------------------------------------------------------------------
# Main adapter
# ---------------------------------------------------------------------------

class SwitchChatModel(BaseChatModel):
    """LangChain ``BaseChatModel`` backed by ``switch.py``'s ``UnifiedLLM``.

    Acts as a **drop-in replacement** for ``ChatOpenAI``, ``ChatAnthropic``,
    ``ChatGoogleGenerativeAI``, etc. while adding:

    - Correct retry semantics (only retryable errors are retried)
    - Per-vendor model-tier fallback via ``VendorConfig``
    - Built-in cost and latency tracking on every generation
    - First-class OpenRouter support
    - Streaming passthrough

    Parameters
    ----------
    llm:
        A configured ``UnifiedLLM`` instance from switch.py.
    temperature:
        Override the ``default_config`` temperature per invocation.
        ``None`` uses the ``UnifiedLLM.default_config`` value.
    max_tokens:
        Override the ``default_config`` max_tokens per invocation.
    """

    # Pydantic v2 private attribute — not serialised, not validated.
    _llm: UnifiedLLM = PrivateAttr()

    # Optional per-call overrides (exposed as normal Pydantic fields so they
    # participate in the standard LangChain config / binding pattern).
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    response_format: Optional[str] = None  # "text" | "json"
    json_schema: Optional[Dict[str, Any]] = None
    json_schema_name: str = "response"

    def __init__(self, llm: UnifiedLLM, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._llm = llm

    # ------------------------------------------------------------------
    # Required overrides
    # ------------------------------------------------------------------

    @property
    def _llm_type(self) -> str:
        return "switch"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "primary_model": self._llm.primary_model,
            "fallback_models": self._llm.fallback_models,
        }

    def _build_config(self, stop: Optional[List[str]]) -> Optional[LLMConfig]:
        """Build an ``LLMConfig`` from per-call overrides."""
        has_override = any([
            self.temperature is not None,
            self.max_tokens is not None,
            stop,
            self.response_format,
            self.json_schema,
        ])
        if not has_override:
            return None  # use UnifiedLLM.default_config

        fmt: Optional[ResponseFormat] = None
        schema: Optional[StructuredOutput] = None
        if self.response_format == "json":
            fmt = ResponseFormat.JSON
        elif self.response_format == "json_schema" and self.json_schema:
            fmt = ResponseFormat.JSON_SCHEMA
            schema = StructuredOutput(schema=self.json_schema, name=self.json_schema_name)

        return LLMConfig(
            model=self._llm.primary_model,
            temperature=self.temperature if self.temperature is not None else self._llm.default_config.temperature,
            max_tokens=self.max_tokens if self.max_tokens is not None else self._llm.default_config.max_tokens,
            stop_sequences=stop or None,
            response_format=fmt,
            json_schema=schema,
        )

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        switch_messages = _to_switch_messages(messages)
        config = self._build_config(stop)
        resp = self._llm.chat(switch_messages, config=config)

        gen_info = _build_gen_info(resp)
        ai_msg = AIMessage(
            content=resp.content,
            additional_kwargs={
                "cost_usd": resp.cost_usd,
                "provider": resp.provider.value,
                "model": resp.model,
            },
        )
        return ChatResult(
            generations=[ChatGeneration(message=ai_msg, generation_info=gen_info)],
            llm_output=gen_info,
        )

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream tokens from the primary model (no retry/fallback during stream)."""
        switch_messages = _to_switch_messages(messages)
        config = self._build_config(stop)
        effective_config = config or self._llm.default_config
        for chunk_text in self._llm.stream(switch_messages, config=effective_config):
            chunk = ChatGenerationChunk(
                message=AIMessageChunk(content=chunk_text),
            )
            if run_manager:
                run_manager.on_llm_new_token(chunk_text, chunk=chunk)
            yield chunk

    # ------------------------------------------------------------------
    # Convenience bind methods (mirrors LangChain's own ChatOpenAI API)
    # ------------------------------------------------------------------

    def with_structured_output(
        self,
        schema: Dict[str, Any],
        schema_name: str = "response",
        *,
        method: str = "json_schema",
    ) -> "SwitchChatModel":
        """Return a copy of this model configured to emit structured JSON."""
        return self.__class__(
            llm=self._llm,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format="json_schema",
            json_schema=schema,
            json_schema_name=schema_name,
        )

    # ------------------------------------------------------------------
    # Expose metrics from the underlying UnifiedLLM
    # ------------------------------------------------------------------

    def get_metrics(self) -> Dict[str, Any]:
        """Return aggregate metrics (cost, latency percentiles, errors) from switch.py."""
        return self._llm.get_metrics()
