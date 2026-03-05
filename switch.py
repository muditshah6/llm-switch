"""
Unified LLM Client Library v2.0
================================

A single interface to interact with multiple LLM providers (OpenAI, Anthropic,
Google, OpenRouter, Mistral, Cohere, Groq, …) with automatic fallback, schema
transformation, and consistent response handling.

Features:
- Multi-provider support (OpenAI, Anthropic, Google, OpenRouter, Mistral, Cohere, Groq, …)
- Automatic fallback between providers and within a provider across model tiers
- Per-vendor retry configuration with model-level fallback (VendorConfig)
- Maximum vendor fallback limit (max_vendor_fallbacks)
- OpenRouter support: 200+ models via a single OpenAI-compatible endpoint
- Unified exception handling with proper error mapping
- Request tracking and observability (callbacks, metrics)
- Cost estimation
- Structured outputs support (JSON schemas)
- Vision/multimodal support
- Extended thinking support (Anthropic)
- Input validation

Quick start::

    from switch import UnifiedLLM, LLMConfig, VendorConfig

    # Simple usage – primary + flat fallback list
    llm = UnifiedLLM(
        primary="claude-sonnet-4-20250514",
        fallback=["gpt-4o", "gemini-1.5-pro"],
        api_keys={
            "anthropic": "your-key",
            "openai": "your-key",
            "google": "your-key",
        },
    )
    response = llm.chat("Hello!")
    print(response.content)

    # Advanced usage – per-vendor retry + model fallback
    llm = UnifiedLLM(
        primary="claude-sonnet-4-20250514",
        fallback=["gpt-4o", "openrouter/openai/gpt-4o"],
        api_keys={
            "anthropic": "your-key",
            "openai": "your-key",
            "openrouter": "your-openrouter-key",
        },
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
                models=["openrouter/anthropic/claude-3.5-sonnet", "openrouter/openai/gpt-4o"],
                retries_per_model=2,
            ),
        },
        max_vendor_fallbacks=2,   # try at most 2 additional vendors after primary fails
    )
    response = llm.chat("Hello!")
    print(f"Content : {response.content}")
    print(f"Provider: {response.provider.value}")
    print(f"Cost    : ${response.cost_usd:.6f}")
"""

from __future__ import annotations
import os
import json
import time
import uuid
import base64
import random
import logging
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import (
    Any, Dict, List, Optional, Union, Callable,
    TypeVar, Literal, Iterator, Protocol, Tuple, Type
)

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ============================================================================
# CUSTOM EXCEPTIONS
# ============================================================================

class UnifiedLLMError(Exception):
    """Base exception for all UnifiedLLM errors."""

    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        request_id: Optional[str] = None,
        original_error: Optional[Exception] = None,
        status_code: Optional[int] = None
    ):
        self.message = message
        self.provider = provider
        self.model = model
        self.request_id = request_id
        self.original_error = original_error
        self.status_code = status_code
        self.timestamp = datetime.now(timezone.utc).isoformat()
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        parts = [self.message]
        if self.provider:
            parts.append(f"provider={self.provider}")
        if self.model:
            parts.append(f"model={self.model}")
        if self.request_id:
            parts.append(f"request_id={self.request_id}")
        if self.status_code:
            parts.append(f"status={self.status_code}")
        return " | ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for logging/serialization."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "provider": self.provider,
            "model": self.model,
            "request_id": self.request_id,
            "status_code": self.status_code,
            "timestamp": self.timestamp,
            "original_error": str(self.original_error) if self.original_error else None,
        }


class AuthenticationError(UnifiedLLMError):
    """Raised when API authentication fails."""
    pass


class RateLimitError(UnifiedLLMError):
    """Raised when rate limit is exceeded."""

    def __init__(self, *args, retry_after: Optional[float] = None, **kwargs):
        self.retry_after = retry_after
        super().__init__(*args, **kwargs)


class InvalidRequestError(UnifiedLLMError):
    """Raised when the request is invalid (bad parameters, etc.)."""
    pass


class ContentFilterError(UnifiedLLMError):
    """Raised when content is blocked by safety filters."""
    pass


class ModelNotFoundError(UnifiedLLMError):
    """Raised when the specified model doesn't exist."""
    pass


class ContextLengthExceededError(UnifiedLLMError):
    """Raised when input exceeds model's context window."""
    pass


class ServiceUnavailableError(UnifiedLLMError):
    """Raised when the provider service is temporarily unavailable."""
    pass


class TimeoutError(UnifiedLLMError):
    """Raised when a request times out."""
    pass


class ProviderError(UnifiedLLMError):
    """Raised for general provider-specific errors."""
    pass


class ValidationError(UnifiedLLMError):
    """Raised when input validation fails."""
    pass


class AllProvidersFailedError(UnifiedLLMError):
    """Raised when all providers (primary + fallbacks) have failed."""

    def __init__(self, errors: List[UnifiedLLMError], **kwargs):
        self.errors = errors
        message = f"All {len(errors)} provider(s) failed"
        super().__init__(message, **kwargs)

    def to_dict(self) -> Dict[str, Any]:
        result = super().to_dict()
        result["all_errors"] = [e.to_dict() for e in self.errors]
        return result


# Retryable exception types
RETRYABLE_EXCEPTIONS: Tuple[Type[UnifiedLLMError], ...] = (
    RateLimitError,
    ServiceUnavailableError,
    TimeoutError,
)


# ============================================================================
# ERROR MAPPING FUNCTIONS
# ============================================================================

def _map_openai_error(error: Exception, model: str, request_id: str) -> UnifiedLLMError:
    """Map OpenAI errors to unified exceptions."""
    error_name = type(error).__name__
    error_msg = str(error)
    status_code = getattr(error, 'status_code', None)

    if "AuthenticationError" in error_name or "invalid_api_key" in error_msg.lower():
        return AuthenticationError(error_msg, "openai", model, request_id, error, status_code)
    elif "RateLimitError" in error_name or "rate_limit" in error_msg.lower():
        retry_after = getattr(error, 'retry_after', None)
        return RateLimitError(error_msg, "openai", model, request_id, error, status_code, retry_after=retry_after)
    elif "InvalidRequestError" in error_name or "BadRequestError" in error_name:
        if "context_length" in error_msg.lower() or "maximum context" in error_msg.lower():
            return ContextLengthExceededError(error_msg, "openai", model, request_id, error, status_code)
        return InvalidRequestError(error_msg, "openai", model, request_id, error, status_code)
    elif "NotFoundError" in error_name:
        return ModelNotFoundError(error_msg, "openai", model, request_id, error, status_code)
    elif "APIConnectionError" in error_name or "ServiceUnavailableError" in error_name:
        return ServiceUnavailableError(error_msg, "openai", model, request_id, error, status_code)
    elif "Timeout" in error_name:
        return TimeoutError(error_msg, "openai", model, request_id, error, status_code)
    elif "content_filter" in error_msg.lower():
        return ContentFilterError(error_msg, "openai", model, request_id, error, status_code)
    else:
        return ProviderError(error_msg, "openai", model, request_id, error, status_code)


def _map_anthropic_error(error: Exception, model: str, request_id: str) -> UnifiedLLMError:
    """Map Anthropic errors to unified exceptions."""
    error_name = type(error).__name__
    error_msg = str(error)
    status_code = getattr(error, 'status_code', None)

    if "AuthenticationError" in error_name:
        return AuthenticationError(error_msg, "anthropic", model, request_id, error, status_code)
    elif "RateLimitError" in error_name:
        return RateLimitError(error_msg, "anthropic", model, request_id, error, status_code)
    elif "BadRequestError" in error_name or "InvalidRequestError" in error_name:
        if "context" in error_msg.lower() or "too long" in error_msg.lower():
            return ContextLengthExceededError(error_msg, "anthropic", model, request_id, error, status_code)
        return InvalidRequestError(error_msg, "anthropic", model, request_id, error, status_code)
    elif "NotFoundError" in error_name:
        return ModelNotFoundError(error_msg, "anthropic", model, request_id, error, status_code)
    elif "APIConnectionError" in error_name or "ServiceUnavailable" in error_name:
        return ServiceUnavailableError(error_msg, "anthropic", model, request_id, error, status_code)
    elif "529" in error_msg:
        return ServiceUnavailableError(error_msg, "anthropic", model, request_id, error, 529)
    else:
        return ProviderError(error_msg, "anthropic", model, request_id, error, status_code)


def _map_google_error(error: Exception, model: str, request_id: str) -> UnifiedLLMError:
    """Map Google/Gemini errors to unified exceptions."""
    error_name = type(error).__name__
    error_msg = str(error)

    if "InvalidArgument" in error_name or "400" in error_msg:
        return InvalidRequestError(error_msg, "google", model, request_id, error, 400)
    elif "PermissionDenied" in error_name or "403" in error_msg:
        return AuthenticationError(error_msg, "google", model, request_id, error, 403)
    elif "ResourceExhausted" in error_name or "429" in error_msg:
        return RateLimitError(error_msg, "google", model, request_id, error, 429)
    elif "NotFound" in error_name or "404" in error_msg:
        return ModelNotFoundError(error_msg, "google", model, request_id, error, 404)
    elif "Unavailable" in error_name or "503" in error_msg:
        return ServiceUnavailableError(error_msg, "google", model, request_id, error, 503)
    elif "DeadlineExceeded" in error_name:
        return TimeoutError(error_msg, "google", model, request_id, error)
    elif "blocked" in error_msg.lower() or "safety" in error_msg.lower():
        return ContentFilterError(error_msg, "google", model, request_id, error)
    else:
        return ProviderError(error_msg, "google", model, request_id, error)


def _map_provider_error(
    error: Exception,
    provider: str,
    model: str,
    request_id: str
) -> UnifiedLLMError:
    """Map any provider error to a unified exception."""
    if isinstance(error, UnifiedLLMError):
        return error

    mappers = {
        "openai": _map_openai_error,
        "anthropic": _map_anthropic_error,
        "google": _map_google_error,
    }

    mapper = mappers.get(provider)
    if mapper:
        return mapper(error, model, request_id)

    return ProviderError(str(error), provider, model, request_id, error)


# ============================================================================
# ENUMS AND CONSTANTS
# ============================================================================

class Provider(Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    MISTRAL = "mistral"
    COHERE = "cohere"
    GROQ = "groq"
    OLLAMA = "ollama"
    AZURE_OPENAI = "azure_openai"
    TOGETHER = "together"
    FIREWORKS = "fireworks"
    OPENROUTER = "openrouter"


class Role(Enum):
    """Message roles."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    FUNCTION = "function"


class ContentType(Enum):
    """Content types for multimodal messages."""
    TEXT = "text"
    IMAGE_URL = "image_url"
    IMAGE_BASE64 = "image_base64"


class ResponseFormat(Enum):
    """Response format options."""
    TEXT = "text"
    JSON = "json"
    JSON_SCHEMA = "json_schema"


# Model to provider mapping
MODEL_PROVIDER_MAP: Dict[str, Provider] = {
    # OpenAI models
    "gpt-4": Provider.OPENAI,
    "gpt-4-turbo": Provider.OPENAI,
    "gpt-4o": Provider.OPENAI,
    "gpt-4o-mini": Provider.OPENAI,
    "gpt-4.1": Provider.OPENAI,
    "gpt-4.1-mini": Provider.OPENAI,
    "gpt-3.5-turbo": Provider.OPENAI,
    "o1": Provider.OPENAI,
    "o1-mini": Provider.OPENAI,
    "o1-preview": Provider.OPENAI,
    "o3-mini": Provider.OPENAI,

    # Anthropic models
    "claude-3-opus-20240229": Provider.ANTHROPIC,
    "claude-3-sonnet-20240229": Provider.ANTHROPIC,
    "claude-3-haiku-20240307": Provider.ANTHROPIC,
    "claude-sonnet-4-20250514": Provider.ANTHROPIC,
    "claude-opus-4-5-20251101": Provider.ANTHROPIC,
    "claude-3-5-sonnet-20241022": Provider.ANTHROPIC,
    "claude-3-5-haiku-20241022": Provider.ANTHROPIC,

    # Google models
    "gemini-pro": Provider.GOOGLE,
    "gemini-1.5-pro": Provider.GOOGLE,
    "gemini-1.5-flash": Provider.GOOGLE,
    "gemini-2.0-flash": Provider.GOOGLE,
    "gemini-2.0-flash-exp": Provider.GOOGLE,
    "gemini-2.5-pro": Provider.GOOGLE,
    "gemini-2.5-flash": Provider.GOOGLE,

    # Mistral models
    "mistral-large": Provider.MISTRAL,
    "mistral-medium": Provider.MISTRAL,
    "mistral-small": Provider.MISTRAL,
    "mixtral-8x7b": Provider.MISTRAL,
    "codestral": Provider.MISTRAL,

    # Cohere models
    "command-r": Provider.COHERE,
    "command-r-plus": Provider.COHERE,
    "command": Provider.COHERE,

    # Groq models
    "llama-3.1-70b-versatile": Provider.GROQ,
    "llama-3.1-8b-instant": Provider.GROQ,
    "llama-3.3-70b-versatile": Provider.GROQ,
    "mixtral-8x7b-32768": Provider.GROQ,

    # Together AI
    "meta-llama/Llama-3-70b-chat-hf": Provider.TOGETHER,
    "mistralai/Mixtral-8x7B-Instruct-v0.1": Provider.TOGETHER,
}

# Cost per 1M tokens (input, output) - approximate pricing
MODEL_COSTS: Dict[str, Tuple[float, float]] = {
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-4": (30.00, 60.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    "o1": (15.00, 60.00),
    "o1-mini": (3.00, 12.00),
    "o3-mini": (1.10, 4.40),
    # Anthropic
    "claude-opus-4-5-20251101": (15.00, 75.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "claude-3-opus-20240229": (15.00, 75.00),
    "claude-3-sonnet-20240229": (3.00, 15.00),
    "claude-3-haiku-20240307": (0.25, 1.25),
    # Google
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    # Mistral
    "mistral-large": (2.00, 6.00),
    "mistral-small": (0.20, 0.60),
}


# ============================================================================
# OBSERVABILITY - REQUEST CONTEXT & CALLBACKS
# ============================================================================

@dataclass
class RequestContext:
    """Context for tracking a single request through the system."""
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    start_time: float = field(default_factory=time.time)
    model: Optional[str] = None
    provider: Optional[str] = None
    attempt: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        return (time.time() - self.start_time) * 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "start_time": datetime.fromtimestamp(self.start_time, timezone.utc).isoformat(),
            "elapsed_ms": self.elapsed_ms,
            "model": self.model,
            "provider": self.provider,
            "attempt": self.attempt,
            "metadata": self.metadata
        }


class LLMCallbacks(Protocol):
    """Protocol for observability callbacks."""

    def on_request_start(self, ctx: RequestContext, messages: List["Message"], config: "LLMConfig") -> None: ...
    def on_request_end(self, ctx: RequestContext, response: "LLMResponse") -> None: ...
    def on_error(self, ctx: RequestContext, error: UnifiedLLMError) -> None: ...
    def on_retry(self, ctx: RequestContext, error: UnifiedLLMError, delay: float) -> None: ...
    def on_fallback(self, ctx: RequestContext, from_model: str, to_model: str, error: UnifiedLLMError) -> None: ...


class DefaultCallbacks:
    """Default callback implementation with logging."""

    def on_request_start(self, ctx: RequestContext, messages: List["Message"], config: "LLMConfig") -> None:
        logger.info(f"[{ctx.request_id[:8]}] Request started: model={config.model}")

    def on_request_end(self, ctx: RequestContext, response: "LLMResponse") -> None:
        logger.info(
            f"[{ctx.request_id[:8]}] Completed in {ctx.elapsed_ms:.0f}ms | "
            f"tokens={response.usage.total_tokens} | cost=${response.cost_usd:.6f}"
        )

    def on_error(self, ctx: RequestContext, error: UnifiedLLMError) -> None:
        logger.error(f"[{ctx.request_id[:8]}] Error: {type(error).__name__}: {error.message}")

    def on_retry(self, ctx: RequestContext, error: UnifiedLLMError, delay: float) -> None:
        logger.warning(f"[{ctx.request_id[:8]}] Retrying in {delay:.1f}s after {type(error).__name__}")

    def on_fallback(self, ctx: RequestContext, from_model: str, to_model: str, error: UnifiedLLMError) -> None:
        logger.info(f"[{ctx.request_id[:8]}] Falling back: {from_model} -> {to_model}")


class MetricsCollector:
    """Collects metrics for monitoring."""

    def __init__(self):
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.latencies_ms: List[float] = []
        self.errors_by_type: Dict[str, int] = {}
        self.requests_by_model: Dict[str, int] = {}

    def record_success(self, response: "LLMResponse", latency_ms: float):
        self.total_requests += 1
        self.successful_requests += 1
        self.total_tokens += response.usage.total_tokens
        self.total_cost_usd += response.cost_usd
        self.latencies_ms.append(latency_ms)
        self.requests_by_model[response.model] = self.requests_by_model.get(response.model, 0) + 1

    def record_error(self, error: UnifiedLLMError):
        self.total_requests += 1
        self.failed_requests += 1
        error_type = type(error).__name__
        self.errors_by_type[error_type] = self.errors_by_type.get(error_type, 0) + 1

    def get_stats(self) -> Dict[str, Any]:
        avg_latency = sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0
        sorted_latencies = sorted(self.latencies_ms) if self.latencies_ms else [0]
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "success_rate": self.successful_requests / self.total_requests if self.total_requests > 0 else 0,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "avg_latency_ms": avg_latency,
            "p50_latency_ms": sorted_latencies[len(sorted_latencies) // 2],
            "p99_latency_ms": sorted_latencies[min(int(len(sorted_latencies) * 0.99), len(sorted_latencies) - 1)],
            "errors_by_type": self.errors_by_type,
            "requests_by_model": self.requests_by_model
        }


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class ImageContent:
    """Image content for multimodal messages."""
    source: str
    media_type: Optional[str] = None
    detail: Literal["auto", "low", "high"] = "auto"

    @classmethod
    def from_url(cls, url: str, detail: Literal["auto", "low", "high"] = "auto") -> "ImageContent":
        return cls(source=url, detail=detail)

    @classmethod
    def from_base64(cls, data: str, media_type: str, detail: Literal["auto", "low", "high"] = "auto") -> "ImageContent":
        return cls(source=data, media_type=media_type, detail=detail)

    @classmethod
    def from_file(cls, path: Union[str, Path], detail: Literal["auto", "low", "high"] = "auto") -> "ImageContent":
        path = Path(path)
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        suffix_to_mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}
        media_type = suffix_to_mime.get(path.suffix.lower(), "image/png")
        return cls(source=data, media_type=media_type, detail=detail)

    @property
    def is_url(self) -> bool:
        return self.source.startswith(("http://", "https://"))


@dataclass
class ContentBlock:
    """A block of content in a message (text or image)."""
    type: ContentType
    text: Optional[str] = None
    image: Optional[ImageContent] = None

    @classmethod
    def text_block(cls, text: str) -> "ContentBlock":
        return cls(type=ContentType.TEXT, text=text)

    @classmethod
    def image_block(cls, image: ImageContent) -> "ContentBlock":
        return cls(type=ContentType.IMAGE_URL if image.is_url else ContentType.IMAGE_BASE64, image=image)


@dataclass
class Message:
    """Unified message format supporting text and multimodal content."""
    role: Role
    content: Union[str, List[ContentBlock]]
    name: Optional[str] = None
    tool_calls: Optional[List[Dict]] = None
    tool_call_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"role": self.role.value}
        if isinstance(self.content, str):
            d["content"] = self.content
        else:
            d["content"] = [{"type": b.type.value, "text": b.text} if b.type == ContentType.TEXT else {"type": "image"} for b in self.content]
        if self.name:
            d["name"] = self.name
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        return d

    @property
    def text_content(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return " ".join(block.text for block in self.content if block.type == ContentType.TEXT and block.text)

    @property
    def has_images(self) -> bool:
        if isinstance(self.content, str):
            return False
        return any(block.type in (ContentType.IMAGE_URL, ContentType.IMAGE_BASE64) for block in self.content)


@dataclass
class ToolDefinition:
    """Unified tool/function definition."""
    name: str
    description: str
    parameters: Dict[str, Any]
    strict: bool = False

    def to_openai_format(self) -> Dict[str, Any]:
        result = {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}
        if self.strict:
            result["function"]["strict"] = True
        return result

    def to_anthropic_format(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}

    def to_google_format(self) -> Dict[str, Any]:
        return {"function_declarations": [{"name": self.name, "description": self.description, "parameters": self.parameters}]}


@dataclass
class StructuredOutput:
    """Configuration for structured JSON output."""
    schema: Dict[str, Any]
    name: str = "response"
    description: str = "Structured response"
    strict: bool = True


@dataclass
class ThinkingConfig:
    """Configuration for extended thinking (Anthropic)."""
    enabled: bool = False
    budget_tokens: int = 10000


@dataclass
class Usage:
    """Token usage information."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    thinking_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            thinking_tokens=self.thinking_tokens + other.thinking_tokens
        )


@dataclass
class ThinkingBlock:
    """Extended thinking content from the model."""
    thinking: str
    signature: Optional[str] = None


@dataclass
class LLMResponse:
    """Unified response format from any LLM."""
    content: str
    model: str
    provider: Provider
    usage: Usage
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    finish_reason: Optional[str] = None
    tool_calls: Optional[List[Dict]] = None
    raw_response: Optional[Any] = None
    latency_ms: Optional[float] = None
    thinking: Optional[ThinkingBlock] = None

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    @property
    def cost_usd(self) -> float:
        costs = MODEL_COSTS.get(self.model, (0, 0))
        input_cost = (self.usage.prompt_tokens / 1_000_000) * costs[0]
        output_cost = (self.usage.completion_tokens / 1_000_000) * costs[1]
        return input_cost + output_cost

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "model": self.model,
            "provider": self.provider.value,
            "request_id": self.request_id,
            "usage": {"prompt_tokens": self.usage.prompt_tokens, "completion_tokens": self.usage.completion_tokens, "total_tokens": self.usage.total_tokens},
            "finish_reason": self.finish_reason,
            "tool_calls": self.tool_calls,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "thinking": self.thinking.thinking if self.thinking else None
        }


@dataclass
class LLMConfig:
    """Configuration for an LLM model."""
    model: str
    temperature: float = 0.1
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[List[str]] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    response_format: Optional[ResponseFormat] = None
    json_schema: Optional[StructuredOutput] = None
    thinking: Optional[ThinkingConfig] = None
    reasoning_effort: Optional[Literal["low", "medium", "high"]] = None
    timeout_seconds: Optional[float] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_retries: int = 3
    initial_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True


@dataclass
class VendorConfig:
    """Per-vendor retry and model fallback configuration.

    Allows fine-grained control over which models to try within a vendor
    and how many times to retry each model before moving to the next.

    Example::

        vendor_configs = {
            "anthropic": VendorConfig(
                models=["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
                retries_per_model=2,
            ),
            "openai": VendorConfig(
                models=["gpt-4o", "gpt-4o-mini"],
                retries_per_model=3,
            ),
            "openrouter": VendorConfig(
                models=["openrouter/anthropic/claude-3.5-sonnet", "openrouter/openai/gpt-4o"],
                retries_per_model=2,
            ),
        }
    """
    models: List[str]
    retries_per_model: int = 2
    initial_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True


# ============================================================================
# INPUT VALIDATION
# ============================================================================

class InputValidator:
    """Validates inputs before sending to providers."""

    MAX_MESSAGE_LENGTH = 1_000_000
    MAX_MESSAGES = 1000

    @classmethod
    def validate_messages(cls, messages: List[Message]) -> None:
        if not messages:
            raise ValidationError("Messages list cannot be empty")
        if len(messages) > cls.MAX_MESSAGES:
            raise ValidationError(f"Too many messages: {len(messages)} > {cls.MAX_MESSAGES}")
        for i, msg in enumerate(messages):
            if not msg.content and not msg.tool_calls:
                raise ValidationError(f"Message {i} has no content")
            text = msg.text_content if isinstance(msg.content, list) else msg.content
            if len(text) > cls.MAX_MESSAGE_LENGTH:
                raise ValidationError(f"Message {i} exceeds max length")

    @classmethod
    def validate_config(cls, config: LLMConfig) -> None:
        if config.temperature is not None and not 0 <= config.temperature <= 2:
            raise ValidationError(f"Temperature must be between 0 and 2, got {config.temperature}")
        if config.top_p is not None and not 0 <= config.top_p <= 1:
            raise ValidationError(f"top_p must be between 0 and 1, got {config.top_p}")
        if config.max_tokens is not None and config.max_tokens <= 0:
            raise ValidationError(f"max_tokens must be positive, got {config.max_tokens}")

    @classmethod
    def validate_tools(cls, tools: Optional[List[ToolDefinition]]) -> None:
        if not tools:
            return
        names = set()
        for tool in tools:
            if not tool.name:
                raise ValidationError("Tool name cannot be empty")
            if tool.name in names:
                raise ValidationError(f"Duplicate tool name: {tool.name}")
            names.add(tool.name)
            if not tool.description:
                raise ValidationError(f"Tool '{tool.name}' missing description")


# ============================================================================
# SCHEMA TRANSFORMERS
# ============================================================================

class SchemaTransformer:
    """Transforms messages and tools between different provider schemas."""

    @staticmethod
    def messages_to_openai(messages: List[Message]) -> List[Dict]:
        result = []
        for msg in messages:
            if isinstance(msg.content, str):
                d: Dict[str, Any] = {"role": msg.role.value, "content": msg.content}
            else:
                content_parts = []
                for block in msg.content:
                    if block.type == ContentType.TEXT:
                        content_parts.append({"type": "text", "text": block.text})
                    elif block.type in (ContentType.IMAGE_URL, ContentType.IMAGE_BASE64) and block.image:
                        if block.image.is_url:
                            content_parts.append({"type": "image_url", "image_url": {"url": block.image.source, "detail": block.image.detail}})
                        else:
                            content_parts.append({"type": "image_url", "image_url": {"url": f"data:{block.image.media_type};base64,{block.image.source}", "detail": block.image.detail}})
                d = {"role": msg.role.value, "content": content_parts}
            if msg.name:
                d["name"] = msg.name
            if msg.tool_calls:
                d["tool_calls"] = msg.tool_calls
            if msg.tool_call_id:
                d["tool_call_id"] = msg.tool_call_id
            result.append(d)
        return result

    @staticmethod
    def messages_to_anthropic(messages: List[Message], system_prompt: Optional[str] = None) -> Tuple[Optional[str], List[Dict]]:
        anthropic_messages = []
        extracted_system = system_prompt
        for msg in messages:
            if msg.role == Role.SYSTEM:
                extracted_system = msg.text_content
            elif msg.role == Role.TOOL:
                anthropic_messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": msg.tool_call_id, "content": msg.text_content}]})
            else:
                if isinstance(msg.content, str):
                    content: Any = msg.content
                else:
                    content = []
                    for block in msg.content:
                        if block.type == ContentType.TEXT:
                            content.append({"type": "text", "text": block.text})
                        elif block.type in (ContentType.IMAGE_URL, ContentType.IMAGE_BASE64) and block.image:
                            if block.image.is_url:
                                content.append({"type": "image", "source": {"type": "url", "url": block.image.source}})
                            else:
                                content.append({"type": "image", "source": {"type": "base64", "media_type": block.image.media_type, "data": block.image.source}})
                if msg.tool_calls:
                    if isinstance(content, str):
                        content = [{"type": "text", "text": content}] if content else []
                    for tc in msg.tool_calls:
                        try:
                            args = json.loads(tc.get("function", {}).get("arguments", "{}"))
                        except json.JSONDecodeError:
                            args = {}
                        content.append({"type": "tool_use", "id": tc.get("id"), "name": tc.get("function", {}).get("name"), "input": args})
                anthropic_messages.append({"role": msg.role.value, "content": content})
        return extracted_system, anthropic_messages

    @staticmethod
    def messages_to_google(messages: List[Message]) -> Tuple[Optional[str], List[Dict]]:
        system_instruction = None
        contents = []
        for msg in messages:
            if msg.role == Role.SYSTEM:
                system_instruction = msg.text_content
            elif msg.role == Role.USER:
                if isinstance(msg.content, str):
                    contents.append({"role": "user", "parts": [{"text": msg.content}]})
                else:
                    parts = []
                    for block in msg.content:
                        if block.type == ContentType.TEXT:
                            parts.append({"text": block.text})
                        elif block.type in (ContentType.IMAGE_URL, ContentType.IMAGE_BASE64) and block.image:
                            if block.image.is_url:
                                parts.append({"file_data": {"file_uri": block.image.source, "mime_type": block.image.media_type or "image/jpeg"}})
                            else:
                                parts.append({"inline_data": {"mime_type": block.image.media_type, "data": block.image.source}})
                    contents.append({"role": "user", "parts": parts})
            elif msg.role == Role.ASSISTANT:
                contents.append({"role": "model", "parts": [{"text": msg.text_content}]})
            elif msg.role == Role.TOOL:
                contents.append({"role": "function", "parts": [{"function_response": {"name": msg.name, "response": {"result": msg.text_content}}}]})
        return system_instruction, contents

    @staticmethod
    def response_from_openai(response: Any, latency_ms: float, request_id: str) -> LLMResponse:
        choice = response.choices[0]
        message = choice.message
        tool_calls = None
        if hasattr(message, 'tool_calls') and message.tool_calls:
            tool_calls = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in message.tool_calls]
        cache_tokens = 0
        if hasattr(response.usage, 'prompt_tokens_details') and response.usage.prompt_tokens_details:
            cache_tokens = getattr(response.usage.prompt_tokens_details, 'cached_tokens', 0)
        return LLMResponse(
            content=message.content or "",
            model=response.model,
            provider=Provider.OPENAI,
            request_id=request_id,
            usage=Usage(prompt_tokens=response.usage.prompt_tokens, completion_tokens=response.usage.completion_tokens, total_tokens=response.usage.total_tokens, cache_read_tokens=cache_tokens),
            finish_reason=choice.finish_reason,
            tool_calls=tool_calls,
            raw_response=response,
            latency_ms=latency_ms
        )

    @staticmethod
    def response_from_anthropic(response: Any, latency_ms: float, request_id: str) -> LLMResponse:
        content_parts = []
        tool_calls = []
        thinking_block = None
        for block in response.content:
            if block.type == "text":
                content_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append({"id": block.id, "type": "function", "function": {"name": block.name, "arguments": json.dumps(block.input)}})
            elif block.type == "thinking":
                thinking_block = ThinkingBlock(thinking=block.thinking, signature=getattr(block, 'signature', None))
        usage = Usage(
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            cache_read_tokens=getattr(response.usage, 'cache_read_input_tokens', 0),
            cache_write_tokens=getattr(response.usage, 'cache_creation_input_tokens', 0)
        )
        return LLMResponse(content="\n".join(content_parts), model=response.model, provider=Provider.ANTHROPIC, request_id=request_id, usage=usage, finish_reason=response.stop_reason, tool_calls=tool_calls if tool_calls else None, raw_response=response, latency_ms=latency_ms, thinking=thinking_block)

    @staticmethod
    def response_from_google(response: Any, model: str, latency_ms: float, request_id: str) -> LLMResponse:
        candidate = response.candidates[0]
        content_parts = []
        tool_calls = []
        for part in candidate.content.parts:
            if hasattr(part, 'text'):
                content_parts.append(part.text)
            elif hasattr(part, 'function_call'):
                tool_calls.append({"id": f"call_{len(tool_calls)}", "type": "function", "function": {"name": part.function_call.name, "arguments": json.dumps(dict(part.function_call.args))}})
        usage = Usage()
        if hasattr(response, 'usage_metadata'):
            usage = Usage(prompt_tokens=getattr(response.usage_metadata, 'prompt_token_count', 0), completion_tokens=getattr(response.usage_metadata, 'candidates_token_count', 0), total_tokens=getattr(response.usage_metadata, 'total_token_count', 0))
        return LLMResponse(content="\n".join(content_parts), model=model, provider=Provider.GOOGLE, request_id=request_id, usage=usage, finish_reason=str(candidate.finish_reason), tool_calls=tool_calls if tool_calls else None, raw_response=response, latency_ms=latency_ms)


# ============================================================================
# PROVIDER CLIENTS
# ============================================================================

class BaseProviderClient(ABC):
    """Abstract base class for provider clients."""

    @abstractmethod
    def chat(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, request_id: Optional[str] = None, **kwargs) -> LLMResponse:
        pass

    @abstractmethod
    def stream(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, **kwargs) -> Iterator[str]:
        pass


class OpenAIClient(BaseProviderClient):
    """OpenAI API client."""

    def __init__(self, api_key: str, base_url: Optional[str] = None):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, request_id: Optional[str] = None, **kwargs) -> LLMResponse:
        start_time = time.time()
        request_id = request_id or str(uuid.uuid4())
        openai_messages = SchemaTransformer.messages_to_openai(messages)
        is_reasoning = config.model.startswith(("o1", "o3"))
        params: Dict[str, Any] = {"model": config.model, "messages": openai_messages}
        if not is_reasoning:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_completion_tokens" if is_reasoning else "max_tokens"] = config.max_tokens
        if config.top_p is not None and not is_reasoning:
            params["top_p"] = config.top_p
        if config.stop_sequences and not is_reasoning:
            params["stop"] = config.stop_sequences
        if config.presence_penalty is not None and not is_reasoning:
            params["presence_penalty"] = config.presence_penalty
        if config.frequency_penalty is not None and not is_reasoning:
            params["frequency_penalty"] = config.frequency_penalty
        if config.reasoning_effort and is_reasoning:
            params["reasoning_effort"] = config.reasoning_effort
        if config.response_format == ResponseFormat.JSON:
            params["response_format"] = {"type": "json_object"}
        elif config.response_format == ResponseFormat.JSON_SCHEMA and config.json_schema:
            params["response_format"] = {"type": "json_schema", "json_schema": {"name": config.json_schema.name, "description": config.json_schema.description, "schema": config.json_schema.schema, "strict": config.json_schema.strict}}
        if tools:
            params["tools"] = [t.to_openai_format() for t in tools]
        if config.timeout_seconds:
            params["timeout"] = config.timeout_seconds
        params.update(config.extra_params)
        params.update(kwargs)
        response = self.client.chat.completions.create(**params)
        return SchemaTransformer.response_from_openai(response, (time.time() - start_time) * 1000, request_id)

    def stream(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, **kwargs) -> Iterator[str]:
        openai_messages = SchemaTransformer.messages_to_openai(messages)
        is_reasoning = config.model.startswith(("o1", "o3"))
        params: Dict[str, Any] = {"model": config.model, "messages": openai_messages, "stream": True}
        if not is_reasoning:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_completion_tokens" if is_reasoning else "max_tokens"] = config.max_tokens
        params.update(config.extra_params)
        params.update(kwargs)
        stream = self.client.chat.completions.create(**params)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class AnthropicClient(BaseProviderClient):
    """Anthropic API client with extended thinking support."""

    def __init__(self, api_key: str):
        try:
            import anthropic
        except ImportError:
            raise ImportError("Please install anthropic: pip install anthropic")
        self.client = anthropic.Anthropic(api_key=api_key)

    def chat(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, request_id: Optional[str] = None, **kwargs) -> LLMResponse:
        start_time = time.time()
        request_id = request_id or str(uuid.uuid4())
        system, anthropic_messages = SchemaTransformer.messages_to_anthropic(messages)
        params: Dict[str, Any] = {"model": config.model, "messages": anthropic_messages, "max_tokens": config.max_tokens or 4096}
        if system:
            params["system"] = system
        if config.temperature is not None:
            params["temperature"] = config.temperature
        if config.top_p is not None:
            params["top_p"] = config.top_p
        if config.top_k is not None:
            params["top_k"] = config.top_k
        if config.stop_sequences:
            params["stop_sequences"] = config.stop_sequences
        if config.thinking and config.thinking.enabled:
            params["thinking"] = {"type": "enabled", "budget_tokens": config.thinking.budget_tokens}
            params["temperature"] = 1
        if tools:
            params["tools"] = [t.to_anthropic_format() for t in tools]
        params.update(config.extra_params)
        params.update(kwargs)
        response = self.client.messages.create(**params)
        return SchemaTransformer.response_from_anthropic(response, (time.time() - start_time) * 1000, request_id)

    def stream(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, **kwargs) -> Iterator[str]:
        system, anthropic_messages = SchemaTransformer.messages_to_anthropic(messages)
        params: Dict[str, Any] = {"model": config.model, "messages": anthropic_messages, "max_tokens": config.max_tokens or 4096}
        if system:
            params["system"] = system
        if config.temperature is not None:
            params["temperature"] = config.temperature
        params.update(config.extra_params)
        params.update(kwargs)
        with self.client.messages.stream(**params) as stream:
            for text in stream.text_stream:
                yield text


class GoogleClient(BaseProviderClient):
    """Google/Gemini API client."""

    def __init__(self, api_key: str):
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError("Please install google-generativeai: pip install google-generativeai")
        genai.configure(api_key=api_key)
        self.genai = genai

    def chat(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, request_id: Optional[str] = None, **kwargs) -> LLMResponse:
        start_time = time.time()
        request_id = request_id or str(uuid.uuid4())
        system_instruction, contents = SchemaTransformer.messages_to_google(messages)
        generation_config: Dict[str, Any] = {"temperature": config.temperature}
        if config.max_tokens:
            generation_config["max_output_tokens"] = config.max_tokens
        if config.top_p is not None:
            generation_config["top_p"] = config.top_p
        if config.top_k is not None:
            generation_config["top_k"] = config.top_k
        if config.stop_sequences:
            generation_config["stop_sequences"] = config.stop_sequences
        if config.response_format == ResponseFormat.JSON:
            generation_config["response_mime_type"] = "application/json"
        elif config.response_format == ResponseFormat.JSON_SCHEMA and config.json_schema:
            generation_config["response_mime_type"] = "application/json"
            generation_config["response_schema"] = config.json_schema.schema
        model_params: Dict[str, Any] = {"model_name": config.model}
        if system_instruction:
            model_params["system_instruction"] = system_instruction
        model = self.genai.GenerativeModel(**model_params)
        tool_config = None
        if tools:
            function_declarations = [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools]
            tool_config = [self.genai.protos.Tool(function_declarations=[self.genai.protos.FunctionDeclaration(**fd) for fd in function_declarations])]
        response = model.generate_content(contents, generation_config=generation_config, tools=tool_config, **kwargs)
        return SchemaTransformer.response_from_google(response, config.model, (time.time() - start_time) * 1000, request_id)

    def stream(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, **kwargs) -> Iterator[str]:
        system_instruction, contents = SchemaTransformer.messages_to_google(messages)
        generation_config: Dict[str, Any] = {"temperature": config.temperature}
        if config.max_tokens:
            generation_config["max_output_tokens"] = config.max_tokens
        model_params: Dict[str, Any] = {"model_name": config.model}
        if system_instruction:
            model_params["system_instruction"] = system_instruction
        model = self.genai.GenerativeModel(**model_params)
        response = model.generate_content(contents, generation_config=generation_config, stream=True, **kwargs)
        for chunk in response:
            if chunk.text:
                yield chunk.text


class MistralClient(BaseProviderClient):
    """Mistral API client."""

    def __init__(self, api_key: str):
        try:
            from mistralai import Mistral
        except ImportError:
            raise ImportError("Please install mistralai: pip install mistralai")
        self.client = Mistral(api_key=api_key)

    def chat(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, request_id: Optional[str] = None, **kwargs) -> LLMResponse:
        start_time = time.time()
        request_id = request_id or str(uuid.uuid4())
        mistral_messages = SchemaTransformer.messages_to_openai(messages)
        params: Dict[str, Any] = {"model": config.model, "messages": mistral_messages}
        if config.temperature is not None:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_tokens"] = config.max_tokens
        if config.top_p is not None:
            params["top_p"] = config.top_p
        if config.response_format == ResponseFormat.JSON:
            params["response_format"] = {"type": "json_object"}
        if tools:
            params["tools"] = [t.to_openai_format() for t in tools]
        params.update(config.extra_params)
        params.update(kwargs)
        response = self.client.chat.complete(**params)
        choice = response.choices[0]
        return LLMResponse(content=choice.message.content or "", model=response.model, provider=Provider.MISTRAL, request_id=request_id, usage=Usage(prompt_tokens=response.usage.prompt_tokens, completion_tokens=response.usage.completion_tokens, total_tokens=response.usage.total_tokens), finish_reason=choice.finish_reason, raw_response=response, latency_ms=(time.time() - start_time) * 1000)

    def stream(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, **kwargs) -> Iterator[str]:
        mistral_messages = SchemaTransformer.messages_to_openai(messages)
        params: Dict[str, Any] = {"model": config.model, "messages": mistral_messages}
        if config.temperature is not None:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_tokens"] = config.max_tokens
        params.update(config.extra_params)
        params.update(kwargs)
        stream = self.client.chat.stream(**params)
        for event in stream:
            if event.data.choices[0].delta.content:
                yield event.data.choices[0].delta.content


class CohereClient(BaseProviderClient):
    """Cohere API client."""

    def __init__(self, api_key: str):
        try:
            import cohere
        except ImportError:
            raise ImportError("Please install cohere: pip install cohere")
        self.client = cohere.ClientV2(api_key=api_key)

    def chat(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, request_id: Optional[str] = None, **kwargs) -> LLMResponse:
        start_time = time.time()
        request_id = request_id or str(uuid.uuid4())
        cohere_messages = [{"role": "system" if msg.role == Role.SYSTEM else "user" if msg.role == Role.USER else "assistant", "content": msg.text_content} for msg in messages if msg.role in (Role.SYSTEM, Role.USER, Role.ASSISTANT)]
        params: Dict[str, Any] = {"model": config.model, "messages": cohere_messages}
        if config.temperature is not None:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_tokens"] = config.max_tokens
        if config.top_p is not None:
            params["p"] = config.top_p
        if config.top_k is not None:
            params["k"] = config.top_k
        if tools:
            params["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}} for t in tools]
        params.update(config.extra_params)
        params.update(kwargs)
        response = self.client.chat(**params)
        content = response.message.content[0].text if response.message and response.message.content else ""
        return LLMResponse(content=content, model=config.model, provider=Provider.COHERE, request_id=request_id, usage=Usage(prompt_tokens=getattr(response.usage, 'billed_units', {}).get('input_tokens', 0) if hasattr(response, 'usage') else 0, completion_tokens=getattr(response.usage, 'billed_units', {}).get('output_tokens', 0) if hasattr(response, 'usage') else 0), finish_reason=getattr(response, 'finish_reason', None), raw_response=response, latency_ms=(time.time() - start_time) * 1000)

    def stream(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, **kwargs) -> Iterator[str]:
        cohere_messages = [{"role": "system" if msg.role == Role.SYSTEM else "user" if msg.role == Role.USER else "assistant", "content": msg.text_content} for msg in messages if msg.role in (Role.SYSTEM, Role.USER, Role.ASSISTANT)]
        params: Dict[str, Any] = {"model": config.model, "messages": cohere_messages}
        if config.temperature is not None:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_tokens"] = config.max_tokens
        params.update(config.extra_params)
        params.update(kwargs)
        for event in self.client.chat_stream(**params):
            if hasattr(event, 'text'):
                yield event.text


class GroqClient(BaseProviderClient):
    """Groq API client."""

    def __init__(self, api_key: str):
        try:
            from groq import Groq
        except ImportError:
            raise ImportError("Please install groq: pip install groq")
        self.client = Groq(api_key=api_key)

    def chat(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, request_id: Optional[str] = None, **kwargs) -> LLMResponse:
        start_time = time.time()
        request_id = request_id or str(uuid.uuid4())
        groq_messages = SchemaTransformer.messages_to_openai(messages)
        params: Dict[str, Any] = {"model": config.model, "messages": groq_messages}
        if config.temperature is not None:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_tokens"] = config.max_tokens
        if config.top_p is not None:
            params["top_p"] = config.top_p
        if config.stop_sequences:
            params["stop"] = config.stop_sequences
        if config.response_format == ResponseFormat.JSON:
            params["response_format"] = {"type": "json_object"}
        if tools:
            params["tools"] = [t.to_openai_format() for t in tools]
        params.update(config.extra_params)
        params.update(kwargs)
        response = self.client.chat.completions.create(**params)
        result = SchemaTransformer.response_from_openai(response, (time.time() - start_time) * 1000, request_id)
        result.provider = Provider.GROQ
        return result

    def stream(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, **kwargs) -> Iterator[str]:
        groq_messages = SchemaTransformer.messages_to_openai(messages)
        params: Dict[str, Any] = {"model": config.model, "messages": groq_messages, "stream": True}
        if config.temperature is not None:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_tokens"] = config.max_tokens
        params.update(config.extra_params)
        params.update(kwargs)
        stream = self.client.chat.completions.create(**params)
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class OpenRouterClient(BaseProviderClient):
    """OpenRouter API client.

    Provides access to 200+ models from many vendors through a single
    OpenAI-compatible endpoint at https://openrouter.ai/api/v1.

    Model names use the format ``openrouter/<vendor>/<model>``, e.g.::

        openrouter/openai/gpt-4o
        openrouter/anthropic/claude-3.5-sonnet
        openrouter/google/gemini-pro-1.5

    The ``openrouter/`` prefix is stripped before the API call so OpenRouter
    receives the correct vendor-scoped model ID.
    """

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: str, site_url: Optional[str] = None, site_name: Optional[str] = None):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
        extra_headers: Dict[str, str] = {}
        if site_url:
            extra_headers["HTTP-Referer"] = site_url
        if site_name:
            extra_headers["X-Title"] = site_name
        self.client = OpenAI(api_key=api_key, base_url=self.BASE_URL, default_headers=extra_headers)

    def _strip_prefix(self, model: str) -> str:
        """Return the OpenRouter model ID by stripping the openrouter/ prefix."""
        if model.startswith("openrouter/"):
            return model[len("openrouter/"):]
        return model

    def chat(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, request_id: Optional[str] = None, **kwargs) -> LLMResponse:
        start_time = time.time()
        request_id = request_id or str(uuid.uuid4())
        actual_model = self._strip_prefix(config.model)
        openai_messages = SchemaTransformer.messages_to_openai(messages)
        params: Dict[str, Any] = {"model": actual_model, "messages": openai_messages}
        if config.temperature is not None:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_tokens"] = config.max_tokens
        if config.top_p is not None:
            params["top_p"] = config.top_p
        if config.stop_sequences:
            params["stop"] = config.stop_sequences
        if config.presence_penalty is not None:
            params["presence_penalty"] = config.presence_penalty
        if config.frequency_penalty is not None:
            params["frequency_penalty"] = config.frequency_penalty
        if config.response_format == ResponseFormat.JSON:
            params["response_format"] = {"type": "json_object"}
        elif config.response_format == ResponseFormat.JSON_SCHEMA and config.json_schema:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": config.json_schema.name,
                    "description": config.json_schema.description,
                    "schema": config.json_schema.schema,
                    "strict": config.json_schema.strict,
                },
            }
        if tools:
            params["tools"] = [t.to_openai_format() for t in tools]
        if config.timeout_seconds:
            params["timeout"] = config.timeout_seconds
        params.update(config.extra_params)
        params.update(kwargs)
        response = self.client.chat.completions.create(**params)
        result = SchemaTransformer.response_from_openai(response, (time.time() - start_time) * 1000, request_id)
        result.provider = Provider.OPENROUTER
        result.model = config.model  # preserve openrouter/-prefixed name
        return result

    def stream(self, messages: List[Message], config: LLMConfig, tools: Optional[List[ToolDefinition]] = None, **kwargs) -> Iterator[str]:
        actual_model = self._strip_prefix(config.model)
        openai_messages = SchemaTransformer.messages_to_openai(messages)
        params: Dict[str, Any] = {"model": actual_model, "messages": openai_messages, "stream": True}
        if config.temperature is not None:
            params["temperature"] = config.temperature
        if config.max_tokens:
            params["max_tokens"] = config.max_tokens
        params.update(config.extra_params)
        params.update(kwargs)
        stream = self.client.chat.completions.create(**params)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


# ============================================================================
# MAIN UNIFIED CLIENT
# ============================================================================

class UnifiedLLM:
    """
    Unified LLM client supporting multiple providers with automatic fallback.

    Features:
    - Multi-provider support with automatic fallback
    - Unified exception handling
    - Request tracking and observability
    - Cost estimation
    - Structured outputs
    - Vision/multimodal support
    - Extended thinking (Anthropic)
    """

    def __init__(
        self,
        primary: str,
        fallback: Optional[Union[str, List[str]]] = None,
        api_keys: Optional[Dict[str, str]] = None,
        retry_config: Optional[RetryConfig] = None,
        vendor_configs: Optional[Dict[str, "VendorConfig"]] = None,
        max_vendor_fallbacks: Optional[int] = None,
        default_config: Optional[LLMConfig] = None,
        callbacks: Optional[LLMCallbacks] = None,
        validate_inputs: bool = True,
    ):
        """
        Args:
            primary: Primary model to use (e.g. ``"claude-sonnet-4-20250514"``).
            fallback: Fallback model(s) tried in order when the primary fails.
            api_keys: Dict of ``{vendor: api_key}`` pairs.  Missing keys are
                read from environment variables automatically.
            retry_config: Global retry settings used when *vendor_configs* is
                not specified for a vendor.
            vendor_configs: Per-vendor retry + model-fallback configuration.
                Keys are vendor names (``"anthropic"``, ``"openai"``,
                ``"openrouter"``, …).  When present for a vendor, its
                ``models`` list and ``retries_per_model`` override the global
                ``retry_config`` for that vendor.  Example::

                    vendor_configs={
                        "anthropic": VendorConfig(
                            models=["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
                            retries_per_model=2,
                        ),
                        "openai": VendorConfig(
                            models=["gpt-4o", "gpt-4o-mini"],
                            retries_per_model=3,
                        ),
                    }

            max_vendor_fallbacks: Maximum number of *additional* vendors to try
                after the primary vendor fails.  ``None`` means try all
                configured fallback vendors.  Set to ``0`` to disable
                cross-vendor fallback entirely.
            default_config: Default :class:`LLMConfig` applied to all requests.
            callbacks: Observability hooks (logging, metrics, tracing, …).
            validate_inputs: Whether to validate messages and config before
                each request.
        """
        self.primary_model = primary
        self.fallback_models = [fallback] if isinstance(fallback, str) else fallback or []
        self.api_keys = api_keys or {}
        self._load_env_api_keys()
        self.retry_config = retry_config or RetryConfig()
        self.vendor_configs: Dict[str, VendorConfig] = vendor_configs or {}
        self.max_vendor_fallbacks = max_vendor_fallbacks
        self.default_config = default_config or LLMConfig(model=primary)
        self.callbacks = callbacks or DefaultCallbacks()
        self.validate_inputs = validate_inputs
        self._clients: Dict[Provider, BaseProviderClient] = {}
        self.metrics = MetricsCollector()

    def _load_env_api_keys(self):
        env_mappings = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "google": "GOOGLE_API_KEY",
            "mistral": "MISTRAL_API_KEY",
            "cohere": "COHERE_API_KEY",
            "groq": "GROQ_API_KEY",
            "together": "TOGETHER_API_KEY",
            "fireworks": "FIREWORKS_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }
        for provider, env_var in env_mappings.items():
            if provider not in self.api_keys and (key := os.getenv(env_var)):
                self.api_keys[provider] = key

    def _get_provider(self, model: str) -> Provider:
        # OpenRouter models are always prefixed with "openrouter/"
        if model.startswith("openrouter/"):
            return Provider.OPENROUTER
        if model in MODEL_PROVIDER_MAP:
            return MODEL_PROVIDER_MAP[model]
        model_lower = model.lower()
        if model_lower.startswith("gpt") or model_lower.startswith("o1") or model_lower.startswith("o3"):
            return Provider.OPENAI
        if model_lower.startswith("claude"):
            return Provider.ANTHROPIC
        if model_lower.startswith("gemini"):
            return Provider.GOOGLE
        if model_lower.startswith("mistral") or model_lower.startswith("mixtral") or model_lower.startswith("codestral"):
            return Provider.MISTRAL
        if model_lower.startswith("command"):
            return Provider.COHERE
        if model_lower.startswith("llama") or "groq" in model_lower:
            return Provider.GROQ
        raise ModelNotFoundError(f"Unknown model: {model}", model=model)

    def _get_client(self, provider: Provider) -> BaseProviderClient:
        if provider in self._clients:
            return self._clients[provider]
        provider_name = provider.value
        api_key = self.api_keys.get(provider_name)
        if not api_key:
            raise AuthenticationError(
                f"No API key for {provider_name}. "
                f"Set {provider_name.upper()}_API_KEY or pass api_keys dict.",
                provider=provider_name,
            )
        client_classes = {
            Provider.OPENAI: lambda: OpenAIClient(api_key),
            Provider.ANTHROPIC: lambda: AnthropicClient(api_key),
            Provider.GOOGLE: lambda: GoogleClient(api_key),
            Provider.MISTRAL: lambda: MistralClient(api_key),
            Provider.COHERE: lambda: CohereClient(api_key),
            Provider.GROQ: lambda: GroqClient(api_key),
            Provider.TOGETHER: lambda: OpenAIClient(api_key, base_url="https://api.together.xyz/v1"),
            Provider.FIREWORKS: lambda: OpenAIClient(api_key, base_url="https://api.fireworks.ai/inference/v1"),
            Provider.OPENROUTER: lambda: OpenRouterClient(
                api_key,
                site_url=self.api_keys.get("openrouter_site_url"),
                site_name=self.api_keys.get("openrouter_site_name"),
            ),
        }
        if provider not in client_classes:
            raise ProviderError(f"Unsupported provider: {provider}", provider=provider_name)
        self._clients[provider] = client_classes[provider]()
        return self._clients[provider]

    def _build_execution_plan(
        self, flat_models: List[str]
    ) -> List[Tuple[str, str, int, float, float, float, bool]]:
        """Build an ordered execution plan from the flat model list.

        Returns a list of tuples::

            (model, vendor_name, retries, initial_delay, max_delay, exp_base, jitter)

        When *vendor_configs* is empty the flat model list is used as-is with
        the global :attr:`retry_config`.  When *vendor_configs* is set, models
        are grouped by vendor; each vendor is expanded using the models list
        from its :class:`VendorConfig` (if provided) or the models that came
        from the caller's primary/fallback list.  *max_vendor_fallbacks*
        truncates the vendor list to ``1 + max_vendor_fallbacks`` entries.
        """
        if not self.vendor_configs:
            # Legacy / simple mode – flat list, uniform retry config.
            rc = self.retry_config
            plan: List[Tuple[str, str, int, float, float, float, bool]] = []
            for m in flat_models:
                try:
                    vendor_name = self._get_provider(m).value
                except ModelNotFoundError:
                    vendor_name = "unknown"
                plan.append((m, vendor_name, rc.max_retries, rc.initial_delay, rc.max_delay, rc.exponential_base, rc.jitter))
            return plan

        # Advanced mode – group by vendor, apply per-vendor config.
        vendor_order: List[str] = []
        vendor_default_models: Dict[str, List[str]] = {}
        for model in flat_models:
            try:
                vendor_name = self._get_provider(model).value
            except ModelNotFoundError:
                continue
            if vendor_name not in vendor_default_models:
                vendor_order.append(vendor_name)
                vendor_default_models[vendor_name] = []
            vendor_default_models[vendor_name].append(model)

        # Honour max_vendor_fallbacks: keep primary vendor + N fallback vendors.
        if self.max_vendor_fallbacks is not None:
            vendor_order = vendor_order[: 1 + self.max_vendor_fallbacks]

        plan = []
        for vendor_name in vendor_order:
            vc = self.vendor_configs.get(vendor_name)
            if vc:
                models_to_try = vc.models
                retries = vc.retries_per_model
                initial_delay = vc.initial_delay
                max_delay = vc.max_delay
                exp_base = vc.exponential_base
                jitter = vc.jitter
            else:
                models_to_try = vendor_default_models[vendor_name]
                rc = self.retry_config
                retries = rc.max_retries
                initial_delay = rc.initial_delay
                max_delay = rc.max_delay
                exp_base = rc.exponential_base
                jitter = rc.jitter
            for model in models_to_try:
                plan.append((model, vendor_name, retries, initial_delay, max_delay, exp_base, jitter))
        return plan

    def _execute_with_retry(self, func: Callable, models: List[str], ctx: RequestContext, **kwargs) -> LLMResponse:
        errors: List[UnifiedLLMError] = []
        plan = self._build_execution_plan(models)
        for plan_idx, (model, vendor_name, retries, initial_delay, max_delay, exp_base, jitter) in enumerate(plan):
            try:
                provider = self._get_provider(model)
            except ModelNotFoundError as e:
                unified = _map_provider_error(e, vendor_name, model, ctx.request_id)
                errors.append(unified)
                self.callbacks.on_error(ctx, unified)
                continue
            try:
                client = self._get_client(provider)
            except UnifiedLLMError as e:
                errors.append(e)
                self.callbacks.on_error(ctx, e)
                continue
            ctx.model = model
            ctx.provider = provider.value
            for attempt in range(retries):
                ctx.attempt = attempt + 1
                try:
                    response = func(client, model, ctx.request_id, **kwargs)
                    self.callbacks.on_request_end(ctx, response)
                    self.metrics.record_success(response, ctx.elapsed_ms)
                    return response
                except Exception as e:
                    unified_error = _map_provider_error(e, provider.value, model, ctx.request_id)
                    errors.append(unified_error)
                    self.callbacks.on_error(ctx, unified_error)
                    if not isinstance(unified_error, RETRYABLE_EXCEPTIONS):
                        break
                    if attempt < retries - 1:
                        delay = min(initial_delay * (exp_base ** attempt), max_delay)
                        if jitter:
                            delay *= (0.5 + random.random())
                        self.callbacks.on_retry(ctx, unified_error, delay)
                        time.sleep(delay)
            if plan_idx < len(plan) - 1:
                self.callbacks.on_fallback(ctx, model, plan[plan_idx + 1][0], errors[-1])
        final_error = AllProvidersFailedError(errors, request_id=ctx.request_id)
        self.metrics.record_error(final_error)
        raise final_error

    def chat(self, messages: Union[str, List[Message], List[Dict]], config: Optional[LLMConfig] = None, tools: Optional[List[ToolDefinition]] = None, system: Optional[str] = None, **kwargs) -> LLMResponse:
        ctx = RequestContext()
        normalized_messages = self._normalize_messages(messages, system)
        if self.validate_inputs:
            InputValidator.validate_messages(normalized_messages)
            InputValidator.validate_tools(tools)
        effective_config = config or self.default_config
        if self.validate_inputs:
            InputValidator.validate_config(effective_config)
        self.callbacks.on_request_start(ctx, normalized_messages, effective_config)
        models = [self.primary_model] + self.fallback_models

        def _do_chat(client: BaseProviderClient, model: str, request_id: str, **kw) -> LLMResponse:
            cfg = LLMConfig(model=model, temperature=effective_config.temperature, max_tokens=effective_config.max_tokens, top_p=effective_config.top_p, top_k=effective_config.top_k, stop_sequences=effective_config.stop_sequences, presence_penalty=effective_config.presence_penalty, frequency_penalty=effective_config.frequency_penalty, response_format=effective_config.response_format, json_schema=effective_config.json_schema, thinking=effective_config.thinking, reasoning_effort=effective_config.reasoning_effort, timeout_seconds=effective_config.timeout_seconds, extra_params=effective_config.extra_params)
            return client.chat(normalized_messages, cfg, tools, request_id, **kw)

        return self._execute_with_retry(_do_chat, models, ctx, **kwargs)

    def stream(self, messages: Union[str, List[Message], List[Dict]], config: Optional[LLMConfig] = None, system: Optional[str] = None, **kwargs) -> Iterator[str]:
        normalized_messages = self._normalize_messages(messages, system)
        effective_config = config or self.default_config
        provider = self._get_provider(self.primary_model)
        client = self._get_client(provider)
        cfg = LLMConfig(model=self.primary_model, temperature=effective_config.temperature, max_tokens=effective_config.max_tokens, top_p=effective_config.top_p, top_k=effective_config.top_k, stop_sequences=effective_config.stop_sequences, extra_params=effective_config.extra_params)
        yield from client.stream(normalized_messages, cfg, **kwargs)

    def _normalize_messages(self, messages: Union[str, List[Message], List[Dict]], system: Optional[str] = None) -> List[Message]:
        result = []
        if system:
            result.append(Message(role=Role.SYSTEM, content=system))
        if isinstance(messages, str):
            result.append(Message(role=Role.USER, content=messages))
            return result
        for msg in messages:
            if isinstance(msg, Message):
                result.append(msg)
            elif isinstance(msg, dict):
                role = Role(msg.get("role", "user"))
                content = msg.get("content", "")
                if isinstance(content, list):
                    blocks = []
                    for item in content:
                        if isinstance(item, dict):
                            if item.get("type") == "text":
                                blocks.append(ContentBlock.text_block(item.get("text", "")))
                            elif item.get("type") == "image_url":
                                img_data = item.get("image_url", {})
                                blocks.append(ContentBlock.image_block(ImageContent.from_url(img_data.get("url", ""), img_data.get("detail", "auto"))))
                        elif isinstance(item, str):
                            blocks.append(ContentBlock.text_block(item))
                    content = blocks
                result.append(Message(role=role, content=content, name=msg.get("name"), tool_calls=msg.get("tool_calls"), tool_call_id=msg.get("tool_call_id")))
        return result

    def complete(self, prompt: str, **kwargs) -> str:
        return self.chat(prompt, **kwargs).content

    def with_tools(self, tools: List[ToolDefinition], messages: Union[str, List[Message], List[Dict]], **kwargs) -> LLMResponse:
        return self.chat(messages, tools=tools, **kwargs)

    def with_vision(self, prompt: str, images: List[Union[str, Path, ImageContent]], **kwargs) -> LLMResponse:
        content_blocks = [ContentBlock.text_block(prompt)]
        for img in images:
            if isinstance(img, ImageContent):
                content_blocks.append(ContentBlock.image_block(img))
            elif str(img).startswith(("http://", "https://")):
                content_blocks.append(ContentBlock.image_block(ImageContent.from_url(str(img))))
            else:
                content_blocks.append(ContentBlock.image_block(ImageContent.from_file(img)))
        return self.chat([Message(role=Role.USER, content=content_blocks)], **kwargs)

    def with_structured_output(self, prompt: str, schema: Dict[str, Any], schema_name: str = "response", **kwargs) -> LLMResponse:
        config = kwargs.pop("config", None) or LLMConfig(model=self.primary_model)
        config.response_format = ResponseFormat.JSON_SCHEMA
        config.json_schema = StructuredOutput(schema=schema, name=schema_name)
        return self.chat(prompt, config=config, **kwargs)

    def with_thinking(self, prompt: str, budget_tokens: int = 10000, **kwargs) -> LLMResponse:
        config = kwargs.pop("config", None) or LLMConfig(model=self.primary_model)
        config.thinking = ThinkingConfig(enabled=True, budget_tokens=budget_tokens)
        return self.chat(prompt, config=config, **kwargs)

    def get_metrics(self) -> Dict[str, Any]:
        return self.metrics.get_stats()


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def create_tool(name: str, description: str, parameters: Dict[str, Any], strict: bool = False) -> ToolDefinition:
    """Create a tool definition."""
    return ToolDefinition(name=name, description=description, parameters=parameters, strict=strict)


def quick_chat(message: str, model: str = "gpt-4o", **kwargs) -> str:
    """Quick one-off chat without creating a client."""
    return UnifiedLLM(primary=model).complete(message, **kwargs)


# ============================================================================
# ASYNC SUPPORT
# ============================================================================

class AsyncUnifiedLLM:
    """Async version of UnifiedLLM."""

    def __init__(self, *args, **kwargs):
        self._sync_client = UnifiedLLM(*args, **kwargs)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def chat(self, *args, **kwargs) -> LLMResponse:
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(None, lambda: self._sync_client.chat(*args, **kwargs))

    async def complete(self, prompt: str, **kwargs) -> str:
        return (await self.chat(prompt, **kwargs)).content


# ============================================================================
# EXAMPLE SCHEMAS
# ============================================================================

EXAMPLE_SCHEMAS = {
    "person": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Full name"},
            "age": {"type": "integer", "description": "Age in years"},
            "email": {"type": "string", "format": "email"},
            "interests": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["name", "age"]
    },
    "sentiment_analysis": {
        "type": "object",
        "properties": {
            "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral", "mixed"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "key_phrases": {"type": "array", "items": {"type": "string"}},
            "explanation": {"type": "string"}
        },
        "required": ["sentiment", "confidence"]
    },
    "code_review": {
        "type": "object",
        "properties": {
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "severity": {"type": "string", "enum": ["critical", "major", "minor", "info"]},
                        "line": {"type": "integer"},
                        "message": {"type": "string"},
                        "suggestion": {"type": "string"}
                    },
                    "required": ["severity", "message"]
                }
            },
            "summary": {"type": "string"},
            "score": {"type": "integer", "minimum": 0, "maximum": 100}
        },
        "required": ["issues", "summary", "score"]
    },
    "entity_extraction": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "type": {"type": "string", "enum": ["person", "organization", "location", "date", "money", "product", "other"]},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1}
                    },
                    "required": ["text", "type"]
                }
            }
        },
        "required": ["entities"]
    }
}


if __name__ == "__main__":
    print("Unified LLM Library v2.0")
    print("=" * 60)
    print("""
Features:
- Multi-provider support with automatic fallback
- Per-vendor retry + model-tier fallback (VendorConfig)
- OpenRouter support (200+ models via one key)
- Unified exception handling
- Request tracking and observability
- Cost estimation
- Structured outputs (JSON schemas)
- Vision/multimodal support
- Extended thinking (Anthropic)

Example usage:

    from switch import UnifiedLLM, LLMConfig, VendorConfig, create_tool, EXAMPLE_SCHEMAS

    # ── Simple mode ──────────────────────────────────────────────────────
    llm = UnifiedLLM(
        primary="claude-sonnet-4-20250514",
        fallback=["gpt-4o", "gemini-1.5-pro"],
    )
    response = llm.chat("What is the capital of France?")
    print(response.content)
    print(f"Cost: ${response.cost_usd:.6f}  Latency: {response.latency_ms:.0f}ms")

    # ── Per-vendor retry + model fallback ─────────────────────────────────
    llm = UnifiedLLM(
        primary="claude-sonnet-4-20250514",
        fallback=["gpt-4o", "openrouter/google/gemini-pro-1.5"],
        api_keys={
            "anthropic": "sk-ant-...",
            "openai": "sk-...",
            "openrouter": "sk-or-...",
        },
        vendor_configs={
            # Within Anthropic: try Sonnet first, fall back to Haiku.
            # Each model gets 2 retry attempts before moving to the next.
            "anthropic": VendorConfig(
                models=["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
                retries_per_model=2,
            ),
            # Within OpenAI: try gpt-4o first, fall back to gpt-4o-mini.
            "openai": VendorConfig(
                models=["gpt-4o", "gpt-4o-mini"],
                retries_per_model=3,
                initial_delay=0.5,
            ),
            # OpenRouter as a catch-all with multiple hosted models.
            "openrouter": VendorConfig(
                models=[
                    "openrouter/anthropic/claude-3.5-sonnet",
                    "openrouter/openai/gpt-4o",
                    "openrouter/google/gemini-pro-1.5",
                ],
                retries_per_model=1,
            ),
        },
        # After the primary vendor (Anthropic) fails, try at most 2 more vendors.
        max_vendor_fallbacks=2,
    )

    # ── OpenRouter-only usage ─────────────────────────────────────────────
    llm_or = UnifiedLLM(
        primary="openrouter/openai/gpt-4o",
        fallback=["openrouter/anthropic/claude-3.5-sonnet"],
        api_keys={"openrouter": "sk-or-..."},
    )
    response = llm_or.chat("Summarise quantum entanglement in one sentence.")
    print(response.content)

    # ── Structured output ─────────────────────────────────────────────────
    response = llm.with_structured_output(
        "Extract info about John who is 30 years old and loves coding",
        schema=EXAMPLE_SCHEMAS["person"],
    )
    print(response.content)  # JSON string

    # ── Vision ────────────────────────────────────────────────────────────
    response = llm.with_vision(
        "What's in this image?",
        images=["https://example.com/image.jpg"],
    )

    # ── Extended thinking (Anthropic) ─────────────────────────────────────
    response = llm.with_thinking("Solve this complex problem…", budget_tokens=20000)
    if response.thinking:
        print("Thinking:", response.thinking.thinking)
    print("Answer:", response.content)

    # ── Tools ─────────────────────────────────────────────────────────────
    weather_tool = create_tool(
        name="get_weather",
        description="Get current weather",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    response = llm.with_tools([weather_tool], "What's the weather in Paris?")

    # ── Metrics ───────────────────────────────────────────────────────────
    print(llm.get_metrics())
""")
