# Unified LLM Client Library v2.0

A production-ready Python library providing a single, unified interface to interact with multiple LLM providers (OpenAI, Anthropic, Google, Mistral, Cohere, Groq, and more) with automatic fallback, comprehensive error handling, and advanced features.

## Features

### Core Features
- ✅ **Multi-Provider Support**: OpenAI, Anthropic, Google, Mistral, Cohere, Groq, Together AI, Fireworks
- ✅ **Automatic Fallback**: Seamlessly switch between providers if primary fails
- ✅ **Unified Interface**: Single API for all providers with consistent message/response format
- ✅ **Streaming Support**: Real-time response streaming for all providers

### Advanced Features
- ✅ **Structured Outputs**: JSON schema validation with OpenAI and Google
- ✅ **Vision/Multimodal**: Image analysis with GPT-4V, Claude, Gemini
- ✅ **Extended Thinking**: Anthropic's Claude Opus 4.5 thinking mode for complex reasoning
- ✅ **Tool/Function Calling**: Native tool support across providers
- ✅ **Reasoning Models**: Support for OpenAI o1/o3 with reasoning_effort parameter

### Production-Ready
- ✅ **Proper Exception Handling**: Type-safe exception hierarchy with error mapping
- ✅ **Input Validation**: Validate messages, configs, and tools before sending
- ✅ **Request Tracking**: Unique request IDs, context, and correlation
- ✅ **Observability**: Callbacks for logging, metrics, and monitoring
- ✅ **Cost Tracking**: Automatic cost estimation for all models
- ✅ **Retry Logic**: Exponential backoff with jitter for retryable errors
- ✅ **Async Support**: Async/await interface for concurrent requests

## Installation

```bash
pip install openai anthropic google-generativeai mistralai cohere groq
```

## Quick Start

```python
from switch import UnifiedLLM

# Initialize with your primary model
llm = UnifiedLLM(primary="gpt-4o")

# Simple chat
response = llm.chat("What is the capital of France?")
print(response.content)
print(f"Cost: ${response.cost_usd:.6f}")
```

## Usage Examples

### 1. Multi-Provider Fallback

```python
from switch import UnifiedLLM

# Try Claude first, fallback to GPT-4, then Gemini
llm = UnifiedLLM(
    primary="claude-sonnet-4-20250514",
    fallback=["gpt-4o", "gemini-1.5-pro"]
)

response = llm.chat("Explain quantum computing")
print(f"Used model: {response.model}")
```

### 2. Structured Outputs

```python
from switch import UnifiedLLM, EXAMPLE_SCHEMAS

llm = UnifiedLLM(primary="gpt-4o")

response = llm.with_structured_output(
    "Extract info: John is 30 and loves coding",
    schema=EXAMPLE_SCHEMAS["person"]
)

import json
data = json.loads(response.content)
print(data)  # {"name": "John", "age": 30, "interests": ["coding"]}
```

### 3. Vision/Image Analysis

```python
from switch import UnifiedLLM, ImageContent

llm = UnifiedLLM(primary="gpt-4o")

# From URL
response = llm.with_vision(
    "What's in this image?",
    images=["https://example.com/image.jpg"]
)

# From file
response = llm.with_vision(
    "Describe this",
    images=[ImageContent.from_file("photo.jpg", detail="high")]
)
```

### 4. Extended Thinking (Anthropic)

```python
from switch import UnifiedLLM

llm = UnifiedLLM(primary="claude-opus-4-5-20251101")

response = llm.with_thinking(
    "Solve this complex problem step by step...",
    budget_tokens=20000
)

print("Reasoning:", response.thinking.thinking)
print("Answer:", response.content)
```

### 5. Tool/Function Calling

```python
from switch import UnifiedLLM, create_tool

llm = UnifiedLLM(primary="gpt-4o")

weather_tool = create_tool(
    name="get_weather",
    description="Get current weather",
    parameters={
        "type": "object",
        "properties": {
            "city": {"type": "string"}
        },
        "required": ["city"]
    }
)

response = llm.with_tools(
    tools=[weather_tool],
    messages="What's the weather in Paris?"
)

if response.has_tool_calls:
    for call in response.tool_calls:
        print(f"Tool: {call['function']['name']}")
        print(f"Args: {call['function']['arguments']}")
```

### 6. Error Handling

```python
from switch import (
    UnifiedLLM,
    AuthenticationError,
    RateLimitError,
    AllProvidersFailedError
)

llm = UnifiedLLM(primary="gpt-4o", fallback="claude-sonnet-4-20250514")

try:
    response = llm.chat("Hello")
except RateLimitError as e:
    print(f"Rate limited: retry after {e.retry_after}s")
except AuthenticationError as e:
    print(f"Auth failed for {e.provider}")
except AllProvidersFailedError as e:
    print(f"All {len(e.errors)} providers failed")
    for error in e.errors:
        print(f"  {error.provider}: {error.message}")
```

### 7. Custom Callbacks & Metrics

```python
from switch import UnifiedLLM, LLMCallbacks, RequestContext, LLMResponse

class MyCallbacks:
    def on_request_start(self, ctx: RequestContext, messages, config):
        print(f"Starting request {ctx.request_id}")

    def on_request_end(self, ctx: RequestContext, response: LLMResponse):
        print(f"Completed in {ctx.elapsed_ms:.0f}ms")

    def on_error(self, ctx: RequestContext, error):
        print(f"Error: {error.message}")

    def on_retry(self, ctx: RequestContext, error, delay: float):
        print(f"Retrying in {delay:.1f}s")

    def on_fallback(self, ctx: RequestContext, from_model, to_model, error):
        print(f"Fallback: {from_model} -> {to_model}")

llm = UnifiedLLM(
    primary="gpt-4o",
    callbacks=MyCallbacks()
)

# After several requests
metrics = llm.get_metrics()
print(f"Total requests: {metrics['total_requests']}")
print(f"Success rate: {metrics['success_rate']:.1%}")
print(f"Total cost: ${metrics['total_cost_usd']:.6f}")
print(f"Avg latency: {metrics['avg_latency_ms']:.0f}ms")
```

### 8. Streaming

```python
from switch import UnifiedLLM

llm = UnifiedLLM(primary="gpt-4o")

for chunk in llm.stream("Write a poem about coding"):
    print(chunk, end="", flush=True)
```

### 9. Custom Configuration

```python
from switch import UnifiedLLM, LLMConfig

llm = UnifiedLLM(primary="gpt-4o")

# Creative writing config
creative_config = LLMConfig(
    model="gpt-4o",
    temperature=1.5,
    max_tokens=1000,
    top_p=0.95,
    presence_penalty=0.6,
    frequency_penalty=0.6
)

response = llm.chat(
    "Write a creative story",
    config=creative_config
)
```

### 10. Async Usage

```python
from switch import AsyncUnifiedLLM

async def main():
    async with AsyncUnifiedLLM(primary="gpt-4o") as llm:
        response = await llm.chat("Hello async world!")
        print(response.content)

import asyncio
asyncio.run(main())
```

## API Reference

### UnifiedLLM

Main client class for interacting with LLMs.

#### Constructor

```python
UnifiedLLM(
    primary: str,                           # Primary model to use
    fallback: Optional[Union[str, List[str]]] = None,  # Fallback model(s)
    api_keys: Optional[Dict[str, str]] = None,  # API keys by provider
    retry_config: Optional[RetryConfig] = None,  # Retry configuration
    default_config: Optional[LLMConfig] = None,  # Default model config
    callbacks: Optional[LLMCallbacks] = None,   # Observability callbacks
    validate_inputs: bool = True            # Enable input validation
)
```

#### Methods

- `chat(messages, config, tools, system, **kwargs) -> LLMResponse`
- `stream(messages, config, system, **kwargs) -> Iterator[str]`
- `complete(prompt, **kwargs) -> str`
- `with_tools(tools, messages, **kwargs) -> LLMResponse`
- `with_vision(prompt, images, **kwargs) -> LLMResponse`
- `with_structured_output(prompt, schema, **kwargs) -> LLMResponse`
- `with_thinking(prompt, budget_tokens, **kwargs) -> LLMResponse`
- `get_metrics() -> Dict[str, Any]`

### Exception Hierarchy

```
UnifiedLLMError
├── AuthenticationError      # API key invalid
├── RateLimitError          # Rate limit exceeded
├── InvalidRequestError     # Bad parameters
├── ContentFilterError      # Content blocked by safety
├── ModelNotFoundError      # Model doesn't exist
├── ContextLengthExceededError  # Input too long
├── ServiceUnavailableError # Provider down
├── TimeoutError           # Request timeout
├── ValidationError        # Input validation failed
├── ProviderError         # General provider error
└── AllProvidersFailedError  # All providers failed
```

### LLMResponse

Response object with usage and cost tracking.

```python
@dataclass
class LLMResponse:
    content: str              # Response text
    model: str                # Model used
    provider: Provider        # Provider used
    usage: Usage              # Token usage
    request_id: str           # Unique request ID
    finish_reason: str        # Why generation stopped
    tool_calls: List[Dict]    # Tool calls if any
    latency_ms: float         # Request latency
    thinking: ThinkingBlock   # Extended thinking if enabled

    @property
    def cost_usd(self) -> float  # Estimated cost
    @property
    def has_tool_calls(self) -> bool
```

## Supported Models

### OpenAI
- GPT-4o, GPT-4o-mini, GPT-4-turbo, GPT-3.5-turbo
- o1, o1-mini, o1-preview, o3-mini (reasoning models)

### Anthropic
- Claude Opus 4.5, Sonnet 4, Haiku
- Claude 3.5 Sonnet, Claude 3.5 Haiku
- Claude 3 Opus, Sonnet, Haiku

### Google
- Gemini 2.5 Pro, Gemini 2.5 Flash
- Gemini 2.0 Flash, Gemini 2.0 Flash Exp
- Gemini 1.5 Pro, Gemini 1.5 Flash

### Others
- Mistral Large, Medium, Small, Mixtral
- Cohere Command R, Command R+
- Groq (Llama 3.1, Mixtral)
- Together AI, Fireworks AI

## Environment Variables

Set API keys as environment variables:

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="..."
export MISTRAL_API_KEY="..."
export COHERE_API_KEY="..."
export GROQ_API_KEY="..."
```

Or pass them directly:

```python
llm = UnifiedLLM(
    primary="gpt-4o",
    api_keys={
        "openai": "sk-...",
        "anthropic": "sk-ant-..."
    }
)
```

## Built-in Schemas

The library includes several ready-to-use JSON schemas:

- `EXAMPLE_SCHEMAS["person"]` - Extract person information
- `EXAMPLE_SCHEMAS["sentiment_analysis"]` - Sentiment analysis
- `EXAMPLE_SCHEMAS["code_review"]` - Code review with issues
- `EXAMPLE_SCHEMAS["entity_extraction"]` - Named entity extraction

## Cost Tracking

Automatic cost estimation based on token usage:

```python
response = llm.chat("Hello")
print(f"Tokens: {response.usage.total_tokens}")
print(f"Cost: ${response.cost_usd:.6f}")

# Aggregate metrics
metrics = llm.get_metrics()
print(f"Total cost: ${metrics['total_cost_usd']:.6f}")
```

## Observability

Track requests, errors, and performance:

```python
from switch import DefaultCallbacks

# Use default callbacks (logs to console)
llm = UnifiedLLM(
    primary="gpt-4o",
    callbacks=DefaultCallbacks()
)

# Or implement custom callbacks
class MyCallbacks:
    def on_request_start(self, ctx, messages, config):
        # Log to your monitoring system
        pass

    def on_request_end(self, ctx, response):
        # Track metrics in Prometheus/DataDog
        pass

    def on_error(self, ctx, error):
        # Send alerts
        pass
```

## Examples

See [examples.py](examples.py) for comprehensive examples of all features.

Run examples:
```bash
python examples.py
```

## Testing

The library includes comprehensive error handling and input validation:

- Validates message format and length
- Validates configuration parameters
- Maps provider-specific errors to unified exceptions
- Retries on transient failures
- Automatic fallback on provider errors

## Contributing

Contributions welcome! Please:

1. Add tests for new features
2. Update documentation
3. Follow existing code style
4. Add examples for new features

## License

MIT License

## Changelog

### v2.0 (2025-01-27)

**Major Features:**
- ✅ Unified exception hierarchy with proper error mapping
- ✅ Request tracking with unique IDs and context
- ✅ Observability callbacks and metrics collection
- ✅ Input validation for messages, configs, and tools
- ✅ Structured output support (JSON schemas)
- ✅ Vision/multimodal support (images)
- ✅ Extended thinking support (Anthropic Claude Opus 4.5)
- ✅ Reasoning model support (OpenAI o1/o3)
- ✅ Cost tracking and estimation
- ✅ Proper retry logic with exponential backoff

**Improvements:**
- Type-safe exception handling with isinstance checks
- Better error messages with provider/model context
- Automatic API key loading from environment
- Support for latest models (Gemini 2.5, Claude Opus 4.5, o3-mini)
- Comprehensive example schemas
- Production-ready observability

## Support

For issues, questions, or contributions:
- GitHub Issues: [Report bugs or request features]
- Examples: See `examples.py` for usage patterns
- Documentation: This README and inline docstrings

## Credits

Built with support for:
- OpenAI API
- Anthropic API
- Google Generative AI
- Mistral AI
- Cohere
- Groq
- Together AI
- Fireworks AI
