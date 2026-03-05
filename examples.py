"""
Unified LLM Library - Complete Examples
========================================

This file demonstrates all features of the unified LLM library including:
- Basic usage
- Multi-provider fallback
- Structured outputs
- Vision/multimodal
- Extended thinking
- Tool calling
- Error handling
- Observability and metrics
- Custom callbacks
"""

import os
from pathlib import Path
from switch import (
    UnifiedLLM,
    LLMConfig,
    LLMCallbacks,
    RequestContext,
    LLMResponse,
    Message,
    Role,
    ImageContent,
    ContentBlock,
    ToolDefinition,
    ThinkingConfig,
    ResponseFormat,
    StructuredOutput,
    RetryConfig,
    create_tool,
    quick_chat,
    EXAMPLE_SCHEMAS,
    # Exceptions
    UnifiedLLMError,
    RateLimitError,
    AuthenticationError,
    AllProvidersFailedError,
)


# ============================================================================
# EXAMPLE 1: Basic Usage
# ============================================================================

def example_basic_usage():
    """Simple chat with automatic API key detection from environment."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Usage")
    print("="*60)

    # Initialize with primary model (uses env vars for API keys)
    llm = UnifiedLLM(primary="gpt-4o-mini")

    # Simple string chat
    response = llm.chat("What is the capital of France?")

    print(f"Response: {response.content}")
    print(f"Model: {response.model}")
    print(f"Tokens: {response.usage.total_tokens}")
    print(f"Cost: ${response.cost_usd:.6f}")
    print(f"Latency: {response.latency_ms:.0f}ms")


# ============================================================================
# EXAMPLE 2: Multi-Provider Fallback
# ============================================================================

def example_fallback():
    """Automatic fallback to secondary providers if primary fails."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Multi-Provider Fallback")
    print("="*60)

    # Try Claude first, fallback to GPT-4, then Gemini
    llm = UnifiedLLM(
        primary="claude-sonnet-4-20250514",
        fallback=["gpt-4o", "gemini-1.5-flash"],
        api_keys={
            "anthropic": os.getenv("ANTHROPIC_API_KEY"),
            "openai": os.getenv("OPENAI_API_KEY"),
            "google": os.getenv("GOOGLE_API_KEY"),
        }
    )

    try:
        response = llm.chat("Explain quantum computing in one sentence.")
        print(f"Successfully used: {response.model}")
        print(f"Provider: {response.provider.value}")
        print(f"Response: {response.content}")
    except AllProvidersFailedError as e:
        print(f"All providers failed: {len(e.errors)} errors")
        for error in e.errors:
            print(f"  - {error.provider}: {error.message}")


# ============================================================================
# EXAMPLE 3: Structured Outputs
# ============================================================================

def example_structured_output():
    """Extract structured data using JSON schemas."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Structured Outputs")
    print("="*60)

    llm = UnifiedLLM(primary="gpt-4o-mini")

    # Example 1: Person extraction
    prompt = """
    Extract information about this person:
    John Smith is a 35-year-old software engineer from San Francisco.
    His email is john.smith@example.com and he loves coding, hiking, and photography.
    """

    response = llm.with_structured_output(
        prompt,
        schema=EXAMPLE_SCHEMAS["person"],
        schema_name="person_info"
    )

    import json
    person_data = json.loads(response.content)
    print("Person Info:")
    print(json.dumps(person_data, indent=2))

    # Example 2: Sentiment analysis
    prompt2 = "The product exceeded my expectations! Great quality and fast shipping."

    response2 = llm.with_structured_output(
        prompt2,
        schema=EXAMPLE_SCHEMAS["sentiment_analysis"],
        schema_name="sentiment"
    )

    sentiment_data = json.loads(response2.content)
    print("\nSentiment Analysis:")
    print(json.dumps(sentiment_data, indent=2))


# ============================================================================
# EXAMPLE 4: Vision / Multimodal
# ============================================================================

def example_vision():
    """Analyze images with vision models."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Vision / Multimodal")
    print("="*60)

    llm = UnifiedLLM(primary="gpt-4o")

    # Example 1: From URL
    response = llm.with_vision(
        prompt="Describe this image in detail.",
        images=["https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/481px-Cat03.jpg"]
    )
    print(f"Image description: {response.content[:200]}...")

    # Example 2: From local file (if exists)
    # response = llm.with_vision(
    #     prompt="What's in this image?",
    #     images=[Path("./my_image.jpg")]
    # )

    # Example 3: Multiple images with custom detail level
    # images = [
    #     ImageContent.from_url("https://example.com/image1.jpg", detail="high"),
    #     ImageContent.from_url("https://example.com/image2.jpg", detail="low"),
    # ]
    # response = llm.with_vision("Compare these two images", images=images)


# ============================================================================
# EXAMPLE 5: Extended Thinking (Anthropic)
# ============================================================================

def example_thinking():
    """Use extended thinking for complex reasoning."""
    print("\n" + "="*60)
    print("EXAMPLE 5: Extended Thinking (Anthropic)")
    print("="*60)

    llm = UnifiedLLM(primary="claude-opus-4-5-20251101")

    response = llm.with_thinking(
        prompt="""
        A farmer has 17 sheep, and all but 9 die. How many sheep are left?
        Think through this carefully step by step.
        """,
        budget_tokens=5000  # Allow 5k tokens for thinking
    )

    if response.thinking:
        print("Model's Reasoning:")
        print(response.thinking.thinking[:500] + "...")
        print("\n" + "-"*60)

    print("Final Answer:")
    print(response.content)


# ============================================================================
# EXAMPLE 6: Tool Calling / Function Calling
# ============================================================================

def example_tools():
    """Use tools/functions with the model."""
    print("\n" + "="*60)
    print("EXAMPLE 6: Tool Calling")
    print("="*60)

    llm = UnifiedLLM(primary="gpt-4o-mini")

    # Define tools
    weather_tool = create_tool(
        name="get_weather",
        description="Get the current weather for a city",
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city name"
                },
                "units": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature units"
                }
            },
            "required": ["city"]
        }
    )

    calculator_tool = create_tool(
        name="calculate",
        description="Perform mathematical calculations",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression to evaluate"
                }
            },
            "required": ["expression"]
        }
    )

    # Ask a question that requires tools
    response = llm.with_tools(
        tools=[weather_tool, calculator_tool],
        messages="What's the weather in Tokyo and what's 15 * 23?"
    )

    if response.has_tool_calls:
        print("Model wants to call tools:")
        for tool_call in response.tool_calls:
            import json
            print(f"  - {tool_call['function']['name']}")
            print(f"    Args: {json.loads(tool_call['function']['arguments'])}")
    else:
        print(f"Response: {response.content}")


# ============================================================================
# EXAMPLE 7: Custom Configuration
# ============================================================================

def example_custom_config():
    """Use custom configuration for models."""
    print("\n" + "="*60)
    print("EXAMPLE 7: Custom Configuration")
    print("="*60)

    llm = UnifiedLLM(primary="gpt-4o-mini")

    # Creative config (high temperature)
    creative_config = LLMConfig(
        model="gpt-4o-mini",
        temperature=1.5,
        max_tokens=500,
        top_p=0.95,
        presence_penalty=0.6,
        frequency_penalty=0.6
    )

    response = llm.chat(
        "Write a creative short story about a robot.",
        config=creative_config
    )
    print(f"Creative response: {response.content[:200]}...")

    # Precise config (low temperature)
    precise_config = LLMConfig(
        model="gpt-4o-mini",
        temperature=0.0,
        max_tokens=100,
        top_p=0.1
    )

    response2 = llm.chat(
        "What is 2+2?",
        config=precise_config
    )
    print(f"\nPrecise response: {response2.content}")


# ============================================================================
# EXAMPLE 8: Error Handling
# ============================================================================

def example_error_handling():
    """Handle various error types gracefully."""
    print("\n" + "="*60)
    print("EXAMPLE 8: Error Handling")
    print("="*60)

    # Example 1: Invalid API key
    try:
        llm = UnifiedLLM(
            primary="gpt-4o",
            api_keys={"openai": "invalid-key"}
        )
        llm.chat("Hello")
    except AuthenticationError as e:
        print(f"Authentication failed: {e.message}")
        print(f"  Provider: {e.provider}")
        print(f"  Status: {e.status_code}")

    # Example 2: Rate limit with retry
    llm = UnifiedLLM(
        primary="gpt-4o-mini",
        retry_config=RetryConfig(
            max_retries=3,
            initial_delay=2.0,
            exponential_base=2.0,
            jitter=True
        )
    )

    try:
        response = llm.chat("Test")
        print(f"\nSuccess after retries: {response.content[:50]}...")
    except RateLimitError as e:
        print(f"Rate limited: {e.message}")
        if e.retry_after:
            print(f"  Retry after: {e.retry_after}s")
    except UnifiedLLMError as e:
        print(f"Error: {type(e).__name__}: {e.message}")
        print(f"  Error details: {e.to_dict()}")


# ============================================================================
# EXAMPLE 9: Custom Callbacks for Observability
# ============================================================================

class CustomCallbacks:
    """Custom callback implementation for logging/monitoring."""

    def __init__(self):
        self.request_count = 0
        self.error_count = 0

    def on_request_start(self, ctx: RequestContext, messages, config):
        self.request_count += 1
        print(f"[{ctx.request_id[:8]}] Starting request #{self.request_count}")
        print(f"  Model: {config.model}")
        print(f"  Messages: {len(messages)}")

    def on_request_end(self, ctx: RequestContext, response: LLMResponse):
        print(f"[{ctx.request_id[:8]}] Completed in {ctx.elapsed_ms:.0f}ms")
        print(f"  Tokens: {response.usage.total_tokens}")
        print(f"  Cost: ${response.cost_usd:.6f}")

    def on_error(self, ctx: RequestContext, error: UnifiedLLMError):
        self.error_count += 1
        print(f"[{ctx.request_id[:8]}] ERROR: {type(error).__name__}")
        print(f"  Message: {error.message}")

    def on_retry(self, ctx: RequestContext, error: UnifiedLLMError, delay: float):
        print(f"[{ctx.request_id[:8]}] Retrying in {delay:.1f}s...")

    def on_fallback(self, ctx: RequestContext, from_model: str, to_model: str, error: UnifiedLLMError):
        print(f"[{ctx.request_id[:8]}] Fallback: {from_model} -> {to_model}")


def example_custom_callbacks():
    """Use custom callbacks for observability."""
    print("\n" + "="*60)
    print("EXAMPLE 9: Custom Callbacks")
    print("="*60)

    callbacks = CustomCallbacks()

    llm = UnifiedLLM(
        primary="gpt-4o-mini",
        fallback="claude-3-5-haiku-20241022",
        callbacks=callbacks
    )

    response = llm.chat("What is machine learning?")
    print(f"\nFinal response: {response.content[:100]}...")
    print(f"\nStats: {callbacks.request_count} requests, {callbacks.error_count} errors")


# ============================================================================
# EXAMPLE 10: Metrics Collection
# ============================================================================

def example_metrics():
    """Collect and analyze metrics."""
    print("\n" + "="*60)
    print("EXAMPLE 10: Metrics Collection")
    print("="*60)

    llm = UnifiedLLM(primary="gpt-4o-mini")

    # Make several requests
    for i in range(5):
        try:
            response = llm.chat(f"Count to {i+1}")
            print(f"Request {i+1}: {response.usage.total_tokens} tokens, ${response.cost_usd:.6f}")
        except Exception as e:
            print(f"Request {i+1}: Failed - {e}")

    # Get accumulated metrics
    metrics = llm.get_metrics()

    print("\n" + "-"*60)
    print("METRICS SUMMARY")
    print("-"*60)
    print(f"Total requests: {metrics['total_requests']}")
    print(f"Successful: {metrics['successful_requests']}")
    print(f"Failed: {metrics['failed_requests']}")
    print(f"Success rate: {metrics['success_rate']:.1%}")
    print(f"Total tokens: {metrics['total_tokens']:,}")
    print(f"Total cost: ${metrics['total_cost_usd']:.6f}")
    print(f"Avg latency: {metrics['avg_latency_ms']:.0f}ms")
    print(f"P50 latency: {metrics['p50_latency_ms']:.0f}ms")
    print(f"P99 latency: {metrics['p99_latency_ms']:.0f}ms")
    print(f"\nRequests by model:")
    for model, count in metrics['requests_by_model'].items():
        print(f"  {model}: {count}")
    if metrics['errors_by_type']:
        print(f"\nErrors by type:")
        for error_type, count in metrics['errors_by_type'].items():
            print(f"  {error_type}: {count}")


# ============================================================================
# EXAMPLE 11: Streaming Responses
# ============================================================================

def example_streaming():
    """Stream responses for real-time output."""
    print("\n" + "="*60)
    print("EXAMPLE 11: Streaming Responses")
    print("="*60)

    llm = UnifiedLLM(primary="gpt-4o-mini")

    print("Streaming response: ", end="", flush=True)
    for chunk in llm.stream("Write a haiku about coding"):
        print(chunk, end="", flush=True)
    print("\n")


# ============================================================================
# EXAMPLE 12: Multi-turn Conversations
# ============================================================================

def example_conversation():
    """Multi-turn conversation with context."""
    print("\n" + "="*60)
    print("EXAMPLE 12: Multi-turn Conversation")
    print("="*60)

    llm = UnifiedLLM(primary="gpt-4o-mini")

    # Build conversation history
    conversation = [
        Message(role=Role.SYSTEM, content="You are a helpful math tutor."),
        Message(role=Role.USER, content="What is 15 * 7?"),
    ]

    response1 = llm.chat(conversation)
    print(f"Assistant: {response1.content}")

    # Add to conversation
    conversation.append(Message(role=Role.ASSISTANT, content=response1.content))
    conversation.append(Message(role=Role.USER, content="Now divide that by 3"))

    response2 = llm.chat(conversation)
    print(f"Assistant: {response2.content}")


# ============================================================================
# EXAMPLE 13: Quick One-Off Chat
# ============================================================================

def example_quick_chat():
    """Quick one-off chat without creating a client."""
    print("\n" + "="*60)
    print("EXAMPLE 13: Quick Chat")
    print("="*60)

    # Simple one-liner
    result = quick_chat("What is the meaning of life?", model="gpt-4o-mini")
    print(f"Quick response: {result[:100]}...")


# ============================================================================
# EXAMPLE 14: Async Usage
# ============================================================================

async def example_async():
    """Async usage for concurrent requests."""
    print("\n" + "="*60)
    print("EXAMPLE 14: Async Usage")
    print("="*60)

    from switch import AsyncUnifiedLLM

    async with AsyncUnifiedLLM(primary="gpt-4o-mini") as llm:
        response = await llm.chat("What is async programming?")
        print(f"Async response: {response[:100]}...")


# ============================================================================
# EXAMPLE 15: All Schema Examples
# ============================================================================

def example_all_schemas():
    """Demonstrate all built-in schemas."""
    print("\n" + "="*60)
    print("EXAMPLE 15: All Built-in Schemas")
    print("="*60)

    llm = UnifiedLLM(primary="gpt-4o-mini")

    # Entity extraction
    text = "Apple Inc. was founded by Steve Jobs in Cupertino, California on April 1, 1976."
    response = llm.with_structured_output(
        f"Extract entities from: {text}",
        schema=EXAMPLE_SCHEMAS["entity_extraction"]
    )

    import json
    entities = json.loads(response.content)
    print("Entity Extraction:")
    print(json.dumps(entities, indent=2))

    # Code review
    code = """
def divide(a, b):
    return a / b
"""
    response2 = llm.with_structured_output(
        f"Review this code:\n{code}",
        schema=EXAMPLE_SCHEMAS["code_review"]
    )

    review = json.loads(response2.content)
    print("\nCode Review:")
    print(json.dumps(review, indent=2))


# ============================================================================
# RUN ALL EXAMPLES
# ============================================================================

if __name__ == "__main__":
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║         Unified LLM Library - Complete Examples            ║
    ╚════════════════════════════════════════════════════════════╝

    This script demonstrates all features of the library.
    Make sure you have API keys set in environment variables:
    - OPENAI_API_KEY
    - ANTHROPIC_API_KEY
    - GOOGLE_API_KEY

    Press Ctrl+C to skip any example.
    """)

    examples = [
        ("Basic Usage", example_basic_usage),
        ("Multi-Provider Fallback", example_fallback),
        ("Structured Outputs", example_structured_output),
        ("Vision / Multimodal", example_vision),
        ("Extended Thinking", example_thinking),
        ("Tool Calling", example_tools),
        ("Custom Configuration", example_custom_config),
        ("Error Handling", example_error_handling),
        ("Custom Callbacks", example_custom_callbacks),
        ("Metrics Collection", example_metrics),
        ("Streaming", example_streaming),
        ("Multi-turn Conversation", example_conversation),
        ("Quick Chat", example_quick_chat),
        ("All Schemas", example_all_schemas),
    ]

    for name, func in examples:
        try:
            func()
            input("\nPress Enter to continue to next example...")
        except KeyboardInterrupt:
            print(f"\n\nSkipping {name}...")
            continue
        except Exception as e:
            print(f"\n\nError in {name}: {e}")
            import traceback
            traceback.print_exc()
            input("\nPress Enter to continue...")

    print("\n" + "="*60)
    print("All examples completed!")
    print("="*60)
