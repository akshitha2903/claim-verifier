#!/usr/bin/env python3
"""
Simple LLM health check - Makes one request to verify LLM connectivity.
Minimal token usage to preserve free credits.
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.core.config import Settings
from app.llm_gateway.client import Gateway
from app.llm_gateway.routing import RouteTarget
from app.llm_gateway.schemas import Message, TaskType
from redis.asyncio import Redis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple one-shot LLM health check")
    parser.add_argument(
        "--provider",
        choices=["gemini", "groq"],
        default="gemini",
        help="Which provider to test (default: gemini)",
    )
    return parser.parse_args()


async def test_llm(provider: str) -> bool:
    """Test LLM connectivity with a single minimal request."""

    print("🔍 Starting LLM health check...")
    print("-" * 50)

    settings = Settings()

    if provider == "groq" and not settings.groq_api_key:
        print("❌ ERROR: GROQ_API_KEY is not configured in .env")
        return False

    if provider == "gemini" and not settings.google_api_key:
        print("❌ ERROR: GOOGLE_API_KEY is not configured in .env")
        return False

    print(f"✓ Selected provider: {provider}")
    print(f"✓ Groq API Key: {'✓ Set' if settings.groq_api_key else '✗ Not set'}")
    print(f"✓ Google API Key: {'✓ Set' if settings.google_api_key else '✗ Not set'}")
    print("-" * 50)

    print("Connecting to Redis...")
    try:
        redis = Redis(host=settings.redis_host, port=settings.redis_port, decode_responses=True)
        await redis.ping()
        print("✓ Redis connected")
    except Exception as e:
        print(f"⚠ Redis connection failed: {e}")
        print("  Continuing without cache...")
        redis = None

    print("Initializing LLM Gateway...")
    gateway = Gateway(settings, redis)

    try:
        print("-" * 50)
        print("📤 Sending test request...")
        print("   Prompt: 'Say exactly: hello'")

        if provider == "groq":
            groq_model = settings.decompose_model or "llama-3.3-70b-versatile"
            if groq_model in {"", "openai/gpt-oss-120b"}:
                groq_model = "llama-3.3-70b-versatile"
            route = RouteTarget(provider="groq", model=groq_model)
            response = await gateway.complete(
                messages=[Message(role="user", content="Say exactly: hello")],
                task_type=TaskType.DECOMPOSE,
                cache_enabled=False,
                route_override=route,
            )
        else:
            response = await gateway.complete(
                messages=[Message(role="user", content="Say exactly: hello")],
                task_type=TaskType.VERIFY,
            )

        print("-" * 50)
        print("✅ SUCCESS! LLM is working!")
        print("-" * 50)
        print(f"Response: {response.content}")
        print(f"Provider: {response.provider}")
        print(f"Model: {response.model}")
        print(f"Tokens: {response.input_tokens} input, {response.output_tokens} output")
        print(f"Cost: ${response.cost_usd:.6f}")
        print(f"Latency: {response.latency_ms:.0f}ms")
        print("-" * 50)
        return True

    except Exception as e:
        print("-" * 50)
        print(f"❌ FAILED! Error: {type(e).__name__}")
        print(f"   {str(e)}")
        print("-" * 50)
        return False

    finally:
        if redis:
            await redis.close()


if __name__ == "__main__":
    args = parse_args()
    success = asyncio.run(test_llm(args.provider))
    sys.exit(0 if success else 1)
