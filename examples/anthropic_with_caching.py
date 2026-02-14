#!/usr/bin/env python3
"""
Example: Calculate cost for an Anthropic Claude request with prompt caching.

Demonstrates how cache read/write tokens affect the final cost calculation.
Anthropic charges a premium for cache writes and gives a discount for cache reads.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import CostCalculationPipeline


def main():
    pipeline = CostCalculationPipeline.from_config("config/default.yaml")

    # Simulate an Anthropic response with caching
    response = json.dumps({
        "id": "msg_abc123",
        "type": "message",
        "model": "claude-opus-4-20250514",
        "usage": {
            "input_tokens": 5000,
            "output_tokens": 2000,
            "cache_read_input_tokens": 3000,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 1000,
                "ephemeral_1h_input_tokens": 500,
            },
        },
    })

    result = pipeline.calculate_cost(
        response_body=response,
        provider_url="https://api.anthropic.com/v1/messages",
        model="claude-opus-4",
    )

    if result.error:
        print(f"Error: {result.error}")
        return

    print(f"Provider:        {result.provider_name}")
    print(f"Input tokens:    {result.usage.input:,}")
    print(f"Output tokens:   {result.usage.output:,}")

    if result.usage.cache_details:
        cd = result.usage.cache_details
        print(f"Cache read:      {cd.cached_input:,} tokens")
        print(f"Cache write 5m:  {cd.write_5m:,} tokens")
        print(f"Cache write 1h:  {cd.write_1h:,} tokens")

    print(f"\nTotal cost:      ${result.total_cost:.8f}")


if __name__ == "__main__":
    main()
