#!/usr/bin/env python3
"""
Basic usage example: Calculate the cost of an OpenAI GPT-4o request.

This example demonstrates the complete pipeline flow:
1. Parse response to extract token usage
2. Identify the provider from the URL
3. Look up cost rates
4. Compute the total cost
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import CostCalculationPipeline


def main():
    # Initialize pipeline from config
    pipeline = CostCalculationPipeline.from_config("config/default.yaml")

    # Simulate an OpenAI response
    response = json.dumps({
        "id": "chatcmpl-abc123",
        "model": "gpt-4o",
        "usage": {
            "prompt_tokens": 1500,
            "completion_tokens": 800,
            "total_tokens": 2300,
        },
    })

    result = pipeline.calculate_cost(
        response_body=response,
        provider_url="https://api.openai.com/v1/chat/completions",
        model="gpt-4o",
    )

    print(f"Provider:      {result.provider_name}")
    print(f"Input tokens:  {result.usage.input:,}")
    print(f"Output tokens: {result.usage.output:,}")
    print(f"Total cost:    ${result.total_cost:.8f}")
    # Expected: 1500 * $0.0000025 + 800 * $0.00001 = $0.01175


if __name__ == "__main__":
    main()
