#!/usr/bin/env python3
"""
Run the Cost Calculation Pipeline on a single LLM request.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml \
        --provider-url "https://api.openai.com/v1/chat/completions" \
        --model "gpt-4o" \
        --response '{"usage": {"prompt_tokens": 1000, "completion_tokens": 500}}'

    python scripts/run_pipeline.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import CostCalculationPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to pipeline configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--provider-url",
        type=str,
        required=True,
        help='LLM provider API URL (e.g. "https://api.openai.com/v1/chat/completions")',
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help='Model identifier (e.g. "gpt-4o", "claude-opus-4")',
    )
    parser.add_argument(
        "--response",
        type=str,
        required=True,
        help="Raw JSON response body from the LLM provider",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Indicate the response is in streaming (SSE) format",
    )
    parser.add_argument(
        "--response-file",
        type=str,
        help="Path to a file containing the response body (alternative to --response)",
    )

    args = parser.parse_args()

    response_body = args.response
    if args.response_file:
        response_body = Path(args.response_file).read_text()

    logger.info("Starting Cost Calculation Pipeline")
    logger.info("Provider URL: %s", args.provider_url)
    logger.info("Model: %s", args.model)

    pipeline = CostCalculationPipeline.from_config(args.config)

    result = pipeline.calculate_cost(
        response_body=response_body,
        provider_url=args.provider_url,
        model=args.model,
        is_stream=args.stream,
    )

    if result.error:
        logger.error("Pipeline error: %s", result.error)
        sys.exit(1)

    print("\n" + "=" * 60)
    print("COST CALCULATION RESULT")
    print("=" * 60)
    print(f"  Provider:       {result.provider_name}")
    print(f"  Model:          {args.model}")

    if result.usage:
        print(f"  Input tokens:   {result.usage.input:,}")
        print(f"  Output tokens:  {result.usage.output:,}")
        if result.usage.cache_details:
            cd = result.usage.cache_details
            print(f"  Cached input:   {cd.cached_input:,}")
            if cd.write_5m:
                print(f"  Cache write 5m: {cd.write_5m:,}")
            if cd.write_1h:
                print(f"  Cache write 1h: {cd.write_1h:,}")
        if result.usage.thinking:
            print(f"  Thinking:       {result.usage.thinking:,}")

    if result.cost_breakdown:
        bd = result.cost_breakdown
        print(f"\n  Input cost:     ${bd.input_cost:.8f}")
        print(f"  Output cost:    ${bd.output_cost:.8f}")
        if bd.cached_input_cost > 0:
            print(f"  Cached cost:    ${bd.cached_input_cost:.8f}")
        if bd.thinking_cost > 0:
            print(f"  Thinking cost:  ${bd.thinking_cost:.8f}")

    print(f"\n  TOTAL COST:     ${result.total_cost:.8f}")
    print("=" * 60)

    logger.info("Pipeline completed successfully")


if __name__ == "__main__":
    main()
