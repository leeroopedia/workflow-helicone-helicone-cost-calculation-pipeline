"""
Pipeline orchestrator for the Cost Calculation Pipeline.

Ties together all five steps into a single callable pipeline:
1. Response Usage Extraction
2. Model and Provider Identification
3. Cost Rate Lookup
4. Cost Computation
5. ClickHouse Cost SQL Generation

Usage:
    pipeline = CostCalculationPipeline.from_config("config/default.yaml")
    result = pipeline.calculate_cost(
        response_body='{"usage": {"prompt_tokens": 100, "completion_tokens": 50}}',
        provider_url="https://api.openai.com/v1/chat/completions",
        model="gpt-4o",
    )
    print(f"Total cost: ${result.total_cost:.6f}")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.types import CostBreakdown, ModelCostRates, ModelUsage
from src.usage_processors.factory import get_usage_processor
from src.providers.mappings import ProviderMappings
from src.registry.cost_calculator import cost_of_prompt, calculate_cost_from_registry
from src.registry.registry import ModelRegistry
from src.sql_generation.clickhouse import generate_price_calc_sql

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Result of a full pipeline execution."""

    usage: Optional[ModelUsage]
    provider_name: Optional[str]
    cost_breakdown: Optional[CostBreakdown]
    total_cost: float
    error: Optional[str] = None


class CostCalculationPipeline:
    """
    End-to-end cost calculation pipeline.

    Orchestrates the five pipeline steps to compute the monetary cost
    of an LLM API request.
    """

    def __init__(
        self,
        provider_mappings: ProviderMappings,
        registry: Optional[ModelRegistry] = None,
    ) -> None:
        self._mappings = provider_mappings
        self._registry = registry or ModelRegistry()

    @classmethod
    def from_config(cls, config_path: str | Path) -> CostCalculationPipeline:
        """
        Create a pipeline from a YAML configuration file.

        Args:
            config_path: Path to the config file (e.g. ``config/default.yaml``).

        Returns:
            A configured ``CostCalculationPipeline`` instance.
        """
        mappings = ProviderMappings.from_yaml(config_path)
        return cls(provider_mappings=mappings)

    def calculate_cost(
        self,
        response_body: str,
        provider_url: str,
        model: str,
        is_stream: bool = False,
        request_body: Optional[str] = None,
        images: int = 1,
        per_call: int = 1,
    ) -> PipelineResult:
        """
        Run the full cost calculation pipeline.

        Steps:
        1. Extract usage from the response body
        2. Identify the provider from the URL
        3. Look up cost rates for the model
        4. Compute the total cost

        Args:
            response_body: Raw JSON response from the LLM provider.
            provider_url: The provider's API URL.
            model: Model identifier (e.g. "gpt-4o", "claude-opus-4").
            is_stream: Whether the response is streaming (SSE).
            request_body: Optional raw request body.
            images: Number of images (for image-generating models).
            per_call: Number of API calls.

        Returns:
            A ``PipelineResult`` containing the usage, breakdown, and total cost.
        """
        # Step 2: Identify provider
        provider_name, cost_rows = self._mappings.identify(provider_url)
        if not provider_name:
            return PipelineResult(
                usage=None,
                provider_name=None,
                cost_breakdown=None,
                total_cost=0.0,
                error=f"Unknown provider URL: {provider_url}",
            )

        logger.info("Identified provider: %s", provider_name)

        # Step 1: Extract usage
        processor = get_usage_processor(provider_name.lower())
        if not processor:
            # Fall back to OpenAI-compatible processor
            from src.usage_processors.openai_processor import OpenAIUsageProcessor
            processor = OpenAIUsageProcessor()

        usage = processor.parse(
            response_body=response_body,
            model=model,
            is_stream=is_stream,
            request_body=request_body,
        )
        if usage is None:
            return PipelineResult(
                usage=None,
                provider_name=provider_name,
                cost_breakdown=None,
                total_cost=0.0,
                error="Failed to extract usage from response",
            )

        logger.info(
            "Extracted usage: input=%d, output=%d", usage.input, usage.output
        )

        # Step 3: Look up cost rates
        matched_cost = None
        for row in cost_rows:
            if row.model.matches(model):
                matched_cost = row.cost
                break

        if matched_cost is None:
            return PipelineResult(
                usage=usage,
                provider_name=provider_name,
                cost_breakdown=None,
                total_cost=0.0,
                error=f"No cost data for model '{model}' at provider '{provider_name}'",
            )

        # Step 4: Compute cost
        total = cost_of_prompt(usage, matched_cost, images=images, per_call=per_call)

        breakdown = CostBreakdown(
            input_cost=usage.input * matched_cost.prompt_token,
            output_cost=usage.output * matched_cost.completion_token,
            total_cost=total or 0.0,
        )

        logger.info("Computed cost: $%.8f", breakdown.total_cost)

        return PipelineResult(
            usage=usage,
            provider_name=provider_name,
            cost_breakdown=breakdown,
            total_cost=breakdown.total_cost,
        )

    def generate_clickhouse_sql(
        self,
        table: str = "request_response_rmt",
        in_dollars: bool = True,
    ) -> str:
        """
        Step 5: Generate ClickHouse cost SQL expression.

        Args:
            table: ClickHouse table name.
            in_dollars: Whether to divide by precision multiplier.

        Returns:
            A SQL expression string.
        """
        return generate_price_calc_sql(
            providers=self._mappings.providers,
            table=table,
            in_dollars=in_dollars,
        )
