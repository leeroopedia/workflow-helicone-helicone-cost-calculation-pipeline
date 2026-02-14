"""Tests for cost calculation (Steps 3 & 4)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.types import (
    CacheDetails,
    CacheMultipliers,
    CostBreakdown,
    ModelCostRates,
    ModelPricing,
    ModelProviderConfig,
    ModelUsage,
)
from src.registry.cost_calculator import (
    cost_of_prompt,
    calculate_cost_from_registry,
)


class TestCostOfPrompt:
    def test_basic_cost(self):
        usage = ModelUsage(input=1000, output=500)
        rates = ModelCostRates(prompt_token=0.00003, completion_token=0.00006)
        result = cost_of_prompt(usage, rates)
        assert result is not None
        assert abs(result - (1000 * 0.00003 + 500 * 0.00006)) < 1e-12

    def test_with_cache_read(self):
        usage = ModelUsage(
            input=800,
            output=200,
            cache_details=CacheDetails(cached_input=200),
        )
        rates = ModelCostRates(
            prompt_token=0.00003,
            completion_token=0.00006,
            prompt_cache_read_token=0.000003,
        )
        result = cost_of_prompt(usage, rates)
        assert result is not None
        expected = (
            800 * 0.00003  # prompt tokens
            + 200 * 0.00006  # completion tokens
            + 200 * 0.000003  # cache read tokens
        )
        assert abs(result - expected) < 1e-12

    def test_zero_tokens(self):
        usage = ModelUsage(input=0, output=0)
        rates = ModelCostRates(prompt_token=0.00003, completion_token=0.00006)
        result = cost_of_prompt(usage, rates)
        assert result == 0.0

    def test_with_image_cost(self):
        usage = ModelUsage(input=100, output=0)
        rates = ModelCostRates(
            prompt_token=0.00003,
            completion_token=0.00006,
            per_image=0.01,
        )
        result = cost_of_prompt(usage, rates, images=3)
        expected = 100 * 0.00003 + 3 * 0.01
        assert result is not None
        assert abs(result - expected) < 1e-12


class TestCalculateCostFromRegistry:
    def test_basic_registry_cost(self):
        usage = ModelUsage(input=1000, output=500)
        config = ModelProviderConfig(
            provider_model_id="gpt-4o",
            provider="openai",
            author="openai",
            pricing=[
                ModelPricing(threshold=0, input=0.0000025, output=0.00001),
            ],
        )
        breakdown = calculate_cost_from_registry(usage, config)
        assert breakdown is not None
        assert abs(breakdown.input_cost - 1000 * 0.0000025) < 1e-12
        assert abs(breakdown.output_cost - 500 * 0.00001) < 1e-12
        assert abs(breakdown.total_cost - (1000 * 0.0000025 + 500 * 0.00001)) < 1e-12

    def test_tiered_pricing(self):
        usage = ModelUsage(input=200000, output=1000)
        config = ModelProviderConfig(
            provider_model_id="gemini-1.5-pro",
            provider="google-ai-studio",
            author="google",
            pricing=[
                ModelPricing(threshold=0, input=0.00000125, output=0.000005),
                ModelPricing(threshold=128000, input=0.0000025, output=0.00001),
            ],
        )
        breakdown = calculate_cost_from_registry(usage, config)
        assert breakdown is not None
        # With 200000 input tokens, the total prompt is >= 128000, so higher tier applies
        assert abs(breakdown.input_cost - 200000 * 0.0000025) < 1e-12

    def test_with_cache_multipliers(self):
        usage = ModelUsage(
            input=1000,
            output=500,
            cache_details=CacheDetails(cached_input=500),
        )
        config = ModelProviderConfig(
            provider_model_id="claude-opus-4",
            provider="anthropic",
            author="anthropic",
            pricing=[
                ModelPricing(
                    threshold=0,
                    input=0.000015,
                    output=0.000075,
                    cache_multipliers=CacheMultipliers(
                        cached_input=0.1,
                        write_5m=1.25,
                    ),
                ),
            ],
        )
        breakdown = calculate_cost_from_registry(usage, config)
        assert breakdown is not None
        expected_cached = 500 * 0.000015 * 0.1
        assert abs(breakdown.cached_input_cost - expected_cached) < 1e-12

    def test_thinking_tokens(self):
        usage = ModelUsage(input=1000, output=200, thinking=800)
        config = ModelProviderConfig(
            provider_model_id="o1",
            provider="openai",
            author="openai",
            pricing=[
                ModelPricing(
                    threshold=0,
                    input=0.000015,
                    output=0.00006,
                    thinking=0.00006,
                ),
            ],
        )
        breakdown = calculate_cost_from_registry(usage, config)
        assert breakdown is not None
        assert abs(breakdown.thinking_cost - 800 * 0.00006) < 1e-12

    def test_empty_pricing_returns_none(self):
        usage = ModelUsage(input=100, output=50)
        config = ModelProviderConfig(
            provider_model_id="test",
            provider="test",
            author="test",
            pricing=[],
        )
        breakdown = calculate_cost_from_registry(usage, config)
        assert breakdown is None

    def test_direct_cost_passthrough(self):
        usage = ModelUsage(input=100, output=50, cost=0.0042)
        config = ModelProviderConfig(
            provider_model_id="test",
            provider="openrouter",
            author="test",
            pricing=[ModelPricing(threshold=0, input=0.001, output=0.002)],
        )
        breakdown = calculate_cost_from_registry(usage, config)
        assert breakdown is not None
        assert breakdown.total_cost == 0.0042
