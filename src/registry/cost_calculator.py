"""
Step 4: Cost Computation

Calculates the monetary cost of an LLM request given normalized usage data
and cost rates. Supports both the legacy flat-rate system and the new
registry-based system with tiered pricing and multi-modality costs.

This module implements the core cost formulas from Helicone's
``packages/cost/index.ts`` (costOfPrompt) and
``packages/cost/models/calculate-cost.ts`` (calculateModelCostBreakdown).
"""

from __future__ import annotations

import logging
from typing import Optional

from src.types import (
    CostBreakdown,
    ModelCostRates,
    ModelPricing,
    ModelProviderConfig,
    ModelUsage,
    ModalityCostBreakdown,
    ModalityUsage,
    ModalityPricing,
)
from src.registry.registry import ModelRegistry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Legacy cost computation (flat per-token rates)
# ---------------------------------------------------------------------------

def cost_of_prompt(
    usage: ModelUsage,
    rates: ModelCostRates,
    images: int = 1,
    per_call: int = 1,
) -> Optional[float]:
    """
    Compute total cost using legacy flat per-token rates.

    This mirrors ``costOfPrompt()`` from ``packages/cost/index.ts``.

    Args:
        usage: Normalized token usage from a provider response.
        rates: Per-token cost rates for the model.
        images: Number of images in the request.
        per_call: Number of API calls (usually 1).

    Returns:
        Total cost in USD, or ``None`` if rates are all zero.
    """
    total = 0.0

    # Prompt tokens
    total += usage.input * rates.prompt_token

    # Cache write tokens
    cache = usage.cache_details
    if cache:
        prompt_cache_write = cache.write_5m + cache.write_1h
        if rates.prompt_cache_write_token > 0 and prompt_cache_write > 0:
            effective_write = prompt_cache_write - cache.write_5m - cache.write_1h
            effective_write = max(0, effective_write)
            total += effective_write * rates.prompt_cache_write_token
            if rates.prompt_cache_creation_5m > 0 and cache.write_5m > 0:
                total += cache.write_5m * rates.prompt_cache_creation_5m
            if rates.prompt_cache_creation_1h > 0 and cache.write_1h > 0:
                total += cache.write_1h * rates.prompt_cache_creation_1h
        elif prompt_cache_write > 0:
            total += prompt_cache_write * rates.prompt_token

        # Cache read tokens
        if rates.prompt_cache_read_token > 0 and cache.cached_input > 0:
            total += cache.cached_input * rates.prompt_cache_read_token
        elif cache.cached_input > 0:
            total += cache.cached_input * rates.prompt_token

    # Audio tokens
    if usage.audio:
        if rates.prompt_audio_token > 0 and usage.audio.input > 0:
            total += usage.audio.input * rates.prompt_audio_token
        elif usage.audio.input > 0:
            total += usage.audio.input * rates.prompt_token

    # Completion tokens
    total += usage.output * rates.completion_token

    # Completion audio tokens
    if usage.audio:
        if rates.completion_audio_token > 0 and usage.audio.output > 0:
            total += usage.audio.output * rates.completion_audio_token
        elif usage.audio.output > 0:
            total += usage.audio.output * rates.completion_token

    # Images and per-call fees
    total += images * rates.per_image
    total += per_call * rates.per_call

    return total


# ---------------------------------------------------------------------------
# Registry-based cost computation (tiered pricing)
# ---------------------------------------------------------------------------

def _preprocess_pricing_tiers(sorted_pricing: list[ModelPricing]) -> list[ModelPricing]:
    """
    Fill missing fields in higher tiers from lower tiers.

    Pricing tiers are defined sparsely -- a tier only needs to override
    fields that differ from the previous tier. This function makes each
    tier self-contained by copying forward any missing values.
    """
    import copy
    result = []
    for i, tier in enumerate(sorted_pricing):
        filled = copy.deepcopy(tier)
        if i > 0:
            prev = result[i - 1]
            if filled.input == 0 and prev.input != 0:
                filled.input = prev.input
            if filled.output == 0 and prev.output != 0:
                filled.output = prev.output
            if filled.thinking is None:
                filled.thinking = prev.thinking
            if filled.cache_multipliers is None:
                filled.cache_multipliers = prev.cache_multipliers
            if filled.web_search is None:
                filled.web_search = prev.web_search
            if filled.request is None:
                filled.request = prev.request
        result.append(filled)
    return result


def _get_pricing_tier(
    preprocessed: list[ModelPricing], threshold_value: int
) -> ModelPricing:
    """Return the highest pricing tier whose threshold the value meets."""
    matched = preprocessed[0]
    for tier in preprocessed:
        if threshold_value >= tier.threshold:
            matched = tier
    return matched


def _get_threshold_value(
    provider: str, usage: ModelUsage, cost_field: str
) -> int:
    """
    Compute the threshold comparison value based on provider semantics.

    Different providers define pricing tiers against different usage metrics:
    - Vertex: input cost tiers compare against input tokens
    - Google AI Studio: tiers compare against total prompt length
    - Anthropic: tiers compare against total prompt + cached + cache writes
    """
    if provider == "vertex":
        if cost_field in ("input_cost", "output_cost"):
            return usage.input
        if cost_field == "cached_input_cost":
            return usage.cache_details.cached_input if usage.cache_details else 0
        return 0

    if provider == "google-ai-studio":
        if cost_field in ("input_cost", "output_cost", "cached_input_cost"):
            cached = usage.cache_details.cached_input if usage.cache_details else 0
            return usage.input + cached
        return 0

    if provider == "anthropic":
        if cost_field in ("input_cost", "output_cost"):
            cached = usage.cache_details.cached_input if usage.cache_details else 0
            w5 = usage.cache_details.write_5m if usage.cache_details else 0
            w1 = usage.cache_details.write_1h if usage.cache_details else 0
            return usage.input + cached + w5 + w1
        return 0

    if provider == "xai":
        if cost_field in ("input_cost", "output_cost", "cached_input_cost"):
            cached = usage.cache_details.cached_input if usage.cache_details else 0
            return usage.input + cached
        return 0

    return 0


def _calculate_modality_cost(
    modality_usage: ModalityUsage,
    modality_pricing: Optional[ModalityPricing],
    base_pricing: ModelPricing,
) -> ModalityCostBreakdown:
    """Calculate costs for a single modality (image, audio, video, file)."""
    input_rate = modality_pricing.input if modality_pricing else base_pricing.input
    output_rate = modality_pricing.output if modality_pricing else base_pricing.output

    cached_multiplier = 1.0
    if modality_pricing and modality_pricing.cached_input_multiplier != 1.0:
        cached_multiplier = modality_pricing.cached_input_multiplier
    elif base_pricing.cache_multipliers:
        cached_multiplier = base_pricing.cache_multipliers.cached_input

    return ModalityCostBreakdown(
        input_cost=modality_usage.input * input_rate,
        cached_input_cost=modality_usage.cached_input * input_rate * cached_multiplier,
        output_cost=modality_usage.output * output_rate,
    )


def calculate_cost_from_registry(
    usage: ModelUsage,
    config: ModelProviderConfig,
    request_count: int = 1,
) -> Optional[CostBreakdown]:
    """
    Compute a detailed cost breakdown using registry pricing.

    This mirrors ``calculateModelCostBreakdown()`` from
    ``packages/cost/models/calculate-cost.ts``.

    Args:
        usage: Normalized token usage.
        config: Model-provider configuration from the registry.
        request_count: Number of requests (for per-request pricing).

    Returns:
        A ``CostBreakdown`` with per-component costs, or ``None`` if
        no pricing data is available.
    """
    if not config.pricing:
        return None

    sorted_pricing = sorted(config.pricing, key=lambda p: p.threshold)
    preprocessed = _preprocess_pricing_tiers(sorted_pricing)
    base = preprocessed[0]
    provider = config.provider

    breakdown = CostBreakdown()

    # Input cost
    threshold_val = _get_threshold_value(provider, usage, "input_cost")
    input_tier = _get_pricing_tier(preprocessed, threshold_val)
    breakdown.input_cost = usage.input * input_tier.input

    # Cached input cost
    if usage.cache_details:
        if usage.cache_details.cached_input > 0:
            cached_threshold = _get_threshold_value(provider, usage, "cached_input_cost")
            cached_tier = _get_pricing_tier(preprocessed, cached_threshold)
            multiplier = (
                cached_tier.cache_multipliers.cached_input
                if cached_tier.cache_multipliers
                else 1.0
            )
            breakdown.cached_input_cost = (
                usage.cache_details.cached_input * cached_tier.input * multiplier
            )

        if usage.cache_details.write_5m:
            w5_mult = base.cache_multipliers.write_5m if base.cache_multipliers else 1.0
            breakdown.cache_write_5m_cost = usage.cache_details.write_5m * base.input * w5_mult

        if usage.cache_details.write_1h:
            w1_mult = base.cache_multipliers.write_1h if base.cache_multipliers else 1.0
            breakdown.cache_write_1h_cost = usage.cache_details.write_1h * base.input * w1_mult

    # Output cost
    output_threshold = _get_threshold_value(provider, usage, "output_cost")
    output_tier = _get_pricing_tier(preprocessed, output_threshold)
    breakdown.output_cost = usage.output * output_tier.output

    # Thinking tokens
    if usage.thinking > 0:
        thinking_rate = base.thinking if base.thinking is not None else base.output
        breakdown.thinking_cost = usage.thinking * thinking_rate

    # Modality costs
    modality_map = {
        "image": (usage.image, base.image),
        "audio": (usage.audio, base.audio),
        "video": (usage.video, base.video),
        "file": (usage.file, base.file),
    }
    modality_total = 0.0
    for name, (mod_usage, mod_pricing) in modality_map.items():
        if mod_usage and (mod_usage.input > 0 or mod_usage.cached_input > 0 or mod_usage.output > 0):
            mod_breakdown = _calculate_modality_cost(mod_usage, mod_pricing, base)
            setattr(breakdown, name, mod_breakdown)
            modality_total += mod_breakdown.input_cost + mod_breakdown.cached_input_cost + mod_breakdown.output_cost

    # Web search cost
    if usage.web_search > 0 and base.web_search:
        breakdown.web_search_cost = usage.web_search * base.web_search

    # Per-request cost
    if request_count > 0 and base.request:
        breakdown.request_cost = request_count * base.request

    # Total
    if usage.cost is not None:
        breakdown.total_cost = usage.cost
    else:
        breakdown.total_cost = (
            breakdown.input_cost
            + breakdown.output_cost
            + breakdown.cached_input_cost
            + breakdown.cache_write_5m_cost
            + breakdown.cache_write_1h_cost
            + breakdown.thinking_cost
            + modality_total
            + breakdown.web_search_cost
            + breakdown.request_cost
        )

    return breakdown
