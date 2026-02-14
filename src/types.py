"""
Core type definitions for the cost calculation pipeline.

These dataclasses mirror the TypeScript interfaces from the Helicone source
and provide type-safe representations of usage data, cost rates, and breakdowns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Usage types (Step 1 output)
# ---------------------------------------------------------------------------

@dataclass
class ModalityUsage:
    """Token counts for a single modality (image, audio, video, file)."""

    input: int = 0
    cached_input: int = 0
    output: int = 0


@dataclass
class CacheDetails:
    """Token counts related to prompt caching."""

    cached_input: int = 0
    write_5m: int = 0
    write_1h: int = 0


@dataclass
class ModelUsage:
    """
    Normalized usage extracted from an LLM provider response.

    This is the unified structure that every provider-specific UsageProcessor
    produces. It captures prompt/completion token counts plus optional
    modality-specific breakdowns and cache details.
    """

    input: int = 0
    output: int = 0
    cache_details: Optional[CacheDetails] = None
    thinking: int = 0

    image: Optional[ModalityUsage] = None
    audio: Optional[ModalityUsage] = None
    video: Optional[ModalityUsage] = None
    file: Optional[ModalityUsage] = None

    web_search: int = 0

    # Direct USD cost passthrough (e.g. OpenRouter)
    cost: Optional[float] = None


# ---------------------------------------------------------------------------
# Cost rate types (Step 3 output)
# ---------------------------------------------------------------------------

@dataclass
class ModelCostRates:
    """
    Per-token cost rates for a single model at a specific provider.

    All values are in USD per token.
    """

    prompt_token: float = 0.0
    completion_token: float = 0.0
    per_image: float = 0.0
    per_call: float = 0.0
    prompt_cache_write_token: float = 0.0
    prompt_cache_read_token: float = 0.0
    prompt_audio_token: float = 0.0
    completion_audio_token: float = 0.0
    prompt_cache_creation_5m: float = 0.0
    prompt_cache_creation_1h: float = 0.0


@dataclass
class TextOperator:
    """Matching operator for model name lookup."""

    value: str
    operator: str = "equals"  # "equals" | "startsWith" | "includes"

    def matches(self, model: str) -> bool:
        model_lower = model.lower()
        value_lower = self.value.lower()
        if self.operator == "equals":
            return model_lower == value_lower
        elif self.operator == "startsWith":
            return model_lower.startswith(value_lower)
        elif self.operator == "includes":
            return value_lower in model_lower
        return False


@dataclass
class ModelRow:
    """A model entry in a provider's cost table."""

    model: TextOperator
    cost: ModelCostRates


# ---------------------------------------------------------------------------
# Cost breakdown types (Step 4 output)
# ---------------------------------------------------------------------------

@dataclass
class ModalityCostBreakdown:
    """Per-modality cost breakdown."""

    input_cost: float = 0.0
    cached_input_cost: float = 0.0
    output_cost: float = 0.0


@dataclass
class CostBreakdown:
    """
    Detailed cost breakdown for a single LLM request.

    Every field is in USD. The ``total_cost`` is the sum of all component costs.
    """

    input_cost: float = 0.0
    output_cost: float = 0.0
    cached_input_cost: float = 0.0
    cache_write_5m_cost: float = 0.0
    cache_write_1h_cost: float = 0.0
    thinking_cost: float = 0.0

    image: Optional[ModalityCostBreakdown] = None
    audio: Optional[ModalityCostBreakdown] = None
    video: Optional[ModalityCostBreakdown] = None
    file: Optional[ModalityCostBreakdown] = None

    web_search_cost: float = 0.0
    request_cost: float = 0.0
    total_cost: float = 0.0


# ---------------------------------------------------------------------------
# Provider mapping types (Step 2)
# ---------------------------------------------------------------------------

@dataclass
class ProviderMapping:
    """
    Maps a provider's URL pattern to its name and cost table.

    The ``pattern`` is a regex string that matches the provider's API base URL.
    """

    name: str
    pattern: str
    costs: list[ModelRow] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Registry pricing types (new system)
# ---------------------------------------------------------------------------

@dataclass
class CacheMultipliers:
    """Multipliers applied to base input rate for cached tokens."""

    cached_input: float = 1.0
    write_5m: float = 1.0
    write_1h: float = 1.0


@dataclass
class ModalityPricing:
    """Per-token pricing for a single modality."""

    input: float = 0.0
    output: float = 0.0
    cached_input_multiplier: float = 1.0


@dataclass
class ModelPricing:
    """
    A single pricing tier from the model registry.

    The ``threshold`` indicates the minimum token count (prompt length) at which
    this tier's rates apply. Models with tiered pricing use ascending thresholds,
    e.g. threshold=0 for base rate and threshold=128000 for extended context.
    """

    threshold: int = 0
    input: float = 0.0
    output: float = 0.0
    thinking: Optional[float] = None
    cache_multipliers: Optional[CacheMultipliers] = None
    web_search: Optional[float] = None
    request: Optional[float] = None
    image: Optional[ModalityPricing] = None
    audio: Optional[ModalityPricing] = None
    video: Optional[ModalityPricing] = None
    file: Optional[ModalityPricing] = None


@dataclass
class ModelProviderConfig:
    """
    Complete pricing configuration for a model at a specific provider.

    The key in the registry is ``{model_name}:{provider}``, e.g.
    ``claude-opus-4:anthropic``.
    """

    provider_model_id: str
    provider: str
    author: str
    pricing: list[ModelPricing] = field(default_factory=list)
    context_length: int = 0
    max_completion_tokens: int = 0
