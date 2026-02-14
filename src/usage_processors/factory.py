"""
Usage processor factory (Step 1 entry point).

Selects the appropriate provider-specific usage processor based on
the provider identifier string. Many providers use the OpenAI-compatible
format and share the same processor.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.usage_processors.base import BaseUsageProcessor
from src.usage_processors.openai_processor import OpenAIUsageProcessor
from src.usage_processors.anthropic_processor import AnthropicUsageProcessor

logger = logging.getLogger(__name__)

# Providers that use OpenAI-compatible response format
_OPENAI_COMPATIBLE_PROVIDERS = frozenset({
    "openai", "azure", "baseten", "canopywave", "chutes", "deepinfra",
    "helicone", "mistral", "nebius", "novita", "fireworks", "cerebras",
    "perplexity",
})


def get_usage_processor(provider: str) -> Optional[BaseUsageProcessor]:
    """
    Return the appropriate usage processor for a given provider.

    Args:
        provider: Lowercase provider identifier (e.g. "openai", "anthropic").

    Returns:
        A ``BaseUsageProcessor`` instance, or ``None`` if the provider
        is not recognized.

    Example:
        >>> processor = get_usage_processor("openai")
        >>> usage = processor.parse('{"usage": {"prompt_tokens": 100, ...}}')
    """
    provider_lower = provider.lower()

    if provider_lower in _OPENAI_COMPATIBLE_PROVIDERS:
        return OpenAIUsageProcessor()

    if provider_lower == "anthropic":
        return AnthropicUsageProcessor()

    # Additional processors could be added here for:
    # groq, xai, openrouter, deepseek, vertex, google-ai-studio, bedrock
    # For now, OpenAI-compatible format is used as a reasonable fallback
    # for providers not explicitly listed above.
    logger.debug("No dedicated processor for provider '%s'; returning None", provider)
    return None
