"""
Provider URL pattern matching and model cost lookup (Steps 2 & 3).

The legacy cost system identifies providers by matching the target URL
against a list of regex patterns, then looks up the model in the provider's
cost table using text operators (equals, startsWith, includes).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import yaml

from src.types import (
    ModelCostRates,
    ModelRow,
    ProviderMapping,
    TextOperator,
)

logger = logging.getLogger(__name__)


class ProviderMappings:
    """
    Container for provider URL patterns and their associated cost tables.

    Loaded from YAML configuration or constructed programmatically.
    """

    def __init__(self, providers: list[ProviderMapping]) -> None:
        self._providers = providers
        self._compiled: list[tuple[re.Pattern, ProviderMapping]] = [
            (re.compile(p.pattern), p) for p in providers
        ]

    @classmethod
    def from_yaml(cls, path: str | Path) -> ProviderMappings:
        """
        Load provider mappings from a YAML configuration file.

        Args:
            path: Path to the YAML config file.

        Returns:
            A ``ProviderMappings`` instance.

        Example:
            >>> mappings = ProviderMappings.from_yaml("config/default.yaml")
        """
        path = Path(path)
        with open(path) as f:
            config = yaml.safe_load(f)

        providers_data = config.get("providers", [])
        providers = []
        for p in providers_data:
            costs = []
            for c in p.get("costs", []):
                model_def = c["model"]
                cost_def = c["cost"]
                costs.append(ModelRow(
                    model=TextOperator(
                        value=model_def["value"],
                        operator=model_def.get("operator", "equals"),
                    ),
                    cost=ModelCostRates(
                        prompt_token=cost_def.get("prompt_token", 0.0),
                        completion_token=cost_def.get("completion_token", 0.0),
                        per_image=cost_def.get("per_image", 0.0),
                        per_call=cost_def.get("per_call", 0.0),
                        prompt_cache_write_token=cost_def.get("prompt_cache_write_token", 0.0),
                        prompt_cache_read_token=cost_def.get("prompt_cache_read_token", 0.0),
                        prompt_audio_token=cost_def.get("prompt_audio_token", 0.0),
                        completion_audio_token=cost_def.get("completion_audio_token", 0.0),
                    ),
                ))
            providers.append(ProviderMapping(
                name=p["name"],
                pattern=p["pattern"],
                costs=costs,
            ))
        return cls(providers)

    @property
    def providers(self) -> list[ProviderMapping]:
        return self._providers

    def identify(self, url: str) -> tuple[Optional[str], list[ModelRow]]:
        """
        Identify the provider from a target URL.

        Args:
            url: The LLM provider's API URL.

        Returns:
            Tuple of (provider_name, cost_rows) or (None, []) if no match.
        """
        for pattern, mapping in self._compiled:
            if pattern.search(url):
                return mapping.name, mapping.costs
        return None, []

    def get_default_provider(self) -> Optional[ProviderMapping]:
        """Return the OpenAI provider (used as default fallback)."""
        for p in self._providers:
            if p.name == "OPENAI":
                return p
        return self._providers[0] if self._providers else None


def identify_provider(
    url: str, mappings: ProviderMappings
) -> tuple[Optional[str], list[ModelRow]]:
    """
    Convenience function to identify a provider from a URL.

    Args:
        url: Target LLM API URL.
        mappings: Loaded provider mappings.

    Returns:
        Tuple of (provider_name, cost_rows).
    """
    return mappings.identify(url)
