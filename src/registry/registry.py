"""
Model registry with O(1) endpoint lookup (Step 3 alternate path).

The registry stores ``ModelProviderConfig`` entries keyed by
``{model_name}:{provider}`` and ``{provider_model_id}:{provider}``,
enabling constant-time lookups for cost rate resolution.

This mirrors the Helicone registry system in ``packages/cost/models/registry.ts``
and ``packages/cost/models/build-indexes.ts``.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.types import ModelProviderConfig

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    In-memory registry of model-provider configurations.

    Supports two lookup paths:
    1. By canonical model name + provider: ``get_config("claude-opus-4", "anthropic")``
    2. By provider model ID + provider: ``get_config_by_provider_model_id("claude-opus-4-20250514", "anthropic")``
    """

    def __init__(self) -> None:
        # model:provider -> config
        self._by_model_provider: dict[str, ModelProviderConfig] = {}
        # provider_model_id:provider -> config
        self._by_provider_model_id: dict[str, ModelProviderConfig] = {}
        # provider -> set of model names
        self._provider_to_models: dict[str, set[str]] = {}

    def register(
        self,
        model_name: str,
        config: ModelProviderConfig,
    ) -> None:
        """
        Register a model-provider configuration.

        Args:
            model_name: Canonical model name (e.g. "claude-opus-4").
            config: Full pricing configuration for this model at the provider.
        """
        key = f"{model_name}:{config.provider}"
        self._by_model_provider[key] = config

        pmid_key = f"{config.provider_model_id}:{config.provider}"
        self._by_provider_model_id[pmid_key] = config

        if config.provider not in self._provider_to_models:
            self._provider_to_models[config.provider] = set()
        self._provider_to_models[config.provider].add(model_name)

        logger.debug("Registered %s", key)

    def get_config(
        self, model: str, provider: str
    ) -> Optional[ModelProviderConfig]:
        """
        Look up a config by canonical model name and provider.

        Args:
            model: Canonical model name.
            provider: Provider identifier.

        Returns:
            The ``ModelProviderConfig``, or ``None`` if not found.
        """
        return self._by_model_provider.get(f"{model}:{provider}")

    def get_config_by_provider_model_id(
        self, provider_model_id: str, provider: str
    ) -> Optional[ModelProviderConfig]:
        """
        Look up a config by the provider-specific model ID.

        Args:
            provider_model_id: Provider's model identifier string.
            provider: Provider identifier.

        Returns:
            The ``ModelProviderConfig``, or ``None`` if not found.
        """
        return self._by_provider_model_id.get(f"{provider_model_id}:{provider}")

    def get_models_for_provider(self, provider: str) -> set[str]:
        """Return the set of model names registered under a provider."""
        return self._provider_to_models.get(provider, set())

    @property
    def size(self) -> int:
        """Number of model-provider configurations in the registry."""
        return len(self._by_model_provider)

    def __contains__(self, key: str) -> bool:
        return key in self._by_model_provider
