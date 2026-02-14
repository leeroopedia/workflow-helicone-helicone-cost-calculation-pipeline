"""
Step 2: Model and Provider Identification

Maps provider API URLs to provider names using regex pattern matching,
and resolves model names within each provider's cost table.

Usage:
    from src.providers import identify_provider, ProviderMappings
    mappings = ProviderMappings.from_yaml("config/default.yaml")
    provider_name, costs = mappings.identify("https://api.openai.com/v1/chat/completions")
"""

from src.providers.mappings import ProviderMappings, identify_provider

__all__ = ["ProviderMappings", "identify_provider"]
