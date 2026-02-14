"""
Step 3 (alternate): Model Registry with O(1) Lookups

The new cost system uses an author/model/endpoint hierarchy with
tiered pricing, cache multipliers, and multi-modality support.

Usage:
    from src.registry import ModelRegistry
    registry = ModelRegistry()
    registry.register("claude-opus-4:anthropic", config)
    config = registry.get_config("claude-opus-4", "anthropic")
"""

from src.registry.registry import ModelRegistry

__all__ = ["ModelRegistry"]
