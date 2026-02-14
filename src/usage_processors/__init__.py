"""
Step 1: Response Usage Extraction

Provider-specific processors that parse raw LLM response bodies and extract
normalized token usage into a unified ``ModelUsage`` structure.

Usage:
    processor = get_usage_processor("openai")
    if processor:
        usage = processor.parse(response_body, model="gpt-4o", is_stream=False)
"""

from src.usage_processors.factory import get_usage_processor
from src.usage_processors.base import BaseUsageProcessor

__all__ = ["get_usage_processor", "BaseUsageProcessor"]
