"""
Abstract base class for provider-specific usage processors.

Each provider returns token counts in a different JSON format.
Subclasses implement ``parse`` to handle their provider's specifics
and return a normalized ``ModelUsage`` object.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Optional

from src.types import ModelUsage

logger = logging.getLogger(__name__)


class BaseUsageProcessor(ABC):
    """
    Interface for extracting normalized token usage from LLM responses.

    Args:
        response_body: Raw JSON string of the LLM response.
        model: Model identifier (used by some providers to detect format).
        is_stream: Whether the response is a streaming SSE response.
        request_body: Optional raw request body (for request-time info).

    Returns:
        A ``ModelUsage`` instance, or ``None`` on parse failure.
    """

    @abstractmethod
    def parse(
        self,
        response_body: str,
        model: str = "",
        is_stream: bool = False,
        request_body: Optional[str] = None,
    ) -> Optional[ModelUsage]:
        ...

    @staticmethod
    def _safe_json_parse(text: str) -> Optional[dict]:
        """Parse JSON, returning None on failure."""
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None
