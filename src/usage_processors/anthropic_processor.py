"""
Anthropic usage processor.

Extracts token counts from Anthropic Claude response formats, including
streaming (SSE) and non-streaming responses. Handles cache read/write
tokens with ephemeral 5m and 1h breakdowns, as well as web search usage.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from src.types import CacheDetails, ModelUsage
from src.usage_processors.base import BaseUsageProcessor

logger = logging.getLogger(__name__)


class AnthropicUsageProcessor(BaseUsageProcessor):
    """Parses Anthropic Claude API responses."""

    def parse(
        self,
        response_body: str,
        model: str = "",
        is_stream: bool = False,
        request_body: Optional[str] = None,
    ) -> Optional[ModelUsage]:
        try:
            if is_stream:
                return self._parse_stream(response_body)
            else:
                return self._parse_non_stream(response_body)
        except Exception as exc:
            logger.warning("Failed to parse Anthropic usage: %s", exc)
            return None

    def _parse_non_stream(self, response_body: str) -> Optional[ModelUsage]:
        parsed = self._safe_json_parse(response_body)
        if parsed is None:
            return None
        return self._extract_usage(parsed)

    def _parse_stream(self, response_body: str) -> Optional[ModelUsage]:
        lines = response_body.split("\n")
        chunks = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("data: "):
                data_str = line.removeprefix("data: ").strip()
                if data_str == "[DONE]":
                    continue
                try:
                    chunks.append(json.loads(data_str))
                except json.JSONDecodeError:
                    continue

        consolidated = self._consolidate_stream(chunks)
        return self._extract_usage(consolidated)

    @staticmethod
    def _consolidate_stream(chunks: list[dict]) -> dict:
        """
        Merge streaming events to get final usage.

        Anthropic uses ``message_start`` (initial usage) and ``message_delta``
        (final output tokens) events.
        """
        final_usage = None
        for chunk in chunks:
            chunk_type = chunk.get("type", "")
            if chunk_type == "message_start" and isinstance(chunk.get("message"), dict):
                final_usage = chunk["message"].get("usage")
            if chunk_type == "message_delta" and chunk.get("usage"):
                final_usage = {**(final_usage or {}), **chunk["usage"]}
        return {"usage": final_usage}

    def _extract_usage(self, parsed: dict) -> ModelUsage:
        """Extract normalized ModelUsage from a parsed Anthropic response."""
        if not parsed or not isinstance(parsed, dict):
            return ModelUsage()

        # Standard Anthropic response with usage object
        usage = parsed.get("usage")
        if isinstance(usage, dict):
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            cache_read = usage.get("cache_read_input_tokens", 0)

            cache_creation = usage.get("cache_creation") or {}
            write_5m = cache_creation.get("ephemeral_5m_input_tokens", 0)
            write_1h = cache_creation.get("ephemeral_1h_input_tokens", 0)

            # Web search
            server_tool_use = usage.get("server_tool_use") or {}
            web_search_requests = server_tool_use.get("web_search_requests", 0)

            model_usage = ModelUsage(input=input_tokens, output=output_tokens)

            if cache_read > 0 or write_5m > 0 or write_1h > 0:
                model_usage.cache_details = CacheDetails(cached_input=cache_read)
                if write_5m > 0:
                    model_usage.cache_details.write_5m = write_5m
                if write_1h > 0:
                    model_usage.cache_details.write_1h = write_1h

            if web_search_requests > 0:
                model_usage.web_search = web_search_requests

            return model_usage

        # Tool-only token summary at root level
        if "input_tokens" in parsed:
            return ModelUsage(input=parsed.get("input_tokens", 0), output=0)

        return ModelUsage()
