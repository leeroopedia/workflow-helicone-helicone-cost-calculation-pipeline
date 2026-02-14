"""
OpenAI usage processor.

Extracts token counts from OpenAI-compatible response formats, including
the Chat Completions API and the Responses API. Also used as the default
processor for OpenAI-compatible providers (Azure, Fireworks, Mistral,
Cerebras, Perplexity, DeepInfra, etc.).

Handles both streaming (SSE) and non-streaming responses.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from src.types import CacheDetails, ModalityUsage, ModelUsage
from src.usage_processors.base import BaseUsageProcessor

logger = logging.getLogger(__name__)


class OpenAIUsageProcessor(BaseUsageProcessor):
    """Parses OpenAI and OpenAI-compatible provider responses."""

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
            logger.warning("Failed to parse OpenAI usage: %s", exc)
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
            if not line or "OPENROUTER PROCESSING" in line:
                continue
            if line.startswith("event:"):
                continue
            if line == "data: [DONE]":
                continue
            data_str = line.removeprefix("data: ")
            try:
                chunks.append(json.loads(data_str))
            except json.JSONDecodeError:
                continue

        consolidated = self._consolidate_stream(chunks)
        return self._extract_usage(consolidated)

    @staticmethod
    def _consolidate_stream(chunks: list[dict]) -> dict:
        """Find the chunk containing usage data (typically the last one)."""
        # Responses API format: chunk.response.usage
        for chunk in reversed(chunks):
            if isinstance(chunk.get("response"), dict):
                if chunk["response"].get("usage"):
                    return {
                        "usage": chunk["response"]["usage"],
                        "model": chunk["response"].get("model"),
                        "output": chunk["response"].get("output", []),
                    }

        # Chat Completions format: chunk.usage
        for chunk in reversed(chunks):
            if chunk.get("usage"):
                return chunk

        # Fallback: consolidate across chunks
        result: dict = {"usage": None}
        for chunk in chunks:
            if chunk.get("usage"):
                result["usage"] = chunk["usage"]
            elif isinstance(chunk.get("response"), dict) and chunk["response"].get("usage"):
                result["usage"] = chunk["response"]["usage"]
            if chunk.get("model"):
                result["model"] = chunk["model"]
        return result

    def _extract_usage(self, parsed: dict) -> ModelUsage:
        """Extract normalized ModelUsage from a parsed response object."""
        if not parsed or not isinstance(parsed, dict):
            return ModelUsage()

        usage = parsed.get("usage") or {}

        prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0

        prompt_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}

        cached_tokens = prompt_details.get("cached_tokens", 0)
        prompt_audio_tokens = prompt_details.get("audio_tokens", 0)
        completion_audio_tokens = completion_details.get("audio_tokens", 0)
        reasoning_tokens = completion_details.get("reasoning_tokens", 0)

        # Cache write tokens
        cache_write_details = prompt_details.get("cache_write_details")
        cache_write_total = prompt_details.get("cache_write_tokens", 0)
        write_5m = (cache_write_details or {}).get("write_5m_tokens", cache_write_total)
        write_1h = (cache_write_details or {}).get("write_1h_tokens", 0)

        effective_prompt = max(0, prompt_tokens - cached_tokens - prompt_audio_tokens)
        effective_completion = max(0, completion_tokens - completion_audio_tokens - reasoning_tokens)

        model_usage = ModelUsage(input=effective_prompt, output=effective_completion)

        # Cache details
        if cached_tokens > 0 or write_5m > 0 or write_1h > 0:
            model_usage.cache_details = CacheDetails(
                cached_input=cached_tokens,
                write_5m=write_5m,
                write_1h=write_1h,
            )

        # Reasoning / thinking tokens
        if reasoning_tokens > 0:
            model_usage.thinking = reasoning_tokens

        # Modality tokens (new format)
        modality_tokens = usage.get("modality_tokens") or {}
        if modality_tokens.get("audio"):
            audio = modality_tokens["audio"]
            model_usage.audio = ModalityUsage(
                input=audio.get("input_tokens", 0),
                cached_input=audio.get("cached_tokens", 0),
                output=audio.get("output_tokens", 0),
            )
        elif prompt_audio_tokens > 0 or completion_audio_tokens > 0:
            model_usage.audio = ModalityUsage(
                input=prompt_audio_tokens,
                output=completion_audio_tokens,
            )

        if modality_tokens.get("image"):
            img = modality_tokens["image"]
            model_usage.image = ModalityUsage(
                input=img.get("input_tokens", 0),
                cached_input=img.get("cached_tokens", 0),
                output=img.get("output_tokens", 0),
            )

        if modality_tokens.get("video"):
            vid = modality_tokens["video"]
            model_usage.video = ModalityUsage(
                input=vid.get("input_tokens", 0),
                cached_input=vid.get("cached_tokens", 0),
                output=vid.get("output_tokens", 0),
            )

        if modality_tokens.get("file"):
            f = modality_tokens["file"]
            model_usage.file = ModalityUsage(
                input=f.get("input_tokens", 0),
                cached_input=f.get("cached_tokens", 0),
                output=f.get("output_tokens", 0),
            )

        # Prediction tokens
        rejected = completion_details.get("rejected_prediction_tokens", 0)
        accepted = completion_details.get("accepted_prediction_tokens", 0)
        if rejected > 0 or accepted > 0:
            model_usage.output = effective_completion + accepted

        # Web search (Responses API)
        for output_item in parsed.get("output", []):
            if isinstance(output_item, dict) and output_item.get("type") == "web_search_call":
                model_usage.web_search += 1

        # Direct cost passthrough
        if usage.get("cost"):
            model_usage.cost = usage["cost"]

        return model_usage
