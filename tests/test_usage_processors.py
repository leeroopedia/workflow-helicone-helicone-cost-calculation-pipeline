"""Tests for usage processors (Step 1)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.usage_processors.openai_processor import OpenAIUsageProcessor
from src.usage_processors.anthropic_processor import AnthropicUsageProcessor
from src.usage_processors.factory import get_usage_processor


class TestOpenAIUsageProcessor:
    def test_basic_non_stream(self):
        response = json.dumps({
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
            }
        })
        processor = OpenAIUsageProcessor()
        usage = processor.parse(response, model="gpt-4o")
        assert usage is not None
        assert usage.input == 100
        assert usage.output == 50

    def test_with_cached_tokens(self):
        response = json.dumps({
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 80,
                "prompt_tokens_details": {
                    "cached_tokens": 50,
                },
            }
        })
        processor = OpenAIUsageProcessor()
        usage = processor.parse(response)
        assert usage is not None
        assert usage.input == 150  # 200 - 50
        assert usage.output == 80
        assert usage.cache_details is not None
        assert usage.cache_details.cached_input == 50

    def test_with_reasoning_tokens(self):
        response = json.dumps({
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 200,
                "completion_tokens_details": {
                    "reasoning_tokens": 150,
                },
            }
        })
        processor = OpenAIUsageProcessor()
        usage = processor.parse(response)
        assert usage is not None
        assert usage.input == 100
        assert usage.output == 50  # 200 - 150
        assert usage.thinking == 150

    def test_stream_response(self):
        lines = [
            'data: {"choices": [], "model": "gpt-4o"}',
            'data: {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}',
            "data: [DONE]",
        ]
        response = "\n".join(lines)
        processor = OpenAIUsageProcessor()
        usage = processor.parse(response, is_stream=True)
        assert usage is not None
        assert usage.input == 100
        assert usage.output == 50

    def test_audio_modality_tokens(self):
        response = json.dumps({
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "modality_tokens": {
                    "audio": {
                        "input_tokens": 30,
                        "cached_tokens": 0,
                        "output_tokens": 20,
                    }
                },
            }
        })
        processor = OpenAIUsageProcessor()
        usage = processor.parse(response)
        assert usage is not None
        assert usage.audio is not None
        assert usage.audio.input == 30
        assert usage.audio.output == 20

    def test_empty_response(self):
        processor = OpenAIUsageProcessor()
        usage = processor.parse("{}")
        assert usage is not None
        assert usage.input == 0
        assert usage.output == 0

    def test_invalid_json(self):
        processor = OpenAIUsageProcessor()
        usage = processor.parse("not json")
        assert usage is None


class TestAnthropicUsageProcessor:
    def test_basic_response(self):
        response = json.dumps({
            "usage": {
                "input_tokens": 150,
                "output_tokens": 75,
            }
        })
        processor = AnthropicUsageProcessor()
        usage = processor.parse(response)
        assert usage is not None
        assert usage.input == 150
        assert usage.output == 75

    def test_with_cache(self):
        response = json.dumps({
            "usage": {
                "input_tokens": 200,
                "output_tokens": 100,
                "cache_read_input_tokens": 80,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 30,
                    "ephemeral_1h_input_tokens": 10,
                },
            }
        })
        processor = AnthropicUsageProcessor()
        usage = processor.parse(response)
        assert usage is not None
        assert usage.input == 200
        assert usage.cache_details is not None
        assert usage.cache_details.cached_input == 80
        assert usage.cache_details.write_5m == 30
        assert usage.cache_details.write_1h == 10

    def test_with_web_search(self):
        response = json.dumps({
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "server_tool_use": {
                    "web_search_requests": 3,
                },
            }
        })
        processor = AnthropicUsageProcessor()
        usage = processor.parse(response)
        assert usage is not None
        assert usage.web_search == 3

    def test_stream_response(self):
        lines = [
            'data: {"type": "message_start", "message": {"usage": {"input_tokens": 100}}}',
            'data: {"type": "content_block_delta", "delta": {"text": "Hello"}}',
            'data: {"type": "message_delta", "usage": {"output_tokens": 50}}',
        ]
        response = "\n".join(lines)
        processor = AnthropicUsageProcessor()
        usage = processor.parse(response, is_stream=True)
        assert usage is not None
        assert usage.input == 100
        assert usage.output == 50


class TestGetUsageProcessor:
    def test_openai(self):
        processor = get_usage_processor("openai")
        assert isinstance(processor, OpenAIUsageProcessor)

    def test_anthropic(self):
        processor = get_usage_processor("anthropic")
        assert isinstance(processor, AnthropicUsageProcessor)

    def test_azure_uses_openai(self):
        processor = get_usage_processor("azure")
        assert isinstance(processor, OpenAIUsageProcessor)

    def test_unknown_returns_none(self):
        processor = get_usage_processor("unknown_provider")
        assert processor is None
