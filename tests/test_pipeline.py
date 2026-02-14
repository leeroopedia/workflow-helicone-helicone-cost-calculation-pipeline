"""Tests for the full pipeline orchestration."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import CostCalculationPipeline
from src.types import ModelCostRates, ModelRow, ProviderMapping, TextOperator
from src.providers.mappings import ProviderMappings


def _make_pipeline() -> CostCalculationPipeline:
    mappings = ProviderMappings([
        ProviderMapping(
            name="OPENAI",
            pattern=r"^https://(us\.)?api\.openai\.com(/|$)",
            costs=[
                ModelRow(
                    model=TextOperator(value="gpt-4o", operator="equals"),
                    cost=ModelCostRates(
                        prompt_token=0.0000025,
                        completion_token=0.00001,
                    ),
                ),
            ],
        ),
        ProviderMapping(
            name="ANTHROPIC",
            pattern=r"^https://api\.anthropic\.com",
            costs=[
                ModelRow(
                    model=TextOperator(value="claude-opus-4", operator="equals"),
                    cost=ModelCostRates(
                        prompt_token=0.000015,
                        completion_token=0.000075,
                    ),
                ),
            ],
        ),
    ])
    return CostCalculationPipeline(provider_mappings=mappings)


class TestPipeline:
    def test_openai_cost(self):
        pipeline = _make_pipeline()
        response = json.dumps({
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        })
        result = pipeline.calculate_cost(
            response_body=response,
            provider_url="https://api.openai.com/v1/chat/completions",
            model="gpt-4o",
        )
        assert result.error is None
        assert result.provider_name == "OPENAI"
        assert result.usage is not None
        assert result.usage.input == 1000
        assert result.usage.output == 500
        expected = 1000 * 0.0000025 + 500 * 0.00001
        assert abs(result.total_cost - expected) < 1e-12

    def test_anthropic_cost(self):
        pipeline = _make_pipeline()
        response = json.dumps({
            "usage": {"input_tokens": 2000, "output_tokens": 800},
        })
        result = pipeline.calculate_cost(
            response_body=response,
            provider_url="https://api.anthropic.com/v1/messages",
            model="claude-opus-4",
        )
        assert result.error is None
        assert result.provider_name == "ANTHROPIC"
        expected = 2000 * 0.000015 + 800 * 0.000075
        assert abs(result.total_cost - expected) < 1e-12

    def test_unknown_provider(self):
        pipeline = _make_pipeline()
        result = pipeline.calculate_cost(
            response_body="{}",
            provider_url="https://unknown.com/v1",
            model="test",
        )
        assert result.error is not None
        assert "Unknown provider" in result.error

    def test_unknown_model(self):
        pipeline = _make_pipeline()
        response = json.dumps({
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        })
        result = pipeline.calculate_cost(
            response_body=response,
            provider_url="https://api.openai.com/v1",
            model="nonexistent-model",
        )
        assert result.error is not None
        assert "No cost data" in result.error

    def test_generate_clickhouse_sql(self):
        pipeline = _make_pipeline()
        sql = pipeline.generate_clickhouse_sql()
        assert "sum(" in sql
        assert "CASE" in sql

    def test_from_config(self):
        config_path = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
        if not config_path.exists():
            return
        pipeline = CostCalculationPipeline.from_config(config_path)
        response = json.dumps({
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        })
        result = pipeline.calculate_cost(
            response_body=response,
            provider_url="https://api.openai.com/v1/chat/completions",
            model="gpt-4o",
        )
        assert result.error is None
        assert result.total_cost > 0
