"""Tests for provider identification and mapping (Step 2)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.types import ModelCostRates, ModelRow, ProviderMapping, TextOperator
from src.providers.mappings import ProviderMappings


def _make_mappings() -> ProviderMappings:
    return ProviderMappings([
        ProviderMapping(
            name="OPENAI",
            pattern=r"^https://(us\.)?api\.openai\.com(/|$)",
            costs=[
                ModelRow(
                    model=TextOperator(value="gpt-4o", operator="equals"),
                    cost=ModelCostRates(prompt_token=0.0000025, completion_token=0.00001),
                ),
                ModelRow(
                    model=TextOperator(value="gpt-4-turbo", operator="startsWith"),
                    cost=ModelCostRates(prompt_token=0.00001, completion_token=0.00003),
                ),
            ],
        ),
        ProviderMapping(
            name="ANTHROPIC",
            pattern=r"^https://api\.anthropic\.com",
            costs=[
                ModelRow(
                    model=TextOperator(value="claude-opus-4", operator="equals"),
                    cost=ModelCostRates(prompt_token=0.000015, completion_token=0.000075),
                ),
            ],
        ),
    ])


class TestProviderMappings:
    def test_identify_openai(self):
        mappings = _make_mappings()
        name, costs = mappings.identify("https://api.openai.com/v1/chat/completions")
        assert name == "OPENAI"
        assert len(costs) == 2

    def test_identify_openai_us_region(self):
        mappings = _make_mappings()
        name, _ = mappings.identify("https://us.api.openai.com/v1/chat/completions")
        assert name == "OPENAI"

    def test_identify_anthropic(self):
        mappings = _make_mappings()
        name, costs = mappings.identify("https://api.anthropic.com/v1/messages")
        assert name == "ANTHROPIC"
        assert len(costs) == 1

    def test_identify_unknown(self):
        mappings = _make_mappings()
        name, costs = mappings.identify("https://unknown-provider.com/v1")
        assert name is None
        assert costs == []


class TestTextOperator:
    def test_equals(self):
        op = TextOperator(value="gpt-4o", operator="equals")
        assert op.matches("gpt-4o")
        assert op.matches("GPT-4o")
        assert not op.matches("gpt-4o-mini")

    def test_starts_with(self):
        op = TextOperator(value="gpt-4-turbo", operator="startsWith")
        assert op.matches("gpt-4-turbo")
        assert op.matches("gpt-4-turbo-2024-04-09")
        assert not op.matches("gpt-4o")

    def test_includes(self):
        op = TextOperator(value="turbo", operator="includes")
        assert op.matches("gpt-4-turbo")
        assert op.matches("gpt-3.5-turbo-16k")
        assert not op.matches("gpt-4o")


class TestFromYaml:
    def test_load_default_config(self):
        config_path = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
        if not config_path.exists():
            return  # Skip if config not available
        mappings = ProviderMappings.from_yaml(config_path)
        assert len(mappings.providers) > 0

        # Should identify OpenAI
        name, costs = mappings.identify("https://api.openai.com/v1/chat/completions")
        assert name == "OPENAI"
        assert len(costs) > 0
