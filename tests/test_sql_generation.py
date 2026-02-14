"""Tests for ClickHouse SQL generation (Step 5)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.types import ModelCostRates, ModelRow, ProviderMapping, TextOperator
from src.sql_generation.clickhouse import (
    generate_price_calc_sql,
    generate_model_filter_sql,
    COST_PRECISION_MULTIPLIER,
)


def _make_providers() -> list[ProviderMapping]:
    return [
        ProviderMapping(
            name="OPENAI",
            pattern=r"^https://api\.openai\.com",
            costs=[
                ModelRow(
                    model=TextOperator(value="gpt-4o", operator="equals"),
                    cost=ModelCostRates(prompt_token=0.0000025, completion_token=0.00001),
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
    ]


class TestGeneratePriceCalcSql:
    def test_generates_valid_sql(self):
        sql = generate_price_calc_sql(_make_providers())
        assert "sum(" in sql
        assert "CASE" in sql
        assert "WHEN" in sql
        assert "request_response_rmt" in sql

    def test_includes_provider_check(self):
        sql = generate_price_calc_sql(_make_providers())
        assert "ANTHROPIC" in sql

    def test_default_provider_in_else(self):
        sql = generate_price_calc_sql(_make_providers())
        assert "gpt-4o" in sql

    def test_in_dollars_divides(self):
        sql = generate_price_calc_sql(_make_providers(), in_dollars=True)
        assert str(COST_PRECISION_MULTIPLIER) in sql

    def test_custom_table(self):
        sql = generate_price_calc_sql(_make_providers(), table="my_table")
        assert "my_table" in sql


class TestGenerateModelFilterSql:
    def test_filter_sql(self):
        rows = [
            ("OPENAI", ModelRow(
                model=TextOperator(value="gpt-4o", operator="equals"),
                cost=ModelCostRates(),
            )),
        ]
        sql = generate_model_filter_sql(rows)
        assert "gpt-4o" in sql
        assert "OPENAI" in sql
