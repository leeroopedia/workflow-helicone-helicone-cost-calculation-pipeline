"""
ClickHouse SQL CASE expression generator (Step 5).

Translates provider cost mappings into SQL CASE/WHEN expressions that
ClickHouse can evaluate server-side during analytics queries. This avoids
per-row cost lookups and enables efficient aggregation over millions of rows.

The generated SQL references columns like ``prompt_tokens``,
``completion_tokens``, ``prompt_cache_write_tokens``, etc. from the
ClickHouse ``request_response_rmt`` table.

Mirrors ``clickhousePriceCalc()``, ``caseForCost()``, and related functions
from ``packages/cost/index.ts``.
"""

from __future__ import annotations

import logging

from src.types import ModelRow, ProviderMapping

logger = logging.getLogger(__name__)

# Costs stored as integers in ClickHouse, multiplied by this value.
# Dividing by this gives the cost in USD.
COST_PRECISION_MULTIPLIER = 1_000_000_000


def _case_for_cost(
    costs: list[ModelRow],
    table: str,
    multiplier: int,
    use_default_cost: bool = False,
) -> str:
    """
    Generate a SQL CASE expression for a single provider's model costs.

    Each model gets a WHEN clause that computes cost from token columns.
    """
    cases: list[str] = []

    for row in costs:
        cost = row.cost
        parts: list[str] = []

        prompt_m = round(cost.prompt_token * multiplier)
        completion_m = round(cost.completion_token * multiplier)
        prompt_audio_m = round((cost.prompt_audio_token or cost.prompt_token) * multiplier)
        completion_audio_m = round((cost.completion_audio_token or cost.completion_token) * multiplier)
        cache_write_m = round((cost.prompt_cache_write_token or cost.prompt_token) * multiplier)
        cache_read_m = round((cost.prompt_cache_read_token or cost.prompt_token) * multiplier)
        image_m = round(cost.per_image * multiplier)
        per_call_m = round(cost.per_call * multiplier)

        if prompt_m > 0:
            parts.append(f"{prompt_m} * {table}.prompt_tokens")
        if completion_m > 0:
            parts.append(f"{completion_m} * {table}.completion_tokens")
        if prompt_audio_m > 0:
            parts.append(f"{prompt_audio_m} * {table}.prompt_audio_tokens")
        if completion_audio_m > 0:
            parts.append(f"{completion_audio_m} * {table}.completion_audio_tokens")
        if cache_write_m > 0:
            parts.append(f"{cache_write_m} * {table}.prompt_cache_write_tokens")
        if cache_read_m > 0:
            parts.append(f"{cache_read_m} * {table}.prompt_cache_read_tokens")
        if image_m > 0:
            parts.append(str(image_m))
        if per_call_m > 0:
            parts.append(str(per_call_m))

        cost_expr = " + ".join(parts) if parts else "0"

        op = row.model.operator
        val = row.model.value
        if op == "equals":
            condition = f"{table}.model ILIKE '{val}'"
        elif op == "startsWith":
            condition = f"{table}.model LIKE '{val}%'"
        elif op == "includes":
            condition = f"{table}.model ILIKE '%{val}%'"
        else:
            continue

        cases.append(f"    WHEN ({condition}) THEN {cost_expr}")

    else_clause = f"toInt64({table}.cost)" if use_default_cost else "toInt64(0)"

    return (
        "  CASE\n"
        + "\n".join(cases)
        + f"\n    ELSE {else_clause}\n"
        + "  END"
    )


def generate_price_calc_sql(
    providers: list[ProviderMapping],
    table: str = "request_response_rmt",
    in_dollars: bool = True,
    default_provider_name: str = "OPENAI",
) -> str:
    """
    Generate the complete ClickHouse cost aggregation SQL expression.

    This produces a ``sum(CASE ... END)`` expression that computes total
    cost across all providers and models.

    Args:
        providers: List of provider mappings with cost data.
        table: ClickHouse table name.
        in_dollars: If True, divide by precision multiplier to get USD.
        default_provider_name: Provider used as fallback for unknown models.

    Returns:
        A SQL expression string for use in ClickHouse queries.

    Example:
        >>> sql = generate_price_calc_sql(mappings.providers)
        >>> query = f"SELECT organization_id, {sql} as total_cost FROM ..."
    """
    default_provider = None
    non_default = []

    for p in providers:
        if p.name == default_provider_name:
            default_provider = p
        elif p.costs:
            non_default.append(p)

    if not default_provider or not default_provider.costs:
        logger.warning("Default provider '%s' has no costs", default_provider_name)
        return "0"

    provider_cases: list[str] = []
    for p in non_default:
        inner = _case_for_cost(p.costs, table, COST_PRECISION_MULTIPLIER)
        provider_cases.append(
            f"  WHEN ({table}.provider = '{p.name}') THEN ({inner})"
        )

    default_case = _case_for_cost(
        default_provider.costs, table, COST_PRECISION_MULTIPLIER
    )

    divisor = f" / {COST_PRECISION_MULTIPLIER}" if in_dollars else ""

    return (
        "sum(\n"
        "  CASE\n"
        + "\n".join(provider_cases) + "\n"
        + f"    ELSE {default_case}\n"
        + "  END\n"
        + f"){divisor}"
    )


def generate_model_filter_sql(
    models: list[tuple[str, ModelRow]],
    table: str = "request_response_rmt",
) -> str:
    """
    Generate a SQL WHERE clause that filters for specific model/provider combinations.

    Args:
        models: List of (provider_name, model_row) tuples.
        table: ClickHouse table name.

    Returns:
        SQL filter expression.
    """
    model_conditions = []
    providers_set = set()

    for provider_name, row in models:
        providers_set.add(provider_name)
        op = row.model.operator
        val = row.model.value
        if op == "equals":
            model_conditions.append(f"{table}.model = '{val}'")
        elif op == "startsWith":
            model_conditions.append(f"{table}.model LIKE '{val}%'")
        elif op == "includes":
            model_conditions.append(f"{table}.model ILIKE '%{val}%'")

    provider_list = ", ".join(f"'{p}'" for p in providers_set)

    return (
        f"(\n"
        f"  ({' OR '.join(model_conditions)})\n"
        f"  AND\n"
        f"  ({table}.provider IN ({provider_list}))\n"
        f")"
    )


def generate_non_aggregated_price_sql(
    models: list[tuple[str, ModelRow]],
    table: str = "request_response_rmt",
) -> str:
    """
    Generate a non-aggregated CASE expression for per-row cost computation.

    Used for backfilling costs on existing rows.

    Args:
        models: List of (provider_name, model_row) tuples.
        table: ClickHouse table name.

    Returns:
        SQL CASE expression computing per-row cost.
    """
    by_provider: dict[str, list[ModelRow]] = {}
    for provider_name, row in models:
        by_provider.setdefault(provider_name, []).append(row)

    provider_cases = []
    for provider_name, rows in by_provider.items():
        inner = _case_for_cost(rows, table, COST_PRECISION_MULTIPLIER)
        provider_cases.append(
            f"  WHEN ({table}.provider = '{provider_name}') THEN ({inner})"
        )

    return (
        "(\n"
        "  CASE\n"
        + "\n".join(provider_cases) + "\n"
        + "    ELSE 0\n"
        + "  END\n"
        + ")"
    )
