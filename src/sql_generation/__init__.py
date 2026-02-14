"""
Step 5: ClickHouse Cost SQL Generation

Generates SQL CASE/WHEN expressions that embed cost lookup logic directly
into ClickHouse queries, enabling server-side cost computation during
analytics aggregation.

Usage:
    from src.sql_generation import generate_price_calc_sql
    sql = generate_price_calc_sql(mappings, table="request_response_rmt")
"""

from src.sql_generation.clickhouse import (
    generate_price_calc_sql,
    generate_model_filter_sql,
    generate_non_aggregated_price_sql,
)

__all__ = [
    "generate_price_calc_sql",
    "generate_model_filter_sql",
    "generate_non_aggregated_price_sql",
]
