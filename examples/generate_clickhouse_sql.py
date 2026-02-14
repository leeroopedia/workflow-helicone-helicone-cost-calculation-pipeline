#!/usr/bin/env python3
"""
Example: Generate a ClickHouse SQL cost expression.

Shows how to create a SQL CASE expression that computes cost
directly in ClickHouse queries for analytics dashboards.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import CostCalculationPipeline


def main():
    pipeline = CostCalculationPipeline.from_config("config/default.yaml")

    sql = pipeline.generate_clickhouse_sql(
        table="request_response_rmt",
        in_dollars=True,
    )

    print("Generated ClickHouse cost SQL expression:")
    print("=" * 60)
    print(sql)
    print("=" * 60)
    print()
    print("Usage in a query:")
    print(f"""
SELECT
    organization_id,
    {sql} as total_cost_usd
FROM request_response_rmt
WHERE created_at >= now() - INTERVAL 30 DAY
GROUP BY organization_id
ORDER BY total_cost_usd DESC
LIMIT 10
""")


if __name__ == "__main__":
    main()
