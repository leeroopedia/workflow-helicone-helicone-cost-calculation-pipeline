#!/usr/bin/env python3
"""
Generate ClickHouse cost SQL expression from provider mappings.

Outputs a SQL CASE expression that can be embedded directly in
ClickHouse analytics queries to compute request costs server-side.

Usage:
    python scripts/generate_sql.py --config config/default.yaml
    python scripts/generate_sql.py --config config/default.yaml --table my_table --no-dollars
    python scripts/generate_sql.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.providers.mappings import ProviderMappings
from src.sql_generation.clickhouse import generate_price_calc_sql

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to pipeline configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--table",
        type=str,
        default="request_response_rmt",
        help="ClickHouse table name (default: request_response_rmt)",
    )
    parser.add_argument(
        "--no-dollars",
        action="store_true",
        help="Do not divide by precision multiplier (output raw integer costs)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Write SQL to a file instead of stdout",
    )

    args = parser.parse_args()

    logger.info("Loading provider mappings from %s", args.config)
    mappings = ProviderMappings.from_yaml(args.config)

    logger.info("Generating ClickHouse cost SQL for table '%s'", args.table)
    sql = generate_price_calc_sql(
        providers=mappings.providers,
        table=args.table,
        in_dollars=not args.no_dollars,
    )

    if args.output:
        Path(args.output).write_text(sql)
        logger.info("SQL written to %s", args.output)
    else:
        print(sql)

    logger.info("SQL generation completed successfully")


if __name__ == "__main__":
    main()
