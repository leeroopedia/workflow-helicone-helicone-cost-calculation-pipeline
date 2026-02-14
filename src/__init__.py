"""
Helicone Cost Calculation Pipeline

A data processing pipeline that computes the monetary cost of LLM API requests
using a dual-tier cost system: legacy provider-based mapping and a model registry
with O(1) lookups, tiered pricing, and ClickHouse SQL generation.
"""

__version__ = "1.0.0"
