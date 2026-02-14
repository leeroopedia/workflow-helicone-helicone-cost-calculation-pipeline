# Helicone Cost Calculation Pipeline

> Compute the monetary cost of LLM API requests using provider-specific usage extraction, tiered pricing, and ClickHouse SQL generation.

## Overview

### What is this?

This pipeline calculates how much money each LLM API request costs. When an application sends a request to an LLM provider (OpenAI, Anthropic, Google, etc.), the response contains token usage data in provider-specific formats. This pipeline extracts that usage, matches it against pricing data, and computes the exact cost in USD.

### Why use this?

LLM providers each return usage data in different JSON formats, have different pricing structures (flat rates, tiered pricing, cache discounts), and update their rates frequently. Without a unified system, you'd need to:

- Write custom parsers for each provider's response format
- Maintain a mapping of model names to per-token rates across 35+ providers
- Handle edge cases like cached tokens, reasoning tokens, audio tokens, and image costs
- Generate SQL expressions for server-side cost aggregation in analytics databases

This pipeline handles all of that in a single, tested, extensible system.

### When to use this?

- You're building an LLM observability or monitoring platform
- You need to track and report LLM spending across multiple providers
- You want to compute costs server-side in ClickHouse analytics queries
- You're implementing cost alerts or budget controls for LLM usage

**Example use cases:**

- Calculate the cost of every request flowing through an LLM proxy
- Generate ClickHouse SQL for a cost analytics dashboard
- Compare pricing across providers for the same model family
- Audit LLM spending with per-request cost breakdowns

---

## Quick Start

### Prerequisites

- Python 3.10+
- No external services required (pure computation)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-helicone-helicone-cost-calculation-pipeline.git
cd workflow-helicone-helicone-cost-calculation-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Calculate cost for a single request
python scripts/run_pipeline.py \
    --provider-url "https://api.openai.com/v1/chat/completions" \
    --model "gpt-4o" \
    --response '{"usage": {"prompt_tokens": 1000, "completion_tokens": 500}}'

# Generate ClickHouse SQL expression
python scripts/generate_sql.py --config config/default.yaml
```

### Python API

```python
from src.pipeline import CostCalculationPipeline

pipeline = CostCalculationPipeline.from_config("config/default.yaml")
result = pipeline.calculate_cost(
    response_body='{"usage": {"prompt_tokens": 1000, "completion_tokens": 500}}',
    provider_url="https://api.openai.com/v1/chat/completions",
    model="gpt-4o",
)
print(f"Total cost: ${result.total_cost:.6f}")  # $0.007500
```

---

## Project Structure

```
workflow-helicone-helicone-cost-calculation-pipeline/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Provider cost rates and pipeline settings
├── src/
│   ├── __init__.py
│   ├── types.py                   # Core dataclasses (ModelUsage, CostBreakdown, etc.)
│   ├── pipeline.py                # Pipeline orchestrator (ties all 5 steps together)
│   ├── usage_processors/          # Step 1: Response Usage Extraction
│   │   ├── __init__.py
│   │   ├── base.py                # Abstract base processor interface
│   │   ├── factory.py             # Provider-to-processor mapping
│   │   ├── openai_processor.py    # OpenAI and compatible providers
│   │   └── anthropic_processor.py # Anthropic Claude
│   ├── providers/                 # Steps 2 & 3: Provider ID and Cost Rate Lookup
│   │   ├── __init__.py
│   │   └── mappings.py            # URL pattern matching and rate lookup
│   ├── registry/                  # Steps 3 & 4: Registry-based cost computation
│   │   ├── __init__.py
│   │   ├── registry.py            # O(1) model-provider config lookup
│   │   └── cost_calculator.py     # Legacy and registry cost computation
│   └── sql_generation/            # Step 5: ClickHouse SQL Generation
│       ├── __init__.py
│       └── clickhouse.py          # CASE expression generator
├── scripts/
│   ├── run_pipeline.py            # CLI: calculate cost for a single request
│   └── generate_sql.py            # CLI: generate ClickHouse cost SQL
├── tests/
│   ├── test_usage_processors.py   # 11 tests for usage extraction
│   ├── test_cost_calculation.py   # 10 tests for cost computation
│   ├── test_provider_mappings.py  # 8 tests for provider identification
│   ├── test_sql_generation.py     # 6 tests for SQL generation
│   └── test_pipeline.py           # 6 tests for end-to-end pipeline
└── examples/
    ├── basic_usage.py             # Simple OpenAI cost calculation
    ├── anthropic_with_caching.py  # Anthropic with prompt caching
    └── generate_clickhouse_sql.py # ClickHouse SQL generation
```

**Why this structure?** The pipeline has five distinct processing steps, each with different responsibilities. The directory structure mirrors these steps: `usage_processors/` handles extraction, `providers/` handles identification and legacy lookup, `registry/` handles the new tiered pricing system, and `sql_generation/` handles ClickHouse output. This separation makes it straightforward to add new providers or modify pricing logic without touching unrelated code.

---

## Pipeline Steps

The pipeline processes each LLM request through five sequential steps:

```
Response Body ──► [1] Usage Extraction ──► [2] Provider ID ──► [3] Rate Lookup ──► [4] Cost Computation ──► Cost ($)
                                                                                                            │
Provider Mappings ─────────────────────────────────────────────────────────────► [5] SQL Generation ──► ClickHouse SQL
```

### Step 1: Response Usage Extraction

Parses the raw LLM response body and extracts token counts into a normalized `ModelUsage` structure. Each provider returns usage differently:

- **OpenAI**: `usage.prompt_tokens`, `usage.completion_tokens`, plus `prompt_tokens_details` for cached/audio
- **Anthropic**: `usage.input_tokens`, `usage.output_tokens`, plus `cache_creation` for ephemeral cache tokens
- **Streaming**: Consolidates usage from SSE chunks (final chunk typically contains cumulative usage)

### Step 2: Model and Provider Identification

Matches the provider's API URL against regex patterns to identify which provider served the request. For example, `https://api.openai.com/v1/...` maps to `OPENAI`, `https://api.anthropic.com/...` maps to `ANTHROPIC`.

### Step 3: Cost Rate Lookup

Retrieves per-token cost rates for the identified model. Supports two systems:

- **Legacy**: Flat per-token rates from the provider's cost table, matched by model name
- **Registry**: Tiered pricing with threshold-based rates, cache multipliers, and modality-specific costs

### Step 4: Cost Computation

Multiplies token counts by rates to compute the total cost:

```
totalCost = (inputTokens × inputRate)
          + (outputTokens × outputRate)
          + (cachedTokens × inputRate × cacheReadMultiplier)
          + (cacheWriteTokens × inputRate × cacheWriteMultiplier)
          + (thinkingTokens × thinkingRate)
          + (images × perImageRate)
          + perCallFee
```

All costs are stored as integers (multiplied by 1,000,000,000) to avoid floating-point precision issues in ClickHouse.

### Step 5: ClickHouse Cost SQL Generation

Generates SQL `CASE/WHEN` expressions that embed the complete cost lookup logic directly into ClickHouse queries. This enables server-side cost computation across millions of rows without per-row API calls.

---

## Configuration

### Config File (`config/default.yaml`)

The configuration defines provider URL patterns and per-token cost rates.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `pipeline.cost_precision_multiplier` | Integer multiplier for ClickHouse storage | `1_000_000_000` |
| `pipeline.default_table` | ClickHouse table name | `request_response_rmt` |
| `pipeline.sql_in_dollars` | Divide by multiplier in generated SQL | `true` |
| `providers[].name` | Provider identifier (e.g. `OPENAI`) | — |
| `providers[].pattern` | Regex matching the provider's API URL | — |
| `providers[].costs[].model.value` | Model name or prefix | — |
| `providers[].costs[].model.operator` | Match type: `equals`, `startsWith`, `includes` | `equals` |
| `providers[].costs[].cost.prompt_token` | USD per input token | `0.0` |
| `providers[].costs[].cost.completion_token` | USD per output token | `0.0` |

---

## Detailed Usage

### CLI: Calculate Cost

```bash
# Basic usage
python scripts/run_pipeline.py \
    --provider-url "https://api.openai.com/v1/chat/completions" \
    --model "gpt-4o" \
    --response '{"usage": {"prompt_tokens": 1000, "completion_tokens": 500}}'

# From a response file
python scripts/run_pipeline.py \
    --provider-url "https://api.anthropic.com/v1/messages" \
    --model "claude-opus-4" \
    --response-file response.json

# Streaming response
python scripts/run_pipeline.py \
    --provider-url "https://api.openai.com/v1/chat/completions" \
    --model "gpt-4o" \
    --response-file stream_response.txt \
    --stream
```

### CLI: Generate ClickHouse SQL

```bash
# Default settings
python scripts/generate_sql.py

# Custom table name, output to file
python scripts/generate_sql.py --table my_analytics_table --output cost_sql.sql

# Raw integer costs (no dollar conversion)
python scripts/generate_sql.py --no-dollars
```

### Python API: Registry-Based Cost

```python
from src.types import ModelUsage, CacheMultipliers, ModelPricing, ModelProviderConfig
from src.registry.cost_calculator import calculate_cost_from_registry

usage = ModelUsage(input=5000, output=2000, thinking=800)
config = ModelProviderConfig(
    provider_model_id="claude-opus-4-20250514",
    provider="anthropic",
    author="anthropic",
    pricing=[
        ModelPricing(
            threshold=0,
            input=0.000015,
            output=0.000075,
            thinking=0.000075,
            cache_multipliers=CacheMultipliers(cached_input=0.1, write_5m=1.25),
        ),
    ],
)

breakdown = calculate_cost_from_registry(usage, config)
print(f"Input:    ${breakdown.input_cost:.6f}")
print(f"Output:   ${breakdown.output_cost:.6f}")
print(f"Thinking: ${breakdown.thinking_cost:.6f}")
print(f"Total:    ${breakdown.total_cost:.6f}")
```

---

## Development

### Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

All 45 tests cover the five pipeline steps:

- `test_usage_processors.py` — OpenAI and Anthropic response parsing
- `test_cost_calculation.py` — Legacy and registry-based cost math
- `test_provider_mappings.py` — URL pattern matching and YAML loading
- `test_sql_generation.py` — ClickHouse SQL expression generation
- `test_pipeline.py` — End-to-end pipeline orchestration

### Adding a New Provider

1. Create a new processor in `src/usage_processors/` implementing `BaseUsageProcessor`
2. Register it in `src/usage_processors/factory.py`
3. Add URL pattern and cost data to `config/default.yaml`
4. Add tests in `tests/`

---

## References

- [Helicone](https://github.com/Helicone/helicone) — Source repository
- [Helicone Cost Docs](https://docs.helicone.ai/faq/how-we-calculate-cost) — How Helicone calculates cost
- Source files: `packages/cost/index.ts`, `packages/cost/models/calculate-cost.ts`, `packages/cost/usage/getUsageProcessor.ts`

---

## License

This project is for educational and reference purposes, based on the open-source Helicone project.
