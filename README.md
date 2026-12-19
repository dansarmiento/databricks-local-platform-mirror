# Databricks Local Platform Mirror (`v1.0.0`)

[![CI](https://github.com/dansarmiento/databricks-local-platform-mirror/actions/workflows/ci.yml/badge.svg)](https://github.com/dansarmiento/databricks-local-platform-mirror/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![Cloud Spend](https://img.shields.io/badge/cloud_spend-%240.00-brightgreen.svg)](docs/architecture/FREE_EDITION_QUOTA_LEDGER.md)

A loopback-only (`127.0.0.1`) local mirror of the Databricks AI & Lakehouse platform engineered for **`$0.00` cloud spend** development, deterministic offline CI verification, and zero-rewrite promotion from **Databricks Free Edition (`dev_free_edition`)** to **Databricks Enterprise (`prod_enterprise` with HIPAA BAA + ESC)**.

## Platform Architecture

```mermaid
flowchart TB
    subgraph L3["L3: CLI & Agent Parity Harnesses"]
        CLI["Doctor CLI (src.cli.doctor)"]
        AGENT["MLflow 3 ResponsesAgent & GenAI Eval"]
        MCP["Streamable HTTP MCP (/mcp)"]
        SEARCH["Hybrid Search Parity (ANN + BM25 + RRF)"]
    end

    subgraph L2["L2: Control Plane & Readiness Probes"]
        GW["Local Unity Gateway (127.0.0.1:4000/v1)"]
        PROBES["Health Probes & Quota Ledger (src.probes)"]
    end

    subgraph L1["L1: Storage & Runtime Config"]
        DELTA["Zerobus ACID Delta Sink (19-Column Schema)"]
        CFG["Runtime Settings (src.config)"]
    end

    subgraph L0["L0: Frozen Zero-Dependency Contracts"]
        CONTRACTS["Immutable Contracts C1-C7 & Protocols (src.contracts)"]
    end

    subgraph SPINE["Loopback-Only Local Services (127.0.0.1)"]
        PG["Lakebase Postgres 17 (127.0.0.1:5434)"]
        MLF["MLflow 3 Server (127.0.0.1:5050)"]
        PHX["Arize Phoenix OTLP/HTTP (127.0.0.1:6007/v1/traces)"]
        LLM["Local Open-Weight Model Endpoint (127.0.0.1:18091/v1)"]
        SPARK["PySpark 3.5 + Delta ANSI SQL (OpenJDK 17)"]
    end

    CLI --> PROBES
    AGENT --> GW
    AGENT --> MLF
    AGENT --> PHX
    GW --> DELTA
    GW --> LLM
    PROBES --> PG
    PROBES --> MLF
    PROBES --> PHX
    PROBES --> LLM
    PROBES --> SPARK
    DELTA --> SPARK
    MLF --> PG
    L3 --> L2
    L2 --> L1
    L1 --> L0
```

Imports flow strictly downward (`L3 -> L2 -> L1 -> L0`), enforced by `import-linter` (`exhaustive = true`), with `src.probes` explicitly isolated from `src.gateway`. Frozen Contract `C1` (`PlatformConfig`) enforces loopback-only binding, pairwise distinct ports, a `44.0 GiB` unified memory ceiling, and rejection of forbidden host ports (`8080`, `18080`, `18081`, `18090`, `5000`, `5432`, `6006`, `4317`).

## Loopback Service & Port Allocation

Every local service binds strictly to `127.0.0.1` (never `0.0.0.0`):

| Service | Loopback Endpoint | Role & Platform Parity |
| :--- | :--- | :--- |
| **Local Unity Gateway** | `http://127.0.0.1:4000/v1` | OpenAI-compatible inference control plane with logical route aliasing, fail-closed input guardrails (prompt injection, SSN PHI, API secrets), atomic QPM/TPM rate limiting, and Zerobus-compatible ACID Delta inference logging. |
| **MLflow 3 Tracking & Registry** | `http://127.0.0.1:5050` | Managed MLflow 3 mirror (`dbx-mlflow3-mirror`) backed by PostgreSQL 17 (`mlflow_db`) with `--serve-artifacts` HTTP artifact proxying, Prompt Registry alias rollback (`prompts:/<name>@<alias>`), and `mlflow.genai.evaluate`. |
| **Lakebase PostgreSQL 17** | `127.0.0.1:5434` | Single Postgres 17 container (`dbx-lakebase-mirror`) idempotently hosting four isolated databases: `mlflow_db`, `lakebase_sessions`, `prior_auth`, and `lakehouse_apps`. |
| **Arize Phoenix OTLP/HTTP** | `http://127.0.0.1:6007/v1/traces` | OpenTelemetry OTLP/HTTP protobuf trace collector (`dbx-phoenix-otel`). Strictly HTTP `/v1/traces` only; gRPC port `:4317` is unpublished and rejected by contract. |
| **Local Open-Weight Model Endpoint** | `http://127.0.0.1:18091/v1` | Externally managed, read-only OpenAI-compatible local open-weight model endpoint targeted by the Unity Gateway upstream client. |

Downstream application loopback ports `127.0.0.1:8110` (Streamable HTTP MCP server at `/mcp`) and `127.0.0.1:8120` (Databricks App mirror) remain reserved and unbound by the base spine.

## Quickstart

### Prerequisites
- Python `3.12` and `uv`
- OpenJDK `17` (for local PySpark 3.5 + Delta Lake ANSI SQL execution)
- OrbStack / Docker Compose (for live local spine containers)

### 1. Install Locked Dependencies

```bash
uv sync --locked --group dev
```

### 2. Start the Loopback OrbStack Compose Spine

Copy the environment template to a gitignored `.env.local` file and inject `LAKEBASE_POSTGRES_PASSWORD` at runtime (via macOS Keychain or `.env.local`; never commit credentials):

```bash
cp .env.local.example .env.local
# Edit .env.local to set LAKEBASE_POSTGRES_PASSWORD, then start the spine:
docker compose --env-file .env.local -f docker/docker-compose.yml up -d --build
```

### 3. Run the Platform Doctor CLI

Validate offline contracts, unified memory recipes (`<= 44.0 GiB` ceiling, `>= 20.0 GiB` Spark-stopped rule), and the Free Edition quota ledger with zero network calls:

```bash
uv run python -m src.cli.doctor --mode offline
```

Run the strict machine-readable JSON audit used in CI gates:

```bash
uv run python -m src.cli.doctor --mode offline --json --strict
```

Probe the live loopback spine (`:5434`, `:5050`, `:6007`, optional `:18091`, OpenJDK 17 PySpark, and a Streamable HTTP `/mcp` server) and emit an immutable C7 parity smoke receipt under `.cache/`:

```bash
uv run python -m src.cli.doctor --mode live --mcp-url http://127.0.0.1:8110/mcp --receipt-out .cache/parity_receipt.json
```

### 4. Start the Local Unity Gateway & Run Verification Checks

Launch the Local Unity Gateway on `127.0.0.1:4000`:

```bash
uv run uvicorn src.gateway.app:create_app --factory --host 127.0.0.1 --port 4000
```

Run the full offline verification suite:

```bash
uv run ruff check src tests .agents/hooks
uv run ruff format --check src tests .agents/hooks
uv run basedpyright
uv run lint-imports
uv run pytest -v -m "not live"
```

## `$0.00` Cloud Spend Guarantee

This repository enforces a hard **`$0.00` cloud spend ceiling** (`spend_ceiling_usd: 0.0` in `config/free_edition_quotas.yaml`) across all local and Free Edition workflows:

- **Serverless-Only Compute:** `compute_mode: "SERVERLESS_ONLY"`, `environment_version: "4"`, `default_performance_target: "STANDARD"`, with classic clusters and init scripts strictly disallowed.
- **Portfolio Quota Caps:** Enforced statically and at doctor runtime across all four logical portfolio allocations — maximum **`3`** Databricks Apps, **`1`** AI Search endpoint, **`1`** Lakebase project, and **`1`** active Lakeflow pipeline per type.
- **Forbidden Paid Resources:** Any bundle or job manifest referencing `new_cluster`, `job_cluster_key`, `existing_cluster_id`, `init_scripts`, `provisioned_throughput`, or `gpu_serving_endpoint` fails automated schema and quota validation.

## Dual-Target Databricks Asset Bundles (DABs)

`databricks.yml` and `resources/mirror_smoke_job.yml` define an explicit dual-target promotion path with zero hardcoded workspace URLs or credentials:

| Target | Mode | Compute & Quotas | Security & Compliance Profile |
| :--- | :--- | :--- | :--- |
| **`dev_free_edition`** *(default)* | `development` | `SERVERLESS_ONLY` (`environment_version: "4"`, `STANDARD`), `PAUSED` schedule, `max_concurrent_runs: 1`, `timeout_seconds: 900`, `$0.00` spend cap, 100% synthetic datasets | Free Edition sandbox with zero classic clusters, zero `dbfs:/` root paths, and zero paid serving endpoints |
| **`prod_enterprise`** | `production` | Unity Catalog managed schemas, Unity Gateway model & External MCP routing (`/mcp`), Managed Lakebase PostgreSQL 17, scalable Serverless workloads | **`HIPAA BAA` + `ESC`** (`security_profile: "hipaa_baa_esc"`): OAuth M2M auth, CMEK/PrivateLink readiness, audited inference tables, and PHI redaction |

## Visual Showcase

### Platform Doctor CLI (Offline Strict Audit)

![Platform Doctor CLI offline strict audit](docs/assets/doctor_cli_offline.svg)

Deterministic offline validation (`uv run python -m src.cli.doctor --mode offline --strict`) verifying OpenJDK 17 + PySpark 3.5 + Delta Lake, reserved loopback ports (`:8110`, `:8120`), the Free Edition `$0.00` quota ledger, and the `44.0 GiB` unified memory recipe matrix.

### Local Unity Gateway OpenAPI Control Plane (`127.0.0.1:4000`)

![Local Unity Gateway Swagger OpenAPI UI](docs/assets/unity_gateway_swagger.png)

FastAPI OpenAI-compatible inference gateway (`/healthz`, `/v1/models`, `/v1/chat/completions`) enforcing logical route aliasing, fail-closed input guardrails, atomic QPM/TPM rate limiting, and Zerobus-compatible ACID Delta inference logging.

### MLflow 3 Tracking & Registry Mirror (`127.0.0.1:5050`)

![MLflow 3 Tracking and Registry UI](docs/assets/mlflow3_ui.png)

PostgreSQL 17-backed MLflow 3 server with GenAI evaluation, Prompt Registry alias workflows, and HTTP artifact proxying (`--serve-artifacts`) bound strictly to loopback.

### Arize Phoenix OTLP/HTTP Tracing Dashboard (`127.0.0.1:6007`)

![Arize Phoenix OTLP/HTTP Traces Dashboard](docs/assets/phoenix_otel_ui.png)

Local OpenTelemetry OTLP/HTTP trace collector (`/v1/traces` only; gRPC `:4317` unpublished) capturing trace volume, latency percentiles, and span-level diagnostics for agent runs.

## Architecture & Governance Documentation

- **[Local-to-Cloud Parity Matrix](docs/architecture/LOCAL_TO_CLOUD_PARITY.md)** — Component-by-component mapping across Local Mirror, `dev_free_edition`, and `prod_enterprise` (HIPAA BAA + ESC) for Unity Gateway, Lakebase PostgreSQL 17, MLflow 3, OTLP/HTTP tracing, Streamable HTTP MCP, Hybrid Search, and Serverless PySpark 3.5 + Delta ANSI SQL.
- **[Free Edition Quota Ledger](docs/architecture/FREE_EDITION_QUOTA_LEDGER.md)** — Authoritative quota table mirroring `config/free_edition_quotas.yaml`, Projects 0–3 portfolio allocations, forbidden paid resource guards, and the `dev_free_edition` to `prod_enterprise` (HIPAA BAA + ESC) escalation checklist.
- **[Security Policy](SECURITY.md)** — Loopback-only threat model, credential and secret hygiene guardrails, and vulnerability reporting guidance.
- **[License](LICENSE)** — Released under the Apache License, Version 2.0.
