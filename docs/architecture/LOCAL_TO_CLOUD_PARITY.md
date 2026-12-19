# Local-to-Cloud Platform Parity Matrix

This document defines the architectural parity contract across all three deployment tiers of `databricks-local-platform-mirror`:

1. **Local Mirror (`RuntimeEnv.LOCAL`)** — Loopback-only (`127.0.0.1`) workstation topology operating at **`$0.00`** cloud spend.
2. **Databricks Free Edition (`dev_free_edition`)** — Serverless-only cloud validation tier locked to **`$0.00`** spend and strict portfolio caps (`config/free_edition_quotas.yaml`).
3. **Databricks Enterprise (`prod_enterprise`)** — Production cloud tier governed by Unity Catalog, **HIPAA BAA**, and **Enhanced Security and Compliance (`ESC`)**.

## Component Parity Matrix

| Platform Component | Local Mirror (`RuntimeEnv.LOCAL`) | Databricks Free Edition (`dev_free_edition`) | Databricks Enterprise (`prod_enterprise` — HIPAA BAA + ESC) |
| :--- | :--- | :--- | :--- |
| **Unity Gateway** | FastAPI OpenAI-compatible gateway at `127.0.0.1:4000/v1` (`src/gateway/app.py`). Declarative route aliasing (`config/gateway_routes.yaml`), fail-closed input guardrails (prompt injection, unredacted US SSN PHI, API secrets), atomic QPM/TPM rate limiter, 19-column Zerobus ACID Delta sink (`lakehouse/gateway/inference_logs`), and read-only forwarding to the local open-weight model endpoint (`127.0.0.1:18091/v1`). | Foundation Model APIs pay-per-token routing within `$0.00` free-tier limits. `provisioned_throughput` and `gpu_serving_endpoint` are strictly prohibited. Route aliases map 1:1 to `databricks_prod_equivalent` model IDs. | Managed Databricks AI / Unity Gateway with Unity Catalog governance, enterprise QPM/TPM quotas, Zerobus AI Gateway Inference Tables, audit logging, private connectivity, and **HIPAA BAA + ESC** compliance controls. |
| **Lakebase PostgreSQL 17** | `dbx-lakebase-mirror` (`postgres:17-alpine`) bound strictly to `127.0.0.1:5434`. Idempotently initializes four isolated databases via `docker/initdb.d/01_init_databases.sql`: `mlflow_db`, `lakebase_sessions`, `prior_auth`, and `lakehouse_apps`. Credentials injected at runtime only. | Single shared Managed Lakebase PostgreSQL 17 project (`max_lakebase_projects: 1`, allocated to `project_0`) hosting the four logical databases (`mlflow_db`, `lakebase_sessions`, `prior_auth`, `lakehouse_apps`) on synthetic test data. | Managed Lakebase PostgreSQL 17 projects with high availability, point-in-time recovery, Unity Catalog RBAC & OAuth M2M authentication, CMEK encryption, and **HIPAA BAA + ESC** auditing. |
| **MLflow 3** | `dbx-mlflow3-mirror` at `http://127.0.0.1:5050` backed by `mlflow_db` with `--serve-artifacts` HTTP artifact proxy. Isolated per-instance `MlflowClient` Prompt Registry with uncached downward alias rollback (`prompts:/<name>@<alias>`), deterministic `mlflow.genai.evaluate` scorers, and `ResponsesAgent` 3-span tracing. | Managed MLflow 3 (`MLFLOW_TRACKING_URI=databricks`) with Prompt Registry, `mlflow.genai.evaluate`, and `ResponsesAgent` traces scoped to the `workspace` catalog at `$0.00` spend. | Managed MLflow 3 integrated with Unity Catalog RBAC, governed `@champion`/`@challenger` prompt promotion gates, CI evaluation enforcement, lineage tracking, and **HIPAA BAA + ESC** retention policies. |
| **OTLP/HTTP Tracing** | `dbx-phoenix-otel` bound strictly to `http://127.0.0.1:6007/v1/traces` using custom protobuf `PhoenixOtlpHttpSpanExporter` and `phoenix_mlflow_trace_bridge`. **Zero `:4317` gRPC**: port `4317` is unpublished in Compose and hard-rejected by Contract C1 `FORBIDDEN_PORTS` and endpoint validators. | Native MLflow 3 OTLP/HTTP trace ingestion (`otel_http_tracing_enabled: true`, `otel_grpc_port_4317_allowed: false`). | Managed MLflow 3 Tracing and Unity Catalog trace tables over TLS OTLP/HTTP with PHI scrubbing, ESC encryption controls, and **zero `:4317`** unencrypted gRPC exposure. |
| **Streamable HTTP MCP** | Stateful FastMCP ASGI server mounted at `/mcp` (`stateless_http=False`, reserved loopback port `127.0.0.1:8110`), verified by `McpStreamableHttpComplianceProbe` (`initialize` + `mcp-session-id`, `DELETE /mcp`, `list_tools`, `call_tool`). Legacy `/sse` is explicitly rejected (`404`/`405`). | Streamable HTTP `/mcp` contract verified offline/in-memory and deployable via Databricks Apps (`max_databricks_apps: 3`). Legacy `/sse` and stdio endpoints are forbidden. | Unity Gateway External MCP Servers strictly requiring Streamable HTTP (`/mcp`) with Unity Catalog OAuth credential mediation, audit logging, and deprecated `/sse` rejection under **HIPAA BAA + ESC**. |
| **Hybrid Search** | Deterministic `LocalHybridSearchIndex` (`src/harnesses/search_parity_stub.py`) supporting `ANN` (L2 cosine), `FULL_TEXT` (Okapi BM25), and `HYBRID` (weighted Reciprocal Rank Fusion `k=60`), Databricks Vector Search pre-filters (`=`, `IN`, `NOT`/`!=`, `NOT IN`, `>`, `>=`, `<`, `<=`), last-write-wins `upsert()`, and lossless PyArrow serialization. | Single Databricks AI Search / Vector Search endpoint (`max_ai_search_endpoints: 1`, allocated to `project_1`) preserving identical `ANN`/`FULL_TEXT`/`HYBRID` query modes and metadata pre-filter grammar. | Production Databricks Vector Search Delta Sync endpoints governed by Unity Catalog table ACLs, private networking, and **HIPAA BAA + ESC** data protection. |
| **Serverless PySpark 3.5 + Delta ANSI SQL** | Local PySpark 3.5 + Delta Spark 3.3 on OpenJDK 17 (`spark.driver.host=127.0.0.1`, `spark.driver.bindAddress=127.0.0.1`, `spark.ui.enabled=false`, `spark.sql.ansi.enabled=true`) with deterministic `try`/`finally` `spark.stop()` teardown and `sql/gateway_analytics/usage_and_latency.sql` parity. | Databricks Serverless Compute (`SERVERLESS_ONLY`, `environment_version: "4"`, `STANDARD` performance target), Delta managed tables in `workspace` catalog with `ansi_sql_enabled: true`, UC Volumes allowed, `dbfs:/` root forbidden, Lakeflow Job `max_concurrent_runs: 1`, `PAUSED` schedule, `timeout_seconds: 900`. | Dedicated Serverless SQL Warehouses and Serverless Lakeflow Jobs/Pipelines under governed Unity Catalog schemas, automated DABs promotion, production SLAs, and **HIPAA BAA + ESC** isolation. |

## Network & Port Isolation Invariants

Contract `C1` (`src/contracts/platform.py`) enforces strict loopback isolation and prevents port collisions with host services:

| Category | Ports | Enforcement Rule |
| :--- | :--- | :--- |
| **Canonical Loopback Spine** | `4000`, `5050`, `5434`, `6007`, `18091` | Must bind exclusively to `127.0.0.1` and remain pairwise distinct. |
| **Reserved Downstream App Slots** | `8110`, `8120` | Reserved for Streamable HTTP MCP (`/mcp`) and Databricks App mirrors; verified free by platform probes (`port_8110_free`, `port_8120_free`). |
| **Forbidden Host Ports** | `8080`, `18080`, `18081`, `18090`, `5000`, `5432`, `6006`, `4317` | Hard-rejected by `PlatformConfig.FORBIDDEN_PORTS` and OTLP/MCP endpoint validators. Port `4317` (OTLP/gRPC) is never published or targeted. |

## Environment Switching & Zero-Rewrite Portability

Application code depends only on L0 contracts (`src/contracts/`) and runtime configuration (`src/config.py`):

- **MLflow Tracking URI Resolution:** `PlatformConfig.mlflow_tracking_uri` resolves to `http://127.0.0.1:5050` under `RuntimeEnv.LOCAL` and `"databricks"` under `RuntimeEnv.DATABRICKS`.
- **Gateway Route Aliasing:** Callers always reference logical aliases (`clinical-specialist`, `sql-architect`, `supervisor-rag`, `clinical-verifier`, `edge-router`, `fast-batch`) rather than backend checkpoint identifiers. Internal speculative-draft sidecars (`DRAFT_SIDECAR_INTERNAL`) are blocked from standalone invocation (`403 SIDECAR_ROUTE_FORBIDDEN`).
- **Unified Memory & Spark Mutual Exclusion:** Contract `C6` (`MemoryBudgetPlan`) caps local model weights at `<= 44.0 GiB` and enforces `spark_stopped_verified=True` for any model recipe with `total_weights_gb >= 20.0`.
- **Zero Plaintext Secrets:** Local runtime secrets (`LAKEBASE_POSTGRES_PASSWORD`) are injected via environment variables or macOS Keychain; cloud targets (`dev_free_edition`, `prod_enterprise`) authenticate via OAuth M2M (`DATABRICKS_AUTH_TYPE=oauth-m2m`) with zero embedded credentials.

## Verification Commands

Execute deterministic offline parity checks (no network or live containers required):

```bash
uv run python -m src.cli.doctor --mode offline --json --strict
```

Generate a live loopback C7 parity smoke receipt against the running OrbStack spine and Streamable HTTP `/mcp` endpoint:

```bash
uv run python -m src.cli.doctor --mode live --mcp-url http://127.0.0.1:8110/mcp --receipt-out .cache/parity_receipt.json
```

See [FREE_EDITION_QUOTA_LEDGER.md](FREE_EDITION_QUOTA_LEDGER.md) for the authoritative Free Edition resource budget and the `dev_free_edition` to `prod_enterprise` (HIPAA BAA + ESC) escalation checklist.
