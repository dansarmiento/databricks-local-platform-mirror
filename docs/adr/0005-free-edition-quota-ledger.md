# ADR-0005: Databricks Free Edition Quota Ledger, Portfolio Caps & Dual-Target Serverless Asset Bundle

- **Status:** Accepted
- **Date:** 2026-12-19
- **Milestone:** M3 — Free Edition Quota Ledger, Platform Doctor CLI, Dual-Target DABs & Public Release Packaging (`v1.0.0`)
- **Repository:** `~/Developer/databricks-local-platform-mirror`
- **Enforcing Artifacts:** `config/free_edition_quotas.yaml`, `src/probes/quota_ledger.py`, `docs/architecture/FREE_EDITION_QUOTA_LEDGER.md`, `databricks.yml`, `resources/mirror_smoke_job.yml`, `.github/workflows/ci.yml`, `tests/m3/test_dabs_and_ci_schema.py`, `tests/m3/test_doctor_cli_offline.py`, `tests/m3/test_release_hygiene.py`

## Context

Milestones M0 through M2 established frozen L0 Pydantic v2 contracts (`C1`–`C7`), a strict four-layer downward import fence (`L3 -> L2 -> L1 -> L0`), fail-closed `PreToolUse` guard hooks, the loopback-only OrbStack container spine, the L2 Local Unity Gateway mirror with a 19-column Zerobus ACID Delta sink, and the L3 MLflow 3 / `ResponsesAgent` / OTLP/HTTP / Streamable HTTP MCP / Hybrid Search parity harnesses (ADR-0001 through ADR-0004).

For the `v1.0.0` release, the platform mirror must enforce an auditable, zero-cost (`$0.00`) bridge between local development and **Databricks Free Edition** while preserving clean, zero-rewrite promotion semantics to **Databricks Enterprise (`HIPAA BAA + ESC`)**. Without machine-enforced quota and bundle boundaries, four failure modes routinely erode Free Edition portfolios:

1. **Silent Paid-Resource Drift:** Adding classic clusters (`new_cluster`, `job_cluster_key`, `existing_cluster_id`), cluster `init_scripts`, `provisioned_throughput`, or `gpu_serving_endpoint` keys into Lakeflow Job or DABs manifests breaks Free Edition compatibility or incurs unexpected cloud spend.
2. **Cross-Project Portfolio Over-Allocation:** Independent portfolio projects compete for scarce account-wide Free Edition ceilings (Databricks Apps, AI Search endpoints, Managed Lakebase PostgreSQL 17 projects, and active Lakeflow declarative pipelines) unless allocations are declared and summed in a single authoritative ledger.
3. **Documentation-to-Config Divergence:** Human-readable quota tables drift away from YAML budgets and bundle variables unless automated offline tests enforce exact numeric parity across YAML, Markdown, and DABs targets.
4. **CI Dependency on Host `databricks` CLI & Live Workspaces:** Validating Databricks Asset Bundles solely via `databricks bundle validate` assumes a preinstalled host CLI binary and live workspace authentication that are unavailable in minimal workstations or zero-credential GitHub Actions CI.

## Decision

Introduce a machine-readable **Free Edition Quota Ledger** (`config/free_edition_quotas.yaml`), an L2 strict Pydantic v2 **Quota Ledger Auditor** (`src/probes/quota_ledger.py`), a synchronized human-readable ledger (`docs/architecture/FREE_EDITION_QUOTA_LEDGER.md`), and a **Dual-Target Serverless Databricks Asset Bundle** (`databricks.yml` + `resources/mirror_smoke_job.yml`) validated strictly offline in CI without requiring the host `databricks` CLI or mutating any frozen repository fence.

---

### 1. Machine-Readable Free Edition Quota Ledger (`config/free_edition_quotas.yaml`)

`config/free_edition_quotas.yaml` (`schema_version: "1.0.0"`) is the single source of truth for `$0.00` Databricks Free Edition constraints:

| Section / Field | Locked Value | Governance Invariant |
| :--- | :--- | :--- |
| `schema_version` | `"1.0.0"` | Strict literal schema version enforced by `FreeEditionQuotaLedger` |
| `edition` | `"databricks_free_edition"` | Target Databricks Free Edition governance tier |
| `spend_ceiling_usd` | `0.0` (`$0.00`) | Hard zero-spend ceiling (`NON_ZERO_SPEND_CEILING` on any value `!= 0.0`) |
| `compute.compute_mode` | `"SERVERLESS_ONLY"` | Serverless compute exclusively; zero classic or all-purpose clusters |
| `compute.classic_clusters_allowed` | `false` | Classic compute declarations fail quota audit |
| `compute.init_scripts_allowed` | `false` | Cluster init scripts are forbidden |
| `compute.serverless_environment_version` | `"4"` | Pinned Databricks Serverless Python environment version `"4"` |
| `compute.default_performance_target` | `"STANDARD"` | Cost-free Serverless `STANDARD` performance target |
| `jobs.max_concurrent_runs` | `1` | Strictly serialized Lakeflow Job execution |
| `jobs.pause_status` | `"PAUSED"` | Scheduled triggers paused by default for `$0.00` safety |
| `jobs.max_job_timeout_seconds` | `900` | Bounded 15-minute job execution ceiling |
| `jobs.allowed_task_types` | `spark_python_task`, `notebook_task`, `python_wheel_task`, `sql_task` | Serverless-compatible task types (`spark_python_task` mandatory) |
| `storage` | `default_catalog: "workspace"`, `DELTA`, `ansi_sql_enabled: true`, `dbfs_root_allowed: false`, `volumes_allowed: true` | Unity Catalog managed Delta + ANSI SQL; zero `dbfs:/` root paths |
| `lakebase` | `postgres_major_version: 17`, `max_projects: 1`, `local_loopback_port: 5434`, 4 managed DBs | Hosts `mlflow_db`, `lakebase_sessions`, `prior_auth`, `lakehouse_apps` |
| `mlflow` | `major_version: 3`, `tracking_uri_cloud: "databricks"`, `tracking_uri_local: "http://127.0.0.1:5050"`, `otel_http_tracing_enabled: true`, `otel_grpc_port_4317_allowed: false` | MLflow 3 + OTLP/HTTP only; gRPC port `4317` hard-forbidden |
| `model_serving` | `provisioned_gpu_endpoints_allowed: false`, `max_provisioned_gpu_endpoints: 0`, `pay_per_token_allowed: true`, `custom_gpu_serving_allowed: false`, `local_gateway_port: 4000` | Zero provisioned GPU serving; pay-per-token / local gateway parity |

#### L2 Quota Auditor (`src/probes/quota_ledger.py`)
`src/probes/quota_ledger.py` stays strictly inside L2 (`src.probes -> L0 src.contracts` only; zero `src.gateway` or `src.harnesses` imports) and provides:

- **Strict Frozen Pydantic v2 Models (`extra="forbid"`, `frozen=True`, `allow_inf_nan=False`):** `FreeEditionQuotaLedger`, `ComputeQuotaPolicy`, `PortfolioCaps`, `PortfolioProjectDeclaration`, `JobsQuotaPolicy`, `StorageQuotaPolicy`, `LakebaseQuotaPolicy`, `MlflowQuotaPolicy`, and `ModelServingQuotaPolicy`.
- **Fail-Closed Evaluation (`load_quota_ledger`, `audit_quota_ledger`, `audit_quota_file`):** Evaluates spend, compute, hard cap ceilings, unique `project_id` declarations, portfolio totals against caps, job/storage/Lakebase/MLflow/serving guardrails, C1 `FORBIDDEN_PORTS` non-overlap, canonical managed database completeness, and mandatory `forbidden_paid_resources` coverage. Returns an immutable `QuotaAuditReport` containing `PortfolioUsageSummary` and structured `QuotaViolation` entries (including `QUOTA_LEDGER_LOAD_ERROR` if YAML loading or schema parsing fails).
- **Synchronized Human-Readable Ledger (`docs/architecture/FREE_EDITION_QUOTA_LEDGER.md`):** Documents every spend, cap, project allocation, subsystem guardrail, forbidden paid resource, and the `dev_free_edition -> prod_enterprise (HIPAA BAA + ESC)` promotion checklist.

---

### 2. Portfolio Hard Caps & Declared Budget Across Projects 0–3

Account-wide Free Edition ceilings (`portfolio_caps`) and per-project declarations (`portfolio_declarations`) are locked so that summed usage fits strictly within every hard cap with zero over-allocation:

| Project ID | Logical Name | Databricks Apps | AI Search Endpoints | Lakebase Projects | Active Lakeflow Pipelines | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `project_0` | `local-platform-mirror-foundation` | `0` | `0` | `1` | `0` | Shared Lakebase Postgres 17 project hosting all 4 logical mirror DBs (`mlflow_db`, `lakebase_sessions`, `prior_auth`, `lakehouse_apps`). |
| `project_1` | `clinical-workflow-agent-app` | `1` | `1` | `0` | `0` | Primary Databricks App and sole AI Search / Vector Search endpoint allocation. |
| `project_2` | `lakehouse-ansi-etl-app` | `1` | `0` | `0` | `1` | Databricks App paired with the sole active Lakeflow declarative pipeline. |
| `project_3` | `observability-eval-workbench-app` | `1` | `0` | `0` | `0` | Third and final Databricks App slot for evaluation and governance review. |
| **Declared Sum** | — | **`3`** (`0+1+1+1`) | **`1`** (`0+1+0+0`) | **`1`** (`1+0+0+0`) | **`1`** (`0+0+1+0`) | Verified by `PortfolioUsageSummary.within_all_caps` |
| **Hard Cap** | — | **`<= 3`** | **`<= 1`** | **`<= 1`** | **`<= 1`** (per type) | Enforced by `FREE_EDITION_MAX_*` constants & YAML caps |

#### Mandatory Forbidden Paid Resources (`REQUIRED_FORBIDDEN_PAID_RESOURCES`)
Every quota ledger and Free Edition bundle must declare and reject all six paid resource keys:
1. `new_cluster`
2. `job_cluster_key`
3. `existing_cluster_id`
4. `init_scripts`
5. `provisioned_throughput`
6. `gpu_serving_endpoint`

(Bundle schema validation additionally rejects `job_clusters` across `databricks.yml` and `resources/mirror_smoke_job.yml`.)

---

### 3. Dual-Target Databricks Asset Bundle (`databricks.yml` & `resources/mirror_smoke_job.yml`)

A single parameterized Databricks Asset Bundle (`bundle.name: databricks-local-platform-mirror`, including `resources/*.yml`) governs both tiers with zero hardcoded workspace host URLs, zero credentials, zero `..` path traversals, and zero `dbfs:/` paths:

| Dimension | `dev_free_edition` (Default Target) | `prod_enterprise` (Enterprise Parity Target) |
| :--- | :--- | :--- |
| **Bundle Target Mode** | `default: true`, `mode: development` | `mode: production` |
| **Workspace Root Path** | `/Workspace/Bundles/${bundle.name}/${bundle.target}` | `/Workspace/Shared/.bundle/${bundle.name}/${bundle.target}` |
| **Edition & Spend** | `databricks_free_edition`, `spend_ceiling_usd: 0.0` | `databricks_enterprise` |
| **Compute & Jobs** | `SERVERLESS_ONLY`, `environment_version: "4"`, `STANDARD`, `job_pause_status: PAUSED`, `max_concurrent_runs: 1` | `SERVERLESS_ONLY`, `environment_version: "4"`, `STANDARD`, `job_pause_status: PAUSED`, `max_concurrent_runs: 1` |
| **Unity Catalog Governance** | `catalog_name: workspace`, `schema_name: mirror_free_edition_synthetic` | `catalog_name: platform_mirror_prod`, `unity_catalog_managed_schemas: unity_governance_prod,gateway_inference_prod,lakebase_audit_prod` |
| **Gateway & External MCP** | `local-unity-gateway-synthetic`, `local-mcp-streamable-http-synthetic` | `unity-gateway-enterprise-router`, `uc-external-mcp-streamable-http` |
| **Lakebase Postgres 17** | `dbx-lakebase-mirror-free` (PG `17`) | `lakebase-managed-pg17-prod` (PG `17`) |
| **Security Profile** | `free_edition_synthetic` (100% synthetic fixtures) | `hipaa_baa_esc` (HIPAA BAA + Enhanced Security and Compliance) |

#### Serverless Lakeflow Job (`resources/mirror_smoke_job.yml`)
`mirror_smoke_job` defines a single Serverless-only `spark_python_task` (`offline_doctor_smoke`) running `${workspace.file_path}/src/cli/doctor.py` with `["--mode", "offline", "--format", "json"]`:
- Enforces `max_concurrent_runs: 1`, `timeout_seconds: 900`, `performance_target: STANDARD`, and `schedule.pause_status: ${var.job_pause_status}`.
- Declares a single `environments` entry (`serverless_py312_v4`, `environment_version: "4"`) pinning 7 exact `==` dependencies matched against frozen `uv.lock`: `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `click==8.5.1`, `rich==15.0.0`, `pyyaml==6.0.5`, `httpx==0.29.0`, and `psycopg[binary]==3.3.10`.

#### Deterministic Offline Bundle Validation Architecture
Because the host `databricks` CLI binary is not assumed on GitHub Actions runners or minimal workstations—and CI runs with zero cloud credentials—bundle correctness is enforced offline through three stacked validators in `tests/m3/test_dabs_and_ci_schema.py`:
1. **`pyyaml` Parsing & Structural Hygiene:** Rejects hardcoded workspace URLs (`databricks` / `dbc-` / `adb-`), `host:` blocks, secret prefixes, `..` traversals, `dbfs:/` references, C1 `FORBIDDEN_PORTS`, and all forbidden classic/paid resource keys.
2. **Strict JSON Schema Draft 2020-12 (`jsonschema.Draft202012Validator`):** Validates `databricks.yml`, `resources/mirror_smoke_job.yml`, and `.github/workflows/ci.yml` with `additionalProperties: False`, locking required fields, `environment_version: "4"`, `STANDARD`, `max_concurrent_runs: 1`, `timeout_seconds: 900`, and `${var.job_pause_status}`.
3. **Official Databricks Python SDK Deserialization (`databricks.sdk.service.jobs.JobSettings.from_dict()`):** Resolves `${bundle.*}`, `${workspace.file_path}`, and `${var.*}` non-mutatingly for both `dev_free_edition` and `prod_enterprise`, asserts zero unresolved `${...}` placeholders remain, and instantiates `JobSettings` directly from locked `databricks-sdk` to verify typed `PerformanceTarget.STANDARD`, `PauseStatus.PAUSED`, `environment_version == "4"`, zero classic cluster attributes, and lockfile-exact dependency pins.

---

### 4. Alternatives Considered

1. **Relying Solely on `databricks bundle validate` in CI:**
   - *Rejected.* Requires installing an external binary outside `uv.lock` and fails or degrades without Databricks workspace profiles/tokens. Offline `pyyaml` + Draft 2020-12 `jsonschema` + `databricks.sdk.service.jobs.JobSettings.from_dict()` runs deterministically in `static-gates` with zero network access while keeping full schema compatibility with the Databricks Jobs API.
2. **Prose-Only Quota Documentation Without Machine-Readable YAML:**
   - *Rejected.* Prose tables cannot be audited programmatically by `src.cli.doctor` or cross-checked against `databricks.yml` and `resources/mirror_smoke_job.yml`. Pairing `config/free_edition_quotas.yaml` with `src/probes/quota_ledger.py` and `tests/m3/test_release_hygiene.py` makes quota drift a build-breaking CI failure.
3. **Separate Bundles for Free Edition vs. Enterprise:**
   - *Rejected.* Duplicating resource definitions across separate bundle roots invites structural drift between dev and prod jobs. A single dual-target `databricks.yml` guarantees that `dev_free_edition` and `prod_enterprise` execute the identical Serverless Lakeflow Job topology parameterized strictly by target variables.

---

### 5. Verification Invariants

| Verification Suite / Gate | Enforced Invariants |
| :--- | :--- |
| `tests/m3/test_dabs_and_ci_schema.py` | Strict JSON Schema validation of `databricks.yml`, `resources/mirror_smoke_job.yml`, and `.github/workflows/ci.yml`; `JobSettings.from_dict()` deserialization across both targets; exact `==` version parity between job dependencies and frozen `uv.lock`; cross-check of DABs variables against `config/free_edition_quotas.yaml` and C1 `FORBIDDEN_PORTS`; verification that `src/cli/doctor.py` exists. |
| `tests/m3/test_doctor_cli_offline.py` | Unit and adversarial tests for `load_quota_ledger`, `audit_quota_ledger`, and `audit_quota_file` (over-cap Apps/AI Search/Lakebase/pipelines, non-zero spend ceiling, classic clusters, unpaused jobs, forbidden ports, missing managed DBs, missing forbidden paid resources, malformed YAML). |
| `tests/m3/test_release_hygiene.py` | Exact numeric alignment between `docs/architecture/FREE_EDITION_QUOTA_LEDGER.md` and `config/free_edition_quotas.yaml` (spend ceiling, compute policy, all four `portfolio_caps`, all four `portfolio_declarations` rows and column sums, Jobs/Lakebase/MLflow/Model Serving parameters, all six `forbidden_paid_resources`, and `HIPAA BAA` + `ESC` escalation tokens). |
| `.github/workflows/ci.yml` | `static-gates` runs `tests/m3/test_release_hygiene.py` and `tests/m3/test_dabs_and_ci_schema.py` on every push/PR to `main`; `offline-tests` runs `uv run python -m src.cli.doctor --mode offline --json --strict`. |

## Consequences

### Positive
- Guarantees an auditable **`$0.00` Free Edition** budget across Projects 0–3 with hard machine-enforced ceilings (`3` Apps, `1` AI Search endpoint, `1` Lakebase PG17 project, `1` active Lakeflow pipeline per type) and zero paid/classic compute drift.
- Provides a clean, single-bundle promotion path from synthetic `dev_free_edition` to governed `prod_enterprise` (`hipaa_baa_esc`) without altering job topology or breaking frozen `pyproject.toml`/`uv.lock` fences.
- Validates DABs and Lakeflow Job manifests strictly offline using locked `pyyaml`, `jsonschema`, and `databricks-sdk` in GitHub Actions CI without workspace credentials or host CLI assumptions.

### Trade-Offs & Operational Notes
- Updating any pinned Python dependency inside `uv.lock` in future post-`v1.0.0` releases requires synchronously updating the 7 pinned versions in `resources/mirror_smoke_job.yml` (enforced automatically by `test_mirror_smoke_job_dependencies_match_uv_lock`).
- Offline `JobSettings.from_dict()` validates Jobs API payload structure and enum types rather than live Databricks workspace permissions or Unity Catalog object existence; live workspace deployment (`databricks bundle validate -t dev_free_edition`) remains an operator-executed step when targeting a real cloud workspace.
