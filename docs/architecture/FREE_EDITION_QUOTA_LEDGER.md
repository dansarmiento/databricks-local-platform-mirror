# Databricks Free Edition Quota Ledger

This ledger is the human-readable companion to `config/free_edition_quotas.yaml`, enforced offline and in CI by `src.probes.quota_ledger` and `uv run python -m src.cli.doctor --mode offline --json --strict`.

## Spend & Compute Policy

| Policy Parameter | Configured Value | Enforcement Guarantee |
| :--- | :--- | :--- |
| `schema_version` | `"1.0.0"` | Locked quota ledger schema version |
| `edition` | `"databricks_free_edition"` | Target Databricks Free Edition governance tier |
| `spend_ceiling_usd` | `0.0` (`$0.00`) | Hard **`$0.00`** cloud spend ceiling across all dev/validation runs |
| `compute.compute_mode` | `"SERVERLESS_ONLY"` | Strictly Serverless compute; zero classic or all-purpose clusters |
| `compute.classic_clusters_allowed` | `false` | Classic compute declarations fail schema & quota validation |
| `compute.init_scripts_allowed` | `false` | Cluster init scripts are forbidden |
| `compute.serverless_environment_version` | `"4"` | Pinned Databricks Serverless `environment_version: "4"` |
| `compute.default_performance_target` | `"STANDARD"` | Cost-free Serverless `STANDARD` performance target |

## Hard Portfolio Caps (`portfolio_caps`)

| Resource Cap Key | Hard Cap | Scope |
| :--- | :---: | :--- |
| `max_databricks_apps` | `3` | Total concurrent Databricks Apps across the portfolio |
| `max_ai_search_endpoints` | `1` | Total Databricks AI Search / Vector Search endpoints |
| `max_lakebase_projects` | `1` | Total Managed Lakebase PostgreSQL 17 projects |
| `max_active_lakeflow_pipelines_per_type` | `1` | Maximum active Lakeflow declarative pipelines per pipeline type |

## Portfolio Allocation Table (Projects 0–3)

Allocations across Projects 0–3 sum strictly within every Free Edition cap with zero over-allocation:

| Project ID | Logical Name | Databricks Apps | AI Search Endpoints | Lakebase Projects | Active Lakeflow Pipelines | Allocation Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `project_0` | `local-platform-mirror-foundation` | 0 | 0 | 1 | 0 | Shared Lakebase Postgres 17 project hosting all four logical mirror databases. |
| `project_1` | `clinical-workflow-agent-app` | 1 | 1 | 0 | 0 | Primary Databricks App and sole AI Search / Vector Search endpoint allocation. |
| `project_2` | `lakehouse-ansi-etl-app` | 1 | 0 | 0 | 1 | Databricks App paired with the sole active Lakeflow declarative pipeline. |
| `project_3` | `observability-eval-workbench-app` | 1 | 0 | 0 | 0 | Third and final Databricks App slot for evaluation and governance review. |
| **Total Allocated** | — | **3** | **1** | **1** | **1** | `0+1+1+1=3`, `0+1+0+0=1`, `1+0+0+0=1`, `0+0+1+0=1` |
| **Hard Cap** | — | **3** | **1** | **1** | **1** | Validated by `config/free_edition_quotas.yaml` |

## Runtime Subsystem Guardrails

### Jobs (`jobs`)
- `max_concurrent_runs`: `1`
- `pause_status`: `"PAUSED"`
- `max_job_timeout_seconds`: `900`
- `allowed_task_types`: `spark_python_task`, `notebook_task`, `python_wheel_task`, `sql_task`

### Storage (`storage`)
- `default_catalog`: `"workspace"`
- `managed_table_format`: `"DELTA"`
- `ansi_sql_enabled`: `true`
- `dbfs_root_allowed`: `false`
- `volumes_allowed`: `true`

### Lakebase (`lakebase`)
- `postgres_major_version`: `17`
- `max_projects`: `1`
- `local_loopback_port`: `5434`
- `managed_databases`: `mlflow_db`, `lakebase_sessions`, `prior_auth`, `lakehouse_apps`

### MLflow (`mlflow`)
- `major_version`: `3`
- `tracking_uri_cloud`: `"databricks"`
- `tracking_uri_local`: `"http://127.0.0.1:5050"`
- `prompt_registry_enabled`: `true`
- `otel_http_tracing_enabled`: `true`
- `otel_grpc_port_4317_allowed`: `false`

### Model Serving (`model_serving`)
- `provisioned_gpu_endpoints_allowed`: `false`
- `max_provisioned_gpu_endpoints`: `0`
- `pay_per_token_allowed`: `true`
- `custom_gpu_serving_allowed`: `false`
- `local_gateway_port`: `4000`

## Forbidden Paid Resources (`forbidden_paid_resources`)

Any Databricks Asset Bundle, Lakeflow Job manifest, or serving configuration declaring one of the following paid resource keys is rejected under `dev_free_edition`:

- `new_cluster`
- `job_cluster_key`
- `existing_cluster_id`
- `init_scripts`
- `provisioned_throughput`
- `gpu_serving_endpoint`

## Escalation Checklist: `dev_free_edition` -> `prod_enterprise` (HIPAA BAA + ESC)

Use this checklist before promoting workloads from the `$0.00` synthetic `dev_free_edition` target to `prod_enterprise`:

1. **Compliance & Account Prerequisites**
   - [ ] Provision a Databricks Enterprise workspace with an executed **HIPAA BAA** and **Enhanced Security and Compliance (`ESC`)** enabled (`security_profile: "hipaa_baa_esc"`).
   - [ ] Configure Customer-Managed Keys (CMEK), PrivateLink / VPC network isolation, and account-level audit log delivery.
2. **Identity & Secret Governance**
   - [ ] Replace developer tokens with Unity Catalog service principals using OAuth M2M (`DATABRICKS_AUTH_TYPE=oauth-m2m`); verify zero static credentials exist in bundles or CI logs.
   - [ ] Bind least-privilege Unity Catalog RBAC grants across production catalogs, schemas, volumes, and External MCP connections.
3. **Data & PHI Controls**
   - [ ] Confirm `dev_free_edition` remains strictly on 100% synthetic fixtures; enable regulated/PHI datasets exclusively inside governed `prod_enterprise` Unity Catalog schemas.
   - [ ] Verify Zerobus AI Gateway Inference Table redaction (`[REDACTED_SSN]`, `[REDACTED_SECRET]`, `[REDACTED_BLOCKED]`) and Delta retention policies.
4. **Compute, Serving & Quota Promotion**
   - [ ] Approve production budgets before enabling scaled Databricks Apps (`> 3`), additional Vector Search endpoints (`> 1`), high-availability Managed Lakebase PostgreSQL 17 projects (`> 1`), or `provisioned_throughput` endpoints.
   - [ ] Keep Serverless compute (`environment_version: "4"`) and `spark.sql.ansi.enabled=true` enabled; never reintroduce `dbfs:/` root paths or unapproved `init_scripts`.
5. **Observability & Pre-Promotion Verification**
   - [ ] Confirm MLflow 3 Prompt Registry `@champion` aliases and `mlflow.genai.evaluate` threshold gates pass with zero failures.
   - [ ] Verify OTLP/HTTP trace export (`otel_http_tracing_enabled: true`) with zero `:4317` gRPC exposure.
   - [ ] Run `uv run python -m src.cli.doctor --mode offline --json --strict` and the full CI `static-gates` + `offline-tests` pipeline prior to bundle deployment.

See [LOCAL_TO_CLOUD_PARITY.md](LOCAL_TO_CLOUD_PARITY.md) for the full component parity matrix across Local Mirror, `dev_free_edition`, and `prod_enterprise`.
