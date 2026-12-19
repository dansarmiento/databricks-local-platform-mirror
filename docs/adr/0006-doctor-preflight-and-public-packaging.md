# ADR-0006: Platform Doctor Preflight CLI, L2 Probe Isolation, C7 Receipt Integrity & Public Release Packaging

- **Status:** Accepted
- **Date:** 2026-12-19
- **Milestone:** M3 — Free Edition Quota Ledger, Platform Doctor CLI, Dual-Target DABs & Public Release Packaging (`v1.0.0`)
- **Repository:** `~/Developer/databricks-local-platform-mirror`
- **Enforcing Artifacts:** `src/cli/__init__.py`, `src/cli/doctor.py`, `src/probes/__init__.py`, `src/probes/models.py`, `src/probes/service_probes.py`, `src/probes/runtime_probes.py`, `src/probes/mcp_probe.py`, `src/probes/runner.py`, `.github/workflows/ci.yml`, `README.md`, `docs/architecture/LOCAL_TO_CLOUD_PARITY.md`, `docs/architecture/FREE_EDITION_QUOTA_LEDGER.md`, `tests/m3/`

## Context

With L0 contracts (`C1`–`C7`), L1 storage/config, L2 Local Unity Gateway, and L3 MLflow 3 / MCP / Hybrid Search harnesses completed in Milestones M0–M2, downstream projects and CI pipelines need a single deterministic preflight entrypoint—a **Platform Doctor CLI**—that can:

1. Validate offline contracts, Free Edition quotas, unified memory recipes, OpenJDK 17 / PySpark 3.5 / Delta metadata, and reserved loopback ports with **zero network calls** (including inside Ubuntu Linux CI and Databricks Serverless `spark_python_task` runs).
2. Probe the live loopback OrbStack spine (`:5434`, `:5050`, `:6007`), optional `:18091` upstream model server, opt-in `:4000` Unity Gateway, and live Streamable HTTP `/mcp` servers—producing an immutable, schema-validated L0 C7 `ParitySmokeReceipt` without fabricating live proofs offline.
3. Preserve all frozen repository fences (`pyproject.toml`, `uv.lock`, `src/contracts/`, `.importlinter`, `.agents/hooks.json`, and M0–M2 modules) without adding dependencies or `[project.scripts]` console entrypoints.
4. Package the repository cleanly for public release (`v1.0.0`) with executive architecture documentation, a two-job offline Ubuntu + Temurin OpenJDK 17 CI pipeline, and automated two-scope hygiene tests guarding against secret, home-path, sibling-repo, raw-runtime, and internal-jargon leakage.

## Decision

Implement the L3 Platform Doctor CLI (`uv run python -m src.cli.doctor`) backed by a modular, strictly isolated L2 probe layer (`src/probes/*`), paired with Ubuntu/Temurin 17 GitHub Actions CI (`.github/workflows/ci.yml`) and two-scope public release packaging (`README.md`, `docs/architecture/*.md`, `tests/m3/test_release_hygiene.py`).

---

### 1. CLI Architecture & Strict Four-Layer Fence Compliance

- **Module Entrypoint (`uv run python -m src.cli.doctor`):** Built on locked `click` and `rich` without touching frozen `pyproject.toml` or `uv.lock` (no `[project.scripts]` additions). `src/cli/__init__.py` resolves `doctor_main` and `render_doctor_table` lazily via module `__getattr__` so `python -m src.cli.doctor` executes cleanly with zero `runpy` pre-import warnings.
- **Strict `.importlinter` Discipline:**
  - `L3 src.cli` imports only from `L2 src.probes` and `L0 src.contracts` (zero imports from `src.harnesses`).
  - `L2 src.probes` imports only from `L1 src.config` and `L0 src.contracts` (explicitly forbidden by `probes_no_gateway` from importing `src.gateway`, and strictly forbidden from importing `L3 src.harnesses`). Consequently, `audit_memory_recipes()` validates `config/gateway_routes.yaml` directly via `pyyaml` and frozen L0 `ModelRoutePolicy` / `MemoryBudgetPlan` rather than importing `src.gateway.route_registry`.
- **9 Non-Mutating Probes Implementing Frozen L0 `HealthProbeProtocol`:**

| # | Canonical `service_name` | Probe Class (`src/probes/`) | Mode | Verification Behavior |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `postgres_17` | `Postgres17Probe` | Live | Connects read-only via `psycopg.conninfo.make_conninfo(...)`, checks `SHOW server_version_num` (`>= 170000`) and all `4/4` managed DBs (`mlflow_db`, `lakebase_sessions`, `prior_auth`, `lakehouse_apps`). |
| 2 | `mlflow_3` | `Mlflow3Probe` | Live | Read-only `GET http://127.0.0.1:5050/health` (`200 OK` -> `HEALTHY`). |
| 3 | `phoenix_otel` | `PhoenixOtelProbe` | Live | Read-only `GET http://127.0.0.1:6007/healthz` (`200 OK` -> `HEALTHY`, OTLP/HTTP `/v1/traces` only). |
| 4 | `unity_gateway` | `UnityGatewayProbe` | Live (opt-in `--include-gateway`) | Read-only `GET http://127.0.0.1:4000/healthz`; validates JSON object with `status in ('ok', 'healthy')`, `loaded_routes` list, and `delta_sink_healthy is True`. |
| 5 | `rapid_mlx` | `RapidMlxProbe` | Live (optional per C7) | Read-only `GET http://127.0.0.1:18091/v1/models`; validates OpenAI `data` list without starting or mutating the server. |
| 6 | `openjdk_17_spark` | `OpenJdk17SparkProbe` | Offline & Live | Local: checks OpenJDK 17 + `pyspark 3.5.x` + `delta-spark 3.2.x/3.3.x` metadata (zero JVM launch). Databricks Serverless: short-circuits `HEALTHY` on Spark Connect. |
| 7 | `port_8110_free` | `Port8110FreeProbe` | Offline & Live | Fail-closed dual-stack loopback check ensuring reserved MCP port `8110` has no conflicting listener. |
| 8 | `port_8120_free` | `Port8120FreeProbe` | Offline & Live | Fail-closed dual-stack loopback check ensuring reserved Databricks App port `8120` has no conflicting listener. |
| 9 | `mcp_streamable_http` | `LightweightMcpStreamableHttpProbe` | Live (when `--mcp-url` supplied) | Self-contained `httpx`-only Streamable HTTP probe (zero `src.harnesses` imports): validates loopback non-SSE URL, `POST` JSON-RPC `initialize` (`mcp-session-id` + negotiated `mcp-protocol-version`, default `2025-11-25`), `DELETE` session teardown (`200`/`202`/`204`), and negative `GET /sse` rejection (`404`/`405`). |

---

### 2. Strict C7 `ParitySmokeReceipt` Integrity & Unified Exit Semantics

To eliminate silent false passes or receipt/stdout divergence, M3 locks six receipt integrity invariants across `src/probes/runner.py` and `src/cli/doctor.py`:

1. **Zero Offline Receipt Fabrication:** In `--mode offline`, supplying either `--receipt-out` or `--mcp-url` fails immediately with `click.UsageError`. Independently, `build_parity_smoke_receipt()` refuses any non-`DoctorMode.LIVE` report with `ValueError`.
2. **Mandatory MCP Verification for Live Receipts:** Passing `--receipt-out` in `--mode live` requires `--mcp-url` so `mcp_streamable_http_verified` is grounded in a real Streamable HTTP handshake rather than defaulting silently to `False`.
3. **Unified Immutable `effective_report`:** After persisting a C7 receipt via `write_parity_smoke_receipt()`, the CLI constructs an immutable `effective_report = report.model_copy(update=...)`. If `receipt.passed` is `False`, `effective_report` sets `receipt_passed=False`, `passed=False`, `strict_passed=False`, and appends an explicit receipt-failure error—guaranteeing that CLI exit code (`0` vs `1`), stdout JSON (`receipt_passed`), Rich terminal output (`render_doctor_table`), and the on-disk C7 JSON file never disagree.
4. **Strict `databases_verified` Gating:** `Postgres17Probe.last_verified_databases` is populated **only** when the probe achieves `ServiceStatus.HEALTHY` (PostgreSQL major version `>= 17` AND all `4/4` managed databases confirmed); `build_parity_smoke_receipt()` additionally gates `databases_verified` on `postgres_probe.status == ServiceStatus.HEALTHY`.
5. **Opt-In Gateway Probing (`--include-gateway`):** Because the Local Unity Gateway (`:4000`) is an on-demand FastAPI process rather than an always-on OrbStack container, `unity_gateway` is probed and included in `receipt.probes` only when `--include-gateway` is explicitly passed.
6. **Optional Model Server Tolerance:** `rapid_mlx` (`:18091`) belongs to frozen L0 `OPTIONAL_PROBE_SERVICES`. When the external local model server is stopped, `RapidMlxProbe` reports `UNREACHABLE` with an actionable remediation hint without falsely failing `DoctorReport.passed`, `DoctorReport.strict_passed`, or `ParitySmokeReceipt.passed`.

---

### 3. Direct Serverless Script Bootstrap & Databricks Runtime Awareness

- **Direct File Execution (`spark_python_task`):** `resources/mirror_smoke_job.yml` executes `${workspace.file_path}/src/cli/doctor.py` directly as a script rather than via `-m`. At import time, `src/cli/doctor.py` checks `if __package__ in {None, ""}` and prepends `Path(__file__).resolve().parents[2]` to `sys.path`, guaranteeing identical package resolution under Databricks Serverless Lakeflow Jobs and local `uv run python -m src.cli.doctor`.
- **Spark Connect Awareness in `OpenJdk17SparkProbe`:** When `PlatformConfig.env == RuntimeEnv.DATABRICKS` or `DATABRICKS_RUNTIME_VERSION` is non-empty, `OpenJdk17SparkProbe` resolves `endpoint = "databricks://serverless-spark-connect"` and returns `HEALTHY` without probing for a local macOS/Linux JVM. Under `RuntimeEnv.LOCAL`, it resolves OpenJDK 17 across `JAVA_HOME`, Homebrew `openjdk@17` paths, `/usr/libexec/java_home -v 17`, and `PATH`, and inspects `importlib.metadata` for `pyspark` (`3.5.x`) and `delta-spark` (`3.2.x`/`3.3.x`) without starting a Spark JVM.

---

### 4. Cross-Platform Security, Credential Hygiene & Socket Fail-Closed Design

1. **Safe Libpq Conninfo & Secret Redaction (`src/probes/service_probes.py`):** `Postgres17Probe` builds connection strings exclusively via `psycopg.conninfo.make_conninfo(...)` (eliminating DSN injection/escaping bugs for special-character passwords) and scrubs resolved passwords, `password=...` tokens, and URI password segments via `_redact_secret_from_error()` before placing exception text in remediation hints.
2. **Non-Keychain Credential Precedence (`resolve_postgres_credentials`):** Resolves `LAKEBASE_POSTGRES_USER` and `LAKEBASE_POSTGRES_PASSWORD` strictly from runtime `os.environ` first, then an optional gitignored `.env.local` (with quote-aware inline `#` comment parsing). Never shells out to macOS Keychain or external credential helpers; explicitly classifies missing values and the template sentinel `__SET_VIA_LOCAL_ENV_OR_KEYCHAIN__` as non-usable (`DEGRADED` with remediation hint).
3. **Fail-Closed Dual-Stack Loopback Port Probing (`default_port_free_checker`):** For `127.0.0.1` or `localhost`, probes both IPv4 (`127.0.0.1`) and IPv6 (`::1`) via `socket.getaddrinfo` + `connect_ex`. Gracefully skips unavailable IPv6 (`EAFNOSUPPORT`, `EADDRNOTAVAIL`, `socket.gaierror`), treats `ECONNREFUSED` as free, treats `rc == 0` as occupied (`DEGRADED`), and raises `OSError` (mapped to `DEGRADED` with remediation guidance) on `EPERM`, `EACCES`, or any other socket error so restricted sandboxes never produce false-positive `HEALTHY` port statuses.
4. **Opportunistic Workstation Registry Enrichment (`audit_memory_recipes`):** Validates all routes and recipes against `<= 44.0 GiB`, `>= 20.0 GiB` `spark_stopped_verified=True` + active Spark process detection (`ps -eo command`), and non-standalone `DRAFT_SIDECAR_INTERNAL` / `"MTP"` guards. Opportunistically reads `~/.config/workstation-models/registry.yaml` (supporting both top-level `models`/`cached_models` and nested `caches.<name>.models` schemas) to populate `registry_cached_models` and `workstation_registry_enriched=True` on configured workstations while degrading cleanly to a no-op (`workstation_registry_enriched=False`) on Linux CI or when absent/disabled.

---

### 5. Offline GitHub Actions CI & Two-Scope Public Release Packaging

#### Ubuntu + Temurin OpenJDK 17 CI (`.github/workflows/ci.yml`)
Configured with least-privilege `permissions: { contents: read }`, branch concurrency cancellation, and zero live/cloud/network tests (`-m live` and `--mode live` forbidden):
- **`static-gates` (`ubuntu-latest`, 15 min):** `astral-sh/setup-uv@v5` (`python-version: "3.12"`, cache enabled), `uv lock --check`, `uv sync --locked --group dev`, `ruff check`, `ruff format --check`, `basedpyright`, `basedpyright .agents/hooks`, `lint-imports`, and `pytest -v tests/m3/test_release_hygiene.py tests/m3/test_dabs_and_ci_schema.py`.
- **`offline-tests` (`ubuntu-latest`, 20 min, `needs: static-gates`):** `actions/setup-java@v4` (`distribution: temurin`, `java-version: "17"`), `.cache/ivy` caching keyed on `hashFiles('uv.lock')`, `uv sync --locked --group dev`, `uv run pytest -v -m "not live"`, and `uv run python -m src.cli.doctor --mode offline --json --strict`.

#### Two-Scope Public Release Hygiene (`tests/m3/test_release_hygiene.py`)
Protects the public `v1.0.0` portfolio deliverables (`README.md`, `docs/architecture/LOCAL_TO_CLOUD_PARITY.md`, `docs/architecture/FREE_EDITION_QUOTA_LEDGER.md`) and the full repository workspace:
- **Scope 1 (Repo-Wide Tracked + Non-Ignored Files, with Deterministic Filesystem Fallback):** Enforces zero credential prefixes across all scanned files, zero concrete user home paths or `file://` home URIs outside `tests/`, and zero sibling workstation repository names outside a minimal explicit M0 governance allowlist (`AGENTS.md`, `docs/adr/0001-shared-orbstack-postgres17-topology.md`, `tests/contracts/test_hooks_guards.py`, `.agents/`).
- **Scope 2 (Public Portfolio Docs):** Enforces zero raw local runtime or quantization identifiers, zero internal orchestration/build-log/prompt-craft jargon, required Mermaid flowchart, `$0.00` quickstart, all five canonical loopback ports (`4000`, `5050`, `5434`, `6007`, `18091`), full local-to-Free-Edition-to-Enterprise (`HIPAA BAA + ESC`) parity coverage, and exact numeric alignment with `config/free_edition_quotas.yaml`.

---

### 6. Consequences & Risk Mitigations

| Risk / Failure Mode | Architectural Mitigation | Trade-Off / Operational Note |
| :--- | :--- | :--- |
| **Layer Fence Regression (`src.probes` -> `src.gateway` or `src.harnesses`)** | Self-contained `httpx` MCP probe (`src/probes/mcp_probe.py`) and direct YAML/L0 memory auditing (`src/probes/runtime_probes.py`) enforced by `lint-imports` (`2 kept / 0 broken`). | Lightweight L2 MCP probe checks `initialize`, `DELETE /mcp`, and negative `GET /sse`, leaving full `fastmcp.Client` `list_tools`/`call_tool` validation to L3 `src.harnesses.mcp_compliance_probe`. |
| **False-Positive Receipts or Exit/Output Mismatch** | Offline refusal of `--receipt-out`/`--mcp-url`, live `--receipt-out` requiring `--mcp-url`, `HEALTHY`-gated `databases_verified`, and unified immutable `effective_report`. | Live receipt generation requires a reachable loopback Streamable HTTP `/mcp` server (such as an ephemeral FastMCP server on `:8110`). |
| **Credential Leakage or Platform Lock-In** | `make_conninfo(...)`, regex/literal secret redaction, non-Keychain env/dotenv resolution, fail-closed dual-stack port probing, and graceful no-op workstation registry enrichment. | Operators relying on macOS Keychain inject `LAKEBASE_POSTGRES_PASSWORD` into the invoking shell environment rather than expecting the probe process to invoke `security`. |
| **Public Portfolio Leakage (`v1.0.0`)** | Two-scope automated hygiene suite in `tests/m3/test_release_hygiene.py` executed on every CI run in `static-gates`. | Public docs intentionally abstract local open-weight runtimes and checkpoint quantization behind logical Unity Gateway aliases. |
