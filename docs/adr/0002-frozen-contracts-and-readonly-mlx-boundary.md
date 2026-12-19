# ADR-0002: Frozen L0 Contracts, Read-Only `rapid-mlx` Boundary & Fail-Closed Guard Hooks

- **Status:** Accepted
- **Date:** 2026-12-18
- **Milestone:** M0 — Foundation, Contracts & Spine
- **Repository:** `~/Developer/databricks-local-platform-mirror`
- **Enforcing Artifacts:** `src/contracts/`, `.importlinter`, `pyproject.toml`, `uv.lock`, `.agents/hooks.json`, `.agents/hooks/*.py`, `tests/contracts/`

## Context

`databricks-local-platform-mirror` is built incrementally across milestones (M0 foundation and contracts, followed by gateway, storage, probes, harnesses, and CLI layers) with extensive automated agent involvement. Without strict architectural boundaries established and locked in M0:

1. **Contract drift and circular dependencies** could couple data schemas to runtime SDKs (`pyspark`, `mlflow`, `psycopg`, `fastapi`, `httpx`), breaking offline verification and Databricks-vs-local parity.
2. **Unmanaged local MLX lifecycle actions or excessive model weights** on a 64 GiB Apple Silicon workstation could destabilize an external `rapid-mlx` daemon, collide with sibling ports (`:8080`, `:18080`, `:18081`, `:18090`), exhaust unified memory while PySpark/OpenJDK 17 is active, or expose speculative draft/MTP sidecars as standalone routes.
3. **Agentic tooling regressions** could accidentally mutate locked contracts/dependencies, invoke privileged host commands (`sudo`, `sysctl`), touch isolated sibling repositories, or leak concrete macOS user home paths or plaintext API credential prefixes into tracked files.

## Decision

Establish three interlocking governance boundaries at the close of Milestone M0: (1) a frozen, zero-dependency L0 contract package guarded by four-layer import fences and five immutable repository fences; (2) a strictly read-only external `rapid-mlx` boundary paired with deterministic unified memory and sidecar invariants; and (3) a fail-closed `PreToolUse` protojson hook triad in `.agents/hooks.json`.

---

### 1. Four-Layer Architecture & Frozen L0 Contract Layer (`src/contracts/`)

#### Strict Downward Import Fence (`.importlinter`)
Import direction is verified by `import-linter` (`exhaustive = true`) with two enforced contracts:
- **`layered_architecture`** (`L3 -> L2 -> L1 -> L0`):
  - **L3:** `src.cli | src.harnesses`
  - **L2:** `src.gateway | src.probes`
  - **L1:** `src.storage | src.config`
  - **L0:** `src.contracts`
- **`probes_no_gateway`:** `src.probes` is explicitly forbidden from importing `src.gateway`.

#### Zero-Dependency AST Purity & Pydantic v2 Invariants
Verified offline by `tests/contracts/test_ast_purity.py` and `tests/contracts/test_schemas_c1_c7.py`:
- Modules under `src/contracts/` may import **only** Python 3.12 standard library modules (excluding `os`, `sys`, and `subprocess`), `pydantic` v2, and internal `src.contracts.*` modules. Imports of `pydantic_settings`, `httpx`, `psycopg`, `mlflow`, `pyspark`, `deltalake`, `fastapi`, and `fastmcp` are rejected by AST inspection.
- Every contract model (C1–C7) declares `model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)`.
- Derived URLs and URIs (`mlflow_tracking_uri`, `gateway_base_url`, `upstream_mlx_base_url`, `phoenix_otlp_endpoint`) use plain `@property` rather than `@computed_field` so `Model.model_validate(instance.model_dump())` round-trips cleanly under `extra="forbid"`.

#### Frozen L0 Surface Inventory
1. **Six Canonical `StrEnum` Enumerations (`src/contracts/enums.py`):**
   - `RuntimeEnv` (`LOCAL`, `DATABRICKS`)
   - `ModelRoleTier` (`CLINICAL_SPECIALIST`, `SQL_ARCHITECT_JUDGE`, `SUPERVISOR_RAG`, `CLINICAL_VERIFIER`, `EDGE_ROUTER`, `FAST_BATCH`, `BIOMEDICAL_EMBEDDER`, `DRAFT_SIDECAR_INTERNAL`)
   - `DestinationType` (`LOCAL_OPEN_WEIGHT`, `PAY_PER_TOKEN_FOUNDATION_MODEL`, `PROVISIONED_THROUGHPUT`, `CUSTOM_GPU_SERVING`)
   - `RateLimitKind` (`NONE`, `QPM`, `TPM`, `GUARDRAIL_BLOCKED`)
   - `ServiceStatus` (`HEALTHY`, `DEGRADED`, `UNREACHABLE`)
   - `LicenseComplianceClass` (`APACHE_2_0`, `GEMMA_TERMS`, `HAI_DEF_TERMS`, `MIT`)

2. **Seven Immutable Models (C1–C7):**
   - **C1 `PlatformConfig` (`src/contracts/platform.py`):** Loopback service topology, `schema_version="1.0.0"`, `FORBIDDEN_PORTS` rejection, pairwise distinct port check, `postgres_major_version == 17`, unique non-empty `managed_databases`, relative path validation for `delta_inference_table_dir` (forbidding home path prefixes, `~`, and `..`), and `ram_ceiling_gb <= 44.0`.
   - **C2 `ModelRoutePolicy` (`src/contracts/routing.py`):** Logical alias-to-model routing policy (`route_alias`, `target_model_id`, `role_tier`, `estimated_weights_gb > 0`, `qpm_limit >= 1`, `tpm_limit >= 1000`, `max_context_tokens >= 512`, `databricks_prod_equivalent`, `license_class`, `allow_standalone`) with validator prohibiting standalone draft/MTP routes.
   - **C3 `GatewayInferenceRecord` (`src/contracts/inference_log.py`):** 1:1 Unity Gateway Zerobus Inference Table record (`schema_version="1.0.0"`), enforcing `StrictInt` for `latency_ms` and `time_to_first_byte_ms`, `time_to_first_byte_ms <= latency_ms`, `total_tokens == prompt_tokens + completion_tokens`, timezone-aware UTC `event_time`, and `0.0 < sampling_fraction <= 1.0`.
   - **C4 `RateLimitDecision` (`src/contracts/rate_limit.py`):** Admission decision enforcing consistency between `allowed`, `limit_kind`, `retry_after_sec`, and `blocked_reason` (`allowed=True` requires `NONE`, `0.0`, `None`; `allowed=False` forbids `NONE` and requires `retry_after_sec > 0.0` for `QPM`/`TPM`, while permitting `0.0` for `GUARDRAIL_BLOCKED`).
   - **C5 `ServiceHealthProbe` (`src/contracts/health.py`):** Non-mutating health check result (`service_name`, `endpoint`, `status`, `latency_ms >= 0.0`, optional `version_info`, timezone-aware UTC `checked_at_utc`, optional `remediation_hint`).
   - **C6 `MemoryBudgetPlan` (`src/contracts/memory.py`):** Unified memory ceiling and Spark co-residency validator requiring non-empty `active_models` and exact consistency of `within_ceiling`.
   - **C7 `ParitySmokeReceipt` (`src/contracts/receipt.py`):** Immutable parity verification receipt (`schema_version="1.0.0"`, timezone-aware UTC `generated_at_utc`) declaring `OPTIONAL_PROBE_SERVICES = {"rapid-mlx", "rapid_mlx"}` and enforcing that `passed` matches all mandatory checks plus zero `UNREACHABLE` required probes.

3. **Five `@runtime_checkable` Protocols (`src/contracts/protocols.py`):**
   - `InferenceGatewayProtocol` (`async invoke`, `list_routes`)
   - `InferenceLogSinkProtocol` (`append`, `flush`)
   - `RateLimiterProtocol` (`check_and_consume`)
   - `PromptRegistryProtocol` (`register_prompt`, `load_prompt`)
   - `HealthProbeProtocol` (`async probe`)

#### Five Post-M0 Frozen Fences
After Milestone M0 Session 1, the following five paths are immutable during automated development and enforced with zero environment-variable bypasses:
1. `src/contracts/`
2. `.importlinter`
3. `pyproject.toml`
4. `uv.lock`
5. `.agents/hooks.json`

---

### 2. Read-Only External `rapid-mlx` Boundary & Unified Memory Governance

- **Read-Only Upstream Boundary (`127.0.0.1:18091/v1`):** Local open-weight inference delegates to an externally managed `rapid-mlx` OpenAI-compatible server on `127.0.0.1:18091/v1`. This repository performs non-mutating probes (`GET /v1/models`) and inference requests only; it **never** starts, restarts, kills (`kill`/`pkill`/`killall`), or reconfigures `rapid-mlx`, and **never** binds or probes forbidden ports `:8080`, `:18080`, `:18081`, or `:18090`.
- **Graceful Offline Handling:** Because `rapid-mlx` is managed out-of-band, `OPTIONAL_PROBE_SERVICES` in C7 `ParitySmokeReceipt` treats `rapid-mlx` / `rapid_mlx` as optional. When `:18091` is offline, `test_rapid_mlx_models_probe` skips gracefully with an explicit remediation hint (`rapid-mlx serve <alias> --host 127.0.0.1 --port 18091`) instead of failing platform readiness.
- **44.0 GiB Unified Memory Ceiling & Spark Co-Residency Gate (C1 & C6):**
  - Both C1 `PlatformConfig` (`ram_ceiling_gb <= 44.0`) and C6 `MemoryBudgetPlan` cap resident model weights at `44.0 GB` on the 64 GiB Apple Silicon host to preserve headroom for macOS, OrbStack containers, and Python/JVM runtimes.
  - C6 enforces `within_ceiling == (total_weights_gb <= 44.0 and (total_weights_gb < 20.0 or spark_stopped_verified))`: any model recipe with `total_weights_gb >= 20.0` requires verified PySpark teardown (`spark_stopped_verified=True`, confirmed via `spark.stop()` and `SparkSession.getActiveSession() is None`) prior to loading.
- **Standalone Prohibition on `DRAFT_SIDECAR_INTERNAL` and `"MTP"` Checkpoints (C2):**
  - C2 `ModelRoutePolicy._reject_standalone_draft_or_mtp` rejects any route where `allow_standalone=True` and either `role_tier == ModelRoleTier.DRAFT_SIDECAR_INTERNAL` or `"mtp"` appears (case-insensitively) in `target_model_id`. Speculative decoding draft heads and MTP sidecars may be registered only as internal non-standalone helpers (`allow_standalone=False`).

---

### 3. Fail-Closed Protojson Hook Architecture (`.agents/hooks.json`)

`.agents/hooks.json` registers three `PreToolUse` command guards invoked via `uv run --no-project python ./hooks/<script>.py` (10-second timeout). Each script reads the tool-call event JSON from `stdin` and emits protojson on `stdout` (`{}` to permit, or `{"decision": "deny", "reason": "..."}` to block execution before any filesystem or shell side effect occurs). Zero environment-variable bypass switches exist.

| Guard | Script | Matcher | Enforced Policy |
| :--- | :--- | :--- | :--- |
| **Shell Guard** | `.agents/hooks/shell_guard.py` | `run_command` | Denies `sudo` and `sysctl` (bare or full path), `kill`/`pkill`/`killall` targeting `rapid-mlx`, raw `pip`/`pip3`/`python -m pip install`, and any command referencing the six isolated sibling workstation repositories. |
| **Leakage Guard** | `.agents/hooks/leakage_guard.py` | `write_file\|edit_file\|run_command` | Scans `CommandLine`, `Content`, `Replacement`, and `Edits[].Replacement`. Denies concrete macOS home directory paths and `file://` home URIs everywhere outside `tests/` (resolving paths against `cwd` to block `tests/../` traversals). Denies OpenAI, Google API, and Databricks PAT credential prefixes (`_SECRET_PREFIXES`) everywhere with zero exemptions, including `tests/` and `.env.*.example`. |
| **Contract Immutability Guard** | `.agents/hooks/contract_immutability_guard.py` | `write_file\|edit_file\|run_command` | Resolves relative, `./`, absolute, and `..` traversal paths against `cwd` using `Path.resolve()` and `.removeprefix("./")` (preventing dotfile prefix stripping) to deny `write_file`/`edit_file` targeting any of the 5 frozen fences. Denies `uv add`, `uv remove`, any `uv lock` command segment lacking standalone `--check` (while permitting read-only `uv lock --check` / `uv lock --check --offline`), and mutating shell verbs (`>`, `>>`, `<<`, `tee`, `rm`, `mv`, `cp`, `touch`, `truncate`, `chmod`, `chown`, `install`, `patch`, `sed -i`, `perl -i`, `git checkout\|restore\|reset\|apply`) referencing any frozen fence token. |

All three guards are verified by 70 subprocess contract tests in `tests/contracts/test_hooks_guards.py` and were validated in both live `PreToolUse` probe execution and cold-start adversarial auditing (see `docs/milestone_receipts/M0_receipt.md`).

## Consequences

### Positive
- Downstream layers (L1–L3) build against immutable, strictly typed Pydantic v2 contracts and `@runtime_checkable` protocols with zero risk of silent schema drift or dependency leakage.
- External `rapid-mlx` serving remains insulated from accidental process termination, port conflicts, OOM pressure from Spark co-residency, or misrouted MTP/draft sidecars.
- Policy violations are rejected deterministically at token 0 before mutating the repository or host environment.

### Trade-offs & Governance Evolution
- Because `.agents/hooks.json` and the other four frozen fences have zero environment-variable bypasses, any intentional post-M0 contract or dependency evolution requires an explicit human-authored ADR amendment and direct human maintenance outside automated hook enforcement, followed by re-running the full M0+ verification suite.
- Pre-commit and verification commands that inspect files for home-path or credential leakage must avoid embedding raw forbidden path or secret-prefix literals in shell command strings so they do not trip the `run_command` Leakage Guard.
