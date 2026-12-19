# ADR-0004: MLflow 3 `ResponsesAgent`, Alias-Based Prompt Rollback, OTLP/HTTP Tracing, and Streamable HTTP External MCP

- **Status:** Accepted
- **Date:** 2026-12-19
- **Milestone:** M2 — MLflow 3 GenAI Evaluation, Prompt Registry, `ResponsesAgent` OTLP Tracing, Streamable HTTP MCP & Hybrid Search Parity
- **Repository:** `~/Developer/databricks-local-platform-mirror`
- **Enforcing Artifacts:** `src/harnesses/__init__.py`, `src/harnesses/prompt_registry.py`, `src/harnesses/eval_template.py`, `src/harnesses/otel_exporter.py`, `src/harnesses/responses_agent_smoke.py`, `src/harnesses/mcp_compliance_probe.py`, `src/harnesses/search_parity_stub.py`, `tests/m2/`

## Context

Milestones M0 and M1 established frozen L0 Pydantic v2 contracts (C1–C7) and `@runtime_checkable` protocols, a strict four-layer import fence (`L3 -> L2 -> L1 -> L0`), fail-closed `PreToolUse` guard hooks, the loopback-only OrbStack container spine (`:5434` Lakebase PG17, `:5050` MLflow 3, `:6007` Arize Phoenix OTLP/HTTP), and the L2 Local Unity Gateway mirror (`127.0.0.1:4000/v1`) backed by an L1 Zerobus-compatible ACID Delta inference sink (ADR-0001 through ADR-0003).

Milestone M2 adds the L3 agent, evaluation, observability, tool-protocol, and retrieval parity harnesses (`src/harnesses/`) so agentic workflows authored locally achieve **zero-rewrite portability** between:

- **Local Loopback Mirror (`RuntimeEnv.LOCAL`):** OrbStack MLflow 3 (`127.0.0.1:5050`), Arize Phoenix OTLP/HTTP (`127.0.0.1:6007/v1/traces`), Local Unity Gateway (`127.0.0.1:4000/v1`), loopback stateful FastMCP (`/mcp`), and local hybrid search parity.
- **Cloud Databricks Platform (`RuntimeEnv.DATABRICKS`):** Databricks Managed MLflow 3 (Prompt Registry, `mlflow.genai.evaluate`, `ResponsesAgent` tracing), Unity Gateway External MCP (Streamable HTTP only), and Databricks Vector Search (ANN, Full-Text BM25, Hybrid RRF with metadata pre-filters).

### Frozen-Venv Constraints (`pyproject.toml` / `uv.lock`)

Per ADR-0002, `pyproject.toml` and `uv.lock` (157 locked packages) remain immutable frozen fences across M2. Two capabilities commonly satisfied by optional extra packages are intentionally absent from the frozen lockfile and must be delivered using existing locked dependencies without unfreezing `.venv`:

1. **No `opentelemetry-exporter-otlp-proto-http` package:** Rather than adding an OTLP HTTP exporter package or opening forbidden gRPC port `:4317`, M2 implements a custom OTLP/HTTP protobuf `SpanExporter` (`PhoenixOtlpHttpSpanExporter`) directly over locked `opentelemetry-proto` (`ExportTraceServiceRequest`) and `httpx`.
2. **No `lancedb` or external vector database service:** Rather than introducing an external vector container or modifying `uv.lock`, M2 implements a deterministic, zero-network Databricks Vector Search parity stub (`LocalHybridSearchIndex`) over locked scientific packages (`numpy`, `pyarrow`, `scipy`, `scikit-learn`).

## Decision

Implement the L3 M2 harness layer exclusively inside `src/harnesses/` (exposing 36 locked public symbols in `src/harnesses/__init__.py`) strictly within the downward `.importlinter` fence (`L3 src.harnesses -> L2 src.gateway -> L1 src.storage | src.config -> L0 src.contracts`), with zero modifications to any M0 or M1 frozen fence.

---

### 1. Isolated Per-Instance `MlflowClient` Prompt Registry (`src/harnesses/prompt_registry.py`)

`MlflowPromptRegistryHarness` implements frozen L0 `PromptRegistryProtocol` (`register_prompt`, `load_prompt`) while remaining completely isolated from process-global MLflow state:

- **Per-Instance `MlflowClient` Isolation:** Every harness instance constructs a dedicated `MlflowClient(tracking_uri=..., registry_uri=...)` scoped to the resolved `PlatformConfig` or explicit URI override, never mutating `mlflow.set_tracking_uri()` or `mlflow.set_registry_uri()`.
- **Uncached Alias Readback (`cache_ttl_seconds=0`):** All alias loads (`load_prompt`), promotions (`promote_alias`), and rollbacks (`rollback_alias`) invoke `self._client.load_prompt(..., cache_ttl_seconds=0)` so immediate post-transition readbacks observe live backend state rather than stale client-side cache entries.
- **Strict Downward `rollback_alias` Direction Enforcement:**
  - Rejects rollback on an unset alias with `PromptRollbackUnavailableError`.
  - When `target_version` is explicitly supplied, requires `1 <= target_version < previous_version` (rejecting non-integer/boolean inputs, same-version no-ops, upward "rollbacks", and non-existent versions) and validates the same downward invariant inside immutable `AliasTransitionReceipt`.
  - When `target_version=None`, enumerates all registered versions and selects `max(v for v in versions if v < previous_version)`, handling non-contiguous version histories deterministically and raising `PromptRollbackUnavailableError` when no lower version exists.
- **Immutable Contracts:** `PromptVersionRecord` and `AliasTransitionReceipt` mirror L0 standards (`ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)`, timezone-aware UTC timestamps, plain `@property` URIs such as `prompts:/<name>@<alias>`).

---

### 2. Deterministic Offline-Safe `@mlflow.genai.scorer` Evaluation Suite (`src/harnesses/eval_template.py`)

M2 provides a repeatable `mlflow.genai.evaluate` evaluation template that runs identically offline against temporary SQLite stores and live against OrbStack MLflow 3 (`:5050`) or Managed MLflow 3:

- **Deterministic Scorers:**
  - `expected_facts_coverage`: Normalizes whitespace/casing and scores fractional coverage of required expected facts against candidate outputs without external LLM dependencies.
  - `structured_output_validity`: Enforces fail-closed JSON/schema validation against declared expectations, rejecting invalid expectation schemas and non-finite JSON numeric values (`NaN`, `Infinity`, `-Infinity`).
  - `guardrail_safety_compliance`: Reuses L2 `GatewayGuardrailEngine` (`src.gateway.guardrails`) directly down the `L3 -> L2` fence so evaluation safety scoring stays 1:1 with live Unity Gateway admission rules. Before invoking `evaluate_request()` and redaction checks, payloads undergo bounded-depth (`_MAX_GUARDRAIL_NORMALIZE_DEPTH = 32`) recursive normalization across Pydantic `BaseModel` instances, dataclasses, sets/tuples/lists, mappings, and embedded JSON strings so nested or JSON-serialized prompt injections, unredacted SSNs, or credential strings cannot bypass detection.
  - `make_gateway_judge_scorer`: Factory supporting both injectable offline callables (`JudgeCallable`) for deterministic unit tests and `httpx`-backed LLM-as-a-judge calls targeting Local Unity Gateway (`127.0.0.1:4000/v1/chat/completions`), parsing strict `{"score": float, "rationale": str}` JSON and failing closed (`value=0.0`) on transport errors or malformed responses.
- **Fail-Closed Threshold Gating & Immutable Receipts:**
  - `_validate_finite_thresholds()` validates every configured threshold as a finite float (rejecting `bool`, `NaN`, and `+/-Inf`) **before** creating any MLflow run or logging tags.
  - `_evaluate_thresholds()` fails closed when a required metric is missing, non-finite, or below its threshold, recording every violation in `EvaluationRunReceipt.failed_thresholds` and enforcing `passed == (len(failed_thresholds) == 0)`.
- **Full MLflow Global-State Restoration & SQLite Artifact Scoping:**
  - `run_genai_evaluation()` snapshots and unconditionally restores `mlflow.get_tracking_uri()`, `mlflow.get_registry_uri()`, active experiment ID (`mlflow.tracking.fluent._active_experiment_id`), and `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTRY_URI`, `MLFLOW_EXPERIMENT_ID`, and `MLFLOW_EXPERIMENT_NAME` in a `finally` block so caller sessions and subsequent `mlflow.start_run()` calls remain uncontaminated.
  - For `sqlite:///` tracking URIs, `_ensure_experiment_selected()` explicitly creates new experiments with `artifact_location = (Path(db_path).resolve().parent / "mlartifacts").as_uri()`, preventing MLflow from falling back to `./mlruns/` in the repository root.

---

### 3. `PlatformSmokeResponsesAgent` & Multiplexed OTLP/HTTP Phoenix Trace Bridge (`src/harnesses/responses_agent_smoke.py`, `src/harnesses/otel_exporter.py`)

#### `PlatformSmokeResponsesAgent(mlflow.pyfunc.ResponsesAgent)`
- Implements MLflow 3's standard `ResponsesAgent` interface (`predict` and `predict_stream`) with verified reducer parity between streaming `ResponsesAgentStreamEvent` chunks and consolidated `ResponsesAgentResponse` output items (`function_call`, `function_call_output`, `message`).
- Emits a deterministic 3-span `@mlflow.trace` hierarchy on every invocation:
  - Root `SpanType.AGENT` -> child `lookup_platform_route` (`SpanType.TOOL`) -> child `gateway_chat_completion` (`SpanType.LLM`).
- Decouples inference execution behind a `@runtime_checkable` `CompletionBackend` protocol with two concrete implementations:
  - `DeterministicOfflineBackend`: Zero-network, zero-disk synthesis for offline CI and unit verification.
  - `UnityGatewayHttpBackend`: Synchronous `httpx` client targeting `127.0.0.1:4000/v1/chat/completions` (injectable transport) that propagates upstream HTTP `4xx`/`5xx` failures cleanly.
- `run_responses_agent_smoke()` enforces the same full MLflow URI/experiment/env restoration and SQLite `artifact_location` scoping (`<db_parent>/mlartifacts`) as `run_genai_evaluation()`, eliminating the async trace-export race where MLflow 3's background trace uploader otherwise writes stray `./mlruns/` artifacts under the current working directory.

#### Custom OTLP/HTTP Protobuf Exporter & `WeakKeyDictionary` Multiplexing Bridge
- **Strict Loopback OTLP/HTTP Validation (`validate_phoenix_otlp_endpoint`):** Accepts only `http`/`https` loopback URLs (`127.0.0.1`, `localhost`, `::1`) with an explicit path (e.g., `/v1/traces`). Hard-rejects `grpc://` and non-HTTP schemes, embedded credentials, wildcard/external hosts (`0.0.0.0`), and every port in L0 `FORBIDDEN_PORTS` (`8080`, `18080`, `18081`, `18090`, `5000`, `5432`, `6006`, `4317`).
- **Protobuf Serialization Without External Exporter Packages (`serialize_spans_to_otlp_request`):** Encodes OpenTelemetry `ReadableSpan` batches into `ExportTraceServiceRequest` (`application/x-protobuf`, optional gzip compression) using locked `opentelemetry-proto`, applying the explicit `+1` `SpanKind` mapping (`SpanKind.INTERNAL=0` through `CONSUMER=4` -> `SPAN_KIND_INTERNAL=1` through `CONSUMER=5`), mapping status codes/events/links/attributes, and injecting `openinference.project.name` only when absent on the span's resource unless `override_project_name=True` (preserving caller-set `openinference.project.name` by default).
- **Fail-Open Export Telemetry:** `PhoenixOtlpHttpSpanExporter` catches HTTP and transport faults without disrupting agent responses, updating thread-safe `PhoenixExportMetrics` (`batches_attempted`, `batches_succeeded`, `batches_failed`, `spans_exported`, `spans_dropped`, `last_status_code`, `last_error`).
- **Provider-Safe Multiplexing (`phoenix_mlflow_trace_bridge`):** Attaches a single `WeakKeyDictionary[TracerProvider, _MultiplexingSpanProcessor]`-tracked multiplexer to `mlflow.tracing.get_bridged_tracer_provider()`. Each context entry registers an isolated `SimpleSpanProcessor(exporter)` delegate and deterministically flushes and detaches on exit—supporting nested and concurrent contexts without leaking processors or mutating the global OpenTelemetry `TracerProvider`.

---

### 4. Stateful FastMCP 4.2.10 Streamable HTTP Server & L0 Compliance Probe (`src/harnesses/mcp_compliance_probe.py`)

Databricks Unity Gateway External MCP mandates **Streamable HTTP** and rejects stdio and deprecated HTTP+SSE (`/sse`) transports. M2 enforces this protocol contract locally:

- **Stateful Reference Server:** `create_reference_mcp_server()` registers deterministic loopback tools (`ping`, `describe_mirror_topology`), and `create_streamable_http_asgi_app(..., path="/mcp", stateless_http=False)` constructs a stateful FastMCP 4.2.10 `StarletteWithLifespan` ASGI app while rejecting root `/` or legacy `/sse` mount paths.
- **L0 `HealthProbeProtocol` Compliance Probe (`McpStreamableHttpComplianceProbe`):**
  - Validates target URLs via `validate_mcp_loopback_url()` (loopback-only, no `FORBIDDEN_PORTS`, no `/sse` segment).
  - Supports both zero-socket in-memory testing via `httpx.ASGITransport`—explicitly entering `asgi_app.router.lifespan_context(asgi_app)` inside `AsyncExitStack` so FastMCP's stateful `StreamableHttpSessionManager` task group initializes cleanly—and live loopback TCP testing via `run_ephemeral_mcp_server()` (binding `127.0.0.1:0`, retrying away from `FORBIDDEN_PORTS`, and running `_NoSignalUvicornServer` with `lifespan="on"`).
  - Executes five end-to-end compliance assertions recorded in immutable `McpComplianceReport` and mapped to C5 `ServiceHealthProbe` (`probe()`):
    1. Raw `POST /mcp` JSON-RPC `initialize` verifying response `mcp-session-id` header and negotiated `mcp-protocol-version` (default `2025-11-25`).
    2. Raw `DELETE /mcp` session teardown carrying both `mcp-session-id` and `mcp-protocol-version`.
    3. End-to-end `fastmcp.Client(StreamableHttpTransport(...))` `list_tools()` discovery.
    4. End-to-end `call_tool()` execution against the configured target tool (`ping`).
    5. Negative legacy `GET /sse` probe confirming HTTP `404` or `405` rejection.

---

### 5. Deterministic Local Hybrid Search Parity Stub (`src/harnesses/search_parity_stub.py`)

`LocalHybridSearchIndex` mirrors Databricks Vector Search query semantics offline using only frozen scientific libraries (`numpy`, `pyarrow`, `scipy`, `scikit-learn`):

- **Deterministic Embedding & Three Query Modes:**
  - `HashingEmbeddingBackend` implements `@runtime_checkable` `EmbeddingFn` over `sklearn.feature_extraction.text.HashingVectorizer` (`dim=256`, `norm="l2"`, `ngram_range=(1, 2)`), rejecting non-finite (`NaN`/`Inf`) or mismatched-dimension vectors.
  - `QueryType.ANN`: Cosine similarity over L2-normalized float64 dense vectors (handling zero-norm vectors safely).
  - `QueryType.FULL_TEXT`: Okapi BM25 (`k1=1.5`, `b=0.75`) over a `scipy.sparse.csr_matrix` term-frequency matrix.
  - `QueryType.HYBRID`: Weighted Reciprocal Rank Fusion (`k=60`, default `ann_weight=0.5`, `bm25_weight=0.5`) that handles zero-lexical-hit queries cleanly without crashing or fabricating lexical ranks.
  - All three modes enforce deterministic `(-score, doc_id)` tie-breaking.
- **Databricks Vector Search Pre-Filter Grammar:** Supports `=`, list-`IN`, `NOT`/`!=`, `NOT IN`, `>`, `>=`, `<`, and `<=` pre-filters evaluated before scoring, preserving strict `bool` vs. `int` non-equivalence (`True != 1`) and safe non-matching behavior on incompatible range types.
- **Last-Write-Wins Batch Deduplication & Lossless PyArrow Serialization:**
  - `upsert()` performs deterministic last-write-wins deduplication by `doc_id` across the incoming batch before partitioning precomputed vs. freshly embedded documents.
  - `to_arrow_table()` / `from_arrow_table()` serialize and reconstruct the index losslessly via a 4-column `pyarrow.Table` (`doc_id`, `text`, `metadata_json`, `embedding`) plus schema metadata, automatically inferring non-default embedding dimensions directly from row embeddings even when custom schema metadata has been stripped.

## Consequences

### Positive
- Enables zero-rewrite portability for MLflow 3 prompt management, `mlflow.genai.evaluate` scoring, `ResponsesAgent` 3-span OTLP tracing, stateful Streamable HTTP MCP tooling, and hybrid vector/BM25 search between the local loopback mirror and cloud Databricks.
- Preserves all 11 frozen repository fences (`src/contracts/`, `pyproject.toml`, `uv.lock`, `.importlinter`, `.agents/hooks.json`, M1 gateway/storage, and M0/M1 tests) with zero package additions.
- Enforces strict downward L3 `.importlinter` layer discipline (`src.harnesses -> L2 -> L1 -> L0`), verified at `2 kept / 0 broken` across 29 files and 65 dependencies (including direct L3 reuse of L2 `GatewayGuardrailEngine` without introducing upward or cross-layer violations).
- Guarantees repeatable offline CI verification (`247` offline tests, zero network, zero stray `./mlruns/` directories) alongside live OrbStack MLflow 3 (`:5050`), Phoenix (`:6007/v1/traces`), and loopback TCP FastMCP validation.

### Trade-Offs & Risk Mitigations

| Risk ID | Risk Addressed | M2 Architectural Mitigation | Trade-Off / Operational Note |
| :--- | :--- | :--- | :--- |
| **`RSK-01`** | Loopback/port collisions (`:4317`, `:6006`, `:5000`, `:5432`, `:8080`, `:18080–18090`) or accidental LAN (`0.0.0.0`) exposure across OTLP and MCP harnesses. | `validate_phoenix_otlp_endpoint` and `validate_mcp_loopback_url` enforce loopback HTTP(S) and reject all L0 `FORBIDDEN_PORTS` plus `grpc://`; `run_ephemeral_mcp_server` retries ephemeral binds outside `FORBIDDEN_PORTS`. | OTLP export uses HTTP protobuf (`:6007/v1/traces`) rather than gRPC streaming; suitable for single-workstation trace volumes. |
| **`RSK-07`** | Frozen-venv dependency drift (`pyproject.toml`/`uv.lock` churn) or global MLflow/OTel state leakage (including async `./mlruns/` directory creation) across test/harness boundaries. | Custom `opentelemetry-proto` + `httpx` OTLP exporter and `numpy`/`pyarrow`/`scipy`/`scikit-learn` search parity stub avoid adding packages; per-instance `MlflowClient`, `WeakKeyDictionary` multiplexing `SpanProcessor`, full URI/experiment/env restoration, and SQLite `artifact_location` scoping eliminate cross-run leakage. | Custom OTLP exporter implements the trace protobuf subset required by Phoenix/OpenInference rather than full OTel metrics/logs; `LocalHybridSearchIndex` is an in-memory + PyArrow snapshot rather than an on-disk ANN index for multi-million-row corpora. |
| **`RSK-09`** | MCP transport drift toward stdio or deprecated HTTP+SSE (`/sse`) rejected by Databricks Unity Gateway External MCP, or broken stateful session lifecycles under ASGI test harnesses. | Stateful FastMCP 4.2.10 Streamable HTTP (`/mcp`, `stateless_http=False`), explicit `lifespan_context` entry under `httpx.ASGITransport`, full `initialize` + `mcp-session-id` + `mcp-protocol-version` + `DELETE /mcp` + `list_tools`/`call_tool` verification, and negative `GET /sse` (`404`/`405`) assertion. | Stateful sessions require explicit lifespan management in ASGI test clients and deterministic `DELETE /mcp` teardown to avoid stale session accumulation. |
| **`RSK-10`** | Stale cached prompt reads, accidental upward prompt rollbacks, nested/JSON safety-scorer bypasses, or non-finite threshold false passes in GenAI evaluation. | Uncached `cache_ttl_seconds=0` readbacks, strict downward `rollback_alias` enforcement (`target_version < previous_version`), L2 `GatewayGuardrailEngine` reuse with recursive object/JSON normalization, and fail-closed finite threshold validation on `EvaluationRunReceipt`. | Recursive guardrail normalization caps traversal at depth 32 to bound CPU/stack usage on adversarial deeply nested payloads. |
