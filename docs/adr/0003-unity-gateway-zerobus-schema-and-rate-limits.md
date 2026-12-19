# ADR-0003: Local Unity Gateway Architecture, Admission Controls, Rate Limits & Zerobus Delta Lake Sink

- **Status:** Accepted
- **Date:** 2026-12-19
- **Milestone:** M1 — Local Unity Gateway Mirror, Guardrails, Rate Limiter & Zerobus Delta Sink
- **Repository:** `~/Developer/databricks-local-platform-mirror`
- **Enforcing Artifacts:** `config/gateway_routes.yaml`, `src/gateway/app.py`, `src/gateway/route_registry.py`, `src/gateway/guardrails.py`, `src/gateway/rate_limiter.py`, `src/gateway/upstream_client.py`, `src/storage/delta_inference_sink.py`, `sql/gateway_analytics/usage_and_latency.sql`, `tests/m1/`

## Context

Milestone M0 established frozen L0 Pydantic v2 contracts (C1–C7), five `@runtime_checkable` protocols, a strict four-layer import fence (`L3 -> L2 -> L1 -> L0`), fail-closed `PreToolUse` guard hooks, and the loopback-only OrbStack container spine (ADR-0001 and ADR-0002). Downstream agents, harnesses, and evaluation pipelines now require a local mirror of **Databricks Unity Gateway** paired with **Zerobus-compatible Delta Lake inference logging** that satisfies five operational requirements on the 64 GiB Apple Silicon workstation:

1. **Governed OpenAI-Compatible Control Plane:** Expose a loopback-only HTTP surface (`127.0.0.1:4000/v1`) that decouples callers from raw local checkpoint identifiers and forwards both streaming SSE and non-streaming chat completions to the externally managed, read-only `rapid-mlx` server on `127.0.0.1:18091/v1`.
2. **Declarative Policy & Unified Memory Enforcement:** Load logical route aliases and multi-model memory budgets from a single declarative YAML source validated at startup against frozen contracts C2 `ModelRoutePolicy` and C6 `MemoryBudgetPlan`, preventing standalone invocation of internal speculative-draft / `"MTP"` sidecars and enforcing the `44.0 GiB` memory ceiling plus the `>= 20.0 GB` Spark-stopped gate.
3. **Fail-Closed Security Before Quota or Upstream Spend:** Block prompt injection, unredacted US SSN PHI, and unredacted API secrets or private keys across arbitrarily nested and multipart payloads before touching QPM/TPM budgets or dispatching upstream requests, while deeply scrubbing persisted telemetry payloads.
4. **Atomic, Concurrency-Safe Rate Limiting:** Bound per-`(requester, route_alias)` throughput using an atomic QPM token bucket and 60-second sliding-window TPM limiter with accurate post-call reconciliation under concurrent load.
5. **Zerobus ACID Delta Lake & PySpark 3.5 ANSI SQL Parity:** Persist every gateway request outcome into a local ACID Delta table whose 19-column PyArrow schema round-trips cleanly between `deltalake` (delta-rs) and PySpark 3.5 / Delta Spark 3.3 with `spark.sql.ansi.enabled=true`, failing open on storage I/O faults without disrupting live inference.

## Decision

Implement the L2 Local Unity Gateway (`src/gateway/`) and L1 Zerobus Delta Lake inference sink (`src/storage/delta_inference_sink.py` + `sql/gateway_analytics/usage_and_latency.sql`) strictly within the downward import fence (`L2 src.gateway` -> `L1 src.storage` and `src.config` -> `L0 src.contracts`), without modifying any M0 frozen fence.

---

### 1. Local Unity Gateway HTTP Architecture (`127.0.0.1:4000`)

`src/gateway/app.py` provides a dependency-injectable FastAPI factory (`create_app()`, performing zero disk or network side effects at construction time) wrapping `UnityGatewayService` (which implements frozen L0 `InferenceGatewayProtocol`: `async invoke`, `list_routes`, plus SSE `invoke_stream`). Outbound calls flow exclusively through `RapidMlxUpstreamClient` (`src/gateway/upstream_client.py`, implementing `UpstreamClientProtocol`) targeting the external read-only `127.0.0.1:18091/v1` boundary without managing the `rapid-mlx` process lifecycle.

#### Endpoints & Behavioral Contracts

| Endpoint | Behavior & Guarantees |
| :--- | :--- |
| `GET /healthz` | Executes a non-blocking, read-only `0.5s` timeout probe (`GET /models` via `RapidMlxUpstreamClient.probe_reachable(timeout_sec=0.5)`) and queries `DeltaInferenceSink.is_healthy()` without mutating disk or upstream state. Returns `status: "ok"` only when both `upstream_reachable` and `delta_sink_healthy` are `true` (otherwise `"degraded"`), along with `loaded_routes` containing the 6 public route aliases. |
| `GET /v1/models` | Returns an OpenAI-compatible model list (`object: "list"`) containing **only** the 6 governed standalone public route aliases (`owned_by: "unity-gateway-mirror"`). Each card publishes `role_tier`, `max_context_tokens`, `qpm_limit`, `tpm_limit`, `license_class`, and `databricks_prod_equivalent`. `assert_no_raw_quantization_leak()` verifies zero raw checkpoint paths, upstream community repo prefixes, precision/quantization suffixes, or `"MTP"` markers appear in serialized public metadata. |
| `POST /v1/chat/completions` | Supports both non-streaming JSON (`stream: false`) and streaming Server-Sent Events (`stream: true`, `text/event-stream`). Validates JSON structure (`400` on invalid JSON, non-object payload, missing `model`, or non-list `messages`; `422 INVALID_STREAM_FLAG` on non-boolean `stream`). Resolves `X-Databricks-Requester` (default `"anonymous"`), parses `X-Request-Tags` (JSON object or comma-separated `k=v` pairs, recording `INVALID_REQUEST_TAGS_HEADER` non-fatally when malformed), propagates or generates `X-Request-Id` (`req-<hex>`), and emits a unique `X-Invocation-Id` (`inv-<hex>`) on every response. |

#### Non-Streaming & Streaming SSE Forwarding
- **Public Alias Translation:** Before calling `127.0.0.1:18091/v1/chat/completions`, the gateway rewrites outbound `model` from `route_alias` to the resolved `policy.target_model_id`. On every non-streaming response and every streaming SSE JSON chunk, `_rewrite_public_model_alias()` rewrites `model` back to the public `route_alias`.
- **Non-Streaming (`stream: false`):** Tracks monotonic `ttfb_ms` and `latency_ms` (`StrictInt`, enforcing `ttfb_ms <= latency_ms`), validates upstream `usage` fields (recording `USAGE_MALFORMED` on missing/invalid counts or `USAGE_NORMALIZED` if reported `total_tokens` disagrees with `prompt_tokens + completion_tokens`), reconciles actual tokens against the TPM sliding window when `total_tokens > 0`, and flushes a C3 record. Upstream failures map deterministically to `504 UPSTREAM_TIMEOUT`, `502 UPSTREAM_UNREACHABLE`, or `UPSTREAM_HTTP_<status>`.
- **Streaming SSE (`stream: true`):** Injects `stream_options.include_usage = true` into the forwarded payload and eagerly pulls the first upstream SSE event before committing HTTP `200 text/event-stream`, ensuring connection refusals, timeouts, and initial non-2xx upstream errors still return clean JSON error responses (`502`/`504`/`4xx`/`5xx`) rather than broken SSE streams. `_StreamSetup.aclose()` guarantees cleanup of abandoned upstream iterators. Inside the SSE generator, a `finally` block unconditionally closes the upstream stream, flags `STREAM_ABORTED` on interruption/cancellation (`BaseException`) or `STREAM_USAGE_MISSING` if a completed stream omits usage statistics, reconciles actual tokens when reported, and flushes a C3 record containing the stream summary and accumulated redacted content.
- **Graceful Shutdown Lifespan:** On FastAPI lifespan shutdown, pending Delta records are flushed (fail-open with `stderr` warning) and owned `httpx.AsyncClient` instances are closed cleanly.

---

### 2. Declarative Route Aliasing, Sidecar Blocking & Unified Memory Recipes

`RouteRegistry.from_yaml()` (`src/gateway/route_registry.py`) loads `config/gateway_routes.yaml` (`schema_version: "1.0.0"`, `ram_ceiling_gb: 44.0`) and validates every route against C2 `ModelRoutePolicy` and every memory deployment recipe against C6 `MemoryBudgetPlan`. Startup fails closed on duplicate aliases, duplicate recipe names, unknown recipe model references, route or recipe weights exceeding `ram_ceiling_gb <= 44.0`, or recipe `total_weights_gb` deviating from the sum of referenced route weights by more than `0.1 GB`.

#### Governed Route Catalog (`config/gateway_routes.yaml`)

| Route Alias | Role Tier | Conceptual Checkpoint Role | Est. Weights (GB) | QPM | TPM | Max Context | Databricks Prod Equivalent | License Class | Standalone |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| `clinical-specialist` | `CLINICAL_SPECIALIST` | Clinical specialist open-weight model | 21.7 | 20 | 40,000 | 8,192 | `databricks-meta-llama-3-3-70b-instruct` | `HAI_DEF_TERMS` | `true` |
| `sql-architect` | `SQL_ARCHITECT_JUDGE` | SQL architect and judge model | 16.1 | 25 | 60,000 | 16,384 | `databricks-meta-llama-3-3-70b-instruct` | `APACHE_2_0` | `true` |
| `supervisor-rag` | `SUPERVISOR_RAG` | Supervisor RAG orchestration model | 11.0 | 40 | 80,000 | 16,384 | `databricks-gemma-3-12b-it` | `GEMMA_TERMS` | `true` |
| `clinical-verifier` | `CLINICAL_VERIFIER` | Clinical verification model | 8.9 | 45 | 60,000 | 8,192 | `databricks-meta-llama-3-1-8b-instruct` | `HAI_DEF_TERMS` | `true` |
| `edge-router` | `EDGE_ROUTER` | Fast edge routing model | 6.0 | 60 | 120,000 | 16,384 | `databricks-meta-llama-3-1-8b-instruct` | `APACHE_2_0` | `true` |
| `fast-batch` | `FAST_BATCH` | High-throughput batch classification model | 6.8 | 90 | 180,000 | 16,384 | `databricks-meta-llama-3-1-8b-instruct` | `GEMMA_TERMS` | `true` |
| `qwen35-9b-mtp-sidecar` | `DRAFT_SIDECAR_INTERNAL` | Internal `"MTP"` speculative-draft sidecar | 0.16 | 60 | 120,000 | 16,384 | `internal-speculative-draft` | `APACHE_2_0` | `false` |

- **Sidecar Prohibition (`403 SIDECAR_ROUTE_FORBIDDEN`):** Both C2 `ModelRoutePolicy` (load-time validation) and `RouteRegistry._is_forbidden_sidecar()` (runtime lookup and card rendering) block any route with `allow_standalone=False`, `role_tier == ModelRoleTier.DRAFT_SIDECAR_INTERNAL`, or `"MTP"` (case-insensitive) in `target_model_id`. Calling `qwen35-9b-mtp-sidecar` directly raises `SidecarRouteForbiddenError`, returning HTTP `403` with `error.code == "SIDECAR_ROUTE_FORBIDDEN"` and logging a C3 Delta record with zero upstream dispatch. Unknown route aliases return HTTP `404 ROUTE_NOT_FOUND`.

#### Validated C6 Unified Memory Recipes (`<= 44.0 GiB` Ceiling)

| Recipe Name | Active Route Aliases | Total Weights (GB) | KV Headroom (GB) | `spark_stopped_verified` | Gate Rule |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `single-clinical-specialist` | `clinical-specialist` | 21.7 | 8.0 | `true` | `>= 20.0 GB` requires Spark stopped |
| `dual-gemma4-light` | `fast-batch`, `supervisor-rag` | 17.8 | 8.0 | `false` | `< 20.0 GB` allows Spark co-residency |
| `dual-qwen35-sql-router` | `edge-router`, `sql-architect` | 22.1 | 8.0 | `true` | `>= 20.0 GB` requires Spark stopped |
| `single-clinical-verifier` | `clinical-verifier` | 8.9 | 4.0 | `false` | `< 20.0 GB` allows Spark co-residency |

---

### 3. Request Admission Ordering, Fail-Closed Guardrails & Atomic Rate Limiter

Every request entering `POST /v1/chat/completions` (streaming or non-streaming) passes through a strict three-stage admission pipeline (`UnityGatewayService._run_admission`):

```
Request -> [1. Route Lookup] -> [2. Fail-Closed Input Guardrails] -> [3. Atomic QPM/TPM Limiter] -> Upstream (:18091)
               |                          |                                    |
        404 ROUTE_NOT_FOUND        403 GUARDRAIL_BLOCKED                429 RATE_LIMIT_QPM|TPM
        403 SIDECAR_ROUTE_FORBIDDEN  (0 quota burn, 0 upstream)          (+ Retry-After >= 1)
```

#### Stage 1 — Route Lookup
Resolves `route_alias` via `RouteRegistry.resolve()`. Rejects unknown aliases (`404 ROUTE_NOT_FOUND`) and internal sidecars (`403 SIDECAR_ROUTE_FORBIDDEN`) before evaluating guardrails or consuming rate-limit budgets.

#### Stage 2 — Fail-Closed Recursive & Multipart Input Guardrails (`src/gateway/guardrails.py`)
`GatewayGuardrailEngine.evaluate_request()` executes **strictly before** the rate limiter so blocked calls consume **zero QPM/TPM quota** and incur **zero upstream inference spend**:

- **Recursive & Multipart Inspection (`extract_payload_strings(..., include_multipart_joins=True)`):** Walks the entire JSON request tree — all string leaves, nested lists/tuples, tool definitions/arguments, and mapping keys. For any sequence containing two or more adjacent text fragments (raw strings, `{"text": "..."}`, `{"text": {"value": "..."}}`, or non-message `{"content": "..."}`), appends both tight (`""`) and space-joined (`" "`) concatenations so attacks or sensitive tokens split across multipart boundaries cannot bypass detection.
- **Fail-Closed Block Categories -> HTTP `403 GUARDRAIL_BLOCKED`:** Returns C4 `RateLimitDecision(allowed=False, limit_kind=RateLimitKind.GUARDRAIL_BLOCKED, retry_after_sec=0.0)` when any extracted or joined string matches:
  1. **Prompt Injection:** Instruction-override, system-prompt exfiltration, safety-guardrail bypass, jailbreak, or developer-mode/persona hijack patterns.
  2. **Unredacted US SSN PHI:** Delimited 3-2-4 forms (hyphen, space, or non-version/non-IP dotted delimiters) and labeled SSN forms (including compact 9-digit sequences).
  3. **Unredacted Secrets & Private Keys:** Dynamically constructed credential patterns covering OpenAI, Google API, Databricks PAT, AWS access key, and GitHub PAT formats, plus PEM private key headers (`RSA`, `EC`, `DSA`, `OPENSSH`).
- **Deep Blocked & Cross-Part Redaction for Delta Logs:**
  - When `blocked=True`, `redact_payload_for_log()` invokes `_redact_blocked_object()`, replacing **every** user-supplied string leaf and non-allowlisted mapping key recursively with `[REDACTED_BLOCKED]`. Only a clean top-level `model`, allowlisted OpenAI `role`/`type` values, and known structural OpenAI keys (`_KNOWN_STRUCTURAL_KEYS`) survive intact.
  - When `blocked=False`, `redact_payload_for_log()` and `redact_response_for_log()` invoke `_redact_object()`, scrubbing both mapping keys and string leaves across single-part values and cross-part spans (`_compute_cross_part_overrides()` + `_apply_span_redactions()`) with `[REDACTED_SECRET]`, `[REDACTED_SSN]`, `[REDACTED_EMAIL]`, and `[REDACTED_PHONE]`.

#### Stage 3 — Atomic QPM Token-Bucket + 60s Sliding-Window TPM Rate Limiter (`src/gateway/rate_limiter.py`)
`TokenBucketSlidingWindowRateLimiter` implements frozen L0 `RateLimiterProtocol` (`check_and_consume`) with a constructor-injected monotonic clock for deterministic offline tests:

- **Per-`(requester, route_alias)` Isolation & Atomicity:** State is keyed by `(requester, route_alias)` and guarded by a `threading.Lock`. Both QPM and TPM are evaluated under the same lock acquisition; if either check fails, **neither** QPM tokens nor TPM sliding-window entries are mutated.
- **QPM Token Bucket:** Initializes full at `policy.qpm_limit` and refills continuously at `qpm_limit / 60.0` tokens/second (clamped to `qpm_limit`). Exhaustion yields `RateLimitKind.QPM` (`429 RATE_LIMIT_QPM`) with `retry_after_sec = max((1.0 - qpm_tokens) / refill_rate, 1e-3)`.
- **60-Second Sliding-Window TPM:** Pre-call token cost is estimated deterministically via `estimate_request_tokens(payload) = max(1, ceil(total_chars / 4))` over all recursively extracted payload strings/keys. Entries older than `now - 60.0` are pruned on each check. Exhaustion yields `RateLimitKind.TPM` (`429 RATE_LIMIT_TPM`) with `retry_after_sec` calculated from the earliest entry expiry that restores headroom (or `60.0s` when a single request exceeds `tpm_limit`).
- **HTTP `Retry-After` Header:** All `429` responses include an integer header `Retry-After: str(max(1, math.ceil(retry_after_sec)))` (`>= 1`).
- **Concurrency-Safe FIFO `reconcile_tokens`:** Sliding-window entries use mutable `_TpmEntry(timestamp, tokens, reconciled=False)`. When upstream completion returns actual `total_tokens > 0`, `reconcile_tokens(..., estimated_tokens, actual_tokens, started_at=rate_limit_checked_at)` prunes expired entries, aborts if `started_at <= now - 60.0` (preventing expired slow requests from corrupting newer windows), and updates the **oldest unreconciled** entry where `entry.timestamp >= started_at - 1e-6` and `entry.tokens == estimated_tokens`, marking `entry.reconciled = True`. This prevents reconciliation collisions across concurrent identical estimates and avoids upward/downward window swaps.

---

### 4. L1 Zerobus-Compatible ACID Delta Lake Sink & ANSI SQL Analytics

#### L1 Delta Inference Sink (`src/storage/delta_inference_sink.py`)
`DeltaInferenceSink` implements frozen L0 `InferenceLogSinkProtocol` (`append`, `flush`) in L1 (`src.storage`) with zero upward dependency on L2 (`src.gateway`).

##### Exact 19-Column C3 PyArrow Schema (`GATEWAY_INFERENCE_ARROW_SCHEMA`)

| # | Column Name | PyArrow Type | Nullable | PySpark 3.5 / Delta 3.3 SQL Parity |
| :-: | :--- | :--- | :---: | :--- |
| 1 | `request_id` | `string` | `false` | `STRING NOT NULL` |
| 2 | `invocation_id` | `string` | `false` | `STRING NOT NULL` |
| 3 | `request_tags` | `map<key: string NOT NULL, value: string NULL>` | `false` | `MAP<STRING, STRING> NOT NULL` (non-null keys enforced) |
| 4 | `event_time` | `timestamp[us, tz=UTC]` | `false` | `TIMESTAMP NOT NULL` (UTC) |
| 5 | `status_code` | `int32` | `false` | `INT NOT NULL` |
| 6 | `sampling_fraction` | `float64` | `false` | `DOUBLE NOT NULL` |
| 7 | `latency_ms` | `int64` | `false` | `BIGINT NOT NULL` |
| 8 | `time_to_first_byte_ms` | `int64` | `false` | `BIGINT NOT NULL` |
| 9 | `request` | `string` | `false` | `STRING NOT NULL` |
| 10 | `response` | `string` | `false` | `STRING NOT NULL` |
| 11 | `destination_type` | `string` | `false` | `STRING NOT NULL` |
| 12 | `destination_name` | `string` | `false` | `STRING NOT NULL` |
| 13 | `destination_model` | `string` | `false` | `STRING NOT NULL` |
| 14 | `logging_error_codes` | `list<element: string NULL>` | `false` | `ARRAY<STRING> NOT NULL` |
| 15 | `requester` | `string` | `false` | `STRING NOT NULL` |
| 16 | `prompt_tokens` | `int64` | `false` | `BIGINT NOT NULL` |
| 17 | `completion_tokens` | `int64` | `false` | `BIGINT NOT NULL` |
| 18 | `total_tokens` | `int64` | `false` | `BIGINT NOT NULL` |
| 19 | `schema_version` | `string` | `false` | `STRING NOT NULL` (`"1.0.0"`) |

- **Non-Null `request_tags` MAP Keys:** Explicitly constructing `pa.map_(pa.field("key", pa.string(), nullable=False), pa.field("value", pa.string(), nullable=True))` prevents the default PyArrow nullable-key mismatch that otherwise breaks PySpark 3.5 / Delta Spark 3.3 reads of `deltalake`-written Parquet files.
- **Lazy Directory Initialization:** Constructing `DeltaInferenceSink(table_dir)` creates no directories or files. On the first non-empty `flush()`, `_flush_locked()` lazily creates `table_dir` and commits an ACID Delta transaction via `write_deltalake(table_dir, arrow_table, mode="append")`. Empty flushes are deterministic no-ops.
- **Fail-Open I/O Resilience & Bounded Retry Buffer:**
  - `UnityGatewayService._safe_log_record()` isolates `append` + `flush` exceptions, logging a structured `stderr` warning so transient Delta I/O errors never fail user inference responses.
  - On flush failure, `DeltaInferenceSink` retains uncommitted records in its thread-safe `deque` for retry on subsequent flushes and flips `_last_flush_ok = False` (surfacing `delta_sink_healthy: false` and `status: "degraded"` on `GET /healthz`).
  - To prevent unbounded memory growth during prolonged storage outages, the in-memory buffer is capped at `max_buffered_records` (default `10,000`), evicting the oldest records FIFO with a `stderr` warning and incrementing `dropped_count`.
- **Deterministic Readback:** `read_records()` resolves active Parquet files in exact `_delta_log/*.json` commit insertion order, normalizes Arrow MAP representations back to `dict[str, str]`, validates each row against C3 `GatewayInferenceRecord`, and sorts stably by `event_time` so same-timestamp commits retain insertion order.

#### ANSI-Safe Gateway Analytics SQL (`sql/gateway_analytics/usage_and_latency.sql`)
Verified offline by reading `deltalake`-committed Delta tables directly in PySpark 3.5 + Delta Spark 3.3 with `spark.sql.ansi.enabled=true` and deterministic `spark.stop()`:

- **Completed-2xx Percentile Scoping:** `successful_requests`, `p50_latency_ms`, `p95_latency_ms`, `p50_ttfb_ms`, and `p95_ttfb_ms` use `PERCENTILE_CONT(0.50 | 0.95) WITHIN GROUP (ORDER BY CASE WHEN status_code BETWEEN 200 AND 299 AND NOT ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED') THEN CAST(... AS DOUBLE) END)` so aborted SSE streams (`status_code = 200` with `STREAM_ABORTED`) and 4xx/5xx error paths never skew latency or TTFB percentiles.
- **ANSI-Safe Error & Throttling Ratios:** `error_rate` counts `status_code >= 400 OR ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED')` and `rate_429` counts `status_code = 429`; both divide by `CAST(NULLIF(COUNT(*), 0) AS DOUBLE)` to stay immune to ANSI divide-by-zero exceptions.
- **Exact Guardrail Attribution:** `guardrail_blocked_count` filters strictly on `status_code = 403 AND ARRAY_CONTAINS(logging_error_codes, 'GUARDRAIL_BLOCKED')`, ensuring `403 SIDECAR_ROUTE_FORBIDDEN` denials are excluded from guardrail block counts.
- **Token Rollups:** Aggregates `total_prompt_tokens`, `total_completion_tokens`, and `total_tokens` grouped by `(requester, destination_name)` in deterministic ascending order.

## Consequences

### Positive
- Provides a local, drop-in OpenAI and Databricks Unity Gateway mirror on `127.0.0.1:4000` with zero leakage of raw local checkpoint or quantization metadata and zero mutations to the read-only `rapid-mlx` server on `:18091`.
- Enforces fail-closed input guardrails before rate-limit consumption or upstream invocation, eliminating quota exhaustion and upstream compute spend on malicious or non-compliant inputs while ensuring sensitive values cannot survive in Delta logs even when split across multipart payloads.
- Guarantees exact 19-column C3 Zerobus schema parity between lightweight Python `deltalake` appends and PySpark 3.5 / Delta 3.3 ANSI SQL analytics without running a persistent Spark JVM inside the gateway process.
- Preserves live inference availability during transient storage failures via fail-open logging, bounded retry buffering, and degraded-status reporting on `/healthz`.

### Trade-offs & Parked Follow-Ups
- Rate-limiter buckets and sliding windows reside in process memory, which is appropriate for the single-node loopback mirror; multi-replica horizontal scaling would require a shared Lakebase/Redis backing store.
- Under sustained disk unavailability beyond `max_buffered_records` (`10,000`), oldest uncommitted telemetry rows are evicted FIFO to protect workstation memory.
- Two non-blocking polish items are explicitly parked in `docs/milestone_receipts/M1_receipt.md` without modifying frozen L0 contracts: (1) audit `LOW-1` scrubbing of caller-controlled HTTP header fields and unknown `404` `model` strings written to C3 metadata columns, and (2) optional stripping of vendor-specific upstream `metrics.execution_reference` keys from chat completion responses.
