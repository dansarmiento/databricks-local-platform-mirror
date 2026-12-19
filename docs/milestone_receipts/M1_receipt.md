# Milestone M1 Verification Receipt

- **Milestone:** M1 — Local Unity Gateway Mirror, Guardrails, Rate Limiter & Zerobus Delta Sink
- **Repository:** `~/Developer/databricks-local-platform-mirror` (M1 worktree: `~/Developer/databricks-local-platform-mirror-m1`)
- **Branch:** `feat/m1-unity-gateway-mirror` (branched from `m0-contracts-frozen` @ `b14692e`)
- **Target Exit Tag:** `m1-gateway-verified`
- **Date:** 2026-12-19
- **Status:** PASSED (Ready for Human-Executed Commit, Merge & Annotated Tag)
- **Governance ADR:** `docs/adr/0003-unity-gateway-zerobus-schema-and-rate-limits.md`

---

## 1. Disjoint 3-Worker Implementation Inventory & Fence Integrity

Milestone M1 was implemented across **13 files** partitioned cleanly into 3 disjoint worker scopes plus **2 Phase 8 governance documents** (`15` total files). Zero frozen fences (`src/contracts/`, `.importlinter`, `pyproject.toml`, `uv.lock`, `.agents/hooks.json`) and zero M0 test files (`tests/contracts/`, `tests/smoke/`, `tests/conftest.py`) were modified.

| Scope | File Path | Role / Responsibility |
| :--- | :--- | :--- |
| **Worker 1** — Routing, Guardrails & Rate Limits (5 files) | `config/gateway_routes.yaml` | Declarative catalog: 6 standalone public route aliases, 1 internal non-standalone `"MTP"` sidecar, and 4 C6 unified memory recipes (`<= 44.0 GiB`). |
| | `src/gateway/route_registry.py` | C2 `ModelRoutePolicy` & C6 `MemoryBudgetPlan` loader/validator, sidecar rejection (`403 SIDECAR_ROUTE_FORBIDDEN`), and zero raw quantization leak guard. |
| | `src/gateway/guardrails.py` | Fail-closed recursive and multipart input guardrails (`403 GUARDRAIL_BLOCKED`), deep `[REDACTED_BLOCKED]` scrubbing, and cross-part redaction. |
| | `src/gateway/rate_limiter.py` | Thread-safe atomic per-`(requester, route_alias)` QPM token bucket + 60s sliding-window TPM limiter with FIFO `reconcile_tokens`. |
| | `tests/m1/test_routing_and_limits.py` | 12 offline tests covering YAML/C2/C6 validation, zero quantization leakage, guardrails (recursive/multipart/SSN/PAT), rate limits, FIFO reconciliation, and multithreaded contention. |
| **Worker 2** — L1 Zerobus Delta Sink & Analytics SQL (4 files) | `src/storage/__init__.py` | L1 storage package exports (`DeltaInferenceSink`, `GATEWAY_INFERENCE_ARROW_SCHEMA`, `records_to_arrow_table`). |
| | `src/storage/delta_inference_sink.py` | Thread-safe ACID `deltalake` sink with 19-column C3 PyArrow schema (non-null `request_tags` MAP keys), lazy init, bounded retry buffer (`10,000`), and deterministic commit-order readback. |
| | `sql/gateway_analytics/usage_and_latency.sql` | PySpark 3.5 ANSI SQL analytics (`PERCENTILE_CONT` scoped to completed 2xx excluding `STREAM_ABORTED`, `NULLIF`-guarded error/429 rates, `ARRAY_CONTAINS` guardrail count). |
| | `tests/m1/test_delta_inference_sink.py` | 4 offline tests covering 19-column schema parity, lazy init & ACID concurrency, PySpark 3.5 / Delta 3.3 ANSI SQL verification, and bounded failed-flush buffering. |
| **Worker 3** — FastAPI Gateway & Upstream Client (4 files) | `src/gateway/__init__.py` | L2 gateway package exports (`UnityGatewayService`, `create_app`, `app`, registry, guardrails, limiter, upstream client). |
| | `src/gateway/upstream_client.py` | Read-only async `httpx` client targeting external `127.0.0.1:18091/v1` (`0.5s` non-blocking `/models` probe, non-streaming and SSE streaming chat completions). |
| | `src/gateway/app.py` | FastAPI Unity Gateway (`GET /healthz`, `GET /v1/models`, `POST /v1/chat/completions`), admission pipeline ordering, SSE streaming with guaranteed `finally` Delta flush, and fail-open sink handling. |
| | `tests/m1/test_gateway_e2e_offline.py` | 8 offline ASGI (`MockTransport`) E2E tests plus 1 `@pytest.mark.live` E2E test against `127.0.0.1:18091` and local Delta round-trip. |
| **Phase 8** — Governance Docs (2 files) | `docs/adr/0003-unity-gateway-zerobus-schema-and-rate-limits.md` | Architecture decision record for Local Unity Gateway, admission controls, rate limits, Zerobus Delta schema, and ANSI SQL analytics. |
| | `docs/milestone_receipts/M1_receipt.md` | Milestone M1 verification receipt (this document). |

---

## 2. Phase 4 & Phase 5 Cold-Start Distinct-Model Adversarial Audit Trail

- **Auditor Model:** Distinct high-reasoning model (cold-start, separate from implementation sessions)

### Phase 4 — Initial Cold-Start Adversarial Audit
- **Verdict:** `VERDICT: REJECTED`
- **Findings Identified:**
  - **`HIGH-1`:** Nested and multipart input guardrail and redaction bypasses — sensitive payloads embedded inside nested objects, arbitrary mapping keys, or split across multipart content parts could evade admission checks or survive unredacted in C3 Delta logs.
  - **`MEDIUM-1`:** SQL `403` and `STREAM_ABORTED` attribution defects in `sql/gateway_analytics/usage_and_latency.sql` — `403 SIDECAR_ROUTE_FORBIDDEN` denials risked misattribution under `guardrail_blocked_count`, and aborted SSE streams (`status_code = 200` with `STREAM_ABORTED`) risked skewing `successful_requests`, `error_rate`, and `PERCENTILE_CONT` latency/TTFB percentiles.
  - **`MEDIUM-2`:** `reconcile_tokens` collision and FIFO window swap in `src/gateway/rate_limiter.py` — concurrent requests with identical pre-call token estimates or delayed reconciliations completing after window expiry could overwrite already-reconciled or newer-window entries.
  - **`MEDIUM-3`:** Adversarial test coverage gaps for nested/multipart evasion, broadened SSN and non-hex Databricks PAT variants, multithreaded limiter atomicity, FIFO/expired reconciliation non-collision, non-boolean `stream` (`422`), abandoned SSE iterator cleanup, and bounded Delta failure buffers.
  - **`LOW-1`–`LOW-3`:** Defense-in-depth findings covering caller-controlled header / unknown `404` `model` metadata scrubbing (`LOW-1`, explicitly parked in Section 5), request/stream validation and cleanup hardening (`LOW-2`), and bounded failed-flush buffering plus deterministic same-timestamp readback ordering (`LOW-3`).

### Phase 5 — Root-Cause Remediation
- Hardened `src/gateway/guardrails.py` with full recursive key/value extraction, multipart tight and space-joined boundary inspection, deep `[REDACTED_BLOCKED]` replacement for blocked calls, and cross-part span redaction for allowed calls; aligned `estimate_request_tokens` with recursive extraction.
- Hardened `sql/gateway_analytics/usage_and_latency.sql` so `successful_requests` and all four `PERCENTILE_CONT` metrics filter strictly on `status_code BETWEEN 200 AND 299 AND NOT ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED')`, `error_rate` counts `status_code >= 400 OR ARRAY_CONTAINS(logging_error_codes, 'STREAM_ABORTED')`, and `guardrail_blocked_count` filters strictly on `status_code = 403 AND ARRAY_CONTAINS(logging_error_codes, 'GUARDRAIL_BLOCKED')`.
- Upgraded `TokenBucketSlidingWindowRateLimiter` to track `_TpmEntry(timestamp, tokens, reconciled=False)` with `started_at` cutoff scoping and oldest-unreconciled FIFO matching under `threading.Lock`.
- Added strict `422 INVALID_STREAM_FLAG` validation, `_StreamSetup.aclose()` cleanup for abandoned upstream iterators, bounded failed-flush buffering (`max_buffered_records=10,000`, `dropped_count`), and deterministic commit-order Delta readback.
- Added targeted adversarial and multithreaded tests across `tests/m1/` (bringing M1 coverage to `24` offline tests + `1` live test).

### Phase 5 — Fresh Cold-Start Re-Audit
- **Auditor Model:** Distinct high-reasoning model (fresh cold-start context)
- **Verdict:** `VERDICT: APPROVED`
- **Outcome:** All `HIGH`, `MEDIUM`, and remediated `LOW` items verified resolved; `LOW-1` explicitly documented and parked as a non-blocking follow-up (Section 5).

---

## 3. Phase 6 Native Terminal 9-Point Red-Gate Verification

All nine M1 Red-Gate checks passed in native terminal verification on `feat/m1-unity-gateway-mirror`:

| # | Gate / Command | Verified Result |
| :-: | :--- | :--- |
| 1 | `uv lock --check` | **PASS** — `uv.lock` matches frozen `pyproject.toml` with zero drift |
| 2 | `uv sync --locked --offline` | **PASS** — deterministic offline `.venv` sync with zero package changes |
| 3 | `uv run ruff check src tests .agents/hooks` & `ruff format --check` | **PASS** — zero lint or formatting issues across M0 + M1 |
| 4 | `uv run basedpyright` | **PASS** — zero static type errors (Python 3.12) |
| 5 | `uv run lint-imports` | **PASS** — `2 kept / 0 broken` across `23` files / `49` dependencies (`layered_architecture` + `probes_no_gateway`) |
| 6 | `uv run pytest -v -m "not live"` | **PASS** — `145 passed / 5 deselected` (M0 `121` + M1 `24` offline tests; `0` failures) |
| 7 | OrbStack Spine Health (`:5434` / `:5050` / `:6007`) | **PASS** — all 3 loopback services healthy (`dbx-lakebase-mirror` PG17 `:5434`, `dbx-mlflow3-mirror` `:5050`, `dbx-phoenix-otel` `:6007`) |
| 8 | Hygiene & Leakage Scan | **PASS** — clean (zero concrete home paths, zero home URIs, zero plaintext credential prefixes, zero frozen-fence or M0 test diffs) |
| 9 | Spark JVM Teardown Verification | **PASS** — zero orphaned Spark JVMs verified after transient test exit (`SparkSession.getActiveSession() is None`) |

---

## 4. Phase 7 Human Live Smoke Sign-Off

### Live TCP Gateway Smoke (`127.0.0.1:4000 -> 127.0.0.1:18091`)
- **Route Alias:** `edge-router`
- **HTTP Response:** Status `200`, assistant content `"OK"`
- **Usage & Latency:** `21` total tokens, `ttfb=515ms`, `lat=516ms` (C3 `time_to_first_byte_ms <= latency_ms` invariant satisfied)
- **Delta ACID Persistence:** Committed Delta version `0` (`_delta_log/00000000000000000000.json`) with verified C3 `GatewayInferenceRecord` readback

### Live Pytest Suite & Combined M0 + M1 Totals
- **`uv run pytest -v -m live`:** **PASS** — `5/5` passed (`0` skipped), covering the 4 M0 OrbStack/`rapid-mlx` live probes plus M1 `test_live_gateway_e2e_rapid_mlx_and_delta_roundtrip`.
- **Combined M0 + M1 Test Total:** **`150/150` passing tests** (`145` offline + `5` live; `0` failures, `0` skipped).

---

## 5. Explicit Scope Parking (Non-Blocking Post-M1 Follow-Ups)

The following two non-blocking items are intentionally parked outside M1 to preserve scope discipline and frozen L0 contracts:

1. **Audit `LOW-1` — Scrubbing Caller-Controlled HTTP Headers & Unknown `404` `model` Strings in C3 Delta Metadata Columns:**
   - **Observation:** While `request` and `response` JSON payloads in C3 `GatewayInferenceRecord` undergo full recursive, cross-part, and deep `[REDACTED_BLOCKED]` redaction, caller-supplied HTTP metadata fields (`X-Databricks-Requester` -> `requester`, `X-Request-Tags` -> `request_tags`, `X-Request-Id` -> `request_id`) and unresolved `404 ROUTE_NOT_FOUND` `model` strings (`destination_name`) are stored verbatim without passing through `redact_text()`.
   - **Planned Follow-Up:** Add targeted scrubbing or bounded character-class sanitization on untrusted header-derived metadata columns and unresolved `404` `destination_name` values in a post-M1 hardening pass while retaining C3 non-empty field invariants.
2. **Phase 7 Live Observation — Optional Stripping of Vendor-Specific Upstream `metrics.execution_reference` Keys:**
   - **Observation:** Live responses forwarded from `rapid-mlx` (`127.0.0.1:18091`) include vendor-specific upstream keys (`metrics.execution_reference`) alongside standard OpenAI chat completion fields; the gateway rewrites `model` to the public route alias and passes remaining keys through.
   - **Planned Follow-Up:** Evaluate an optional response-envelope normalization filter to strip vendor-specific `metrics.execution_reference` keys if strict OpenAI / Databricks Unity Gateway response-schema minimalism is required by downstream SDK clients.

---

## 6. M1 Exit Target

- **Git Branch:** `feat/m1-unity-gateway-mirror` (from `m0-contracts-frozen` @ `b14692e`)
- **Worktree:** `~/Developer/databricks-local-platform-mirror-m1`
- **Release Action (Human-Executed — Not Performed Automatically):**
  1. Review final diff and commit the 13 M1 implementation files + 2 Phase 8 governance docs on `feat/m1-unity-gateway-mirror`.
  2. Merge into `main` per repository release policy and create annotated exit tag `m1-gateway-verified`.
