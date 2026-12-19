# Milestone M2 Verification Receipt

- **Milestone:** M2 — MLflow 3 GenAI Evaluation, Prompt Registry, `ResponsesAgent` OTLP Tracing, Streamable HTTP MCP & Hybrid Search Parity
- **Repository:** `~/Developer/databricks-local-platform-mirror` (M2 worktree: `~/Developer/databricks-local-platform-mirror-m2`)
- **Branch:** `feat/m2-mlflow3-mcp-harness` (branched from `m1-gateway-verified` @ `883e116`)
- **Target Exit Tag:** `m2-mlflow-mcp-verified`
- **Date:** 2026-12-19
- **Status:** PASSED (Ready for Human-Executed Commit, Merge & Annotated Tag)
- **Governance ADR:** `docs/adr/0004-mlflow3-responses-agent-and-streamable-http-mcp.md`

---

## 1. Deliverables Inventory & Frozen Fence Integrity

Milestone M2 comprises an exact **12-file footprint**: **10 verified implementation and test files** under `src/harnesses/` and `tests/m2/` (with **36 locked public exports** in `src/harnesses/__init__.py`) plus **2 Phase 8 governance documents** (`ADR-0004` and `M2_receipt.md`).

| Scope | File Path | Role / Responsibility |
| :--- | :--- | :--- |
| **Package Facade** (1 file) | `src/harnesses/__init__.py` | Locked L3 public export surface re-exporting all 36 M2 classes, protocols, functions, and error types across the six harness modules. |
| **Worker 1** — MLflow 3 Prompt Registry & GenAI Eval (3 files) | `src/harnesses/prompt_registry.py` | Per-instance `MlflowClient` Prompt Registry (`MlflowPromptRegistryHarness`) implementing L0 `PromptRegistryProtocol`, `cache_ttl_seconds=0` uncached readbacks, strict downward `rollback_alias`, and immutable Pydantic v2 receipts. |
| | `src/harnesses/eval_template.py` | Offline-safe `@mlflow.genai.scorer` suite (`expected_facts_coverage`, `structured_output_validity`, L2-reusing `guardrail_safety_compliance` with recursive/JSON normalization, `make_gateway_judge_scorer`), fail-closed finite threshold gating, full MLflow URI/experiment/env restoration, and SQLite `artifact_location` scoping. |
| | `tests/m2/test_prompt_registry_and_eval.py` | Offline unit/adversarial tests plus 1 `@pytest.mark.live` test against live OrbStack MLflow 3 (`127.0.0.1:5050`). |
| **Worker 2** — `ResponsesAgent` & Phoenix OTLP/HTTP Bridge (3 files) | `src/harnesses/otel_exporter.py` | Loopback-only OTLP/HTTP protobuf `SpanExporter` (`PhoenixOtlpHttpSpanExporter`) over `opentelemetry-proto` + `httpx`, hard-rejecting `grpc://`, `:4317`, `:6006`, and non-loopback hosts, preserving caller `openinference.project.name`, and `WeakKeyDictionary`-tracked `phoenix_mlflow_trace_bridge`. |
| | `src/harnesses/responses_agent_smoke.py` | `PlatformSmokeResponsesAgent(mlflow.pyfunc.ResponsesAgent)` (`predict` + `predict_stream`, 3-span `AGENT -> TOOL -> LLM` hierarchy), pluggable `CompletionBackend`, full MLflow state restoration, and SQLite `artifact_location` scoping. |
| | `tests/m2/test_responses_agent_and_otel.py` | Offline wire-roundtrip, bridge-isolation, and smoke tests plus 1 `@pytest.mark.live` test exporting OTLP/HTTP spans to live OrbStack Phoenix (`127.0.0.1:6007/v1/traces`) with `trace_id` readback. |
| **Worker 3** — Streamable HTTP MCP & Hybrid Search Parity (3 files) | `src/harnesses/mcp_compliance_probe.py` | Stateful FastMCP 4.2.10 Streamable HTTP (`/mcp`, `stateless_http=False`) reference server, ephemeral loopback TCP runner, and L0 `HealthProbeProtocol` probe (`McpStreamableHttpComplianceProbe`) with explicit ASGI lifespan entry (`httpx.ASGITransport`) and negative `GET /sse` (`404`/`405`) verification. |
| | `src/harnesses/search_parity_stub.py` | Deterministic `LocalHybridSearchIndex` (`ANN`, `FULL_TEXT` BM25, `HYBRID` RRF) + `HashingEmbeddingBackend`, Databricks Vector Search pre-filter grammar, last-write-wins batch `upsert` deduplication, and lossless `pyarrow.Table` round-trip with automatic dimension inference. |
| | `tests/m2/test_mcp_streamable_http_and_search.py` | Offline ASGI MCP compliance, hybrid search, pre-filter, Arrow round-trip, and 36-export lock tests plus 1 `@pytest.mark.live` ephemeral loopback TCP FastMCP test. |
| **Phase 8** — Governance Docs (2 files) | `docs/adr/0004-mlflow3-responses-agent-and-streamable-http-mcp.md` | Architecture decision record covering frozen-venv constraints, MLflow 3 prompt/eval/agent harnesses, OTLP/HTTP Phoenix bridge, Streamable HTTP MCP, hybrid search parity, and risk mitigations (`RSK-01`, `RSK-07`, `RSK-09`, `RSK-10`). |
| | `docs/milestone_receipts/M2_receipt.md` | Milestone M2 verification receipt (this document). |

### Frozen Fence Confirmation (Zero Diffs)
Zero files were modified across all **11 frozen fences** relative to `m1-gateway-verified` (`883e116`):
1. `src/contracts/`
2. `pyproject.toml`
3. `uv.lock`
4. `.importlinter`
5. `.agents/hooks.json`
6. `src/gateway/`
7. `src/storage/`
8. `tests/contracts/`
9. `tests/smoke/`
10. `tests/conftest.py`
11. `tests/m1/`

---

## 2. Verification & Multi-Round Cold-Start Adversarial Audit Trail

### Phase 3 — Disjoint 3-Worker Swarm Implementation
- **Build & Verification:** Parallel implementation across 3 disjoint scopes (`prompt_registry` + `eval_template`; `otel_exporter` + `responses_agent_smoke`; `mcp_compliance_probe` + `search_parity_stub`) followed by automated offline verification.
- **Initial Offline Baseline:** `229 passed, 8 deselected` (`uv run pytest -v -m "not live"`).

### Phase 4 — Cold-Start Adversarial Audit Round 1
- **Auditor Model:** Distinct high-reasoning model (cold-start, separate from implementation)
- **Verdict:** `VERDICT: REJECTED` (`0 CRITICAL, 2 HIGH, 4 MEDIUM, 1 LOW`)
- **Findings Identified:**
  - **`HIGH-1`:** Incomplete MLflow active experiment ID and `MLFLOW_*` environment variable restoration in evaluation and smoke runners.
  - **`HIGH-2`:** `guardrail_safety_compliance` required bounded recursive object normalization (Pydantic models, dataclasses, sets, nested containers) and embedded JSON string unpacking to close evasion gaps.
  - **`MEDIUM-1`:** `rollback_alias` required strict downward direction enforcement (`target_version < previous_version`), rejection of unset aliases, and deterministic selection across non-contiguous version histories.
  - **`MEDIUM-2`:** Evaluation scorers and threshold gating required fail-closed schema validation and strict finite threshold enforcement (`NaN`/`Inf` rejected before creating runs or tags).
  - **`MEDIUM-3`:** `PhoenixOtlpHttpSpanExporter` needed to preserve caller-supplied `openinference.project.name` resource attributes by default (`override_project_name=False`).
  - **`MEDIUM-4`:** `LocalHybridSearchIndex.from_arrow_table()` needed automatic non-default dimension inference when schema metadata is absent, and `upsert()` needed deterministic last-write-wins deduplication within a single batch.
  - **`LOW-1`:** Additional adversarial regression tests and Phoenix poll-helper hardening (null GraphQL `data` handling and REST cursor pagination).

### Phase 5 — Remediation Round 1
- **Implementer Model:** Primary implementation model
- **Outcome:** Closed all 7 Round 1 findings (`HIGH-1`, `HIGH-2`, `MEDIUM-1`–`MEDIUM-4`, `LOW-1`) with targeted regression tests across `tests/m2/`.
- **Offline Verification:** `246 passed, 8 deselected`.

### Phase 4 — Cold-Start Re-Audit Round 2
- **Auditor Model:** Distinct high-reasoning model (fresh cold-start context)
- **Verdict:** `VERDICT: REJECTED` (`0 CRITICAL, 1 HIGH, 0 MEDIUM, 0 LOW`)
- **Findings Identified:**
  - Confirmed all 7 Round 1 findings fully closed.
  - **`HIGH-NEW-1`:** Unscoped SQLite experiment `artifact_location` in `src/harnesses/responses_agent_smoke.py` and tests created an async trace-export race capable of leaking `./mlruns/` directories into the repository root.

### Phase 5 — Remediation Round 2
- **Implementer Model:** Primary implementation model
- **Outcome:** Closed `HIGH-NEW-1` by explicitly scoping SQLite experiment `artifact_location` to `<db_parent>/mlartifacts` in `responses_agent_smoke.py` and adding regression coverage verifying zero `./mlruns/` creation.
- **Verification:** 3 consecutive clean runs (`40 passed` each, zero `./mlruns/` created) and full offline suite `247 passed, 8 deselected`.

### Phase 4 — Final Cold-Start Sign-Off
- **Auditor Model:** Distinct high-reasoning model (fresh cold-start context)
- **Verdict:** `VERDICT: APPROVED` (`0 CRITICAL, 0 HIGH, 0 MEDIUM, 0 LOW`)

---

## 3. Phase 6 Native Terminal 9-Point Red-Gate Verification

All nine native terminal Red-Gate checks passed on `feat/m2-mlflow3-mcp-harness`:

| # | Gate / Check | Verified Result |
| :-: | :--- | :--- |
| 1 | `uv lock --check` | **PASS** — 157 locked packages match frozen `pyproject.toml` with zero drift |
| 2 | `uv run ruff check` & `ruff format --check` | **PASS** — zero lint or formatting issues across 44 files |
| 3 | `uv run basedpyright` | **PASS** — `0` errors across workspace (`src`, `tests`) + `.agents/hooks` |
| 4 | `uv run lint-imports` | **PASS** — `2 kept / 0 broken` across `29` files / `65` dependencies (`layered_architecture` + `probes_no_gateway`) |
| 5 | `uv run pytest -v -m "not live"` | **PASS** — `247 passed, 8 deselected` (M0 `121` + M1 `24` + M2 `102` offline tests) |
| 6 | Hygiene & Leakage Scan | **PASS** — `HYGIENE_SCAN: CLEAN` |
| 7 | Root Artifact Hygiene | **PASS** — `NO_STRAY_ROOT_ARTIFACTS: OK` (zero `./mlruns/` or scratch artifacts) |
| 8 | Transient Process Cleanup | **PASS** — `PID_43563_EXITED: OK` |
| 9 | Spark JVM Teardown Verification | **PASS** — `NO_ORPHANED_SPARK_JVM: OK` |

---

## 4. Phase 7 Live Smoke Sign-Off (`uv run pytest -v -m live`)

- **Command:** `uv run pytest -v -m live`
- **Result:** **PASS** — `6 passed, 2 skipped, 247 deselected` in `7.72s`
- **Breakdown:**
  - **All 3 M2 Live Tests Passed:**
    1. `tests/m2/test_prompt_registry_and_eval.py::test_live_mlflow3_prompt_registry_and_genai_eval_smoke` — passed against live OrbStack MLflow 3 (`127.0.0.1:5050`).
    2. `tests/m2/test_responses_agent_and_otel.py::test_live_phoenix_otlp_export_and_readback` — passed against live OrbStack Arize Phoenix (`127.0.0.1:6007/v1/traces`) with OTLP/HTTP export and `trace_id` readback.
    3. `tests/m2/test_mcp_streamable_http_and_search.py::test_mcp_probe_live_ephemeral_loopback_tcp` — passed against an ephemeral loopback TCP FastMCP 4.2.10 Streamable HTTP server.
  - **All 3 Required OrbStack Spine Probes Passed:** `dbx-lakebase-mirror` PG17 (`:5434`), `dbx-mlflow3-mirror` (`:5050`), and `dbx-phoenix-otel` (`:6007`).
  - **2 Optional Inference Tests Skipped Cleanly:** Both optional `:18091` (`rapid-mlx`) live tests skipped cleanly while the external local inference server was stopped (matching C7 `OPTIONAL_PROBE_SERVICES` policy).
- **Combined Verified M2 Suite Total:** **`253/253` executed passing** (`247` offline + `6` live; `0` failures).

---

## 5. Non-Blocking Scope Parking

- **New M2 Parked Findings:** **None (`0`)** — all Round 1 (`7`) and Round 2 (`1`) audit findings were closed and approved before sign-off.
- **Carried Forward Unchanged from Prior Milestones:**
  - **From M0 (`docs/milestone_receipts/M0_receipt.md`):** Non-blocking hook polish items `LOW-02` and `LOW-03`.
  - **From M1 (`docs/milestone_receipts/M1_receipt.md`):**
    1. Audit `LOW-1` — targeted scrubbing of caller-controlled HTTP header fields (`X-Databricks-Requester`, `X-Request-Tags`, `X-Request-Id`) and unresolved `404` `model` strings written to C3 Delta metadata columns.
    2. Phase 7 live observation — optional stripping of vendor-specific upstream `metrics.execution_reference` keys from chat completion responses.

---

## 6. M2 Exit Target

- **Git Branch:** `feat/m2-mlflow3-mcp-harness` (from `m1-gateway-verified` @ `883e116`)
- **Worktree:** `~/Developer/databricks-local-platform-mirror-m2`
- **Release Action (Human-Executed — Not Performed Automatically):**
  1. Review the exact 12-file diff (`10` M2 code/test files + `docs/adr/0004-mlflow3-responses-agent-and-streamable-http-mcp.md` + `docs/milestone_receipts/M2_receipt.md`) and commit on `feat/m2-mlflow3-mcp-harness`.
  2. Merge into `main` per repository release policy and create annotated exit tag `m2-mlflow-mcp-verified`.
