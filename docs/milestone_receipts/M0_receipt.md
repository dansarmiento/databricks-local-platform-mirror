# Milestone M0 Verification Receipt

- **Milestone:** M0 — Foundation, Frozen Contracts, Guard Hooks & OrbStack Spine
- **Repository:** `~/Developer/databricks-local-platform-mirror`
- **Branch:** `main`
- **Date:** 2026-12-18
- **Status:** PASSED (Ready for Atomic M0 Commit & Annotated Tag)
- **Governance ADRs:**
  - `docs/adr/0001-shared-orbstack-postgres17-topology.md`
  - `docs/adr/0002-frozen-contracts-and-readonly-mlx-boundary.md`

---

## 1. Verified Toolchain & Locked Package Versions

All Python execution is strictly managed via `uv` (`uv.lock` pinned to Python `>=3.12,<3.13`, `.python-version = 3.12`) with Homebrew OpenJDK 17 resolved for PySpark 3.5 + Delta Lake:

| Component | Verified Version | Notes |
| :--- | :--- | :--- |
| `uv` | `0.13.10` | Homebrew `aarch64-apple-darwin` |
| Python | `3.12.16` | Managed `.venv` via `uv sync --locked --offline` |
| Homebrew OpenJDK | `17.0.21.1` | `openjdk@17` (build `17.0.21.1+0`) |
| `pyspark` | `3.5.10` | ANSI SQL enabled (`spark.sql.ansi.enabled=true`), deterministic `spark.stop()` |
| `delta-spark` | `3.3.3` | Delta round-trip verified offline in `tests/smoke/test_pyspark_delta_smoke.py` |
| `mlflow` | `3.18.2` | Tracking, artifact proxy (`--serve-artifacts`), and prompt registry |
| `pydantic` | `2.14.4` | Frozen L0 C1–C7 contracts (`extra="forbid"`, `frozen=True`, `allow_inf_nan=False`) |

Supporting locked versions verified in `.venv`: `psycopg==3.3.10`, `fastapi==0.168.3`, `fastmcp==4.2.10`, `httpx==0.29.0`, `deltalake==1.7.0`, `ruff==0.17.8`, `basedpyright==1.40.2`, `import-linter==2.18`, `pytest==9.2.0`.

---

## 2. Frozen Fences & Contract Scope

The following five post-M0 frozen fences are locked and enforced by `.agents/hooks.json` with zero environment-variable bypasses:

1. `src/contracts/` (6 canonical `StrEnum`s, C1–C7 immutable Pydantic v2 models, 5 `@runtime_checkable` protocols; AST-pure stdlib + `pydantic` only)
2. `.importlinter` (`layered_architecture` L3 -> L2 -> L1 -> L0 `exhaustive = true` + `probes_no_gateway`)
3. `pyproject.toml`
4. `uv.lock`
5. `.agents/hooks.json`

---

## 3. Session 2 Live `.agents/hooks.json` Enforcement Proof

Live `PreToolUse` execution was probed against all three guards registered in `.agents/hooks.json`:

| Guard | Hook Script | Matcher | Live Probe Outcome |
| :--- | :--- | :--- | :--- |
| `shell-guard` | `.agents/hooks/shell_guard.py` | `run_command` | Denied live probe at token 0 (`{"decision": "deny", "reason": "..."}`); zero side effects |
| `leakage-guard` | `.agents/hooks/leakage_guard.py` | `write_file\|edit_file\|run_command` | Denied live probe at token 0 (`{"decision": "deny", "reason": "..."}`); zero workspace mutations |
| `contract-immutability-guard` | `.agents/hooks/contract_immutability_guard.py` | `write_file\|edit_file\|run_command` | Denied live probe at token 0 (`{"decision": "deny", "reason": "..."}`); zero workspace mutations |

All three guards intercepted live adversarial probes before tool execution with zero workspace mutations.

---

## 4. Cold-Start Distinct-Model Adversarial Audit Trail

- **Auditor Model:** Distinct high-reasoning model (cold-start, separate from implementation sessions)

### Pass 1 — Initial Cold-Start Audit
- **Verdict:** `VERDICT: REJECTED`
- **Findings Identified:**
  - `CRITICAL-01`: `.lstrip("./")` dotfile bypass in `.agents/hooks/contract_immutability_guard.py`, which stripped leading `.` characters from dotfiles (such as `.importlinter` and `.agents/hooks.json`) during path normalization.
  - `MEDIUM-01`: Hook hardening finding identified during adversarial shell/path review.
  - `MEDIUM-02`: Hook hardening finding identified during adversarial guard-coverage review.
  - `LOW-01`: Non-critical hygiene/hardening finding flagged for remediation.

### Remediation & Subprocess Test Hardening
- Replaced `.lstrip("./")` with `Path.resolve()` + `.removeprefix("./")` normalization and remediated `CRITICAL-01`, `MEDIUM-01`, `MEDIUM-02`, and `LOW-01` across `.agents/hooks/`.
- Added **70 subprocess contract tests** in `tests/contracts/test_hooks_guards.py` validating all three guards across relative, `./`, absolute, and `..` traversal paths, all five frozen fences, mutating vs. read-only `uv lock --check` commands, bare and full-path `sudo`/`sysctl`, `rapid-mlx` kill patterns, `pip install`, sibling repository references, home-path/URI leakage (including `tests/../` traversal denial), and API credential prefix blocking across `write_file`, `edit_file` (`Edits` arrays), and `run_command`.

### Pass 2 — Fresh Cold-Start Re-Audit
- **Auditor Model:** Distinct high-reasoning model (fresh cold-start context)
- **Verdict:** `VERDICT: APPROVED`
- **Parked Non-Blocking Items:** `LOW-02` and `LOW-03` documented and parked as non-blocking follow-ups without altering frozen fences.

---

## 5. 9-Point Native Terminal Red-Gate Verification

All nine M0 Red-Gate checks passed in native terminal verification:

| # | Gate / Command | Verified Result |
| :---: | :--- | :--- |
| 1 | `uv lock --check` | **PASS** — lockfile matches `pyproject.toml` |
| 2 | `uv sync --locked --offline` | **PASS** — deterministic offline environment sync |
| 3 | `uv run ruff check src tests .agents/hooks` | **PASS** — zero lint errors |
| 4 | `uv run ruff format --check src tests .agents/hooks` | **PASS** — zero formatting drift |
| 5 | `uv run basedpyright` | **PASS** — zero type errors (`standard` mode, Python 3.12) |
| 6 | `uv run lint-imports` | **PASS** — `2 kept / 0 broken` (`layered_architecture` + `probes_no_gateway`) |
| 7 | `uv run pytest -v -m "not live"` | **PASS** — `121 passed / 4 deselected` (AST purity, C1–C7 invariants, 70 subprocess hook tests, offline PySpark/Delta ANSI smoke) |
| 8 | OrbStack Spine Health (`:5434` / `:5050` / `:6007`) | **PASS** — all 3 loopback containers healthy (`dbx-lakebase-mirror` PG17 with `mlflow_db`, `lakebase_sessions`, `prior_auth`, `lakehouse_apps`; `dbx-mlflow3-mirror` HTTP 200 `/health`; `dbx-phoenix-otel` HTTP 200 `/healthz`) |
| 9 | `uv run pytest -v -m smoke` | **PASS** — `4 passed / 1 skipped` (PySpark/Delta + `:5434` + `:5050` + `:6007` passed; `:18091` `rapid-mlx` skipped gracefully with remediation hint) |

---

## 6. M0 Exit Target

- **Git Branch:** `main`
- **Release Action (Human-Executed):**
  1. Single atomic commit on `main` capturing the M0 foundation, frozen contracts, guard hooks, OrbStack spine, test suite, and `docs/` governance records.
  2. Annotated Git tag `m0-contracts-frozen` pointing to the atomic M0 commit:
     ```bash
     git tag -a m0-contracts-frozen -m "Milestone M0: frozen L0 contracts, fail-closed guard hooks, and loopback OrbStack spine"
     ```
