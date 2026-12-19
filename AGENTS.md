# `databricks-local-platform-mirror`

Local loopback-only mirror of the Databricks AI & Lakehouse platform (Unity Gateway, Lakebase PostgreSQL 17, MLflow 3, Arize Phoenix OTLP/HTTP, and Delta Lake with PySpark 3.5 ANSI SQL).

## Layer Architecture (`.importlinter`)

Imports flow strictly downward (`exhaustive = true`):
- **L3**: `src.cli`, `src.harnesses`
- **L2**: `src.gateway`, `src.probes` (`src.probes` is forbidden from importing `src.gateway`)
- **L1**: `src.storage`, `src.config`
- **L0**: `src.contracts` (frozen zero-dependency leaf: Python 3.12 stdlib + Pydantic v2 only)

## Frozen Fences

After Milestone M0 Session 1, the following five paths are frozen and guarded by `.agents/hooks.json`:
1. `src/contracts/`
2. `.importlinter`
3. `pyproject.toml`
4. `uv.lock`
5. `.agents/hooks.json`

## Standard Verification Commands

Always execute Python tooling via `uv run`:
- `uv run ruff check src tests .agents/hooks`
- `uv run ruff format --check src tests .agents/hooks`
- `uv run basedpyright`
- `uv run lint-imports`
- `uv run pytest -v -m "not live"` (offline contracts + PySpark/Delta smoke)
- `uv run pytest -v -m smoke` (PySpark/Delta + OrbStack/MLX smoke)

See `.agents/rules/01-contracts-and-fences.md` through `.agents/rules/04-workstation-hygiene.md` for full operational guardrails.
