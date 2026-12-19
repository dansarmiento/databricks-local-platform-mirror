---
trigger: always_on
description: "L0-L3 layer boundaries, AST purity for src/contracts, and the 5 frozen fences."
---

# Contracts and Architectural Fences

## Zero-Dependency L0 Leaf (`src/contracts/`)
- `src/contracts/` may import **only** Python 3.12 standard library modules and `pydantic` v2 (plus internal `src.contracts.*` modules).
- Never import `pydantic_settings`, `os`, `sys`, `subprocess`, `httpx`, `psycopg`, `mlflow`, `pyspark`, `deltalake`, `fastapi`, or `fastmcp` inside `src/contracts/`.
- Every Pydantic model in `src/contracts/` must declare `model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)`.
- Use plain `@property` (not `@computed_field`) for derived URLs/URIs so `Model.model_validate(instance.model_dump())` round-trips cleanly under `extra="forbid"`.

## Four-Layer Import Fence (`.importlinter`)
- Imports flow strictly downward with `exhaustive = true`:
  - `L3`: `src.cli | src.harnesses`
  - `L2`: `src.gateway | src.probes`
  - `L1`: `src.storage | src.config`
  - `L0`: `src.contracts`
- `src.probes` is explicitly forbidden from importing `src.gateway`.

## Frozen Fences
After Milestone M0 Session 1, the following five paths are immutable and enforced by `.agents/hooks.json`:
1. `src/contracts/`
2. `.importlinter`
3. `pyproject.toml`
4. `uv.lock`
5. `.agents/hooks.json`
