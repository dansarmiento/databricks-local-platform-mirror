---
trigger: always_on
description: "uv Python 3.12 execution, linting, typing, PySpark OpenJDK 17 ANSI discipline, and pytest markers."
---

# Python, Spark, and Verification Discipline

## Python Toolchain
- Pin Python to `3.12` (`>=3.12,<3.13` in `pyproject.toml`, `.python-version` = `3.12`).
- Execute all Python commands through `uv run`; never run `pip install` against system or project Python.
- Verification suite:
  1. `uv run ruff check src tests .agents/hooks`
  2. `uv run ruff format --check src tests .agents/hooks`
  3. `uv run basedpyright`
  4. `uv run lint-imports`
  5. `uv run pytest -v -m "not live"` (strictly offline: AST purity, C1–C7 schemas, PySpark/Delta smoke)
  6. `uv run pytest -v -m smoke` (PySpark/Delta + live OrbStack/MLX probes)

## PySpark + Delta Lake on macOS
- Always resolve Homebrew OpenJDK 17 (`openjdk@17`) for PySpark 3.5 + Delta Spark 3.2/3.3.
- Always configure:
  - `spark.driver.host=127.0.0.1`
  - `spark.driver.bindAddress=127.0.0.1`
  - `spark.ui.enabled=false`
  - `spark.sql.ansi.enabled=true`
- Always tear down Spark deterministically in a `try`/`finally` block with `spark.stop()` and verify `SparkSession.getActiveSession() is None`.
