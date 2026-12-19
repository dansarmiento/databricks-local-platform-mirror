"""Release hygiene and documentation alignment tests (Milestone M3).

Two-scope offline verification suite:
- Scope 1: Repo-wide tracked + non-ignored workspace files (secret prefixes,
  concrete home paths outside tests/, sibling repo leakage on public/runtime surfaces).
- Scope 2: Public portfolio documentation (README.md, LOCAL_TO_CLOUD_PARITY.md,
  FREE_EDITION_QUOTA_LEDGER.md) checked for zero raw runtime/quantization names,
  zero internal build-log/prompt jargon, positive parity assertions, and exact
  numeric alignment with config/free_edition_quotas.yaml.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
QUOTAS_YAML_PATH = REPO_ROOT / "config" / "free_edition_quotas.yaml"

README_PATH = REPO_ROOT / "README.md"
PARITY_DOC_PATH = REPO_ROOT / "docs" / "architecture" / "LOCAL_TO_CLOUD_PARITY.md"
QUOTA_LEDGER_DOC_PATH = REPO_ROOT / "docs" / "architecture" / "FREE_EDITION_QUOTA_LEDGER.md"

PUBLIC_PORTFOLIO_DOCS: tuple[Path, ...] = (
    README_PATH,
    PARITY_DOC_PATH,
    QUOTA_LEDGER_DOC_PATH,
)

# Dynamically concatenate secret prefixes so this test file satisfies PreToolUse
# secret-hygiene hooks without storing raw credential prefixes in source text.
_SECRET_PREFIXES: tuple[str, ...] = (
    "sk" + "-",
    "AI" + "za",
    "da" + "pi",
)

_SECRET_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "|".join(re.escape(prefix) for prefix in _SECRET_PREFIXES)
    + r")[A-Za-z0-9_-]*"
)

# Matches concrete /Users/<name> or /home/<name> paths (case-insensitively) and file:// home URIs
# without false-positiving on regex character classes or placeholders like '/Users/<user>'.
_CONCRETE_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+", re.IGNORECASE)
_FILE_HOME_URI_RE = re.compile(r"file://" + r"/(?:Users|home)/", re.IGNORECASE)

# Dynamically assemble sibling repository names so they are checked cleanly
# without triggering workstation hygiene filters in runtime/public surfaces.
_SIBLING_REPO_NAMES: tuple[str, ...] = (
    "databricks-hls-" + "prior-auth-agent",
    "lakehouse-pyspark-" + "migration-kit",
    "databricks-interview-" + "gauntlet",
    "Local" + "AgentLab",
    "Clinical" + "Prism",
    "human-psych-" + "guard",
)

_RAW_RUNTIME_AND_QUANT_TOKENS: tuple[str, ...] = (
    "-4bit",
    "-6bit",
    "-8bit",
    "mlx-community",
    "nativ-community",
    "rapid-mlx",
    "rapid_mlx",
)

_INTERNAL_JARGON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("swarm", re.compile(r"\bswarm\b", re.IGNORECASE)),
    ("grill-me", re.compile(r"\bgrill-me\b", re.IGNORECASE)),
    ("Phase 0-8", re.compile(r"\bPhase\s+[0-8]\b", re.IGNORECASE)),
    ("Worker A/B/C", re.compile(r"\bWorker\s+[ABC]\b", re.IGNORECASE)),
    ("Cold-Start", re.compile(r"\bCold[- ]Start\b", re.IGNORECASE)),
    ("Gemini", re.compile(r"\bGemini\b", re.IGNORECASE)),
    ("Antigravity", re.compile(r"\bAntigravity\b", re.IGNORECASE)),
    ("Red-Gate", re.compile(r"\bRed[- ]Gate\b", re.IGNORECASE)),
    ("M0-M3 receipt", re.compile(r"\bM[0-3]_receipt\b", re.IGNORECASE)),
)

_EXCLUDED_WALK_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        ".cache",
        "__pycache__",
        ".ruff_cache",
        ".pytest_cache",
        ".mypy_cache",
        ".import_linter_cache",
        "lakehouse",
        "spark-warehouse",
        "metastore_db",
        "data",
        "dist",
        "build",
        "mlruns",
        "mlartifacts",
    }
)

_EXCLUDED_WALK_FILES: frozenset[str] = frozenset(
    {
        ".git",
        ".env",
        ".env.local",
        ".env.databricks",
        ".DS_Store",
        "derby.log",
    }
)

_EXCLUDED_WALK_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".pem", ".key"})

# Minimal explicit allowlist for governance / frozen M0 files that legitimately
# enumerate workstation deny-lists or port isolation rationale.
# Never exempt docker/, sql/, .env.*.example, tests/m1/, tests/m2/, tests/m3/, or M3 docs.
_SIBLING_REPO_ALLOWLIST_FILES: frozenset[str] = frozenset(
    {
        "AGENTS.md",
        "docs/adr/0001-shared-orbstack-postgres17-topology.md",
        "tests/contracts/test_hooks_guards.py",
    }
)


def _walk_workspace_files_fallback(root: Path) -> list[Path]:
    """Deterministic filesystem fallback when git cannot read a worktree gitfile."""
    discovered: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _EXCLUDED_WALK_DIRS and not d.endswith(".egg-info")
        )
        base = Path(dirpath)
        for filename in sorted(filenames):
            if filename in _EXCLUDED_WALK_FILES:
                continue
            candidate = base / filename
            if candidate.suffix in _EXCLUDED_WALK_SUFFIXES:
                continue
            if candidate.is_file():
                discovered.append(candidate)
    return sorted(discovered)


def _discover_scope1_files(root: Path = REPO_ROOT) -> list[Path]:
    """Discover tracked + non-ignored untracked files via git, with filesystem fallback."""
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            capture_output=True,
            check=False,
            timeout=10,
        )
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=root,
            capture_output=True,
            check=False,
            timeout=10,
        )
    except OSError:
        return _walk_workspace_files_fallback(root)

    if tracked.returncode != 0 or untracked.returncode != 0:
        return _walk_workspace_files_fallback(root)

    rel_entries: set[str] = set()
    for raw_bytes in (tracked.stdout, untracked.stdout):
        for chunk in raw_bytes.split(b"\x00"):
            if chunk:
                rel_entries.add(chunk.decode("utf-8"))

    paths = [root / rel for rel in sorted(rel_entries) if (root / rel).is_file()]
    return paths


def _is_sibling_repo_allowlisted(rel_path: Path) -> bool:
    rel_posix = rel_path.as_posix()
    if rel_posix in _SIBLING_REPO_ALLOWLIST_FILES:
        return True
    return bool(rel_path.parts and rel_path.parts[0] == ".agents")


def _read_text_if_utf8(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _load_quotas_yaml() -> dict[str, Any]:
    if not QUOTAS_YAML_PATH.is_file():
        pytest.fail(f"Missing required quota ledger YAML: {QUOTAS_YAML_PATH}")
    loaded = yaml.safe_load(QUOTAS_YAML_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), "config/free_edition_quotas.yaml must parse to a mapping"
    return loaded


def test_filesystem_fallback_walker_excludes_ignored_artifacts() -> None:
    """Fallback workspace walker must remain deterministic and skip venv/cache/secrets."""
    files = _walk_workspace_files_fallback(REPO_ROOT)
    assert files, "Expected workspace walker to discover repository files"
    rel_paths = {p.relative_to(REPO_ROOT) for p in files}
    assert Path("README.md") in rel_paths
    assert Path("pyproject.toml") in rel_paths
    for rel in rel_paths:
        assert not (set(rel.parts) & _EXCLUDED_WALK_DIRS), f"Excluded dir leaked: {rel}"
        assert rel.name not in _EXCLUDED_WALK_FILES, f"Excluded file leaked: {rel}"


def test_scope1_zero_secret_prefixes_repo_wide() -> None:
    """Scope 1: Zero credential prefixes across all tracked and non-ignored files."""
    files = _discover_scope1_files()
    assert files, "No files discovered for Scope 1 hygiene scan"

    violations: list[str] = []
    for path in files:
        content = _read_text_if_utf8(path)
        if content is None:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(content.splitlines(), start=1):
            match = _SECRET_PREFIX_RE.search(line)
            if match is not None:
                violations.append(f"{rel}:{lineno}: matched secret prefix {match.group(0)!r}")

    assert not violations, "Secret prefix leakage detected:\n" + "\n".join(violations)


def test_scope1_zero_concrete_home_paths_outside_tests() -> None:
    """Scope 1: Zero concrete home paths or file:// home URIs outside tests/."""
    files = _discover_scope1_files()
    violations: list[str] = []

    for path in files:
        rel_path = path.relative_to(REPO_ROOT)
        if rel_path.parts and rel_path.parts[0] == "tests":
            continue
        content = _read_text_if_utf8(path)
        if content is None:
            continue
        rel = rel_path.as_posix()
        for lineno, line in enumerate(content.splitlines(), start=1):
            if _CONCRETE_HOME_PATH_RE.search(line):
                violations.append(
                    f"{rel}:{lineno}: concrete '/Users/<name>' or '/home/<name>' path detected"
                )
            if _FILE_HOME_URI_RE.search(line):
                violations.append(f"{rel}:{lineno}: concrete 'file://' home URI detected")

    assert not violations, "Concrete home path leakage detected:\n" + "\n".join(violations)


def test_scope1_zero_sibling_repo_names_repo_wide() -> None:
    """Scope 1: Zero sibling repository names across all Scope 1 files outside minimal allowlist."""
    files = _discover_scope1_files()
    scanned_files: set[str] = set()
    violations: list[str] = []

    for path in files:
        rel_path = path.relative_to(REPO_ROOT)
        if _is_sibling_repo_allowlisted(rel_path):
            continue
        content = _read_text_if_utf8(path)
        if content is None:
            continue
        rel = rel_path.as_posix()
        scanned_files.add(rel)
        lowered = content.lower()
        for sibling in _SIBLING_REPO_NAMES:
            if sibling.lower() in lowered:
                violations.append(f"{rel}: contains forbidden sibling repo name {sibling!r}")

    for must_be_scanned in (
        "README.md",
        "docs/architecture/LOCAL_TO_CLOUD_PARITY.md",
        "docs/architecture/FREE_EDITION_QUOTA_LEDGER.md",
        "docker/docker-compose.yml",
        ".env.local.example",
        "tests/m3/test_doctor_cli_offline.py",
        "tests/m3/test_release_hygiene.py",
    ):
        assert must_be_scanned in scanned_files, (
            f"Expected {must_be_scanned} to be scanned by sibling-repo guard"
        )
    assert not violations, "Sibling repository leakage detected:\n" + "\n".join(violations)


def test_scope2_public_docs_exist_and_are_non_empty() -> None:
    """Scope 2: All three required executive/architecture markdown documents exist."""
    for doc_path in PUBLIC_PORTFOLIO_DOCS:
        assert doc_path.is_file(), f"Missing required documentation file: {doc_path}"
        assert doc_path.read_text(encoding="utf-8").strip(), f"Empty documentation file: {doc_path}"


def test_scope2_zero_raw_quantization_or_runtime_identifiers() -> None:
    """Scope 2: Zero raw quantization suffixes or local runtime identifiers in public docs."""
    violations: list[str] = []
    for doc_path in PUBLIC_PORTFOLIO_DOCS:
        rel = doc_path.relative_to(REPO_ROOT).as_posix()
        content = doc_path.read_text(encoding="utf-8")
        lowered = content.lower()
        for token in _RAW_RUNTIME_AND_QUANT_TOKENS:
            if token.lower() in lowered:
                violations.append(f"{rel}: contains forbidden raw identifier {token!r}")

    assert not violations, "Raw runtime/quantization leakage in public docs:\n" + "\n".join(
        violations
    )


def test_scope2_zero_internal_build_log_or_prompt_jargon() -> None:
    """Scope 2: Zero internal orchestration, prompt-craft, or build-log jargon in public docs."""
    violations: list[str] = []
    for doc_path in PUBLIC_PORTFOLIO_DOCS:
        rel = doc_path.relative_to(REPO_ROOT).as_posix()
        content = doc_path.read_text(encoding="utf-8")
        for label, pattern in _INTERNAL_JARGON_PATTERNS:
            match = pattern.search(content)
            if match is not None:
                violations.append(
                    f"{rel}: contains forbidden internal jargon ({label}: {match.group(0)!r})"
                )

    assert not violations, (
        "Internal build-log/prompt jargon detected in public docs:\n" + "\n".join(violations)
    )


def test_scope2_readme_and_parity_doc_positive_invariants() -> None:
    """Scope 2: Verify required executive README and parity matrix content."""
    readme = README_PATH.read_text(encoding="utf-8")
    parity = PARITY_DOC_PATH.read_text(encoding="utf-8")

    # Mermaid architecture diagram in README
    assert "```mermaid" in readme
    assert re.search(r"```mermaid\s*\n\s*(?:flowchart|graph)\b", readme) is not None

    # Required README quickstart, spend guarantee, targets, and doc links
    for required_token in (
        "$0.00",
        "uv sync --locked --group dev",
        "uv run python -m src.cli.doctor",
        "--mode offline",
        "--json --strict",
        "--mode live --mcp-url http://127.0.0.1:8110/mcp --receipt-out .cache/parity_receipt.json",
        "dev_free_edition",
        "prod_enterprise",
        "HIPAA BAA",
        "ESC",
        "docs/architecture/LOCAL_TO_CLOUD_PARITY.md",
        "docs/architecture/FREE_EDITION_QUOTA_LEDGER.md",
    ):
        assert required_token in readme, f"README.md missing required token: {required_token!r}"

    # All five canonical loopback ports must appear in both README and parity matrix
    for port in ("4000", "5050", "5434", "6007", "18091"):
        assert port in readme, f"README.md missing loopback port {port}"
        assert port in parity, f"LOCAL_TO_CLOUD_PARITY.md missing loopback port {port}"

    # Required parity matrix coverage
    for required_parity_token in (
        "dev_free_edition",
        "prod_enterprise",
        "HIPAA BAA",
        "ESC",
        "Unity Gateway",
        "Lakebase",
        "mlflow_db",
        "lakebase_sessions",
        "prior_auth",
        "lakehouse_apps",
        "MLflow 3",
        "/v1/traces",
        "4317",
        "/mcp",
        "/sse",
        "Hybrid Search",
        "PySpark 3.5",
        "ANSI SQL",
        "--mode live --mcp-url http://127.0.0.1:8110/mcp --receipt-out .cache/parity_receipt.json",
    ):
        assert required_parity_token in parity, (
            f"LOCAL_TO_CLOUD_PARITY.md missing required coverage: {required_parity_token!r}"
        )


def test_scope2_quota_ledger_exact_numeric_alignment_with_yaml() -> None:
    """Scope 2: FREE_EDITION_QUOTA_LEDGER.md must match config/free_edition_quotas.yaml exactly."""
    quotas = _load_quotas_yaml()
    ledger = QUOTA_LEDGER_DOC_PATH.read_text(encoding="utf-8")

    # Spend ceiling and core compute invariants
    assert quotas["spend_ceiling_usd"] == 0.0
    assert "$0.00" in ledger

    compute = quotas["compute"]
    assert compute["compute_mode"] in ledger
    assert f'"{compute["serverless_environment_version"]}"' in ledger
    assert compute["default_performance_target"] in ledger

    # Exact numeric alignment with every cap in portfolio_caps
    caps: dict[str, int] = quotas["portfolio_caps"]
    for cap_key, cap_value in caps.items():
        cap_pattern = re.compile(rf"`{re.escape(cap_key)}`\s*\|\s*`{cap_value}`")
        assert cap_pattern.search(ledger) is not None, (
            f"FREE_EDITION_QUOTA_LEDGER.md missing exact cap row for {cap_key}={cap_value}"
        )

    # Exact alignment with every project row in portfolio_declarations and column sums
    declarations: list[dict[str, Any]] = quotas["portfolio_declarations"]
    total_apps = 0
    total_ai_search = 0
    total_lakebase = 0
    total_pipelines = 0

    for entry in declarations:
        project_id = str(entry["project_id"])
        logical_name = str(entry["logical_name"])
        apps = int(entry["databricks_apps"])
        ai_search = int(entry["ai_search_endpoints"])
        lakebase = int(entry["lakebase_projects"])
        pipelines = int(entry["active_lakeflow_pipelines"])

        total_apps += apps
        total_ai_search += ai_search
        total_lakebase += lakebase
        total_pipelines += pipelines

        row_pattern = re.compile(
            rf"\|\s*`{re.escape(project_id)}`\s*\|\s*`{re.escape(logical_name)}`\s*\|"
            rf"\s*{apps}\s*\|\s*{ai_search}\s*\|\s*{lakebase}\s*\|\s*{pipelines}\s*\|"
        )
        assert row_pattern.search(ledger) is not None, (
            f"FREE_EDITION_QUOTA_LEDGER.md missing exact allocation row for {project_id}"
        )

    assert total_apps <= caps["max_databricks_apps"]
    assert total_ai_search <= caps["max_ai_search_endpoints"]
    assert total_lakebase <= caps["max_lakebase_projects"]
    assert total_pipelines <= caps["max_active_lakeflow_pipelines_per_type"]

    totals_pattern = re.compile(
        rf"\|\s*\*\*Total Allocated\*\*\s*\|\s*—\s*\|"
        rf"\s*\*\*{total_apps}\*\*\s*\|\s*\*\*{total_ai_search}\*\*\s*\|"
        rf"\s*\*\*{total_lakebase}\*\*\s*\|\s*\*\*{total_pipelines}\*\*\s*\|"
    )
    assert totals_pattern.search(ledger) is not None, (
        "FREE_EDITION_QUOTA_LEDGER.md totals row does not match YAML portfolio sum"
    )

    # Jobs, Lakebase, MLflow, Model Serving exact numeric & database alignment
    jobs = quotas["jobs"]
    assert f"`max_concurrent_runs`: `{jobs['max_concurrent_runs']}`" in ledger
    assert f'`pause_status`: `"{jobs["pause_status"]}"`' in ledger
    assert f"`max_job_timeout_seconds`: `{jobs['max_job_timeout_seconds']}`" in ledger

    lakebase_cfg = quotas["lakebase"]
    assert f"`postgres_major_version`: `{lakebase_cfg['postgres_major_version']}`" in ledger
    assert f"`local_loopback_port`: `{lakebase_cfg['local_loopback_port']}`" in ledger
    for db_name in lakebase_cfg["managed_databases"]:
        assert f"`{db_name}`" in ledger

    mlflow_cfg = quotas["mlflow"]
    assert f"`major_version`: `{mlflow_cfg['major_version']}`" in ledger
    assert mlflow_cfg["tracking_uri_local"] in ledger

    serving_cfg = quotas["model_serving"]
    assert f"`max_provisioned_gpu_endpoints`: `{serving_cfg['max_provisioned_gpu_endpoints']}`" in (
        ledger
    )
    assert f"`local_gateway_port`: `{serving_cfg['local_gateway_port']}`" in ledger

    # Every forbidden paid resource must be documented verbatim
    for resource in quotas["forbidden_paid_resources"]:
        assert f"`{resource}`" in ledger, (
            f"FREE_EDITION_QUOTA_LEDGER.md missing forbidden paid resource {resource!r}"
        )

    # Escalation checklist requirements
    for escalation_token in ("dev_free_edition", "prod_enterprise", "HIPAA BAA", "ESC"):
        assert escalation_token in ledger, (
            f"FREE_EDITION_QUOTA_LEDGER.md missing escalation token {escalation_token!r}"
        )


def test_hygiene_patterns_catch_synthetic_leaks_without_false_positives() -> None:
    """Guard regexes must detect synthetic violations and ignore regex literal definitions."""
    synthetic_secrets = (
        "sk" + "-live-abc123",
        "AI" + "zaSyExample999",
        "da" + "pi9988776655",
    )
    for token in synthetic_secrets:
        assert _SECRET_PREFIX_RE.search(f"token={token}") is not None

    assert _CONCRETE_HOME_PATH_RE.search("/Users/example/project") is not None
    assert _CONCRETE_HOME_PATH_RE.search("/users/example/project") is not None
    assert _CONCRETE_HOME_PATH_RE.search("/home/runner/work") is not None
    assert _CONCRETE_HOME_PATH_RE.search("/HOME/runner/work") is not None
    assert _FILE_HOME_URI_RE.search("file://" + "/Users/example/doc.md") is not None
    assert _FILE_HOME_URI_RE.search("file://" + "/home/runner/doc.md") is not None

    # Must not false-positive on placeholder tokens or regex character classes
    assert _CONCRETE_HOME_PATH_RE.search("concrete '/Users/<user>' path") is None
    assert _CONCRETE_HOME_PATH_RE.search("concrete '/home/<user>' path") is None
    assert _CONCRETE_HOME_PATH_RE.search(r're.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+")') is None
