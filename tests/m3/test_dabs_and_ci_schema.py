"""Offline schema, DABs SDK, lockfile parity, and CI validation tests for M3."""

from __future__ import annotations

import copy
import re
import tomllib
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml
from databricks.sdk.service.jobs import JobSettings, PauseStatus, PerformanceTarget

from src.contracts.platform import FORBIDDEN_PORTS, PlatformConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
DATABRICKS_YML = REPO_ROOT / "databricks.yml"
MIRROR_SMOKE_JOB_YML = REPO_ROOT / "resources" / "mirror_smoke_job.yml"
CI_WORKFLOW_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"
QUOTAS_YAML = REPO_ROOT / "config" / "free_edition_quotas.yaml"
UV_LOCK = REPO_ROOT / "uv.lock"
DOCTOR_PY = REPO_ROOT / "src" / "cli" / "doctor.py"

FORBIDDEN_CLASSIC_KEYS: frozenset[str] = frozenset(
    {
        "new_cluster",
        "job_clusters",
        "job_cluster_key",
        "existing_cluster_id",
        "init_scripts",
    }
)

LOCKED_QUOTA_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "edition",
        "spend_ceiling_usd",
        "compute",
        "portfolio_caps",
        "portfolio_declarations",
        "jobs",
        "storage",
        "lakebase",
        "mlflow",
        "model_serving",
        "forbidden_paid_resources",
    }
)

EXPECTED_PINNED_PACKAGES: tuple[str, ...] = (
    "pydantic",
    "pydantic-settings",
    "click",
    "rich",
    "pyyaml",
    "httpx",
    "psycopg[binary]",
)

_SECRET_PREFIXES: tuple[str, ...] = ("sk" + "-", "AI" + "za", "da" + "pi")
_SECRET_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?:" + "|".join(_SECRET_PREFIXES) + r")[A-Za-z0-9_-]*"
)
_HARDCODED_WORKSPACE_URL_PATTERN = re.compile(
    r"https?://(?:[a-z0-9.-]*databricks|dbc-|adb-)",
    re.IGNORECASE,
)
_PINNED_DEP_PATTERN = re.compile(
    r"^(?P<name>[A-Za-z0-9_.-]+)(?:\[(?P<extras>[A-Za-z0-9_,.-]+)\])?==(?P<version>[A-Za-z0-9._+-]+)$"
)
_PORT_EXPRESSION_PATTERN = re.compile(r"(?:127\.0\.0\.1|localhost|0\.0\.0\.0):(\d{2,5})")

DATABRICKS_BUNDLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["bundle", "include", "variables", "targets"],
    "properties": {
        "bundle": {
            "type": "object",
            "additionalProperties": False,
            "required": ["name"],
            "properties": {
                "name": {"type": "string", "const": "databricks-local-platform-mirror"},
            },
        },
        "include": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "minLength": 1},
        },
        "variables": {
            "type": "object",
            "minProperties": 1,
            "additionalProperties": {
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "default"],
                "properties": {
                    "description": {"type": "string", "minLength": 1},
                    "default": {"type": ["string", "number", "integer", "boolean"]},
                },
            },
        },
        "targets": {
            "type": "object",
            "additionalProperties": False,
            "required": ["dev_free_edition", "prod_enterprise"],
            "properties": {
                "dev_free_edition": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["default", "mode", "workspace", "variables"],
                    "properties": {
                        "default": {"type": "boolean", "const": True},
                        "mode": {"type": "string", "const": "development"},
                        "workspace": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["root_path"],
                            "properties": {
                                "root_path": {"type": "string", "minLength": 1},
                            },
                        },
                        "variables": {"type": "object", "minProperties": 1},
                    },
                },
                "prod_enterprise": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["mode", "workspace", "variables"],
                    "properties": {
                        "mode": {"type": "string", "const": "production"},
                        "workspace": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["root_path"],
                            "properties": {
                                "root_path": {"type": "string", "minLength": 1},
                            },
                        },
                        "variables": {"type": "object", "minProperties": 1},
                    },
                },
            },
        },
    },
}

MIRROR_SMOKE_JOB_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["resources"],
    "properties": {
        "resources": {
            "type": "object",
            "additionalProperties": False,
            "required": ["jobs"],
            "properties": {
                "jobs": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["mirror_smoke_job"],
                    "properties": {
                        "mirror_smoke_job": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "name",
                                "description",
                                "max_concurrent_runs",
                                "timeout_seconds",
                                "performance_target",
                                "schedule",
                                "tags",
                                "environments",
                                "tasks",
                            ],
                            "properties": {
                                "name": {"type": "string", "minLength": 1},
                                "description": {"type": "string", "minLength": 1},
                                "max_concurrent_runs": {"type": "integer", "const": 1},
                                "timeout_seconds": {"type": "integer", "const": 900},
                                "performance_target": {"type": "string", "const": "STANDARD"},
                                "schedule": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": [
                                        "quartz_cron_expression",
                                        "timezone_id",
                                        "pause_status",
                                    ],
                                    "properties": {
                                        "quartz_cron_expression": {
                                            "type": "string",
                                            "minLength": 1,
                                        },
                                        "timezone_id": {"type": "string", "minLength": 1},
                                        "pause_status": {
                                            "type": "string",
                                            "const": "${var.job_pause_status}",
                                        },
                                    },
                                },
                                "tags": {
                                    "type": "object",
                                    "minProperties": 1,
                                    "additionalProperties": {"type": "string", "minLength": 1},
                                },
                                "environments": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": 1,
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": ["environment_key", "spec"],
                                        "properties": {
                                            "environment_key": {"type": "string", "minLength": 1},
                                            "spec": {
                                                "type": "object",
                                                "additionalProperties": False,
                                                "required": ["environment_version", "dependencies"],
                                                "properties": {
                                                    "environment_version": {
                                                        "type": "string",
                                                        "const": "4",
                                                    },
                                                    "dependencies": {
                                                        "type": "array",
                                                        "minItems": 7,
                                                        "items": {
                                                            "type": "string",
                                                            "minLength": 1,
                                                        },
                                                    },
                                                },
                                            },
                                        },
                                    },
                                },
                                "tasks": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": 1,
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "required": [
                                            "task_key",
                                            "description",
                                            "environment_key",
                                            "spark_python_task",
                                        ],
                                        "properties": {
                                            "task_key": {"type": "string", "minLength": 1},
                                            "description": {"type": "string", "minLength": 1},
                                            "environment_key": {"type": "string", "minLength": 1},
                                            "spark_python_task": {
                                                "type": "object",
                                                "additionalProperties": False,
                                                "required": ["python_file", "parameters"],
                                                "properties": {
                                                    "python_file": {
                                                        "type": "string",
                                                        "const": (
                                                            "${workspace.file_path}"
                                                            "/src/cli/doctor.py"
                                                        ),
                                                    },
                                                    "parameters": {
                                                        "type": "array",
                                                        "prefixItems": [
                                                            {"const": "--mode"},
                                                            {"const": "offline"},
                                                            {"const": "--format"},
                                                            {"const": "json"},
                                                        ],
                                                        "minItems": 4,
                                                        "maxItems": 4,
                                                    },
                                                },
                                            },
                                        },
                                    },
                                },
                            },
                        }
                    },
                }
            },
        }
    },
}

CI_WORKFLOW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["name", "on", "permissions", "concurrency", "jobs"],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "on": {"type": "object", "minProperties": 1},
        "permissions": {
            "type": "object",
            "additionalProperties": False,
            "required": ["contents"],
            "properties": {
                "contents": {"type": "string", "const": "read"},
            },
        },
        "concurrency": {
            "type": "object",
            "additionalProperties": False,
            "required": ["group", "cancel-in-progress"],
            "properties": {
                "group": {"type": "string", "minLength": 1},
                "cancel-in-progress": {"type": "boolean"},
            },
        },
        "jobs": {
            "type": "object",
            "additionalProperties": False,
            "required": ["static-gates", "offline-tests"],
            "properties": {
                "static-gates": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "runs-on", "timeout-minutes", "steps"],
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "runs-on": {"type": "string", "const": "ubuntu-latest"},
                        "timeout-minutes": {"type": "integer", "minimum": 1, "maximum": 60},
                        "steps": {"type": "array", "minItems": 1},
                    },
                },
                "offline-tests": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "needs", "runs-on", "timeout-minutes", "steps"],
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "needs": {"type": "string", "const": "static-gates"},
                        "runs-on": {"type": "string", "const": "ubuntu-latest"},
                        "timeout-minutes": {"type": "integer", "minimum": 1, "maximum": 60},
                        "steps": {"type": "array", "minItems": 1},
                    },
                },
            },
        },
    },
}


def _load_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"Expected YAML mapping in {path.name}"
    normalized: dict[str, Any] = {}
    for key, value in raw.items():
        normalized["on" if key is True else str(key)] = value
    return normalized


def _collect_keys_and_strings(node: Any) -> tuple[set[str], list[str]]:
    keys: set[str] = set()
    strings: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            keys.add(str(k))
            sub_keys, sub_strings = _collect_keys_and_strings(v)
            keys.update(sub_keys)
            strings.extend(sub_strings)
    elif isinstance(node, list):
        for item in node:
            sub_keys, sub_strings = _collect_keys_and_strings(item)
            keys.update(sub_keys)
            strings.extend(sub_strings)
    elif isinstance(node, str):
        strings.append(node)
    return keys, strings


def _resolve_placeholders(node: Any, replacements: dict[str, str]) -> Any:
    if isinstance(node, dict):
        return {k: _resolve_placeholders(v, replacements) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve_placeholders(item, replacements) for item in node]
    if isinstance(node, str):
        resolved = node
        for token, value in replacements.items():
            resolved = resolved.replace(token, value)
        return resolved
    return node


def _build_target_replacements(bundle_doc: dict[str, Any], target_name: str) -> dict[str, str]:
    bundle_name = str(bundle_doc["bundle"]["name"])
    target_cfg = bundle_doc["targets"][target_name]
    merged_vars: dict[str, Any] = {
        name: spec["default"] for name, spec in bundle_doc["variables"].items()
    }
    merged_vars.update(target_cfg["variables"])

    root_path = (
        str(target_cfg["workspace"]["root_path"])
        .replace("${bundle.name}", bundle_name)
        .replace("${bundle.target}", target_name)
    )
    replacements: dict[str, str] = {
        "${bundle.name}": bundle_name,
        "${bundle.target}": target_name,
        "${workspace.file_path}": f"{root_path}/files",
    }
    for var_name, var_val in merged_vars.items():
        replacements[f"${{var.{var_name}}}"] = str(var_val)
    return replacements


def _load_uv_lock_versions() -> dict[str, str]:
    lock_data = tomllib.loads(UV_LOCK.read_text(encoding="utf-8"))
    packages = lock_data.get("package", [])
    versions: dict[str, str] = {}
    for pkg in packages:
        if isinstance(pkg, dict) and "name" in pkg and "version" in pkg:
            versions[str(pkg["name"]).lower()] = str(pkg["version"])
    return versions


def test_databricks_bundle_schema_and_dual_targets() -> None:
    """Validate databricks.yml against strict JSON Schema and dual-target invariants."""
    bundle_doc = _load_yaml(DATABRICKS_YML)
    jsonschema.Draft202012Validator(DATABRICKS_BUNDLE_SCHEMA).validate(bundle_doc)

    assert "resources/*.yml" in bundle_doc["include"]

    dev_vars = bundle_doc["targets"]["dev_free_edition"]["variables"]
    assert dev_vars["edition"] == "databricks_free_edition"
    assert dev_vars["compute_mode"] == "SERVERLESS_ONLY"
    assert dev_vars["serverless_environment_version"] == "4"
    assert dev_vars["performance_target"] == "STANDARD"
    assert dev_vars["job_pause_status"] == "PAUSED"
    assert dev_vars["max_concurrent_runs"] == 1
    assert dev_vars["spend_ceiling_usd"] == 0.0
    assert "synthetic" in str(dev_vars["security_profile"])

    prod_vars = bundle_doc["targets"]["prod_enterprise"]["variables"]
    assert prod_vars["edition"] == "databricks_enterprise"
    assert prod_vars["compute_mode"] == "SERVERLESS_ONLY"
    assert prod_vars["security_profile"] == "hipaa_baa_esc"
    assert prod_vars["catalog_name"]
    assert prod_vars["schema_name"]
    assert prod_vars["unity_catalog_managed_schemas"]
    assert prod_vars["gateway_model_endpoint_name"]
    assert prod_vars["external_mcp_connection_name"]
    assert prod_vars["lakebase_project_name"]
    assert prod_vars["lakebase_postgres_major_version"] == 17

    raw_text = DATABRICKS_YML.read_text(encoding="utf-8")
    assert not _HARDCODED_WORKSPACE_URL_PATTERN.search(raw_text)
    assert not _SECRET_PATTERN.search(raw_text)
    assert "host:" not in raw_text
    assert ".." not in raw_text
    assert "dbfs:/" not in raw_text

    all_keys, all_strings = _collect_keys_and_strings(bundle_doc)
    assert FORBIDDEN_CLASSIC_KEYS.isdisjoint(all_keys)
    for text in all_strings:
        assert ".." not in text
        assert "dbfs:/" not in text
        assert not _HARDCODED_WORKSPACE_URL_PATTERN.search(text)


@pytest.mark.parametrize("target_name", ["dev_free_edition", "prod_enterprise"])
def test_mirror_smoke_job_schema_and_sdk_validation(target_name: str) -> None:
    """Validate mirror_smoke_job.yml via JSON Schema and Databricks SDK JobSettings."""
    bundle_doc = _load_yaml(DATABRICKS_YML)
    job_doc = _load_yaml(MIRROR_SMOKE_JOB_YML)
    jsonschema.Draft202012Validator(MIRROR_SMOKE_JOB_SCHEMA).validate(job_doc)

    raw_text = MIRROR_SMOKE_JOB_YML.read_text(encoding="utf-8")
    assert ".." not in raw_text
    assert "dbfs:/" not in raw_text
    assert not _SECRET_PATTERN.search(raw_text)

    all_keys, all_strings = _collect_keys_and_strings(job_doc)
    assert FORBIDDEN_CLASSIC_KEYS.isdisjoint(all_keys)
    for text in all_strings:
        assert ".." not in text
        assert "dbfs:/" not in text

    raw_job = job_doc["resources"]["jobs"]["mirror_smoke_job"]
    snapshot_before = copy.deepcopy(raw_job)
    replacements = _build_target_replacements(bundle_doc, target_name)
    resolved_job = _resolve_placeholders(raw_job, replacements)

    # Confirm placeholder resolution does not mutate the loaded YAML structure.
    assert raw_job == snapshot_before
    _, resolved_strings = _collect_keys_and_strings(resolved_job)
    assert all("${" not in s for s in resolved_strings), (
        f"Unresolved template placeholder remained: {resolved_strings}"
    )

    sdk_job = JobSettings.from_dict(resolved_job)
    assert sdk_job.max_concurrent_runs == 1
    assert sdk_job.timeout_seconds == 900
    assert sdk_job.performance_target == PerformanceTarget.STANDARD
    assert sdk_job.schedule is not None
    assert sdk_job.schedule.pause_status == PauseStatus.PAUSED
    assert not sdk_job.job_clusters

    assert sdk_job.environments is not None
    assert len(sdk_job.environments) == 1
    env = sdk_job.environments[0]
    assert env.spec is not None
    assert env.spec.environment_version == "4"
    assert env.spec.dependencies is not None

    assert sdk_job.tasks is not None
    assert len(sdk_job.tasks) == 1
    task = sdk_job.tasks[0]
    assert task.environment_key == env.environment_key
    assert task.new_cluster is None
    assert task.job_cluster_key is None
    assert task.existing_cluster_id is None
    assert task.spark_python_task is not None
    assert task.spark_python_task.python_file.endswith("/src/cli/doctor.py")
    assert task.spark_python_task.parameters == ["--mode", "offline", "--format", "json"]


def test_mirror_smoke_job_dependencies_match_uv_lock() -> None:
    """Verify every pinned serverless job dependency matches frozen uv.lock."""
    job_doc = _load_yaml(MIRROR_SMOKE_JOB_YML)
    lock_versions = _load_uv_lock_versions()

    dependencies: list[str] = job_doc["resources"]["jobs"]["mirror_smoke_job"]["environments"][0][
        "spec"
    ]["dependencies"]
    parsed_names: list[str] = []

    for dep in dependencies:
        match = _PINNED_DEP_PATTERN.match(dep)
        assert match is not None, f"Dependency must be strictly pinned with '==': {dep!r}"
        pkg_name = match.group("name").lower()
        extras = match.group("extras")
        pinned_version = match.group("version")

        assert pkg_name in lock_versions, f"Package {pkg_name!r} not found in uv.lock"
        assert lock_versions[pkg_name] == pinned_version, (
            f"Version mismatch for {pkg_name}: job pins {pinned_version}, "
            f"uv.lock has {lock_versions[pkg_name]}"
        )
        if extras:
            for extra in extras.split(","):
                companion = f"{pkg_name}-{extra.strip().lower()}"
                if companion in lock_versions:
                    assert lock_versions[companion] == pinned_version, (
                        f"Extra companion version mismatch for {companion}: "
                        f"job pins {pinned_version}, uv.lock has {lock_versions[companion]}"
                    )
        parsed_names.append(f"{pkg_name}[{extras}]" if extras else pkg_name)

    for expected in EXPECTED_PINNED_PACKAGES:
        assert expected in parsed_names, f"Missing expected pinned dependency {expected!r}"


def test_ci_workflow_schema_and_required_gates() -> None:
    """Validate .github/workflows/ci.yml against strict schema and required CI steps."""
    ci_doc = _load_yaml(CI_WORKFLOW_YML)
    jsonschema.Draft202012Validator(CI_WORKFLOW_SCHEMA).validate(ci_doc)

    raw_text = CI_WORKFLOW_YML.read_text(encoding="utf-8")
    assert not _SECRET_PATTERN.search(raw_text)
    assert "-m live" not in raw_text
    assert "--mode live" not in raw_text

    static_steps: list[dict[str, Any]] = ci_doc["jobs"]["static-gates"]["steps"]
    static_uses = [str(s.get("uses", "")) for s in static_steps if "uses" in s]
    static_runs = [str(s.get("run", "")).strip() for s in static_steps if "run" in s]

    assert "actions/checkout@v4" in static_uses
    uv_step = next(s for s in static_steps if s.get("uses") == "astral-sh/setup-uv@v5")
    assert uv_step["with"]["enable-cache"] is True
    assert str(uv_step["with"]["python-version"]) == "3.12"

    expected_static_runs = [
        "uv lock --check",
        "uv sync --locked --group dev",
        "uv run ruff check src tests .agents/hooks",
        "uv run ruff format --check src tests .agents/hooks",
        "uv run basedpyright",
        "uv run basedpyright .agents/hooks",
        "uv run lint-imports",
        "uv run pytest -v tests/m3/test_release_hygiene.py tests/m3/test_dabs_and_ci_schema.py",
    ]
    for command in expected_static_runs:
        assert command in static_runs, f"Missing static-gates step: {command!r}"

    offline_steps: list[dict[str, Any]] = ci_doc["jobs"]["offline-tests"]["steps"]
    offline_uses = [str(s.get("uses", "")) for s in offline_steps if "uses" in s]
    offline_runs = [str(s.get("run", "")).strip() for s in offline_steps if "run" in s]

    assert "actions/checkout@v4" in offline_uses
    assert "astral-sh/setup-uv@v5" in offline_uses

    java_step = next(s for s in offline_steps if s.get("uses") == "actions/setup-java@v4")
    assert java_step["with"]["distribution"] == "temurin"
    assert str(java_step["with"]["java-version"]) == "17"

    cache_step = next(s for s in offline_steps if s.get("uses") == "actions/cache@v4")
    assert cache_step["with"]["path"] == ".cache/ivy"

    expected_offline_runs = [
        "uv sync --locked --group dev",
        "uv run python -m src.cli.doctor --mode offline --json --strict",
        'uv run pytest -v -m "not live"',
    ]
    for command in expected_offline_runs:
        assert command in offline_runs, f"Missing offline-tests step: {command!r}"

    sync_idx = offline_runs.index("uv sync --locked --group dev")
    doctor_idx = offline_runs.index(
        "uv run python -m src.cli.doctor --mode offline --json --strict"
    )
    pytest_idx = offline_runs.index('uv run pytest -v -m "not live"')
    assert sync_idx < doctor_idx < pytest_idx, (
        "Pre-flight offline doctor check must run after dependency sync and before pytest "
        "to avoid post-pytest Py4J JVM shutdown races."
    )


def test_forbidden_ports_not_referenced_in_dabs_or_ci() -> None:
    """Verify C1 PlatformConfig.FORBIDDEN_PORTS never appear in DABs or CI configs."""
    cfg = PlatformConfig()
    active_ports = {
        cfg.gateway_port,
        cfg.upstream_mlx_port,
        cfg.mlflow_port,
        cfg.postgres_port,
        cfg.phoenix_port,
    }
    assert active_ports.isdisjoint(FORBIDDEN_PORTS)

    for yaml_path in (DATABRICKS_YML, MIRROR_SMOKE_JOB_YML, CI_WORKFLOW_YML):
        text = yaml_path.read_text(encoding="utf-8")
        for match in _PORT_EXPRESSION_PATTERN.finditer(text):
            port = int(match.group(1))
            assert port not in FORBIDDEN_PORTS, (
                f"Forbidden C1 port {port} referenced in {yaml_path.name}"
            )


def test_cross_check_free_edition_quotas_yaml() -> None:
    """Cross-check DABs and C1 FORBIDDEN_PORTS against config/free_edition_quotas.yaml."""
    assert QUOTAS_YAML.is_file(), f"Expected quota ledger to exist: {QUOTAS_YAML}"

    quotas_doc = _load_yaml(QUOTAS_YAML)
    missing_keys = LOCKED_QUOTA_SCHEMA_KEYS.difference(quotas_doc.keys())
    assert not missing_keys, f"config/free_edition_quotas.yaml missing locked keys: {missing_keys}"

    bundle_doc = _load_yaml(DATABRICKS_YML)
    job_doc = _load_yaml(MIRROR_SMOKE_JOB_YML)
    dev_vars = bundle_doc["targets"]["dev_free_edition"]["variables"]
    prod_vars = bundle_doc["targets"]["prod_enterprise"]["variables"]
    job_cfg = job_doc["resources"]["jobs"]["mirror_smoke_job"]

    assert dev_vars["edition"] == quotas_doc["edition"]
    assert float(dev_vars["spend_ceiling_usd"]) == float(quotas_doc["spend_ceiling_usd"]) == 0.0
    assert dev_vars["compute_mode"] == quotas_doc["compute"]["compute_mode"] == "SERVERLESS_ONLY"
    assert quotas_doc["compute"]["classic_clusters_allowed"] is False
    assert quotas_doc["compute"]["init_scripts_allowed"] is False
    assert (
        str(dev_vars["serverless_environment_version"])
        == str(quotas_doc["compute"]["serverless_environment_version"])
        == str(job_cfg["environments"][0]["spec"]["environment_version"])
    )
    assert (
        str(dev_vars["performance_target"])
        == str(quotas_doc["compute"]["default_performance_target"])
        == str(job_cfg["performance_target"])
    )
    assert (
        int(dev_vars["max_concurrent_runs"])
        == int(quotas_doc["jobs"]["max_concurrent_runs"])
        == int(job_cfg["max_concurrent_runs"])
    )
    assert str(dev_vars["job_pause_status"]) == str(quotas_doc["jobs"]["pause_status"]) == "PAUSED"
    assert int(job_cfg["timeout_seconds"]) <= int(quotas_doc["jobs"]["max_job_timeout_seconds"])
    assert "spark_python_task" in quotas_doc["jobs"]["allowed_task_types"]

    assert dev_vars["catalog_name"] == quotas_doc["storage"]["default_catalog"]
    assert quotas_doc["storage"]["dbfs_root_allowed"] is False
    assert (
        int(dev_vars["lakebase_postgres_major_version"])
        == int(prod_vars["lakebase_postgres_major_version"])
        == int(quotas_doc["lakebase"]["postgres_major_version"])
        == 17
    )
    assert quotas_doc["mlflow"]["otel_grpc_port_4317_allowed"] is False
    assert int(quotas_doc["lakebase"]["local_loopback_port"]) not in FORBIDDEN_PORTS
    assert int(quotas_doc["model_serving"]["local_gateway_port"]) not in FORBIDDEN_PORTS

    dabs_text = (
        DATABRICKS_YML.read_text(encoding="utf-8")
        + "\n"
        + MIRROR_SMOKE_JOB_YML.read_text(encoding="utf-8")
    )
    for forbidden_resource in quotas_doc["forbidden_paid_resources"]:
        assert str(forbidden_resource) not in dabs_text, (
            f"Forbidden paid resource {forbidden_resource!r} referenced in DABs configuration"
        )


def test_doctor_cli_target_file_exists() -> None:
    """Confirm the Lakeflow spark_python_task entrypoint src/cli/doctor.py exists."""
    assert DOCTOR_PY.is_file(), f"Expected Lakeflow job target to exist: {DOCTOR_PY}"
