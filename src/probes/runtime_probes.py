"""L2 local runtime probes (OpenJDK 17/PySpark, reserved ports, memory recipe auditor)."""

from __future__ import annotations

import asyncio
import errno
import importlib.metadata
import json
import math
import os
import re
import shutil
import socket
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import ValidationError

from src.contracts.enums import ModelRoleTier, RuntimeEnv, ServiceStatus
from src.contracts.health import ServiceHealthProbe
from src.contracts.memory import MemoryBudgetPlan
from src.contracts.platform import PlatformConfig
from src.contracts.routing import ModelRoutePolicy
from src.probes.models import MemoryAuditReport, MemoryRecipeAuditItem

DEFAULT_ROUTES_YAML_PATH: Path = (
    Path(__file__).resolve().parents[2] / "config" / "gateway_routes.yaml"
)

_DEFAULT_WORKSTATION_REGISTRY = object()

_MODEL_ENTRY_KEYS: tuple[str, ...] = (
    "hf_repo",
    "rapid_mlx_alias",
    "model_id",
    "target_model_id",
    "repo_id",
    "id",
    "alias",
)

_HOMEBREW_JDK17_CANDIDATES: tuple[Path, ...] = (
    Path("/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
    Path("/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
)

_SPARK_PROCESS_MARKERS: tuple[str, ...] = (
    "org.apache.spark.deploy.sparksubmit",
    "org.apache.spark.executor",
    "pyspark.daemon",
    "spark-submit",
)

_JAVA17_VERSION_RE = re.compile(
    r'(?:version\s+"?17(?:\.[0-9_]+)*"?|\bopenjdk\s+17\b)', re.IGNORECASE
)
_WEIGHT_DRIFT_TOLERANCE_GB = 0.25


def _run_java_version(java_bin: Path) -> str | None:
    if not java_bin.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(java_bin), "-version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except OSError:
        return None
    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    return combined or None


def _is_java17_output(version_output: str | None) -> bool:
    if not version_output:
        return False
    return bool(_JAVA17_VERSION_RE.search(version_output)) or '"17.' in version_output


def default_java17_version_resolver() -> tuple[str | None, str | None]:
    """Resolve OpenJDK 17 home and ``java -version`` output across macOS and Linux CI."""
    candidates: list[Path] = []
    env_home = os.environ.get("JAVA_HOME")
    if env_home:
        candidates.append(Path(env_home))
    candidates.extend(_HOMEBREW_JDK17_CANDIDATES)

    java_home_tool = Path("/usr/libexec/java_home")
    if java_home_tool.is_file():
        try:
            proc = subprocess.run(
                [str(java_home_tool), "-v", "17"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            resolved = proc.stdout.strip()
            if proc.returncode == 0 and resolved:
                candidates.append(Path(resolved))
        except OSError:
            pass

    fallback_output: tuple[str | None, str | None] = (None, None)
    seen: set[Path] = set()
    for home in candidates:
        if home in seen:
            continue
        seen.add(home)
        output = _run_java_version(home / "bin" / "java")
        if output is not None:
            if _is_java17_output(output):
                return (str(home), output)
            if fallback_output == (None, None):
                fallback_output = (str(home), output)

    which_java = shutil.which("java")
    if which_java:
        java_path = Path(which_java)
        output = _run_java_version(java_path)
        if output is not None:
            resolved_home = str(java_path.resolve().parent.parent)
            if _is_java17_output(output):
                return (resolved_home, output)
            if fallback_output == (None, None):
                fallback_output = (resolved_home, output)

    return fallback_output


def default_pyspark_version_resolver() -> tuple[str | None, str | None]:
    """Resolve installed ``pyspark`` and ``delta-spark`` package versions without starting a JVM."""
    try:
        pyspark_ver: str | None = importlib.metadata.version("pyspark")
    except importlib.metadata.PackageNotFoundError:
        pyspark_ver = None
    try:
        delta_ver: str | None = importlib.metadata.version("delta-spark")
    except importlib.metadata.PackageNotFoundError:
        delta_ver = None
    return (pyspark_ver, delta_ver)


class OpenJdk17SparkProbe:
    """L2 probe verifying OpenJDK 17 + PySpark 3.5 + Delta metadata (``openjdk_17_spark``)."""

    service_name: str = "openjdk_17_spark"

    def __init__(
        self,
        config: PlatformConfig | None = None,
        *,
        env: Mapping[str, str] | None = None,
        version_resolver: Callable[[], tuple[str | None, str | None]] | None = None,
        pyspark_version_resolver: Callable[[], tuple[str | None, str | None]] | None = None,
    ) -> None:
        self._config = config
        self._env = env
        self._version_resolver = (
            version_resolver if version_resolver is not None else default_java17_version_resolver
        )
        self._pyspark_version_resolver = (
            pyspark_version_resolver
            if pyspark_version_resolver is not None
            else default_pyspark_version_resolver
        )

    def _databricks_runtime_version(self) -> str:
        env_map = self._env if self._env is not None else os.environ
        return env_map.get("DATABRICKS_RUNTIME_VERSION", "").strip()

    def _is_databricks_serverless(self) -> bool:
        return (self._config is not None and self._config.env == RuntimeEnv.DATABRICKS) or bool(
            self._databricks_runtime_version()
        )

    @property
    def endpoint(self) -> str:
        """Runtime endpoint descriptor for local JVM or Databricks Serverless Spark Connect."""
        if self._is_databricks_serverless():
            return "databricks://serverless-spark-connect"
        return "local://openjdk@17+pyspark"

    async def probe(self) -> ServiceHealthProbe:
        """Inspect OpenJDK 17 and PySpark/Delta metadata without launching a SparkSession."""
        started = time.monotonic()
        if self._is_databricks_serverless():
            dbr_version = self._databricks_runtime_version()
            runtime_label = dbr_version or "serverless"
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.HEALTHY,
                latency_ms=latency_ms,
                version_info=f"databricks_serverless_spark_connect (runtime={runtime_label})",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=None,
            )

        java_home, java_output = await asyncio.to_thread(self._version_resolver)
        pyspark_ver, delta_ver = self._pyspark_version_resolver()
        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)

        first_java_line = (
            java_output.splitlines()[0].strip()
            if java_output and java_output.splitlines()
            else None
        )
        java_is_17 = _is_java17_output(java_output)
        pyspark_is_35 = bool(pyspark_ver and pyspark_ver.startswith("3.5."))
        delta_is_supported = bool(delta_ver and delta_ver.startswith(("3.2.", "3.3.")))

        version_parts: list[str] = []
        if first_java_line:
            version_parts.append(f"java={first_java_line}")
        if pyspark_ver:
            version_parts.append(f"pyspark={pyspark_ver}")
        if delta_ver:
            version_parts.append(f"delta-spark={delta_ver}")
        version_info = "; ".join(version_parts) if version_parts else None

        if java_home is None and java_output is None:
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.UNREACHABLE,
                latency_ms=latency_ms,
                version_info=version_info,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    "OpenJDK 17 was not found. Install Homebrew `brew install openjdk@17` "
                    "(macOS) or Temurin 17 (Linux CI) and export JAVA_HOME."
                ),
            )

        issues: list[str] = []
        if not java_is_17:
            issues.append(
                f"Expected OpenJDK 17 for PySpark 3.5 + Delta Lake; detected {first_java_line!r}."
            )
        if not pyspark_is_35:
            issues.append(f"Expected pyspark 3.5.x; detected {pyspark_ver!r}.")
        if delta_ver is None:
            issues.append("delta-spark package metadata not found.")
        elif not delta_is_supported:
            issues.append(f"Expected delta-spark 3.2.x or 3.3.x; detected {delta_ver!r}.")

        if issues:
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=version_info,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=" ".join(issues),
            )

        return ServiceHealthProbe(
            service_name=self.service_name,
            endpoint=self.endpoint,
            status=ServiceStatus.HEALTHY,
            latency_ms=latency_ms,
            version_info=version_info,
            checked_at_utc=datetime.now(tz=UTC),
            remediation_hint=None,
        )


def default_port_free_checker(host: str, port: int) -> bool:
    """Return True if loopback ``host:port`` has no active TCP listener (fail-closed).

    Checks both IPv4 (``127.0.0.1``) and IPv6 (``::1``) loopback families when ``host`` is
    ``127.0.0.1`` or ``localhost``. Raises ``OSError`` on permission/sandbox errors
    (``EPERM``/``EACCES``) or unexpected socket failures instead of reporting a false free port.
    """
    target_hosts: tuple[str, ...] = (
        ("127.0.0.1", "::1") if host in {"127.0.0.1", "localhost"} else (host,)
    )
    resolved_targets: list[tuple[int, int, int, tuple[object, ...]]] = []
    seen_targets: set[tuple[int, int, int, tuple[object, ...]]] = set()

    for target_host in target_hosts:
        try:
            infos = socket.getaddrinfo(target_host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            if target_host == "::1" and (
                isinstance(exc, socket.gaierror)
                or exc.errno in {errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL}
            ):
                continue
            raise

        for family, socktype, proto, _canonname, sockaddr in infos:
            key = (int(family), int(socktype), int(proto), tuple(sockaddr))
            if key not in seen_targets:
                seen_targets.add(key)
                resolved_targets.append(key)

    probed_any = False
    for family, socktype, proto, sockaddr in resolved_targets:
        try:
            sock = socket.socket(family, socktype, proto)
        except OSError as exc:
            if family == socket.AF_INET6 and exc.errno in {
                errno.EAFNOSUPPORT,
                errno.EADDRNOTAVAIL,
            }:
                continue
            raise

        sock.settimeout(0.2)
        try:
            rc = sock.connect_ex(sockaddr)
        except OSError as exc:
            if family == socket.AF_INET6 and exc.errno in {
                errno.EAFNOSUPPORT,
                errno.EADDRNOTAVAIL,
            }:
                continue
            raise
        finally:
            sock.close()

        if rc == 0:
            return False
        if rc == errno.ECONNREFUSED:
            probed_any = True
            continue
        if family == socket.AF_INET6 and rc in {errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL}:
            continue
        raise OSError(rc, os.strerror(rc))

    if not probed_any:
        raise OSError(
            errno.EADDRNOTAVAIL,
            f"Unable to probe any loopback address family for {host}:{port}.",
        )
    return True


class PortFreeProbe:
    """L2 probe verifying a reserved loopback application port is free."""

    def __init__(
        self,
        *,
        port: int,
        service_name: str | None = None,
        host: str = "127.0.0.1",
        port_checker: Callable[[str, int], bool] | None = None,
    ) -> None:
        self._port = port
        self._host = host
        self._service_name = service_name or f"port_{port}_free"
        self._port_checker = port_checker if port_checker is not None else default_port_free_checker

    @property
    def service_name(self) -> str:
        """Canonical C5 service_name (e.g. ``port_8110_free``)."""
        return self._service_name

    @property
    def endpoint(self) -> str:
        """Loopback host:port target."""
        return f"{self._host}:{self._port}"

    async def probe(self) -> ServiceHealthProbe:
        """Verify no conflicting listener occupies the reserved loopback port."""
        started = time.monotonic()
        try:
            is_free = await asyncio.to_thread(self._port_checker, self._host, self._port)
        except OSError as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self._service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=f"port {self._port} check_error",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    f"Unable to verify whether loopback port {self.endpoint} is free ({exc}). "
                    "Run outside restricted socket sandboxes or inspect listeners with "
                    f"`lsof -nP -iTCP:{self._port} -sTCP:LISTEN`."
                ),
            )
        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)

        if is_free:
            return ServiceHealthProbe(
                service_name=self._service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.HEALTHY,
                latency_ms=latency_ms,
                version_info=f"port {self._port} free",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=None,
            )

        return ServiceHealthProbe(
            service_name=self._service_name,
            endpoint=self.endpoint,
            status=ServiceStatus.DEGRADED,
            latency_ms=latency_ms,
            version_info=f"port {self._port} in_use",
            checked_at_utc=datetime.now(tz=UTC),
            remediation_hint=(
                f"Reserved loopback port {self.endpoint} is currently occupied. "
                "Stop the conflicting local process before starting Databricks App mirrors."
            ),
        )


class Port8110FreeProbe(PortFreeProbe):
    """Canonical ``port_8110_free`` probe."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port_checker: Callable[[str, int], bool] | None = None,
    ) -> None:
        super().__init__(
            port=8110,
            service_name="port_8110_free",
            host=host,
            port_checker=port_checker,
        )


class Port8120FreeProbe(PortFreeProbe):
    """Canonical ``port_8120_free`` probe."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port_checker: Callable[[str, int], bool] | None = None,
    ) -> None:
        super().__init__(
            port=8120,
            service_name="port_8120_free",
            host=host,
            port_checker=port_checker,
        )


def default_process_inspector() -> Sequence[str]:
    """Return active command lines from ``ps -eo command`` (gracefully empty if unavailable)."""
    try:
        proc = subprocess.run(
            ["ps", "-eo", "command"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except OSError:
        return ()
    if proc.returncode != 0:
        return ()
    return tuple(line.strip() for line in proc.stdout.splitlines()[1:] if line.strip())


def detect_active_spark_processes(
    process_inspector: Callable[[], Sequence[str]] | None = None,
) -> bool:
    """Detect whether an active local Spark driver/executor JVM is currently running."""
    inspector = process_inspector if process_inspector is not None else default_process_inspector
    try:
        commands = inspector()
    except Exception:
        return False

    for cmd in commands:
        lowered = cmd.lower()
        if any(marker in lowered for marker in _SPARK_PROCESS_MARKERS):
            return True
    return False


def _collect_registry_model_entries(
    container: object,
    found: set[str],
    entries: list[object],
) -> None:
    """Collect model entries from list or mapping registry structures."""
    if isinstance(container, list):
        entries.extend(container)
    elif isinstance(container, dict):
        for key, val in container.items():
            key_str = str(key).strip()
            if key_str:
                found.add(key_str)
            entries.append(val)


def _load_workstation_cached_models(path: str | Path | None) -> set[str] | None:
    """Opportunistically read cached model IDs from an optional local registry file.

    Supports both top-level ``models`` / ``cached_models`` and nested
    ``caches.<cache_name>.models`` schemas (list or dict entries).
    Returns None when ``path`` is None or does not exist (graceful no-op on Linux CI).
    """
    if path is None:
        return None
    registry_path = Path(path)

    try:
        if not registry_path.is_file():
            return None
        text = registry_path.read_text(encoding="utf-8")
        raw = json.loads(text) if registry_path.suffix.lower() == ".json" else yaml.safe_load(text)
    except (OSError, ValueError, yaml.YAMLError):
        return None

    found: set[str] = set()
    entries: list[object] = []
    if isinstance(raw, list):
        entries.extend(raw)
    elif isinstance(raw, dict):
        _collect_registry_model_entries(raw.get("models"), found, entries)
        _collect_registry_model_entries(raw.get("cached_models"), found, entries)
        caches = raw.get("caches")
        if isinstance(caches, dict):
            for cache_body in caches.values():
                if isinstance(cache_body, dict):
                    _collect_registry_model_entries(cache_body.get("models"), found, entries)
                    _collect_registry_model_entries(cache_body.get("cached_models"), found, entries)

    for entry in entries:
        if isinstance(entry, str) and entry.strip():
            found.add(entry.strip())
        elif isinstance(entry, dict):
            for key in _MODEL_ENTRY_KEYS:
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    found.add(val.strip())
    return found


def _parse_finite_number(value: object) -> float | None:
    """Return a finite float for non-bool int/float inputs, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def audit_memory_recipes(
    *,
    routes_yaml_path: str | Path | None = None,
    ram_ceiling_gb: float = 44.0,
    recipe_filter: str | None = None,
    process_inspector: Callable[[], Sequence[str]] | None = None,
    workstation_registry_path: str | Path | object | None = _DEFAULT_WORKSTATION_REGISTRY,
) -> MemoryAuditReport:
    """Audit ``config/gateway_routes.yaml`` directly via PyYAML + frozen L0 contracts.

    Never imports ``src.gateway``. Enforces:
    - Unified memory ceiling ``<= 44.0 GiB``
    - ``>= 20.0 GiB`` recipes require ``spark_stopped_verified=True`` and zero live Spark JVMs
    - Zero standalone ``DRAFT_SIDECAR_INTERNAL`` or ``MTP`` routes/recipes
    - Opportunistic cache enrichment from the default workstation registry
      (``~/.config/workstation-models/registry.yaml``) or an injected path;
      pass ``workstation_registry_path=None`` to explicitly disable enrichment.
    """
    resolved_path = (
        Path(routes_yaml_path) if routes_yaml_path is not None else DEFAULT_ROUTES_YAML_PATH
    )
    if workstation_registry_path is _DEFAULT_WORKSTATION_REGISTRY:
        resolved_registry_path: str | Path | None = (
            Path.home() / ".config" / "workstation-models" / "registry.yaml"
        )
    elif workstation_registry_path is None or isinstance(workstation_registry_path, (str, Path)):
        resolved_registry_path = workstation_registry_path
    else:
        msg = f"Invalid workstation_registry_path: {workstation_registry_path!r}"
        raise TypeError(msg)

    spark_active = detect_active_spark_processes(process_inspector)
    cached_models = _load_workstation_cached_models(resolved_registry_path)
    enriched = cached_models is not None
    errors: list[str] = []
    caller_ceiling = _parse_finite_number(ram_ceiling_gb)
    if caller_ceiling is None or caller_ceiling <= 0.0:
        errors.append(
            f"Invalid caller ram_ceiling_gb={ram_ceiling_gb!r} "
            "(must be a finite number in (0.0, 44.0])."
        )
        safe_caller_ceiling = 44.0
    elif caller_ceiling > 44.0:
        errors.append(f"Requested ram_ceiling_gb={caller_ceiling} exceeds hard 44.0 GiB ceiling.")
        safe_caller_ceiling = 44.0
    else:
        safe_caller_ceiling = caller_ceiling

    try:
        parsed = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return MemoryAuditReport(
            ram_ceiling_gb=safe_caller_ceiling,
            routes_validated=0,
            sidecar_routes_guarded=0,
            spark_process_detected=spark_active,
            workstation_registry_enriched=enriched,
            recipes=(),
            errors=(*errors, f"Failed to load routes YAML at {resolved_path}: {exc}"),
            passed=False,
            checked_at_utc=datetime.now(tz=UTC),
        )

    if not isinstance(parsed, dict):
        return MemoryAuditReport(
            ram_ceiling_gb=safe_caller_ceiling,
            routes_validated=0,
            sidecar_routes_guarded=0,
            spark_process_detected=spark_active,
            workstation_registry_enriched=enriched,
            recipes=(),
            errors=(*errors, "gateway_routes.yaml root document must be a mapping."),
            passed=False,
            checked_at_utc=datetime.now(tz=UTC),
        )

    if "ram_ceiling_gb" in parsed:
        yaml_ceiling_raw = parsed["ram_ceiling_gb"]
        yaml_ceiling = _parse_finite_number(yaml_ceiling_raw)
        if yaml_ceiling is None:
            errors.append(
                f"Invalid ram_ceiling_gb in YAML: {yaml_ceiling_raw!r} "
                "(must be a finite number in (0.0, 44.0])."
            )
            effective_ceiling = safe_caller_ceiling
        elif yaml_ceiling <= 0.0:
            errors.append(
                f"Invalid ram_ceiling_gb={yaml_ceiling} in YAML (must be > 0.0 and <= 44.0 GiB)."
            )
            effective_ceiling = safe_caller_ceiling
        elif yaml_ceiling > 44.0:
            errors.append(f"Declared ram_ceiling_gb={yaml_ceiling} exceeds hard 44.0 GiB ceiling.")
            effective_ceiling = safe_caller_ceiling
        else:
            effective_ceiling = min(safe_caller_ceiling, yaml_ceiling)
    else:
        effective_ceiling = safe_caller_ceiling

    raw_routes = parsed.get("routes")
    routes_by_alias: dict[str, ModelRoutePolicy] = {}
    sidecar_guarded = 0

    if not isinstance(raw_routes, list) or not raw_routes:
        errors.append("gateway_routes.yaml must declare a non-empty 'routes' list.")
    else:
        for idx, raw_route in enumerate(raw_routes):
            try:
                policy = ModelRoutePolicy.model_validate(raw_route)
            except ValidationError as exc:
                errors.append(f"Route[{idx}] failed L0 ModelRoutePolicy validation: {exc}")
                continue
            if policy.route_alias in routes_by_alias:
                errors.append(f"Duplicate route_alias {policy.route_alias!r} in routes YAML.")
                continue
            routes_by_alias[policy.route_alias] = policy
            if (
                policy.role_tier == ModelRoleTier.DRAFT_SIDECAR_INTERNAL
                or "mtp" in policy.target_model_id.lower()
            ):
                sidecar_guarded += 1

    raw_recipes = parsed.get("memory_recipes")
    recipe_items: list[MemoryRecipeAuditItem] = []

    if not isinstance(raw_recipes, list) or not raw_recipes:
        errors.append("gateway_routes.yaml must declare a non-empty 'memory_recipes' list.")
    else:
        matched_filter = False
        for idx, raw_recipe in enumerate(raw_recipes):
            if not isinstance(raw_recipe, dict):
                errors.append(f"memory_recipes[{idx}] must be a mapping.")
                continue
            name_val = str(raw_recipe.get("recipe_name", "")).strip()
            if recipe_filter is not None and name_val != recipe_filter:
                continue
            matched_filter = True

            issues: list[str] = []
            try:
                plan = MemoryBudgetPlan.model_validate(raw_recipe)
            except ValidationError as exc:
                errors.append(
                    f"Recipe {name_val or f'[{idx}]'} failed L0 MemoryBudgetPlan validation: {exc}"
                )
                continue

            resolved_pairs: list[tuple[str, str]] = []
            computed_weights = 0.0
            for alias in plan.active_models:
                policy = routes_by_alias.get(alias)
                if policy is None:
                    issues.append(f"Unknown route_alias {alias!r} referenced in recipe.")
                    continue
                resolved_pairs.append((alias, policy.target_model_id))
                computed_weights += policy.estimated_weights_gb
                if (
                    not policy.allow_standalone
                    or policy.role_tier == ModelRoleTier.DRAFT_SIDECAR_INTERNAL
                    or "mtp" in policy.target_model_id.lower()
                ):
                    issues.append(
                        f"Route {alias!r} ({policy.target_model_id}) is a non-standalone "
                        "DRAFT_SIDECAR_INTERNAL/MTP checkpoint and cannot be loaded standalone."
                    )

            resolved_ids = [model_id for _, model_id in resolved_pairs]

            if plan.total_weights_gb > effective_ceiling:
                issues.append(
                    f"total_weights_gb={plan.total_weights_gb:.2f} exceeds ceiling "
                    f"{effective_ceiling:.2f} GiB."
                )
            if not plan.within_ceiling:
                issues.append(
                    f"Recipe {plan.recipe_name!r} failed L0 within_ceiling gate "
                    f"(weights={plan.total_weights_gb:.2f} GiB, "
                    f"spark_stopped_verified={plan.spark_stopped_verified})."
                )
            if plan.total_weights_gb >= 20.0:
                if not plan.spark_stopped_verified:
                    issues.append("Recipes >= 20.0 GiB require spark_stopped_verified=True.")
                if spark_active:
                    issues.append(
                        "Active Spark JVM detected while auditing >= 20.0 GiB recipe; "
                        "call spark.stop() before loading heavy weights."
                    )

            if (
                computed_weights > 0.0
                and abs(computed_weights - plan.total_weights_gb) > _WEIGHT_DRIFT_TOLERANCE_GB
            ):
                issues.append(
                    f"Declared total_weights_gb={plan.total_weights_gb:.2f} diverges from sum of "
                    f"route weights ({computed_weights:.2f} GiB)."
                )

            cached_hits: list[str] = []
            cached_misses: list[str] = []
            if cached_models is not None:
                for alias, model_id in resolved_pairs:
                    if model_id in cached_models or alias in cached_models:
                        cached_hits.append(model_id)
                    else:
                        cached_misses.append(model_id)

            recipe_passed = len(issues) == 0
            recipe_items.append(
                MemoryRecipeAuditItem(
                    recipe_name=plan.recipe_name,
                    active_models=tuple(plan.active_models),
                    resolved_model_ids=tuple(resolved_ids),
                    declared_weights_gb=plan.total_weights_gb,
                    computed_weights_gb=round(computed_weights, 2),
                    kv_headroom_gb=plan.kv_headroom_gb,
                    spark_stopped_verified=plan.spark_stopped_verified,
                    spark_currently_active=spark_active,
                    within_ceiling=plan.within_ceiling,
                    passed=recipe_passed,
                    registry_cached_models=tuple(cached_hits),
                    registry_missing_models=tuple(cached_misses),
                    issues=tuple(issues),
                )
            )

        if recipe_filter is not None and not matched_filter:
            errors.append(f"Requested recipe {recipe_filter!r} not found in {resolved_path.name}.")

    all_passed = (
        len(errors) == 0 and len(recipe_items) > 0 and all(item.passed for item in recipe_items)
    )

    return MemoryAuditReport(
        ram_ceiling_gb=effective_ceiling,
        routes_validated=len(routes_by_alias),
        sidecar_routes_guarded=sidecar_guarded,
        spark_process_detected=spark_active,
        workstation_registry_enriched=enriched,
        recipes=tuple(recipe_items),
        errors=tuple(errors),
        passed=all_passed,
        checked_at_utc=datetime.now(tz=UTC),
    )


__all__ = [
    "DEFAULT_ROUTES_YAML_PATH",
    "OpenJdk17SparkProbe",
    "Port8110FreeProbe",
    "Port8120FreeProbe",
    "PortFreeProbe",
    "audit_memory_recipes",
    "default_java17_version_resolver",
    "default_port_free_checker",
    "default_process_inspector",
    "default_pyspark_version_resolver",
    "detect_active_spark_processes",
]
