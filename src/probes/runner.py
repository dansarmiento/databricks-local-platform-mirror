"""Orchestrator for offline and live platform doctor checks and C7 parity receipts."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from pydantic import ValidationError

from src.config import load_platform_config
from src.contracts.enums import RuntimeEnv, ServiceStatus
from src.contracts.health import ServiceHealthProbe
from src.contracts.platform import PlatformConfig
from src.contracts.protocols import HealthProbeProtocol
from src.contracts.receipt import OPTIONAL_PROBE_SERVICES, ParitySmokeReceipt
from src.probes import runtime_probes as _runtime_probes
from src.probes.mcp_probe import LightweightMcpStreamableHttpProbe
from src.probes.models import DoctorMode, DoctorReport
from src.probes.quota_ledger import audit_quota_file
from src.probes.runtime_probes import (
    _DEFAULT_WORKSTATION_REGISTRY,
    OpenJdk17SparkProbe,
    Port8110FreeProbe,
    Port8120FreeProbe,
    audit_memory_recipes,
)
from src.probes.service_probes import (
    Mlflow3Probe,
    PhoenixOtelProbe,
    Postgres17Probe,
    RapidMlxProbe,
    UnityGatewayProbe,
)


def _make_snapshot_process_inspector(
    process_inspector: Callable[[], Sequence[str]] | None,
) -> Callable[[], Sequence[str]]:
    """Capture at most one process-list snapshot per ``run_doctor`` invocation.

    Resolves ``src.probes.runtime_probes.default_process_inspector`` dynamically when
    ``process_inspector`` is ``None`` so monkeypatches in tests remain effective.
    """
    active_inspector: Callable[[], Sequence[str]] = (
        process_inspector
        if process_inspector is not None
        else _runtime_probes.default_process_inspector
    )
    captured = False
    snapshot: tuple[str, ...] = ()
    captured_exc: Exception | None = None

    def _snapshot() -> Sequence[str]:
        nonlocal captured, snapshot, captured_exc
        if not captured:
            captured = True
            try:
                snapshot = tuple(active_inspector())
            except Exception as exc:
                captured_exc = exc
        if captured_exc is not None:
            raise captured_exc
        return snapshot

    return _snapshot


async def run_doctor(
    *,
    mode: DoctorMode = DoctorMode.OFFLINE,
    platform_config: PlatformConfig | None = None,
    quotas_yaml_path: str | Path | None = None,
    routes_yaml_path: str | Path | None = None,
    recipe_name: str | None = None,
    include_gateway: bool = False,
    mcp_url: str | None = None,
    run_id: str | None = None,
    env_file: str | Path | None = ".env.local",
    environ: Mapping[str, str] | None = None,
    workstation_registry_path: str | Path | object | None = _DEFAULT_WORKSTATION_REGISTRY,
    http_transport: httpx.AsyncBaseTransport | None = None,
    postgres_connection_factory: Callable[[str], Any] | None = None,
    java_version_resolver: Callable[[], tuple[str | None, str | None]] | None = None,
    pyspark_version_resolver: Callable[[], tuple[str | None, str | None]] | None = None,
    port_checker: Callable[[str, int], bool] | None = None,
    process_inspector: Callable[[], Sequence[str]] | None = None,
) -> DoctorReport:
    """Execute offline or live platform verification and return a frozen ``DoctorReport``."""
    resolved_run_id = run_id or f"doctor-{uuid4().hex[:12]}"
    errors: list[str] = []
    warnings: list[str] = []

    platform_config_valid = True
    if platform_config is not None:
        cfg = platform_config
    else:
        try:
            env_file_str = str(env_file) if env_file is not None else None
            cfg = load_platform_config(env_file=env_file_str)
        except (ValueError, ValidationError) as exc:
            platform_config_valid = False
            errors.append(f"C1 PlatformConfig validation failed: {exc}")
            cfg = PlatformConfig()

    quota_audit = audit_quota_file(quotas_yaml_path, platform_config=cfg)
    if not quota_audit.passed:
        errors.append(
            f"Free Edition quota ledger audit failed with {len(quota_audit.violations)} "
            "violation(s)."
        )

    snapshot_process_inspector = _make_snapshot_process_inspector(process_inspector)

    memory_audit = audit_memory_recipes(
        routes_yaml_path=routes_yaml_path,
        ram_ceiling_gb=cfg.ram_ceiling_gb,
        recipe_filter=recipe_name,
        process_inspector=snapshot_process_inspector,
        workstation_registry_path=workstation_registry_path,
    )
    if not memory_audit.passed:
        errors.append("Memory recipe audit failed.")

    # OpenJdk17SparkProbe inspects OpenJDK 17 / PySpark / Delta metadata only (no OS
    # process scan or SparkSession launch), so it never re-polls process_inspector.
    runtime_probes: list[HealthProbeProtocol] = [
        OpenJdk17SparkProbe(
            config=cfg,
            env=environ,
            version_resolver=java_version_resolver,
            pyspark_version_resolver=pyspark_version_resolver,
        ),
        Port8110FreeProbe(port_checker=port_checker),
        Port8120FreeProbe(port_checker=port_checker),
    ]

    postgres_probe: Postgres17Probe | None = None
    live_probes: list[HealthProbeProtocol] = []
    if mode == DoctorMode.LIVE:
        postgres_probe = Postgres17Probe(
            cfg,
            connection_factory=postgres_connection_factory,
            environ=environ,
            env_file=env_file,
        )
        live_probes.extend(
            [
                postgres_probe,
                Mlflow3Probe(cfg, transport=http_transport),
                PhoenixOtelProbe(cfg, transport=http_transport),
            ]
        )
        if include_gateway:
            live_probes.append(UnityGatewayProbe(cfg, transport=http_transport))
        live_probes.append(RapidMlxProbe(cfg, transport=http_transport))
        if mcp_url is not None:
            live_probes.append(LightweightMcpStreamableHttpProbe(mcp_url, transport=http_transport))

    all_probes: list[HealthProbeProtocol] = [*runtime_probes, *live_probes]
    probe_results: tuple[ServiceHealthProbe, ...] = tuple(
        await asyncio.gather(*(probe.probe() for probe in all_probes))
    )

    databases_verified: tuple[str, ...] = (
        postgres_probe.last_verified_databases if postgres_probe is not None else ()
    )

    required_probes = [
        result for result in probe_results if result.service_name not in OPTIONAL_PROBE_SERVICES
    ]
    has_unreachable_required = any(
        result.status == ServiceStatus.UNREACHABLE for result in required_probes
    )
    has_degraded_required = any(
        result.status == ServiceStatus.DEGRADED for result in required_probes
    )

    for result in required_probes:
        if result.status == ServiceStatus.DEGRADED:
            warnings.append(
                f"Required probe '{result.service_name}' is DEGRADED"
                + (f": {result.remediation_hint}" if result.remediation_hint else ".")
            )
        elif result.status == ServiceStatus.UNREACHABLE:
            errors.append(
                f"Required probe '{result.service_name}' is UNREACHABLE"
                + (f": {result.remediation_hint}" if result.remediation_hint else ".")
            )

    passed = (
        platform_config_valid
        and quota_audit.passed
        and memory_audit.passed
        and not has_unreachable_required
    )
    strict_passed = passed and not has_degraded_required and not warnings and not errors

    return DoctorReport(
        run_id=resolved_run_id,
        mode=mode,
        env=cfg.env if platform_config_valid else RuntimeEnv.LOCAL,
        platform_config_valid=platform_config_valid,
        probes=probe_results,
        quota_audit=quota_audit,
        memory_audit=memory_audit,
        databases_verified=databases_verified,
        warnings=tuple(warnings),
        errors=tuple(errors),
        passed=passed,
        strict_passed=strict_passed,
        generated_at_utc=datetime.now(tz=UTC),
    )


def run_doctor_sync(
    *,
    mode: DoctorMode = DoctorMode.OFFLINE,
    platform_config: PlatformConfig | None = None,
    quotas_yaml_path: str | Path | None = None,
    routes_yaml_path: str | Path | None = None,
    recipe_name: str | None = None,
    include_gateway: bool = False,
    mcp_url: str | None = None,
    run_id: str | None = None,
    env_file: str | Path | None = ".env.local",
    environ: Mapping[str, str] | None = None,
    workstation_registry_path: str | Path | object | None = _DEFAULT_WORKSTATION_REGISTRY,
    http_transport: httpx.AsyncBaseTransport | None = None,
    postgres_connection_factory: Callable[[str], Any] | None = None,
    java_version_resolver: Callable[[], tuple[str | None, str | None]] | None = None,
    pyspark_version_resolver: Callable[[], tuple[str | None, str | None]] | None = None,
    port_checker: Callable[[str, int], bool] | None = None,
    process_inspector: Callable[[], Sequence[str]] | None = None,
) -> DoctorReport:
    """Synchronous convenience wrapper around ``run_doctor``."""
    return asyncio.run(
        run_doctor(
            mode=mode,
            platform_config=platform_config,
            quotas_yaml_path=quotas_yaml_path,
            routes_yaml_path=routes_yaml_path,
            recipe_name=recipe_name,
            include_gateway=include_gateway,
            mcp_url=mcp_url,
            run_id=run_id,
            env_file=env_file,
            environ=environ,
            workstation_registry_path=workstation_registry_path,
            http_transport=http_transport,
            postgres_connection_factory=postgres_connection_factory,
            java_version_resolver=java_version_resolver,
            pyspark_version_resolver=pyspark_version_resolver,
            port_checker=port_checker,
            process_inspector=process_inspector,
        )
    )


def build_parity_smoke_receipt(
    report: DoctorReport,
    *,
    include_gateway: bool = False,
    prompt_registry_verified: bool | None = None,
    otel_trace_verified: bool | None = None,
    mcp_streamable_http_verified: bool | None = None,
) -> ParitySmokeReceipt:
    """Build a frozen L0 C7 ``ParitySmokeReceipt`` strictly from a LIVE ``DoctorReport``.

    Refuses to fabricate a live receipt from an offline run, and omits ``unity_gateway``
    from ``receipt.probes`` unless ``include_gateway=True``.
    """
    if report.mode != DoctorMode.LIVE:
        msg = "Cannot build a live ParitySmokeReceipt from an offline DoctorReport."
        raise ValueError(msg)

    filtered_probes = [
        probe for probe in report.probes if include_gateway or probe.service_name != "unity_gateway"
    ]
    if not filtered_probes:
        msg = "Cannot build ParitySmokeReceipt with zero probes."
        raise ValueError(msg)

    probes_by_name = {probe.service_name: probe for probe in filtered_probes}

    postgres_probe = probes_by_name.get("postgres_17")
    mlflow_probe = probes_by_name.get("mlflow_3")
    phoenix_probe = probes_by_name.get("phoenix_otel")
    mcp_probe = probes_by_name.get("mcp_streamable_http")

    resolved_prompt_ok = (
        prompt_registry_verified
        if prompt_registry_verified is not None
        else (mlflow_probe is not None and mlflow_probe.status == ServiceStatus.HEALTHY)
    )
    resolved_otel_ok = (
        otel_trace_verified
        if otel_trace_verified is not None
        else (phoenix_probe is not None and phoenix_probe.status == ServiceStatus.HEALTHY)
    )
    resolved_mcp_ok = (
        mcp_streamable_http_verified
        if mcp_streamable_http_verified is not None
        else (mcp_probe is not None and mcp_probe.status == ServiceStatus.HEALTHY)
    )
    free_edition_quota_ok = report.quota_audit.passed
    databases_verified = (
        list(report.databases_verified)
        if postgres_probe is not None and postgres_probe.status == ServiceStatus.HEALTHY
        else []
    )

    mandatory_checks_ok = (
        len(databases_verified) > 0
        and resolved_prompt_ok
        and resolved_otel_ok
        and resolved_mcp_ok
        and free_edition_quota_ok
    )
    has_unreachable_required = any(
        probe.status == ServiceStatus.UNREACHABLE
        for probe in filtered_probes
        if probe.service_name not in OPTIONAL_PROBE_SERVICES
    )
    passed = mandatory_checks_ok and not has_unreachable_required

    return ParitySmokeReceipt(
        run_id=report.run_id,
        env=report.env,
        probes=filtered_probes,
        databases_verified=databases_verified,
        prompt_registry_verified=resolved_prompt_ok,
        otel_trace_verified=resolved_otel_ok,
        mcp_streamable_http_verified=resolved_mcp_ok,
        free_edition_quota_ok=free_edition_quota_ok,
        passed=passed,
        generated_at_utc=datetime.now(tz=UTC),
    )


def write_parity_smoke_receipt(receipt: ParitySmokeReceipt, path: str | Path) -> Path:
    """Persist a validated C7 ``ParitySmokeReceipt`` as formatted JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output_path


__all__ = [
    "build_parity_smoke_receipt",
    "run_doctor",
    "run_doctor_sync",
    "write_parity_smoke_receipt",
]
