"""Offline unit tests for L2 probes, Free Edition quota ledger, memory audit, and L3 doctor CLI.

Also includes two ``@pytest.mark.live`` OrbStack/Rapid-MLX integration tests (skipped by
``-m 'not live'``).
"""

from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from click.testing import CliRunner
from psycopg.conninfo import conninfo_to_dict
from pydantic import ValidationError

from src.cli.doctor import main as doctor_cli
from src.contracts.enums import RuntimeEnv, ServiceStatus
from src.contracts.health import ServiceHealthProbe
from src.contracts.platform import FORBIDDEN_PORTS, PlatformConfig
from src.contracts.protocols import HealthProbeProtocol
from src.contracts.receipt import ParitySmokeReceipt
from src.probes import (
    DEFAULT_QUOTAS_YAML_PATH,
    DEFAULT_ROUTES_YAML_PATH,
    PLACEHOLDER_POSTGRES_PASSWORD,
    DoctorMode,
    DoctorReport,
    LightweightMcpStreamableHttpProbe,
    Mlflow3Probe,
    OpenJdk17SparkProbe,
    PhoenixOtelProbe,
    Port8110FreeProbe,
    Port8120FreeProbe,
    Postgres17Probe,
    RapidMlxProbe,
    UnityGatewayProbe,
    audit_memory_recipes,
    audit_quota_file,
    audit_quota_ledger,
    build_parity_smoke_receipt,
    default_port_free_checker,
    load_quota_ledger,
    resolve_postgres_credentials,
    run_doctor,
    run_doctor_sync,
    validate_mcp_endpoint_url,
)

# ---------------------------------------------------------------------------
# Helpers & fake transports / psycopg connections
# ---------------------------------------------------------------------------


class _FakeCursor:
    def __init__(self, version_num: int, databases: list[str]) -> None:
        self._version_num = version_num
        self._databases = databases
        self._last_sql = ""

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str) -> None:
        self._last_sql = sql.strip().lower()

    def fetchone(self) -> tuple[Any, ...] | None:
        if "server_version_num" in self._last_sql:
            return (str(self._version_num),)
        return None

    def fetchall(self) -> list[tuple[Any, ...]]:
        if "pg_database" in self._last_sql:
            return [(db,) for db in self._databases]
        return []


class _FakeConnection:
    def __init__(self, version_num: int, databases: list[str]) -> None:
        self._version_num = version_num
        self._databases = databases

    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._version_num, self._databases)


def _make_mock_live_transport(
    *,
    mlflow_status: int = 200,
    phoenix_status: int = 200,
    gateway_status: int = 200,
    gateway_payload: dict[str, object] | None = None,
    mlx_online: bool = True,
    mcp_healthy: bool = True,
) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith(":5050/health"):
            return httpx.Response(mlflow_status, text="OK")
        if url.endswith(":6007/healthz"):
            return httpx.Response(phoenix_status, text="ok")
        if url.endswith(":4000/healthz"):
            body = (
                gateway_payload
                if gateway_payload is not None
                else {
                    "status": "ok",
                    "loaded_routes": ["clinical-specialist", "sql-architect"],
                    "upstream_reachable": True,
                    "delta_sink_healthy": True,
                }
            )
            return httpx.Response(gateway_status, json=body)
        if url.endswith(":18091/v1/models"):
            if not mlx_online:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "local-open-weight-model"}]},
            )
        if request.url.path == "/mcp":
            if request.method == "POST":
                headers = (
                    {
                        "mcp-session-id": "sess-1234",
                        "mcp-protocol-version": "2025-11-25",
                        "content-type": "application/json",
                    }
                    if mcp_healthy
                    else {"content-type": "application/json"}
                )
                return httpx.Response(
                    200,
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "protocolVersion": "2025-11-25",
                            "serverInfo": {"name": "mock-mcp", "version": "1.0.0"},
                        },
                    },
                )
            if request.method == "DELETE":
                return httpx.Response(204 if mcp_healthy else 500)
        if request.url.path == "/sse":
            return httpx.Response(404 if mcp_healthy else 200)
        return httpx.Response(404, text="not found")

    return httpx.MockTransport(_handler)


# ---------------------------------------------------------------------------
# Protocol conformance & Pydantic v2 strictness
# ---------------------------------------------------------------------------


def test_all_nine_probes_implement_frozen_health_probe_protocol() -> None:
    cfg = PlatformConfig()
    probes: list[Any] = [
        Postgres17Probe(cfg),
        Mlflow3Probe(cfg),
        PhoenixOtelProbe(cfg),
        UnityGatewayProbe(cfg),
        RapidMlxProbe(cfg),
        OpenJdk17SparkProbe(),
        Port8110FreeProbe(),
        Port8120FreeProbe(),
        LightweightMcpStreamableHttpProbe("http://127.0.0.1:8765/mcp"),
    ]
    expected_names = {
        "postgres_17",
        "mlflow_3",
        "phoenix_otel",
        "unity_gateway",
        "rapid_mlx",
        "openjdk_17_spark",
        "port_8110_free",
        "port_8120_free",
        "mcp_streamable_http",
    }
    observed_names = set()
    for probe in probes:
        observed_names.add(probe.service_name)
        assert isinstance(probe, HealthProbeProtocol)
    assert observed_names == expected_names


def test_probe_models_enforce_extra_forbid_frozen_and_utc() -> None:
    quota_report = audit_quota_file(DEFAULT_QUOTAS_YAML_PATH)
    reloaded = type(quota_report).model_validate(quota_report.model_dump())
    assert reloaded == quota_report

    with pytest.raises(ValidationError):
        type(quota_report).model_validate({**quota_report.model_dump(), "unexpected": 1})

    naive_dt = datetime(2026, 12, 19, 12, 0, 0)
    non_utc_dt = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone(timedelta(hours=-5)))
    for bad_ts in (naive_dt, non_utc_dt):
        with pytest.raises(ValidationError):
            type(quota_report).model_validate(
                {**quota_report.model_dump(), "checked_at_utc": bad_ts}
            )


# ---------------------------------------------------------------------------
# Postgres credential resolution & Postgres17Probe
# ---------------------------------------------------------------------------


def test_resolve_postgres_credentials_precedence_and_placeholders(tmp_path: Path) -> None:
    dotenv_file = tmp_path / ".env.local"
    dotenv_file.write_text(
        "# comment\n"
        "LAKEBASE_POSTGRES_USER='dotenv_user'\n"
        'LAKEBASE_POSTGRES_PASSWORD="dotenv_password"\n',
        encoding="utf-8",
    )

    # Environment overrides dotenv
    from_env = resolve_postgres_credentials(
        environ={
            "LAKEBASE_POSTGRES_USER": "env_user",
            "LAKEBASE_POSTGRES_PASSWORD": "env_password",
        },
        env_file=dotenv_file,
    )
    assert from_env.is_usable is True
    assert from_env.source == "env"
    assert from_env.user == "env_user"
    assert from_env.password == "env_password"

    # Falls back to .env.local when absent from environ
    from_dotenv = resolve_postgres_credentials(environ={}, env_file=dotenv_file)
    assert from_dotenv.is_usable is True
    assert from_dotenv.source == "dotenv"
    assert from_dotenv.user == "dotenv_user"
    assert from_dotenv.password == "dotenv_password"

    # Placeholder in env is rejected with remediation hint
    placeholder_env = resolve_postgres_credentials(
        environ={"LAKEBASE_POSTGRES_PASSWORD": PLACEHOLDER_POSTGRES_PASSWORD},
        env_file=dotenv_file,
    )
    assert placeholder_env.is_usable is False
    assert placeholder_env.source == "placeholder"
    assert placeholder_env.remediation_hint is not None

    # Missing in both env and dotenv
    missing = resolve_postgres_credentials(environ={}, env_file=tmp_path / "does_not_exist")
    assert missing.is_usable is False
    assert missing.source == "missing"
    assert missing.remediation_hint is not None

    # Empty or whitespace-only env user & password both fall back to .env.local
    for empty_val in ("", "   ", "   \t  "):
        fallback_from_empty = resolve_postgres_credentials(
            environ={
                "LAKEBASE_POSTGRES_USER": empty_val,
                "LAKEBASE_POSTGRES_PASSWORD": empty_val,
            },
            env_file=dotenv_file,
        )
        assert fallback_from_empty.is_usable is True
        assert fallback_from_empty.source == "dotenv"
        assert fallback_from_empty.user == "dotenv_user"
        assert fallback_from_empty.password == "dotenv_password"

    # Whitespace-only LAKEBASE_POSTGRES_USER in env falls back to .env.local even with env password
    ws_user_env = resolve_postgres_credentials(
        environ={
            "LAKEBASE_POSTGRES_USER": "   ",
            "LAKEBASE_POSTGRES_PASSWORD": "env_password",
        },
        env_file=dotenv_file,
    )
    assert ws_user_env.is_usable is True
    assert ws_user_env.source == "env"
    assert ws_user_env.user == "dotenv_user"
    assert ws_user_env.password == "env_password"

    # Whitespace-only user in both env and .env.local falls back to DEFAULT_POSTGRES_USER
    ws_dotenv = tmp_path / ".env.ws_user"
    ws_dotenv.write_text(
        'LAKEBASE_POSTGRES_USER="   "\nLAKEBASE_POSTGRES_PASSWORD="pw"\n',
        encoding="utf-8",
    )
    ws_both = resolve_postgres_credentials(
        environ={"LAKEBASE_POSTGRES_USER": "  \t "},
        env_file=ws_dotenv,
    )
    assert ws_both.is_usable is True
    assert ws_both.user == "lakebase_admin"

    # Inline comments stripped from unquoted values; '#' preserved inside single/double quotes
    comment_dotenv = tmp_path / ".env.comments"
    comment_dotenv.write_text(
        "LAKEBASE_POSTGRES_USER=inline_user # trailing user comment\n"
        'LAKEBASE_POSTGRES_PASSWORD="p\'a s\\w#rd" # trailing password comment\n',
        encoding="utf-8",
    )
    from_comments = resolve_postgres_credentials(environ={}, env_file=comment_dotenv)
    assert from_comments.is_usable is True
    assert from_comments.user == "inline_user"
    assert from_comments.password == "p'a s\\w#rd"

    single_quoted_dotenv = tmp_path / ".env.single"
    single_quoted_dotenv.write_text(
        "LAKEBASE_POSTGRES_USER=single_user\t# tab comment\n"
        "LAKEBASE_POSTGRES_PASSWORD='hash#inside#quotes' # comment after single quotes\n",
        encoding="utf-8",
    )
    from_single = resolve_postgres_credentials(environ={}, env_file=single_quoted_dotenv)
    assert from_single.is_usable is True
    assert from_single.user == "single_user"
    assert from_single.password == "hash#inside#quotes"

    unquoted_comment_dotenv = tmp_path / ".env.unquoted"
    unquoted_comment_dotenv.write_text(
        "LAKEBASE_POSTGRES_PASSWORD=plain_secret # inline comment\n",
        encoding="utf-8",
    )
    from_unquoted = resolve_postgres_credentials(environ={}, env_file=unquoted_comment_dotenv)
    assert from_unquoted.is_usable is True
    assert from_unquoted.password == "plain_secret"


async def test_postgres_17_probe_healthy_degraded_and_unreachable() -> None:
    cfg = PlatformConfig()
    all_dbs = ["postgres", *cfg.managed_databases]

    # Missing credentials -> DEGRADED without invoking connection_factory
    called = False

    def _should_not_connect(_conninfo: str) -> Any:
        nonlocal called
        called = True
        return _FakeConnection(170002, all_dbs)

    missing_creds_probe = Postgres17Probe(
        cfg,
        connection_factory=_should_not_connect,
        environ={"LAKEBASE_POSTGRES_PASSWORD": PLACEHOLDER_POSTGRES_PASSWORD},
        env_file=None,
    )
    res_missing = await missing_creds_probe.probe()
    assert res_missing.service_name == "postgres_17"
    assert res_missing.status == ServiceStatus.DEGRADED
    assert res_missing.remediation_hint is not None
    assert called is False

    # Healthy PG 17 with all 4 DBs
    healthy_probe = Postgres17Probe(
        cfg,
        connection_factory=lambda _c: _FakeConnection(170002, all_dbs),
        environ={"LAKEBASE_POSTGRES_PASSWORD": "local-test-password"},
        env_file=None,
    )
    res_ok = await healthy_probe.probe()
    assert res_ok.status == ServiceStatus.HEALTHY
    assert healthy_probe.last_verified_databases == cfg.managed_databases
    assert res_ok.version_info is not None and "PostgreSQL 17" in res_ok.version_info

    # Missing one managed database -> DEGRADED and last_verified_databases == ()
    partial_probe = Postgres17Probe(
        cfg,
        connection_factory=lambda _c: _FakeConnection(170002, ["postgres", "mlflow_db"]),
        environ={"LAKEBASE_POSTGRES_PASSWORD": "local-test-password"},
        env_file=None,
    )
    res_partial = await partial_probe.probe()
    assert res_partial.status == ServiceStatus.DEGRADED
    assert partial_probe.last_verified_databases == ()
    assert res_partial.remediation_hint is not None
    assert "prior_auth" in res_partial.remediation_hint

    # Wrong major version (PG 16) with all 4 DBs -> DEGRADED and last_verified_databases == ()
    old_pg_probe = Postgres17Probe(
        cfg,
        connection_factory=lambda _c: _FakeConnection(160004, all_dbs),
        environ={"LAKEBASE_POSTGRES_PASSWORD": "local-test-password"},
        env_file=None,
    )
    res_old = await old_pg_probe.probe()
    assert res_old.status == ServiceStatus.DEGRADED
    assert old_pg_probe.last_verified_databases == ()

    # Special-character password safely encoded via libpq make_conninfo
    special_password = "p'a s\\w#rd"
    captured_conninfos: list[str] = []

    def _capture_conninfo(conninfo: str) -> Any:
        captured_conninfos.append(conninfo)
        return _FakeConnection(170002, all_dbs)

    special_pw_probe = Postgres17Probe(
        cfg,
        connection_factory=_capture_conninfo,
        environ={"LAKEBASE_POSTGRES_PASSWORD": special_password},
        env_file=None,
    )
    res_special = await special_pw_probe.probe()
    assert res_special.status == ServiceStatus.HEALTHY
    assert len(captured_conninfos) == 1
    parsed_conninfo = conninfo_to_dict(captured_conninfos[0])
    assert parsed_conninfo["password"] == special_password
    assert parsed_conninfo["host"] == cfg.postgres_host
    assert str(parsed_conninfo["port"]) == str(cfg.postgres_port)

    # Connection error leaking raw password or password=... is redacted in remediation_hint
    def _boom_with_secret(_conninfo: str) -> Any:
        raise OSError(
            f"connection failed for conninfo password={special_password} raw={special_password}"
        )

    unreachable_probe = Postgres17Probe(
        cfg,
        connection_factory=_boom_with_secret,
        environ={"LAKEBASE_POSTGRES_PASSWORD": special_password},
        env_file=None,
    )
    res_down = await unreachable_probe.probe()
    assert res_down.status == ServiceStatus.UNREACHABLE
    assert unreachable_probe.last_verified_databases == ()
    assert res_down.remediation_hint is not None
    assert special_password not in res_down.remediation_hint
    assert "[REDACTED]" in res_down.remediation_hint


async def test_postgres_17_degraded_prevents_passing_parity_receipt() -> None:
    """F2: PG 16 or PG 17 missing a DB yields empty databases_verified and a failed receipt."""
    cfg = PlatformConfig()
    all_dbs = ["postgres", *cfg.managed_databases]
    missing_one_db = ["postgres", *cfg.managed_databases[:-1]]
    transport = _make_mock_live_transport(mlx_online=False, mcp_healthy=True)

    for version_num, dbs in ((160004, all_dbs), (170002, missing_one_db)):
        report = await run_doctor(
            mode=DoctorMode.LIVE,
            platform_config=cfg,
            include_gateway=False,
            mcp_url="http://127.0.0.1:8765/mcp",
            environ={"LAKEBASE_POSTGRES_PASSWORD": "local-test-password"},
            env_file=None,
            workstation_registry_path=None,
            http_transport=transport,
            postgres_connection_factory=lambda _c, v=version_num, d=dbs: _FakeConnection(v, d),
            java_version_resolver=lambda: ("/jdk17", 'openjdk version "17.0.14"'),
            pyspark_version_resolver=lambda: ("3.5.5", "3.3.0"),
            port_checker=lambda _h, _p: True,
            process_inspector=lambda: (),
        )
        pg_probe = next(p for p in report.probes if p.service_name == "postgres_17")
        assert pg_probe.status == ServiceStatus.DEGRADED
        assert report.databases_verified == ()

        receipt = build_parity_smoke_receipt(report, include_gateway=False)
        assert receipt.databases_verified == []
        assert receipt.passed is False

    # Defense-in-depth: even if a synthetic DoctorReport carries databases_verified while
    # postgres_17 is DEGRADED, build_parity_smoke_receipt clears databases_verified -> passed=False.
    now = datetime.now(tz=UTC)
    synthetic_report = DoctorReport(
        run_id="doctor-pg-degraded-defense",
        mode=DoctorMode.LIVE,
        env=RuntimeEnv.LOCAL,
        platform_config_valid=True,
        probes=(
            ServiceHealthProbe(
                service_name="postgres_17",
                endpoint="127.0.0.1:5434",
                status=ServiceStatus.DEGRADED,
                latency_ms=1.0,
                checked_at_utc=now,
                remediation_hint="PG 16 detected",
            ),
            ServiceHealthProbe(
                service_name="mlflow_3",
                endpoint="http://127.0.0.1:5050/health",
                status=ServiceStatus.HEALTHY,
                latency_ms=1.0,
                checked_at_utc=now,
            ),
            ServiceHealthProbe(
                service_name="phoenix_otel",
                endpoint="http://127.0.0.1:6007/healthz",
                status=ServiceStatus.HEALTHY,
                latency_ms=1.0,
                checked_at_utc=now,
            ),
            ServiceHealthProbe(
                service_name="mcp_streamable_http",
                endpoint="http://127.0.0.1:8765/mcp",
                status=ServiceStatus.HEALTHY,
                latency_ms=1.0,
                checked_at_utc=now,
            ),
        ),
        quota_audit=audit_quota_file(DEFAULT_QUOTAS_YAML_PATH),
        memory_audit=audit_memory_recipes(
            routes_yaml_path=DEFAULT_ROUTES_YAML_PATH,
            process_inspector=lambda: (),
            workstation_registry_path=None,
        ),
        databases_verified=cfg.managed_databases,
        warnings=(),
        errors=(),
        passed=True,
        strict_passed=False,
        generated_at_utc=now,
    )
    synthetic_receipt = build_parity_smoke_receipt(synthetic_report, include_gateway=False)
    assert synthetic_receipt.databases_verified == []
    assert synthetic_receipt.passed is False


# ---------------------------------------------------------------------------
# HTTP Service Probes (MLflow 3, Phoenix OTLP, Unity Gateway, Rapid-MLX)
# ---------------------------------------------------------------------------


async def test_http_service_probes_healthy_degraded_and_unreachable() -> None:
    cfg = PlatformConfig()
    ok_transport = _make_mock_live_transport()

    mlflow_res = await Mlflow3Probe(cfg, transport=ok_transport).probe()
    assert mlflow_res.service_name == "mlflow_3"
    assert mlflow_res.status == ServiceStatus.HEALTHY

    phoenix_res = await PhoenixOtelProbe(cfg, transport=ok_transport).probe()
    assert phoenix_res.service_name == "phoenix_otel"
    assert phoenix_res.status == ServiceStatus.HEALTHY

    gw_res = await UnityGatewayProbe(cfg, transport=ok_transport).probe()
    assert gw_res.service_name == "unity_gateway"
    assert gw_res.status == ServiceStatus.HEALTHY

    mlx_res = await RapidMlxProbe(cfg, transport=ok_transport).probe()
    assert mlx_res.service_name == "rapid_mlx"
    assert mlx_res.status == ServiceStatus.HEALTHY
    assert mlx_res.version_info == "models=1"
    assert "local-open-weight-model" not in mlx_res.version_info

    # Degraded HTTP statuses & degraded Unity Gateway payload
    degraded_transport = _make_mock_live_transport(
        mlflow_status=503,
        phoenix_status=500,
        gateway_status=200,
        gateway_payload={
            "status": "degraded",
            "loaded_routes": ["clinical-specialist"],
            "upstream_reachable": False,
            "delta_sink_healthy": True,
        },
        mlx_online=False,
    )
    assert (await Mlflow3Probe(cfg, transport=degraded_transport).probe()).status == (
        ServiceStatus.DEGRADED
    )
    assert (await PhoenixOtelProbe(cfg, transport=degraded_transport).probe()).status == (
        ServiceStatus.DEGRADED
    )
    assert (await UnityGatewayProbe(cfg, transport=degraded_transport).probe()).status == (
        ServiceStatus.DEGRADED
    )
    assert (await RapidMlxProbe(cfg, transport=degraded_transport).probe()).status == (
        ServiceStatus.UNREACHABLE
    )

    # ConnectError -> UNREACHABLE for all HTTP probes
    def _refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    down_transport = httpx.MockTransport(_refuse)
    for probe in (
        Mlflow3Probe(cfg, transport=down_transport),
        PhoenixOtelProbe(cfg, transport=down_transport),
        UnityGatewayProbe(cfg, transport=down_transport),
        RapidMlxProbe(cfg, transport=down_transport),
    ):
        res = await probe.probe()
        assert res.status == ServiceStatus.UNREACHABLE
        assert res.remediation_hint is not None


async def test_unity_gateway_probe_strict_healthz_schema_validation() -> None:
    """F6: UnityGatewayProbe requires valid JSON dict with healthy status and sink."""
    cfg = PlatformConfig()

    # Accepts status='healthy' alongside loaded_routes list and delta_sink_healthy=True
    healthy_transport = _make_mock_live_transport(
        gateway_payload={
            "status": "healthy",
            "loaded_routes": ["clinical-specialist"],
            "upstream_reachable": False,
            "delta_sink_healthy": True,
        }
    )
    res_healthy = await UnityGatewayProbe(cfg, transport=healthy_transport).probe()
    assert res_healthy.status == ServiceStatus.HEALTHY
    assert res_healthy.remediation_hint is None

    # Plain-text / HTML 200 -> DEGRADED
    html_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, text="<html><body>OK</body></html>")
    )
    res_html = await UnityGatewayProbe(cfg, transport=html_transport).probe()
    assert res_html.status == ServiceStatus.DEGRADED
    assert res_html.remediation_hint is not None

    # JSON list 200 -> DEGRADED
    list_transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=["ok"]))
    res_list = await UnityGatewayProbe(cfg, transport=list_transport).probe()
    assert res_list.status == ServiceStatus.DEGRADED
    assert res_list.remediation_hint is not None

    # Empty JSON object {} 200 -> DEGRADED
    empty_transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={}))
    res_empty = await UnityGatewayProbe(cfg, transport=empty_transport).probe()
    assert res_empty.status == ServiceStatus.DEGRADED
    assert res_empty.remediation_hint is not None

    # delta_sink_healthy: false -> DEGRADED
    bad_sink_transport = _make_mock_live_transport(
        gateway_payload={
            "status": "ok",
            "loaded_routes": ["clinical-specialist"],
            "upstream_reachable": True,
            "delta_sink_healthy": False,
        }
    )
    res_bad_sink = await UnityGatewayProbe(cfg, transport=bad_sink_transport).probe()
    assert res_bad_sink.status == ServiceStatus.DEGRADED
    assert res_bad_sink.remediation_hint is not None
    assert "delta_sink_healthy" in res_bad_sink.remediation_hint


async def test_rapid_mlx_probe_masks_raw_model_ids() -> None:
    """LOW-05: RapidMlxProbe exposes only model count and never echoes raw upstream model IDs."""
    cfg = PlatformConfig()
    raw_ids = (
        "org-private/internal-model-4bit",
        "/opt/local-weights/custom-checkpoint",
        "mlx-community/Qwen3.5-9B-4bit",
    )
    multi_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={"object": "list", "data": [{"id": model_id} for model_id in raw_ids]},
        )
    )
    res = await RapidMlxProbe(cfg, transport=multi_transport).probe()
    assert res.service_name == "rapid_mlx"
    assert res.status == ServiceStatus.HEALTHY
    assert res.version_info is not None
    assert res.version_info == f"models={len(raw_ids)}"
    serialized = res.model_dump_json()
    for raw_id in raw_ids:
        assert raw_id not in res.version_info
        assert raw_id not in serialized

    empty_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"object": "list", "data": []})
    )
    res_empty = await RapidMlxProbe(cfg, transport=empty_transport).probe()
    assert res_empty.status == ServiceStatus.HEALTHY
    assert res_empty.version_info == "models=0"


# ---------------------------------------------------------------------------
# Runtime Probes (OpenJDK 17 + PySpark, Port 8110/8120)
# ---------------------------------------------------------------------------


async def test_openjdk_17_and_port_free_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    jdk_ok = OpenJdk17SparkProbe(
        config=PlatformConfig(env=RuntimeEnv.LOCAL),
        env={},
        version_resolver=lambda: ("/opt/homebrew/opt/openjdk@17", 'openjdk version "17.0.14"'),
        pyspark_version_resolver=lambda: ("3.5.5", "3.3.0"),
    )
    res_ok = await jdk_ok.probe()
    assert res_ok.service_name == "openjdk_17_spark"
    assert res_ok.status == ServiceStatus.HEALTHY

    jdk_wrong = OpenJdk17SparkProbe(
        config=PlatformConfig(env=RuntimeEnv.LOCAL),
        env={},
        version_resolver=lambda: ("/opt/jdk21", 'openjdk version "21.0.2"'),
        pyspark_version_resolver=lambda: ("3.5.5", "3.3.0"),
    )
    assert (await jdk_wrong.probe()).status == ServiceStatus.DEGRADED

    jdk_wrong_delta = OpenJdk17SparkProbe(
        config=PlatformConfig(env=RuntimeEnv.LOCAL),
        env={},
        version_resolver=lambda: ("/opt/homebrew/opt/openjdk@17", 'openjdk version "17.0.14"'),
        pyspark_version_resolver=lambda: ("3.5.5", "2.4.0"),
    )
    assert (await jdk_wrong_delta.probe()).status == ServiceStatus.DEGRADED

    jdk_missing = OpenJdk17SparkProbe(
        config=PlatformConfig(env=RuntimeEnv.LOCAL),
        env={},
        version_resolver=lambda: (None, None),
        pyspark_version_resolver=lambda: ("3.5.5", "3.3.0"),
    )
    assert (await jdk_missing.probe()).status == ServiceStatus.UNREACHABLE

    # F4: Databricks Serverless mode via config.env=DATABRICKS or DATABRICKS_RUNTIME_VERSION
    serverless_by_cfg = OpenJdk17SparkProbe(
        config=PlatformConfig(env=RuntimeEnv.DATABRICKS),
        env={},
        version_resolver=lambda: (None, None),
        pyspark_version_resolver=lambda: (None, None),
    )
    res_serverless_cfg = await serverless_by_cfg.probe()
    assert res_serverless_cfg.status == ServiceStatus.HEALTHY
    assert res_serverless_cfg.version_info is not None
    assert "serverless" in res_serverless_cfg.version_info.lower()

    serverless_by_env = OpenJdk17SparkProbe(
        config=PlatformConfig(env=RuntimeEnv.LOCAL),
        env={"DATABRICKS_RUNTIME_VERSION": "client.4"},
        version_resolver=lambda: (None, None),
        pyspark_version_resolver=lambda: (None, None),
    )
    res_serverless_env = await serverless_by_env.probe()
    assert res_serverless_env.status == ServiceStatus.HEALTHY
    assert res_serverless_env.version_info is not None
    assert "client.4" in res_serverless_env.version_info

    p8110_free = await Port8110FreeProbe(port_checker=lambda _h, _p: True).probe()
    assert p8110_free.service_name == "port_8110_free"
    assert p8110_free.status == ServiceStatus.HEALTHY

    p8120_busy = await Port8120FreeProbe(port_checker=lambda _h, _p: False).probe()
    assert p8120_busy.service_name == "port_8120_free"
    assert p8120_busy.status == ServiceStatus.DEGRADED
    assert p8120_busy.remediation_hint is not None

    # F7: default_port_free_checker fail-closed behavior (ECONNREFUSED, 0, EPERM, IPv6)
    def _fake_getaddrinfo(
        host: str,
        port: int,
        type: int = 0,
    ) -> list[tuple[int, int, int, str, tuple[Any, ...]]]:
        _ = type
        if host == "127.0.0.1":
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", port))]
        if host == "::1":
            return [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::1", port, 0, 0))]
        raise socket.gaierror(socket.EAI_NONAME, "unknown host")

    class _FakeSocket:
        def __init__(self, family: int, results_by_family: dict[int, int]) -> None:
            self._family = family
            self._results = results_by_family

        def settimeout(self, _timeout: float) -> None:
            return None

        def connect_ex(self, _addr: Any) -> int:
            return self._results[self._family]

        def close(self) -> None:
            return None

    monkeypatch.setattr("src.probes.runtime_probes.socket.getaddrinfo", _fake_getaddrinfo)

    # ECONNREFUSED on both IPv4 & IPv6 -> free (HEALTHY)
    monkeypatch.setattr(
        "src.probes.runtime_probes.socket.socket",
        lambda fam, _st, _pr: _FakeSocket(
            fam, {socket.AF_INET: errno.ECONNREFUSED, socket.AF_INET6: errno.ECONNREFUSED}
        ),
    )
    assert default_port_free_checker("127.0.0.1", 8110) is True
    assert (await Port8110FreeProbe().probe()).status == ServiceStatus.HEALTHY

    # Connected (0) on IPv6 ::1 while IPv4 refused -> occupied (DEGRADED)
    monkeypatch.setattr(
        "src.probes.runtime_probes.socket.socket",
        lambda fam, _st, _pr: _FakeSocket(
            fam, {socket.AF_INET: errno.ECONNREFUSED, socket.AF_INET6: 0}
        ),
    )
    assert default_port_free_checker("127.0.0.1", 8110) is False
    occupied_probe = await Port8110FreeProbe().probe()
    assert occupied_probe.status == ServiceStatus.DEGRADED
    assert occupied_probe.remediation_hint is not None

    # EPERM -> fail-closed OSError -> Port8110FreeProbe returns DEGRADED (never HEALTHY)
    monkeypatch.setattr(
        "src.probes.runtime_probes.socket.socket",
        lambda fam, _st, _pr: _FakeSocket(
            fam, {socket.AF_INET: errno.EPERM, socket.AF_INET6: errno.EPERM}
        ),
    )
    with pytest.raises(OSError) as exc_info:
        default_port_free_checker("127.0.0.1", 8110)
    assert exc_info.value.errno == errno.EPERM
    eperm_probe = await Port8110FreeProbe().probe()
    assert eperm_probe.status == ServiceStatus.DEGRADED
    assert eperm_probe.remediation_hint is not None
    assert "Unable to verify" in eperm_probe.remediation_hint

    # IPv6 EAFNOSUPPORT skipped cleanly when IPv4 returns ECONNREFUSED -> HEALTHY
    monkeypatch.setattr(
        "src.probes.runtime_probes.socket.socket",
        lambda fam, _st, _pr: _FakeSocket(
            fam, {socket.AF_INET: errno.ECONNREFUSED, socket.AF_INET6: errno.EAFNOSUPPORT}
        ),
    )
    assert default_port_free_checker("127.0.0.1", 8110) is True


# ---------------------------------------------------------------------------
# Lightweight MCP Streamable HTTP Probe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://0.0.0.0:8765/mcp",
        "https://example.com/mcp",
        "http://127.0.0.1:4317/mcp",
        "http://127.0.0.1:8765/sse",
        "http://127.0.0.1:8765/",
        "http://user:pass@127.0.0.1:8765/mcp",
        "ftp://127.0.0.1:8765/mcp",
    ],
)
def test_mcp_probe_rejects_unsafe_or_legacy_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_mcp_endpoint_url(bad_url)


async def test_lightweight_mcp_probe_healthy_sse_format_degraded_and_unreachable() -> None:
    ok_transport = _make_mock_live_transport(mcp_healthy=True)
    probe = LightweightMcpStreamableHttpProbe(
        "http://127.0.0.1:8765/mcp",
        transport=ok_transport,
    )
    result = await probe.run_check()
    assert result.compliant is True
    assert result.status == ServiceStatus.HEALTHY
    assert result.session_id == "sess-1234"
    assert result.delete_session_ok is True
    assert result.legacy_sse_rejected is True

    c5 = await probe.probe()
    assert c5.service_name == "mcp_streamable_http"
    assert c5.status == ServiceStatus.HEALTHY

    # SSE-framed initialize response also parses cleanly
    def _sse_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/mcp" and request.method == "POST":
            body = (
                "event: message\n"
                'data: {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-11-25",'
                '"serverInfo":{"name":"sse-framed-mcp","version":"2.0"}}}\n\n'
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "mcp-session-id": "sse-sess-1"},
                text=body,
            )
        if request.url.path == "/mcp" and request.method == "DELETE":
            return httpx.Response(200)
        if request.url.path == "/sse":
            return httpx.Response(405)
        return httpx.Response(404)

    sse_probe = LightweightMcpStreamableHttpProbe(
        "http://127.0.0.1:8765/mcp",
        transport=httpx.MockTransport(_sse_handler),
    )
    sse_res = await sse_probe.run_check()
    assert sse_res.compliant is True
    assert sse_res.server_name == "sse-framed-mcp"

    # Non-compliant server (missing session id, /sse returns 200) -> DEGRADED
    bad_transport = _make_mock_live_transport(mcp_healthy=False)
    bad_probe = LightweightMcpStreamableHttpProbe(
        "http://127.0.0.1:8765/mcp",
        transport=bad_transport,
    )
    bad_res = await bad_probe.probe()
    assert bad_res.status == ServiceStatus.DEGRADED
    assert bad_res.remediation_hint is not None

    # Unreachable server -> UNREACHABLE
    def _fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    down_probe = LightweightMcpStreamableHttpProbe(
        "http://127.0.0.1:8765/mcp",
        transport=httpx.MockTransport(_fail),
    )
    assert (await down_probe.probe()).status == ServiceStatus.UNREACHABLE


async def test_lightweight_mcp_probe_rejects_jsonrpc_error_and_malformed_body() -> None:
    """NEW-3: HTTP 200 + headers with JSON-RPC error or non-JSON body must return DEGRADED."""
    valid_headers = {
        "mcp-session-id": "sess-9999",
        "mcp-protocol-version": "2025-11-25",
        "content-type": "application/json",
    }

    def _make_init_body_transport(init_response: httpx.Response) -> httpx.MockTransport:
        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/mcp" and request.method == "POST":
                return init_response
            if request.url.path == "/mcp" and request.method == "DELETE":
                return httpx.Response(204)
            if request.url.path == "/sse":
                return httpx.Response(404)
            return httpx.Response(404)

        return httpx.MockTransport(_handler)

    # Case 1: JSON-RPC error object despite HTTP 200 + valid MCP headers
    jsonrpc_err_probe = LightweightMcpStreamableHttpProbe(
        "http://127.0.0.1:8765/mcp",
        transport=_make_init_body_transport(
            httpx.Response(
                200,
                headers=valid_headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "error": {"code": -32600, "message": "bad"},
                },
            )
        ),
    )
    err_check = await jsonrpc_err_probe.run_check()
    assert err_check.initialize_ok is False
    assert err_check.status == ServiceStatus.DEGRADED
    assert err_check.compliant is False
    assert any("JSON-RPC error" in e for e in err_check.errors)
    assert (await jsonrpc_err_probe.probe()).status == ServiceStatus.DEGRADED

    # Case 2: Malformed non-JSON body despite HTTP 200 + valid MCP headers
    non_json_probe = LightweightMcpStreamableHttpProbe(
        "http://127.0.0.1:8765/mcp",
        transport=_make_init_body_transport(
            httpx.Response(
                200,
                headers=valid_headers,
                text="<html>not valid json</html>",
            )
        ),
    )
    non_json_check = await non_json_probe.run_check()
    assert non_json_check.initialize_ok is False
    assert non_json_check.status == ServiceStatus.DEGRADED
    assert non_json_check.compliant is False
    assert any("result" in e for e in non_json_check.errors)
    assert (await non_json_probe.probe()).status == ServiceStatus.DEGRADED

    # Case 3: Both 'result' and 'error' present in JSON-RPC payload -> DEGRADED
    both_probe = LightweightMcpStreamableHttpProbe(
        "http://127.0.0.1:8765/mcp",
        transport=_make_init_body_transport(
            httpx.Response(
                200,
                headers=valid_headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"protocolVersion": "2025-11-25"},
                    "error": {"code": -32000, "message": "ambiguous"},
                },
            )
        ),
    )
    both_check = await both_probe.run_check()
    assert both_check.initialize_ok is False
    assert both_check.status == ServiceStatus.DEGRADED
    assert (await both_probe.probe()).status == ServiceStatus.DEGRADED


# ---------------------------------------------------------------------------
# Free Edition Quota Ledger
# ---------------------------------------------------------------------------


def test_real_free_edition_quotas_yaml_passes_all_invariants() -> None:
    ledger = load_quota_ledger(DEFAULT_QUOTAS_YAML_PATH)
    assert ledger.spend_ceiling_usd == 0.0
    assert ledger.compute.compute_mode == "SERVERLESS_ONLY"
    assert ledger.compute.serverless_environment_version == "4"
    assert ledger.compute.default_performance_target == "STANDARD"
    assert ledger.total_databricks_apps == 3
    assert ledger.total_ai_search_endpoints == 1
    assert ledger.total_lakebase_projects == 1
    assert ledger.total_active_lakeflow_pipelines == 1

    report = audit_quota_ledger(ledger, platform_config=PlatformConfig())
    assert report.passed is True
    assert report.violations == ()
    assert report.usage.within_all_caps is True


def test_quota_ledger_detects_cap_spend_compute_and_forbidden_resource_violations(
    tmp_path: Path,
) -> None:
    base_data = yaml.safe_load(DEFAULT_QUOTAS_YAML_PATH.read_text(encoding="utf-8"))
    assert isinstance(base_data, dict)

    mutated = json.loads(json.dumps(base_data))
    mutated["spend_ceiling_usd"] = 25.0
    mutated["compute"]["classic_clusters_allowed"] = True
    mutated["compute"]["init_scripts_allowed"] = True
    mutated["portfolio_declarations"][0]["databricks_apps"] = 2  # pushes apps to 5 > 3
    mutated["portfolio_declarations"][2]["ai_search_endpoints"] = 1  # pushes AI search to 2 > 1
    mutated["mlflow"]["otel_grpc_port_4317_allowed"] = True
    mutated["model_serving"]["provisioned_gpu_endpoints_allowed"] = True
    mutated["model_serving"]["max_provisioned_gpu_endpoints"] = 1
    mutated["lakebase"]["local_loopback_port"] = sorted(FORBIDDEN_PORTS)[0]
    mutated["forbidden_paid_resources"] = ["new_cluster"]

    bad_yaml = tmp_path / "bad_quotas.yaml"
    bad_yaml.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")

    report = audit_quota_file(bad_yaml)
    assert report.passed is False
    codes = {v.code for v in report.violations}
    assert "NON_ZERO_SPEND_CEILING" in codes
    assert "CLASSIC_CLUSTERS_FORBIDDEN" in codes
    assert "INIT_SCRIPTS_FORBIDDEN" in codes
    assert "DATABRICKS_APPS_CAP_EXCEEDED" in codes
    assert "AI_SEARCH_CAP_EXCEEDED" in codes
    assert "OTEL_GRPC_4317_FORBIDDEN" in codes
    assert "PROVISIONED_GPU_FORBIDDEN" in codes
    assert "NON_ZERO_PROVISIONED_GPU_CAP" in codes
    assert "LAKEBASE_FORBIDDEN_PORT" in codes
    assert "MISSING_FORBIDDEN_PAID_RESOURCES" in codes


# ---------------------------------------------------------------------------
# Memory Recipe Auditor
# ---------------------------------------------------------------------------


def test_memory_audit_passes_real_routes_and_enriches_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = audit_memory_recipes(
        routes_yaml_path=DEFAULT_ROUTES_YAML_PATH,
        process_inspector=lambda: ("python -m src.cli.doctor",),
        workstation_registry_path=tmp_path / "missing_registry.json",
    )
    assert report.passed is True
    assert report.routes_validated == 7
    assert report.sidecar_routes_guarded == 1
    assert report.spark_process_detected is False
    assert report.workstation_registry_enriched is False
    assert len(report.recipes) == 4

    # Opportunistic enrichment with top-level JSON schema
    registry_file = tmp_path / "workstation_registry.json"
    registry_file.write_text(
        json.dumps(
            {
                "models": [
                    {"model_id": "nativ-community/medgemma-2-26B-A4B-it-6bit"},
                    {"model_id": "mlx-community/Qwen3.5-9B-4bit"},
                ]
            }
        ),
        encoding="utf-8",
    )
    enriched = audit_memory_recipes(
        routes_yaml_path=DEFAULT_ROUTES_YAML_PATH,
        recipe_filter="single-clinical-specialist",
        process_inspector=lambda: (),
        workstation_registry_path=registry_file,
    )
    assert enriched.passed is True
    assert enriched.workstation_registry_enriched is True
    assert len(enriched.recipes) == 1
    assert (
        "nativ-community/medgemma-2-26B-A4B-it-6bit" in enriched.recipes[0].registry_cached_models
    )

    # F3: Default sentinel lookup resolves ~/.config/workstation-models/registry.yaml
    # and parses nested caches.<name>.models with hf_repo + rapid_mlx_alias;
    # explicit workstation_registry_path=None opts out.
    fake_home = tmp_path / "fake_home"
    default_reg = fake_home / ".config" / "workstation-models" / "registry.yaml"
    default_reg.parent.mkdir(parents=True, exist_ok=True)
    default_reg.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "caches": {
                    "shared": {
                        "models": [
                            {
                                "id": "medgemma-2-26b-a4b-6bit",
                                "hf_repo": "nativ-community/medgemma-2-26B-A4B-it-6bit",
                                "rapid_mlx_alias": None,
                            },
                            {
                                "id": "qwen3.5-27b-4bit",
                                "hf_repo": "mlx-community/Qwen3.5-27B-4bit",
                                "rapid_mlx_alias": "qwen3.5-27b-4bit",
                            },
                            {
                                "id": "qwen3.5-9b-4bit",
                                "hf_repo": "mlx-community/Qwen3.5-9B-4bit",
                                "rapid_mlx_alias": "edge-router",
                            },
                            {
                                "id": "gemma-4-12b-qat-4bit",
                                "hf_repo": "mlx-community/gemma-4-12B-it-qat-4bit",
                                "rapid_mlx_alias": "gemma-4-12b-qat-4bit",
                            },
                            {
                                "id": "gemma-4-e4b-qat-4bit",
                                "hf_repo": "mlx-community/gemma-4-E4B-it-qat-4bit",
                                "rapid_mlx_alias": None,
                            },
                            {
                                "id": "medgemma-2-e4b-8bit",
                                "hf_repo": "nativ-community/medgemma-2-E4B-it-8bit",
                                "rapid_mlx_alias": None,
                            },
                        ]
                    }
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    default_enriched = audit_memory_recipes(
        routes_yaml_path=DEFAULT_ROUTES_YAML_PATH,
        process_inspector=lambda: (),
    )
    assert default_enriched.passed is True
    assert default_enriched.workstation_registry_enriched is True
    for rec in default_enriched.recipes:
        assert rec.registry_missing_models == ()
        assert len(rec.registry_cached_models) == len(rec.resolved_model_ids)

    opted_out = audit_memory_recipes(
        routes_yaml_path=DEFAULT_ROUTES_YAML_PATH,
        process_inspector=lambda: (),
        workstation_registry_path=None,
    )
    assert opted_out.passed is True
    assert opted_out.workstation_registry_enriched is False

    # F3: Missing alias before a valid alias must not mispair subsequent (alias, model_id) tuples
    base = yaml.safe_load(DEFAULT_ROUTES_YAML_PATH.read_text(encoding="utf-8"))
    misalign_doc = json.loads(json.dumps(base))
    misalign_doc["memory_recipes"] = [
        {
            "recipe_name": "partial-unknown-alias",
            "active_models": ["unknown-alias", "edge-router"],
            "total_weights_gb": 6.0,
            "kv_headroom_gb": 4.0,
            "spark_stopped_verified": False,
            "within_ceiling": True,
        }
    ]
    misalign_routes = tmp_path / "misalign_routes.yaml"
    misalign_routes.write_text(yaml.safe_dump(misalign_doc, sort_keys=False), encoding="utf-8")

    alias_only_registry = tmp_path / "alias_only.yaml"
    alias_only_registry.write_text(
        yaml.safe_dump({"caches": {"shared": {"models": [{"rapid_mlx_alias": "edge-router"}]}}}),
        encoding="utf-8",
    )
    misalign_report = audit_memory_recipes(
        routes_yaml_path=misalign_routes,
        process_inspector=lambda: (),
        workstation_registry_path=alias_only_registry,
    )
    assert misalign_report.passed is False
    assert misalign_report.recipes[0].resolved_model_ids == ("mlx-community/Qwen3.5-9B-4bit",)
    assert misalign_report.recipes[0].registry_cached_models == ("mlx-community/Qwen3.5-9B-4bit",)
    assert misalign_report.recipes[0].registry_missing_models == ()


def test_memory_audit_fails_on_active_spark_sidecar_standalone_or_over_ceiling(
    tmp_path: Path,
) -> None:
    # Active Spark JVM fails >= 20 GiB recipe
    active_spark_report = audit_memory_recipes(
        routes_yaml_path=DEFAULT_ROUTES_YAML_PATH,
        recipe_filter="single-clinical-specialist",
        process_inspector=lambda: ("java -cp spark org.apache.spark.deploy.SparkSubmit",),
    )
    assert active_spark_report.passed is False
    assert active_spark_report.spark_process_detected is True
    assert any("Active Spark JVM" in issue for issue in active_spark_report.recipes[0].issues)

    # Recipe referencing DRAFT_SIDECAR_INTERNAL / MTP standalone fails
    base = yaml.safe_load(DEFAULT_ROUTES_YAML_PATH.read_text(encoding="utf-8"))
    bad_sidecar = json.loads(json.dumps(base))
    bad_sidecar["memory_recipes"].append(
        {
            "recipe_name": "illegal-sidecar-recipe",
            "active_models": ["qwen35-9b-mtp-sidecar"],
            "total_weights_gb": 0.16,
            "kv_headroom_gb": 1.0,
            "spark_stopped_verified": False,
            "within_ceiling": True,
        }
    )
    bad_routes_file = tmp_path / "bad_routes.yaml"
    bad_routes_file.write_text(yaml.safe_dump(bad_sidecar, sort_keys=False), encoding="utf-8")

    sidecar_report = audit_memory_recipes(
        routes_yaml_path=bad_routes_file,
        recipe_filter="illegal-sidecar-recipe",
        process_inspector=lambda: (),
    )
    assert sidecar_report.passed is False
    assert any("DRAFT_SIDECAR_INTERNAL" in issue for issue in sidecar_report.recipes[0].issues)

    # Recipe exceeding 44 GiB fails
    over_ceiling = json.loads(json.dumps(base))
    over_ceiling["memory_recipes"] = [
        {
            "recipe_name": "over-44-gb",
            "active_models": ["clinical-specialist", "sql-architect", "supervisor-rag"],
            "total_weights_gb": 48.8,
            "kv_headroom_gb": 4.0,
            "spark_stopped_verified": True,
            "within_ceiling": False,
        }
    ]
    over_file = tmp_path / "over_routes.yaml"
    over_file.write_text(yaml.safe_dump(over_ceiling, sort_keys=False), encoding="utf-8")
    over_report = audit_memory_recipes(routes_yaml_path=over_file, process_inspector=lambda: ())
    assert over_report.passed is False


@pytest.mark.parametrize(
    "raw_yaml_ceiling",
    ["0", "-5.0", ".nan", ".inf", "-.inf", "true", '"not-a-number"', "64.0"],
)
def test_memory_audit_fails_closed_on_invalid_yaml_ram_ceiling_gb(
    tmp_path: Path,
    raw_yaml_ceiling: str,
) -> None:
    """NEW-4: Invalid YAML ram_ceiling_gb returns failed MemoryAuditReport, not ValidationError."""
    base = yaml.safe_load(DEFAULT_ROUTES_YAML_PATH.read_text(encoding="utf-8"))
    assert isinstance(base, dict)
    base.pop("ram_ceiling_gb", None)
    yaml_text = f"ram_ceiling_gb: {raw_yaml_ceiling}\n" + yaml.safe_dump(base, sort_keys=False)
    bad_file = tmp_path / "invalid_ceiling_routes.yaml"
    bad_file.write_text(yaml_text, encoding="utf-8")

    report = audit_memory_recipes(
        routes_yaml_path=bad_file,
        process_inspector=lambda: (),
        workstation_registry_path=None,
    )
    assert report.passed is False
    assert 0.0 < report.ram_ceiling_gb <= 44.0
    assert any("ram_ceiling_gb" in err for err in report.errors)


# ---------------------------------------------------------------------------
# Runner & C7 ParitySmokeReceipt
# ---------------------------------------------------------------------------


async def test_runner_offline_refuses_live_receipt_fabrication() -> None:
    report = await run_doctor(
        mode=DoctorMode.OFFLINE,
        java_version_resolver=lambda: ("/jdk17", 'openjdk version "17.0.14"'),
        pyspark_version_resolver=lambda: ("3.5.5", "3.3.0"),
        port_checker=lambda _h, _p: True,
        process_inspector=lambda: (),
        env_file=None,
    )
    assert report.mode == DoctorMode.OFFLINE
    assert report.passed is True
    assert report.strict_passed is True
    assert {p.service_name for p in report.probes} == {
        "openjdk_17_spark",
        "port_8110_free",
        "port_8120_free",
    }

    with pytest.raises(ValueError, match="offline"):
        build_parity_smoke_receipt(report)


async def test_runner_live_mocked_and_receipt_gateway_gating() -> None:
    cfg = PlatformConfig()
    all_dbs = ["postgres", *cfg.managed_databases]
    transport = _make_mock_live_transport(mlx_online=False, mcp_healthy=True)

    # Without --include-gateway: unity_gateway omitted from probes & receipt; rapid_mlx offline ok
    report_no_gw = await run_doctor(
        mode=DoctorMode.LIVE,
        platform_config=cfg,
        include_gateway=False,
        mcp_url="http://127.0.0.1:8765/mcp",
        environ={"LAKEBASE_POSTGRES_PASSWORD": "local-test-password"},
        env_file=None,
        http_transport=transport,
        postgres_connection_factory=lambda _c: _FakeConnection(170002, all_dbs),
        java_version_resolver=lambda: ("/jdk17", 'openjdk version "17.0.14"'),
        pyspark_version_resolver=lambda: ("3.5.5", "3.3.0"),
        port_checker=lambda _h, _p: True,
        process_inspector=lambda: (),
    )
    assert report_no_gw.passed is True
    assert report_no_gw.strict_passed is True
    assert "unity_gateway" not in {p.service_name for p in report_no_gw.probes}

    receipt_no_gw = build_parity_smoke_receipt(report_no_gw, include_gateway=False)
    assert isinstance(receipt_no_gw, ParitySmokeReceipt)
    assert receipt_no_gw.passed is True
    assert receipt_no_gw.databases_verified == list(cfg.managed_databases)
    assert "unity_gateway" not in {p.service_name for p in receipt_no_gw.probes}

    # With --include-gateway: unity_gateway included in probes & receipt
    report_with_gw = await run_doctor(
        mode=DoctorMode.LIVE,
        platform_config=cfg,
        include_gateway=True,
        mcp_url="http://127.0.0.1:8765/mcp",
        environ={"LAKEBASE_POSTGRES_PASSWORD": "local-test-password"},
        env_file=None,
        http_transport=transport,
        postgres_connection_factory=lambda _c: _FakeConnection(170002, all_dbs),
        java_version_resolver=lambda: ("/jdk17", 'openjdk version "17.0.14"'),
        pyspark_version_resolver=lambda: ("3.5.5", "3.3.0"),
        port_checker=lambda _h, _p: True,
        process_inspector=lambda: (),
    )
    receipt_with_gw = build_parity_smoke_receipt(report_with_gw, include_gateway=True)
    assert receipt_with_gw.passed is True
    assert "unity_gateway" in {p.service_name for p in receipt_with_gw.probes}


async def test_runner_captures_single_process_snapshot_per_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_doctor() captures the process list once via a memoized snapshot callable."""
    # Case 1: Explicitly injected stateful inspector flips from Spark-active on call 1
    # to clean on call 2+. Even if audit_memory_recipes reads the snapshot callable
    # multiple times, the underlying inspector must run once and stay consistent.
    injected_calls = 0

    def _flipping_injected_inspector() -> tuple[str, ...]:
        nonlocal injected_calls
        injected_calls += 1
        if injected_calls == 1:
            return ("java -cp spark org.apache.spark.deploy.SparkSubmit",)
        return ()

    observed_snapshots: list[tuple[str, ...]] = []
    real_audit_memory_recipes = audit_memory_recipes

    def _spying_audit_memory_recipes(**kwargs: Any) -> Any:
        inspector = kwargs["process_inspector"]
        assert inspector is not None
        first_read = tuple(inspector())
        second_read = tuple(inspector())
        assert first_read == second_read
        observed_snapshots.append(first_read)
        return real_audit_memory_recipes(**kwargs)

    monkeypatch.setattr("src.probes.runner.audit_memory_recipes", _spying_audit_memory_recipes)

    spark_report = await run_doctor(
        mode=DoctorMode.OFFLINE,
        env_file=None,
        workstation_registry_path=None,
        java_version_resolver=lambda: ("/jdk17", 'openjdk version "17.0.14"'),
        pyspark_version_resolver=lambda: ("3.5.5", "3.3.0"),
        port_checker=lambda _h, _p: True,
        process_inspector=_flipping_injected_inspector,
    )
    assert injected_calls == 1
    assert observed_snapshots == [("java -cp spark org.apache.spark.deploy.SparkSubmit",)]
    assert spark_report.memory_audit.spark_process_detected is True
    assert all(r.spark_currently_active is True for r in spark_report.memory_audit.recipes)
    assert spark_report.memory_audit.passed is False
    assert spark_report.passed is False
    assert spark_report.strict_passed is False
    spark_probe = next(p for p in spark_report.probes if p.service_name == "openjdk_17_spark")
    assert spark_probe.status == ServiceStatus.HEALTHY

    # Case 2: Monkeypatched runtime_probes.default_process_inspector (process_inspector=None)
    # flips from clean on call 1 to Spark-active on call 2+; must still be honored and called once.
    default_calls = 0

    def _flipping_default_inspector() -> tuple[str, ...]:
        nonlocal default_calls
        default_calls += 1
        if default_calls == 1:
            return ()
        return ("java -cp spark org.apache.spark.deploy.SparkSubmit",)

    monkeypatch.setattr(
        "src.probes.runtime_probes.default_process_inspector",
        _flipping_default_inspector,
    )

    clean_report = await run_doctor(
        mode=DoctorMode.OFFLINE,
        env_file=None,
        workstation_registry_path=None,
        java_version_resolver=lambda: ("/jdk17", 'openjdk version "17.0.14"'),
        pyspark_version_resolver=lambda: ("3.5.5", "3.3.0"),
        port_checker=lambda _h, _p: True,
    )
    assert default_calls == 1
    assert observed_snapshots[-1] == ()
    assert clean_report.memory_audit.spark_process_detected is False
    assert all(r.spark_currently_active is False for r in clean_report.memory_audit.recipes)
    assert clean_report.memory_audit.passed is True
    assert clean_report.passed is True
    assert clean_report.strict_passed is True
    clean_spark_probe = next(p for p in clean_report.probes if p.service_name == "openjdk_17_spark")
    assert clean_spark_probe.status == ServiceStatus.HEALTHY


# ---------------------------------------------------------------------------
# Click CliRunner tests
# ---------------------------------------------------------------------------


def test_doctor_cli_offline_table_json_and_flag_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.probes.runtime_probes.default_process_inspector", lambda: ())
    monkeypatch.setattr(
        "src.probes.runtime_probes.default_port_free_checker",
        lambda _host, _port: True,
    )
    monkeypatch.setattr(
        "src.probes.runtime_probes.default_java17_version_resolver",
        lambda: ("/opt/homebrew/opt/openjdk@17", 'openjdk version "17.0.14"'),
    )
    monkeypatch.setattr(
        "src.probes.runtime_probes.default_pyspark_version_resolver",
        lambda: ("3.5.5", "3.3.0"),
    )

    runner = CliRunner()

    # Table output in offline mode
    res_table = runner.invoke(doctor_cli, ["--mode", "offline"])
    assert res_table.exit_code == 0, res_table.output
    assert "Databricks Local Platform Mirror Doctor" in res_table.output
    assert "Free Edition Quota Ledger" in res_table.output

    # JSON strict output in offline mode
    res_json = runner.invoke(doctor_cli, ["--mode", "offline", "--json", "--strict"])
    assert res_json.exit_code == 0, res_json.output
    parsed = DoctorReport.model_validate_json(res_json.output)
    assert parsed.mode == DoctorMode.OFFLINE
    assert parsed.passed is True
    assert parsed.strict_passed is True
    assert parsed.receipt_passed is None
    assert json.loads(res_json.output)["receipt_passed"] is None

    # Recipe filter succeeds for known recipe and fails for unknown recipe
    res_recipe = runner.invoke(
        doctor_cli,
        ["--mode", "offline", "--recipe", "single-clinical-specialist", "--format", "json"],
    )
    assert res_recipe.exit_code == 0, res_recipe.output
    recipe_report = DoctorReport.model_validate_json(res_recipe.output)
    assert [r.recipe_name for r in recipe_report.memory_audit.recipes] == [
        "single-clinical-specialist"
    ]

    res_bad_recipe = runner.invoke(
        doctor_cli,
        ["--mode", "offline", "--recipe", "does-not-exist", "--json"],
    )
    assert res_bad_recipe.exit_code == 1

    # Conflicting --json and --format table -> exit code 2
    res_conflict = runner.invoke(doctor_cli, ["--json", "--format", "table"])
    assert res_conflict.exit_code == 2

    # --mcp-url in offline mode -> exit code 2
    res_mcp_offline = runner.invoke(
        doctor_cli,
        ["--mode", "offline", "--mcp-url", "http://127.0.0.1:8765/mcp"],
    )
    assert res_mcp_offline.exit_code == 2

    # --receipt-out in offline mode -> exit code 2 and never writes a file
    receipt_path = tmp_path / "offline_receipt.json"
    res_receipt_offline = runner.invoke(
        doctor_cli,
        ["--mode", "offline", "--receipt-out", str(receipt_path)],
    )
    assert res_receipt_offline.exit_code == 2
    assert not receipt_path.exists()

    # --receipt-out in live mode without --mcp-url -> exit code 2 (F1)
    live_no_mcp_receipt = tmp_path / "no_mcp_receipt.json"
    res_live_no_mcp = runner.invoke(
        doctor_cli,
        ["--mode", "live", "--receipt-out", str(live_no_mcp_receipt)],
    )
    assert res_live_no_mcp.exit_code == 2
    assert "--mcp-url" in res_live_no_mcp.output
    assert not live_no_mcp_receipt.exists()

    # Invalid --mcp-url in live mode -> exit code 2
    res_bad_mcp_url = runner.invoke(
        doctor_cli,
        ["--mode", "live", "--mcp-url", "http://0.0.0.0:8765/mcp"],
    )
    assert res_bad_mcp_url.exit_code == 2


def test_doctor_cli_strict_vs_non_strict_and_live_receipt_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = PlatformConfig()
    all_dbs = ["postgres", *cfg.managed_databases]
    runner = CliRunner()

    # Strict vs non-strict driven through real run_doctor_sync with occupied port 8110
    monkeypatch.setattr(
        "src.cli.doctor.run_doctor_sync",
        lambda **kwargs: run_doctor_sync(
            **{
                **kwargs,
                "platform_config": cfg,
                "env_file": None,
                "workstation_registry_path": None,
                "java_version_resolver": lambda: ("/jdk17", 'openjdk version "17.0.14"'),
                "pyspark_version_resolver": lambda: ("3.5.5", "3.3.0"),
                "port_checker": lambda _h, port: port != 8110,
                "process_inspector": lambda: (),
            }
        ),
    )
    assert runner.invoke(doctor_cli, ["--mode", "offline", "--json"]).exit_code == 0
    assert runner.invoke(doctor_cli, ["--mode", "offline", "--json", "--strict"]).exit_code == 1

    # F1: End-to-end live mode with --mcp-url and --receipt-out driving real run_doctor_sync
    ok_transport = _make_mock_live_transport(mlx_online=False, mcp_healthy=True)
    monkeypatch.setattr(
        "src.cli.doctor.run_doctor_sync",
        lambda **kwargs: run_doctor_sync(
            **{
                **kwargs,
                "platform_config": cfg,
                "environ": {"LAKEBASE_POSTGRES_PASSWORD": "local-test-password"},
                "env_file": None,
                "workstation_registry_path": None,
                "http_transport": ok_transport,
                "postgres_connection_factory": lambda _c: _FakeConnection(170002, all_dbs),
                "java_version_resolver": lambda: ("/jdk17", 'openjdk version "17.0.14"'),
                "pyspark_version_resolver": lambda: ("3.5.5", "3.3.0"),
                "port_checker": lambda _h, _p: True,
                "process_inspector": lambda: (),
            }
        ),
    )
    receipt_file = tmp_path / "live_receipt.json"
    res_live = runner.invoke(
        doctor_cli,
        [
            "--mode",
            "live",
            "--json",
            "--mcp-url",
            "http://127.0.0.1:8765/mcp",
            "--receipt-out",
            str(receipt_file),
        ],
    )
    assert res_live.exit_code == 0, res_live.output
    live_payload = json.loads(res_live.output)
    assert live_payload["passed"] is True
    assert live_payload["receipt_passed"] is True
    assert DoctorReport.model_validate(live_payload).receipt_passed is True
    assert receipt_file.is_file()
    loaded_receipt = ParitySmokeReceipt.model_validate_json(
        receipt_file.read_text(encoding="utf-8")
    )
    assert loaded_receipt.passed is True
    assert loaded_receipt.mcp_streamable_http_verified is True
    assert loaded_receipt.databases_verified == list(cfg.managed_databases)
    assert "unity_gateway" not in {p.service_name for p in loaded_receipt.probes}

    # F1 / NEW-1: When receipt.passed is False (degraded MCP where non-strict report.passed=True),
    # doctor MUST exit non-zero, emit passed=False/strict_passed=False/receipt_passed=False in JSON,
    # and NEVER print PASS in table mode.
    bad_mcp_transport = _make_mock_live_transport(mlx_online=False, mcp_healthy=False)
    monkeypatch.setattr(
        "src.cli.doctor.run_doctor_sync",
        lambda **kwargs: run_doctor_sync(
            **{
                **kwargs,
                "platform_config": cfg,
                "environ": {"LAKEBASE_POSTGRES_PASSWORD": "local-test-password"},
                "env_file": None,
                "workstation_registry_path": None,
                "http_transport": bad_mcp_transport,
                "postgres_connection_factory": lambda _c: _FakeConnection(170002, all_dbs),
                "java_version_resolver": lambda: ("/jdk17", 'openjdk version "17.0.14"'),
                "pyspark_version_resolver": lambda: ("3.5.5", "3.3.0"),
                "port_checker": lambda _h, _p: True,
                "process_inspector": lambda: (),
            }
        ),
    )
    failed_receipt_json = tmp_path / "failed_receipt_json.json"
    res_failed_json = runner.invoke(
        doctor_cli,
        [
            "--mode",
            "live",
            "--json",
            "--mcp-url",
            "http://127.0.0.1:8765/mcp",
            "--receipt-out",
            str(failed_receipt_json),
        ],
    )
    assert res_failed_json.exit_code == 1
    failed_payload = json.loads(res_failed_json.output)
    assert failed_payload["passed"] is False
    assert failed_payload["strict_passed"] is False
    assert failed_payload["receipt_passed"] is False
    assert any("ParitySmokeReceipt" in err for err in failed_payload["errors"])
    parsed_failed_receipt = ParitySmokeReceipt.model_validate_json(
        failed_receipt_json.read_text(encoding="utf-8")
    )
    assert parsed_failed_receipt.passed is False
    assert parsed_failed_receipt.mcp_streamable_http_verified is False

    failed_receipt_table = tmp_path / "failed_receipt_table.json"
    res_failed_table = runner.invoke(
        doctor_cli,
        [
            "--mode",
            "live",
            "--mcp-url",
            "http://127.0.0.1:8765/mcp",
            "--receipt-out",
            str(failed_receipt_table),
        ],
    )
    assert res_failed_table.exit_code == 1
    assert "C7 Receipt: FAIL" in res_failed_table.output
    assert "Overall (standard): FAIL" in res_failed_table.output
    assert "Overall (standard): PASS" not in res_failed_table.output
    assert "ParitySmokeReceipt" in res_failed_table.output


def test_doctor_script_direct_execution_bootstraps_sys_path(tmp_path: Path) -> None:
    """F4: Direct script invocation via runpy without repo-root on sys.path succeeds."""
    repo_root = Path(__file__).resolve().parents[2]
    doctor_script = repo_root / "src" / "cli" / "doctor.py"
    shim_bin = tmp_path / "bin"
    shim_bin.mkdir()
    ps_shim = shim_bin / "ps"
    ps_shim.write_text("#!/bin/sh\necho COMMAND\n", encoding="utf-8")
    ps_shim.chmod(0o755)

    bootstrap_probe = (
        "import importlib.util, pathlib, runpy, sys\n"
        f"repo_root = pathlib.Path({str(repo_root)!r}).resolve()\n"
        "sys.path[:] = [\n"
        "    entry for entry in sys.path\n"
        "    if entry != '' and pathlib.Path(entry).resolve() != repo_root\n"
        "]\n"
        "for mod in [m for m in sys.modules if m == 'src' or m.startswith('src.')]:\n"
        "    sys.modules.pop(mod, None)\n"
        "assert importlib.util.find_spec('src') is None, "
        "'src must be unimportable before bootstrap'\n"
        f"sys.argv = [{str(doctor_script)!r}, '--mode', 'offline', '--json']\n"
        f"runpy.run_path({str(doctor_script)!r}, run_name='__main__')\n"
    )
    sub_env = dict(os.environ)
    sub_env["PATH"] = f"{shim_bin}:{sub_env.get('PATH', '')}"
    proc = subprocess.run(
        [sys.executable, "-c", bootstrap_probe],
        cwd=tmp_path,
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    parsed = DoctorReport.model_validate_json(proc.stdout)
    assert parsed.mode == DoctorMode.OFFLINE
    assert parsed.passed is True


# ---------------------------------------------------------------------------
# Live integration probes (skipped under `-m "not live"`)
# ---------------------------------------------------------------------------


@pytest.mark.live
async def test_live_orbstack_doctor_probes_required_spine() -> None:
    """Verify running OrbStack spine (:5434, :5050, :6007); fail hard if unreachable."""
    cfg = PlatformConfig()
    pg_res = await Postgres17Probe(cfg).probe()
    mlflow_res = await Mlflow3Probe(cfg).probe()
    phoenix_res = await PhoenixOtelProbe(cfg).probe()

    assert pg_res.status == ServiceStatus.HEALTHY, (
        f"Lakebase Postgres 17 (:5434) not healthy: {pg_res.remediation_hint}"
    )
    assert mlflow_res.status == ServiceStatus.HEALTHY, (
        f"MLflow 3 (:5050) not healthy: {mlflow_res.remediation_hint}"
    )
    assert phoenix_res.status == ServiceStatus.HEALTHY, (
        f"Phoenix OTLP (:6007) not healthy: {phoenix_res.remediation_hint}"
    )


@pytest.mark.live
async def test_live_rapid_mlx_probe_optional_graceful() -> None:
    """Verify optional Rapid-MLX (:18091) probe handles stopped or running states gracefully."""
    cfg = PlatformConfig()
    res = await RapidMlxProbe(cfg).probe()
    assert res.service_name == "rapid_mlx"
    assert res.status in {ServiceStatus.HEALTHY, ServiceStatus.UNREACHABLE}
    if res.status == ServiceStatus.UNREACHABLE:
        assert res.remediation_hint is not None
