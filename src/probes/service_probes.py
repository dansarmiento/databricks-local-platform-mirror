"""L2 non-mutating service probes implementing frozen L0 HealthProbeProtocol."""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import psycopg
from psycopg.conninfo import make_conninfo

from src.contracts.enums import ServiceStatus
from src.contracts.health import ServiceHealthProbe
from src.contracts.platform import PlatformConfig
from src.probes.models import PostgresCredentialResolution

PLACEHOLDER_POSTGRES_PASSWORD = "__SET_VIA_LOCAL_ENV_OR_KEYCHAIN__"
DEFAULT_POSTGRES_USER = "lakebase_admin"

_PASSWORD_KV_RE = re.compile(r"(?i)(password\s*=\s*)(?:'(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"|\S+)")
_URI_PASSWORD_RE = re.compile(r"(://[^:\s/@]+:)([^@\s]+)(@)")


def _redact_secret_from_error(err_text: str, secret: str | None) -> str:
    """Redact credentials and ``password=...`` fragments before surfacing error hints."""
    redacted = err_text
    if secret:
        redacted = redacted.replace(secret, "[REDACTED]")
        libpq_escaped = secret.replace("\\", "\\\\").replace("'", "\\'")
        if libpq_escaped != secret:
            redacted = redacted.replace(libpq_escaped, "[REDACTED]")
    redacted = _PASSWORD_KV_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _URI_PASSWORD_RE.sub(r"\1[REDACTED]\3", redacted)
    return redacted


def _parse_dotenv_value(raw_val: str) -> str:
    """Parse dotenv value, stripping unquoted inline ``#`` comments and preserving quoted ``#``."""
    clean_val = raw_val.strip()
    if not clean_val:
        return ""

    quote = clean_val[0]
    if quote == "'":
        close_idx = clean_val.find("'", 1)
        if close_idx != -1:
            trailing = clean_val[close_idx + 1 :].strip()
            if not trailing or trailing.startswith("#"):
                return clean_val[1:close_idx]
    elif quote == '"':
        idx = 1
        while idx < len(clean_val):
            if clean_val[idx] == '"':
                backslashes = 0
                probe_idx = idx - 1
                while probe_idx >= 1 and clean_val[probe_idx] == "\\":
                    backslashes += 1
                    probe_idx -= 1
                if backslashes % 2 == 0:
                    trailing = clean_val[idx + 1 :].strip()
                    if not trailing or trailing.startswith("#"):
                        return clean_val[1:idx]
            idx += 1

    if clean_val.startswith("#"):
        return ""
    return re.split(r"\s+#", clean_val, maxsplit=1)[0].strip()


def _parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from an optional local dotenv file without shelling out."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        clean_key = key.strip()
        clean_val = _parse_dotenv_value(raw_val)
        if clean_key:
            values[clean_key] = clean_val
    return values


def resolve_postgres_credentials(
    *,
    environ: Mapping[str, str] | None = None,
    env_file: str | Path | None = ".env.local",
) -> PostgresCredentialResolution:
    """Resolve Lakebase Postgres credentials from os.environ then optional .env.local.

    Never invokes macOS Keychain or external credential helpers. Missing or
    placeholder credentials produce a non-usable resolution with a remediation hint.
    """
    env_map = environ if environ is not None else os.environ
    dotenv_map = _parse_dotenv_file(Path(env_file)) if env_file is not None else {}

    env_user = (env_map.get("LAKEBASE_POSTGRES_USER") or "").strip()
    dotenv_user = (dotenv_map.get("LAKEBASE_POSTGRES_USER") or "").strip()
    user = env_user or dotenv_user or DEFAULT_POSTGRES_USER

    env_password = env_map.get("LAKEBASE_POSTGRES_PASSWORD")
    if env_password is not None:
        cleaned_env = env_password.strip()
        if cleaned_env == PLACEHOLDER_POSTGRES_PASSWORD:
            return PostgresCredentialResolution(
                user=user,
                password=None,
                source="placeholder",
                remediation_hint=(
                    "LAKEBASE_POSTGRES_PASSWORD is still set to the template placeholder. "
                    "Export a real local password via runtime environment or .env.local."
                ),
            )
        if cleaned_env:
            return PostgresCredentialResolution(
                user=user,
                password=cleaned_env,
                source="env",
                remediation_hint=None,
            )

    dotenv_password = dotenv_map.get("LAKEBASE_POSTGRES_PASSWORD")
    if dotenv_password is not None:
        cleaned_dotenv = dotenv_password.strip()
        if cleaned_dotenv == PLACEHOLDER_POSTGRES_PASSWORD:
            return PostgresCredentialResolution(
                user=user,
                password=None,
                source="placeholder",
                remediation_hint=(
                    "LAKEBASE_POSTGRES_PASSWORD in .env.local is still the template placeholder. "
                    "Replace it with your local Lakebase Postgres password."
                ),
            )
        if cleaned_dotenv:
            return PostgresCredentialResolution(
                user=user,
                password=cleaned_dotenv,
                source="dotenv",
                remediation_hint=None,
            )

    return PostgresCredentialResolution(
        user=user,
        password=None,
        source="missing",
        remediation_hint=(
            "LAKEBASE_POSTGRES_PASSWORD is not set. Export it in the runtime environment "
            "or populate a gitignored .env.local file."
        ),
    )


class Postgres17Probe:
    """L2 probe for Lakebase PostgreSQL 17 mirror (``postgres_17``)."""

    service_name: str = "postgres_17"

    def __init__(
        self,
        config: PlatformConfig | None = None,
        *,
        connection_factory: Callable[[str], Any] | None = None,
        environ: Mapping[str, str] | None = None,
        env_file: str | Path | None = ".env.local",
        timeout_s: float = 5.0,
    ) -> None:
        self._config = config or PlatformConfig()
        self._connection_factory: Callable[[str], Any] = (
            connection_factory if connection_factory is not None else psycopg.connect
        )
        self._environ = environ
        self._env_file = env_file
        self._timeout_s = max(1, int(timeout_s))
        self._last_verified_databases: tuple[str, ...] = ()

    @property
    def endpoint(self) -> str:
        """Loopback host:port endpoint for Lakebase Postgres 17."""
        return f"{self._config.postgres_host}:{self._config.postgres_port}"

    @property
    def last_verified_databases(self) -> tuple[str, ...]:
        """Managed databases confirmed during the most recent probe run."""
        return self._last_verified_databases

    def _probe_sync(self, creds: PostgresCredentialResolution) -> tuple[int, set[str]]:
        conninfo = make_conninfo(
            host=self._config.postgres_host,
            port=self._config.postgres_port,
            dbname="postgres",
            user=creds.user,
            password=creds.password,
            connect_timeout=self._timeout_s,
        )
        with self._connection_factory(conninfo) as conn, conn.cursor() as cur:
            cur.execute("SHOW server_version_num;")
            version_row = cur.fetchone()
            if version_row is None:
                msg = "PostgreSQL did not return server_version_num."
                raise RuntimeError(msg)
            version_num = int(version_row[0])

            cur.execute("SELECT datname FROM pg_database WHERE datistemplate = false;")
            existing_dbs = {str(row[0]) for row in cur.fetchall()}
        return version_num, existing_dbs

    async def probe(self) -> ServiceHealthProbe:
        """Execute non-mutating Postgres 17 version and managed-database probe."""
        started = time.monotonic()
        self._last_verified_databases = ()
        creds = resolve_postgres_credentials(environ=self._environ, env_file=self._env_file)
        if not creds.is_usable:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=f"credentials={creds.source}",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=creds.remediation_hint,
            )

        try:
            version_num, existing_dbs = await asyncio.to_thread(self._probe_sync, creds)
        except Exception as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            err_text = _redact_secret_from_error(str(exc), creds.password)
            lowered = err_text.lower()
            is_auth_error = (
                "password authentication failed" in lowered or "authentication failed" in lowered
            )
            status = ServiceStatus.DEGRADED if is_auth_error else ServiceStatus.UNREACHABLE
            hint = (
                "Verify LAKEBASE_POSTGRES_USER / LAKEBASE_POSTGRES_PASSWORD match the running "
                "dbx-lakebase-mirror container."
                if is_auth_error
                else (
                    f"Start the OrbStack spine with `docker compose -f docker/docker-compose.yml "
                    f"up -d` and ensure Postgres 17 is listening on {self.endpoint}. ({err_text})"
                )
            )
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=status,
                latency_ms=latency_ms,
                version_info=None,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=hint,
            )

        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        major_version = version_num // 10000
        expected_dbs = tuple(self._config.managed_databases)
        verified = tuple(db for db in expected_dbs if db in existing_dbs)
        missing = [db for db in expected_dbs if db not in existing_dbs]

        version_info = (
            f"PostgreSQL {major_version} (server_version_num={version_num}); "
            f"managed_dbs={len(verified)}/{len(expected_dbs)}"
        )

        issues: list[str] = []
        if version_num < self._config.postgres_major_version * 10000:
            issues.append(
                f"Expected PostgreSQL {self._config.postgres_major_version}+, "
                f"got major version {major_version}."
            )
        if missing:
            issues.append(
                f"Missing managed databases: {', '.join(missing)}. "
                "Run docker/initdb.d/01_init_databases.sql against dbx-lakebase-mirror."
            )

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

        self._last_verified_databases = verified
        return ServiceHealthProbe(
            service_name=self.service_name,
            endpoint=self.endpoint,
            status=ServiceStatus.HEALTHY,
            latency_ms=latency_ms,
            version_info=version_info,
            checked_at_utc=datetime.now(tz=UTC),
            remediation_hint=None,
        )


class Mlflow3Probe:
    """L2 probe for MLflow 3 server mirror (``mlflow_3``)."""

    service_name: str = "mlflow_3"

    def __init__(
        self,
        config: PlatformConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._config = config or PlatformConfig()
        self._transport = transport
        self._timeout_s = timeout_s

    @property
    def endpoint(self) -> str:
        """Loopback MLflow 3 health check URL."""
        return f"http://{self._config.mlflow_host}:{self._config.mlflow_port}/health"

    async def probe(self) -> ServiceHealthProbe:
        """Probe MLflow 3 ``/health`` endpoint without mutating server state."""
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=httpx.Timeout(self._timeout_s),
            ) as client:
                response = await client.get(self.endpoint)
        except (httpx.ConnectError, httpx.TimeoutException, OSError) as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.UNREACHABLE,
                latency_ms=latency_ms,
                version_info=None,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    "Start dbx-mlflow3-mirror via `docker compose -f docker/docker-compose.yml "
                    f"up -d` and verify {self.endpoint} returns 200 OK. ({exc})"
                ),
            )
        except httpx.HTTPError as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=None,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=f"MLflow 3 health check returned HTTP error: {exc}",
            )

        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        if response.status_code == 200:
            body = response.text.strip()
            version_info = f"mlflow_health={body[:64]}" if body else f"http={response.status_code}"
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.HEALTHY,
                latency_ms=latency_ms,
                version_info=version_info,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=None,
            )

        return ServiceHealthProbe(
            service_name=self.service_name,
            endpoint=self.endpoint,
            status=ServiceStatus.DEGRADED,
            latency_ms=latency_ms,
            version_info=f"http={response.status_code}",
            checked_at_utc=datetime.now(tz=UTC),
            remediation_hint=(
                f"MLflow 3 returned HTTP {response.status_code} at {self.endpoint}; "
                "inspect `docker logs dbx-mlflow3-mirror`."
            ),
        )


class PhoenixOtelProbe:
    """L2 probe for Arize Phoenix OTLP/HTTP trace mirror (``phoenix_otel``)."""

    service_name: str = "phoenix_otel"

    def __init__(
        self,
        config: PlatformConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._config = config or PlatformConfig()
        self._transport = transport
        self._timeout_s = timeout_s

    @property
    def endpoint(self) -> str:
        """Loopback Phoenix ``/healthz`` URL."""
        return f"http://{self._config.phoenix_host}:{self._config.phoenix_port}/healthz"

    async def probe(self) -> ServiceHealthProbe:
        """Probe Phoenix ``/healthz`` endpoint without emitting spans."""
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=httpx.Timeout(self._timeout_s),
            ) as client:
                response = await client.get(self.endpoint)
        except (httpx.ConnectError, httpx.TimeoutException, OSError) as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.UNREACHABLE,
                latency_ms=latency_ms,
                version_info=None,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    "Start dbx-phoenix-otel via `docker compose -f docker/docker-compose.yml "
                    f"up -d` (OTLP/HTTP only at {self._config.phoenix_otlp_endpoint}). ({exc})"
                ),
            )
        except httpx.HTTPError as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=None,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=f"Phoenix OTLP health check failed: {exc}",
            )

        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        if response.status_code == 200:
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.HEALTHY,
                latency_ms=latency_ms,
                version_info=f"otlp_http={self._config.phoenix_otlp_endpoint}",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=None,
            )

        return ServiceHealthProbe(
            service_name=self.service_name,
            endpoint=self.endpoint,
            status=ServiceStatus.DEGRADED,
            latency_ms=latency_ms,
            version_info=f"http={response.status_code}",
            checked_at_utc=datetime.now(tz=UTC),
            remediation_hint=(
                f"Phoenix returned HTTP {response.status_code} at {self.endpoint}; "
                "inspect `docker logs dbx-phoenix-otel`."
            ),
        )


class UnityGatewayProbe:
    """L2 probe for Local Unity Gateway FastAPI mirror (``unity_gateway``)."""

    service_name: str = "unity_gateway"

    def __init__(
        self,
        config: PlatformConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._config = config or PlatformConfig()
        self._transport = transport
        self._timeout_s = timeout_s

    @property
    def endpoint(self) -> str:
        """Loopback Unity Gateway ``/healthz`` URL."""
        return f"http://{self._config.gateway_host}:{self._config.gateway_port}/healthz"

    async def probe(self) -> ServiceHealthProbe:
        """Probe Unity Gateway ``/healthz`` endpoint without invoking model inference."""
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=httpx.Timeout(self._timeout_s),
            ) as client:
                response = await client.get(self.endpoint)
        except (httpx.ConnectError, httpx.TimeoutException, OSError) as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.UNREACHABLE,
                latency_ms=latency_ms,
                version_info=None,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    "Start the local Unity Gateway with `uv run uvicorn "
                    "src.gateway.app:create_app --factory --host 127.0.0.1 "
                    f"--port {self._config.gateway_port}`. ({exc})"
                ),
            )
        except httpx.HTTPError as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=None,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=f"Unity Gateway HTTP health check failed: {exc}",
            )

        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        if response.status_code != 200:
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=f"http={response.status_code}",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    f"Unity Gateway returned HTTP {response.status_code} at {self.endpoint}."
                ),
            )

        try:
            payload = response.json()
        except ValueError:
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info="invalid_json_payload",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    f"Unity Gateway {self.endpoint} returned HTTP 200 with a non-JSON body; "
                    "verify that the Local Unity Gateway FastAPI app is listening on "
                    f"{self._config.gateway_host}:{self._config.gateway_port}."
                ),
            )

        if not isinstance(payload, dict):
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=f"unexpected_json_type={type(payload).__name__}",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    f"Unity Gateway {self.endpoint} returned unexpected JSON payload "
                    "(expected object with status, loaded_routes, and delta_sink_healthy)."
                ),
            )

        raw_status = payload.get("status")
        gw_status = raw_status.lower() if isinstance(raw_status, str) else None
        routes = payload.get("loaded_routes")
        routes_valid = isinstance(routes, list)
        route_count = len(routes) if routes_valid else 0
        upstream_ok = payload.get("upstream_reachable")
        sink_ok = payload.get("delta_sink_healthy")
        version_info = (
            f"status={gw_status}; routes={route_count}; "
            f"upstream_reachable={upstream_ok}; delta_sink_healthy={sink_ok}"
        )

        issues: list[str] = []
        if gw_status not in {"ok", "healthy"}:
            issues.append(f"expected status in ('ok', 'healthy'), got {raw_status!r}")
        if not routes_valid:
            issues.append("missing or invalid 'loaded_routes' list")
        if sink_ok is not True:
            issues.append(f"delta_sink_healthy={sink_ok!r} (expected True)")

        if issues:
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=version_info,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    "Unity Gateway /healthz schema check failed ("
                    + "; ".join(issues)
                    + "); verify the Local Unity Gateway service, upstream model endpoint "
                    f"({self._config.upstream_mlx_base_url}), and Delta inference log sink."
                ),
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


class RapidMlxProbe:
    """L2 optional probe for upstream Rapid-MLX OpenAI endpoint (``rapid_mlx``)."""

    service_name: str = "rapid_mlx"

    def __init__(
        self,
        config: PlatformConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = 3.0,
    ) -> None:
        self._config = config or PlatformConfig()
        self._transport = transport
        self._timeout_s = timeout_s

    @property
    def endpoint(self) -> str:
        """Loopback upstream OpenAI ``/v1/models`` URL."""
        return f"{self._config.upstream_mlx_base_url}/models"

    async def probe(self) -> ServiceHealthProbe:
        """Probe upstream ``/v1/models`` without mutating or starting the model server."""
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=httpx.Timeout(self._timeout_s),
            ) as client:
                response = await client.get(self.endpoint)
        except (httpx.ConnectError, httpx.TimeoutException, OSError) as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.UNREACHABLE,
                latency_ms=latency_ms,
                version_info=None,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    f"Optional upstream local model server on {self.endpoint} is stopped. "
                    "Start it on loopback port "
                    f"{self._config.upstream_mlx_port} when local inference is needed. ({exc})"
                ),
            )
        except httpx.HTTPError as exc:
            latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=None,
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=f"Upstream model server probe HTTP error: {exc}",
            )

        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        if response.status_code != 200:
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info=f"http={response.status_code}",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    f"Upstream model server returned HTTP {response.status_code} "
                    f"at {self.endpoint}."
                ),
            )

        try:
            payload = response.json()
        except ValueError:
            payload = None

        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            return ServiceHealthProbe(
                service_name=self.service_name,
                endpoint=self.endpoint,
                status=ServiceStatus.DEGRADED,
                latency_ms=latency_ms,
                version_info="malformed_models_payload",
                checked_at_utc=datetime.now(tz=UTC),
                remediation_hint=(
                    f"Upstream {self.endpoint} returned unexpected JSON (expected 'data' list)."
                ),
            )

        data_list = payload["data"]
        model_ids = [
            str(entry.get("id"))
            for entry in data_list
            if isinstance(entry, dict) and entry.get("id")
        ]
        summary = ", ".join(model_ids[:3])
        version_info = (
            f"models={len(data_list)} ({summary})" if summary else f"models={len(data_list)}"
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


__all__ = [
    "DEFAULT_POSTGRES_USER",
    "PLACEHOLDER_POSTGRES_PASSWORD",
    "Mlflow3Probe",
    "PhoenixOtelProbe",
    "Postgres17Probe",
    "RapidMlxProbe",
    "UnityGatewayProbe",
    "resolve_postgres_credentials",
]
