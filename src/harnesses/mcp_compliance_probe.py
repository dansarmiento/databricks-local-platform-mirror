"""L3 MCP Streamable HTTP compliance probe and stateful FastMCP reference harness.

Validates stateful Model Context Protocol (MCP) Streamable HTTP servers over
loopback HTTP or zero-socket in-memory ``httpx.ASGITransport``, verifying:

- Loopback-only URL hygiene (rejecting ``0.0.0.0``, external hosts,
  ``FORBIDDEN_PORTS``, and legacy ``/sse`` endpoint paths).
- Raw ``POST /mcp`` ``initialize`` handshake (``mcp-session-id`` header and
  negotiated protocol version).
- Raw ``DELETE /mcp`` session teardown carrying ``mcp-session-id`` and
  ``mcp-protocol-version`` headers.
- End-to-end ``fastmcp.Client(StreamableHttpTransport(...))`` ``list_tools``
  and ``call_tool`` invocation.
- Negative legacy ``GET /sse`` rejection (HTTP 404 or 405).
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import socket
import time
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from urllib.parse import urlparse, urlunparse

import httpx
import uvicorn
from fastmcp import Client, FastMCP
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.server.http import StarletteWithLifespan
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.contracts.enums import ServiceStatus
from src.contracts.health import ServiceHealthProbe
from src.contracts.platform import FORBIDDEN_PORTS, PlatformConfig

DEFAULT_MCP_PROTOCOL_VERSION = "2025-11-25"
_DEFAULT_EPHEMERAL_SOCKET_ATTEMPTS = 32


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower().strip("[]")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _has_legacy_sse_path(path: str) -> bool:
    segments = [seg.lower() for seg in path.split("/") if seg]
    return "sse" in segments


def validate_mcp_loopback_url(url: str) -> str:
    """Validate an MCP Streamable HTTP endpoint URL for strict loopback hygiene.

    Enforces:
    - ``http`` or ``https`` scheme with no embedded credentials or whitespace.
    - Loopback host only (``127.0.0.1``, ``::1``, ``localhost``; rejects
      ``0.0.0.0`` and all non-loopback hosts).
    - Effective port is not in L0 ``FORBIDDEN_PORTS``.
    - Path is non-empty and does not target legacy ``/sse`` endpoints.
    """
    cleaned = url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        msg = f"Invalid MCP endpoint URL (empty or contains whitespace): {url!r}"
        raise ValueError(msg)

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        msg = f"MCP endpoint URL must use http or https scheme; got {parsed.scheme!r}."
        raise ValueError(msg)

    if parsed.username is not None or parsed.password is not None:
        msg = "MCP endpoint URL must not embed credentials."
        raise ValueError(msg)

    hostname = parsed.hostname
    if not hostname:
        msg = f"MCP endpoint URL is missing a hostname: {url!r}"
        raise ValueError(msg)

    if not _is_loopback_host(hostname):
        msg = (
            f"MCP endpoint host {hostname!r} is forbidden; only loopback hosts "
            "(127.0.0.1, ::1, localhost) are permitted."
        )
        raise ValueError(msg)

    try:
        explicit_port = parsed.port
    except ValueError as exc:
        msg = f"MCP endpoint URL has an invalid port: {url!r}"
        raise ValueError(msg) from exc

    effective_port = (
        explicit_port
        if explicit_port is not None
        else (443 if parsed.scheme.lower() == "https" else 80)
    )
    if effective_port in FORBIDDEN_PORTS:
        msg = f"MCP endpoint port {effective_port} is in FORBIDDEN_PORTS {sorted(FORBIDDEN_PORTS)}."
        raise ValueError(msg)

    if not parsed.path or parsed.path == "/":
        msg = f"MCP endpoint URL must include a concrete path (e.g. '/mcp'); got {url!r}."
        raise ValueError(msg)

    if _has_legacy_sse_path(parsed.path):
        msg = (
            f"Legacy HTTP+SSE endpoint path {parsed.path!r} is rejected; "
            "use Streamable HTTP (e.g. '/mcp')."
        )
        raise ValueError(msg)

    return cleaned


class McpComplianceReport(BaseModel):
    """Immutable compliance report emitted by ``McpStreamableHttpComplianceProbe``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    endpoint: str = Field(min_length=1)
    compliant: bool
    status: ServiceStatus
    initialize_ok: bool
    session_id: str | None = None
    protocol_version: str | None = None
    tools_discovered: tuple[str, ...] = ()
    tool_call_ok: bool = False
    tool_call_name: str | None = None
    tool_call_output: str | None = None
    delete_session_ok: bool = False
    delete_status_code: int | None = None
    legacy_sse_rejected: bool = False
    legacy_sse_status_code: int | None = None
    server_name: str | None = None
    server_version: str | None = None
    latency_ms: float = Field(ge=0.0)
    checked_at_utc: datetime
    errors: tuple[str, ...] = ()

    @field_validator("checked_at_utc")
    @classmethod
    def _validate_utc_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            msg = "checked_at_utc must be timezone-aware UTC."
            raise ValueError(msg)
        return value

    @property
    def is_healthy(self) -> bool:
        """Return True when all Streamable HTTP compliance checks passed."""
        return self.compliant and self.status == ServiceStatus.HEALTHY


def create_reference_mcp_server(name: str = "dbx-local-mcp-reference") -> FastMCP:
    """Create a stateful FastMCP reference server for local compliance probing."""
    server = FastMCP(name)

    @server.tool()
    def ping(message: str = "pong") -> dict[str, str]:
        """Echo a message to verify stateful Streamable HTTP tool invocation."""
        return {
            "status": "ok",
            "reply": message,
            "transport": "streamable-http",
        }

    @server.tool()
    def describe_mirror_topology() -> dict[str, object]:
        """Return canonical loopback mirror service endpoints without secrets."""
        cfg = PlatformConfig()
        return {
            "env": cfg.env.value,
            "gateway_base_url": cfg.gateway_base_url,
            "mlflow_tracking_uri": cfg.mlflow_tracking_uri,
            "phoenix_otlp_endpoint": cfg.phoenix_otlp_endpoint,
            "postgres_port": cfg.postgres_port,
        }

    return server


def create_streamable_http_asgi_app(
    server: FastMCP | None = None,
    *,
    path: str = "/mcp",
    json_response: bool = False,
) -> StarletteWithLifespan:
    """Build a stateful Streamable HTTP ASGI app (``stateless_http=False``)."""
    if not path.startswith("/") or path == "/":
        msg = f"MCP Streamable HTTP path must start with '/' and be non-root; got {path!r}."
        raise ValueError(msg)
    if _has_legacy_sse_path(path):
        msg = f"Legacy '/sse' path is forbidden for Streamable HTTP app; got {path!r}."
        raise ValueError(msg)

    mcp_server = server if server is not None else create_reference_mcp_server()
    return mcp_server.http_app(
        path=path,
        transport="streamable-http",
        stateless_http=False,
        json_response=json_response,
    )


class _NoSignalUvicornServer(uvicorn.Server):
    """Uvicorn server subclass that avoids installing global OS signal handlers."""

    def install_signal_handlers(self) -> None:
        return


def _bind_ephemeral_loopback_socket(host: str) -> tuple[socket.socket, int]:
    if not _is_loopback_host(host):
        msg = f"Ephemeral MCP server host must be loopback; got {host!r}."
        raise ValueError(msg)

    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    rejected_sockets: list[socket.socket] = []
    try:
        for _ in range(_DEFAULT_EPHEMERAL_SOCKET_ATTEMPTS):
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, 0))
            port = int(sock.getsockname()[1])
            if port in FORBIDDEN_PORTS:
                rejected_sockets.append(sock)
                continue
            sock.listen(32)
            return sock, port
    finally:
        for stale in rejected_sockets:
            stale.close()

    msg = "Unable to allocate an ephemeral loopback port outside FORBIDDEN_PORTS."
    raise RuntimeError(msg)


@contextlib.asynccontextmanager
async def run_ephemeral_mcp_server(
    *,
    server: FastMCP | None = None,
    host: str = "127.0.0.1",
    path: str = "/mcp",
    startup_timeout_s: float = 10.0,
) -> AsyncIterator[str]:
    """Run a stateful Streamable HTTP FastMCP server on an ephemeral loopback port.

    Binds ``127.0.0.1:0`` (retrying if the OS ever selects a port in
    ``FORBIDDEN_PORTS``), serves the ASGI app via uvicorn with full lifespan
    support, yields the validated ``http://<host>:<port><path>`` URL, and
    performs deterministic shutdown on exit.
    """
    asgi_app = create_streamable_http_asgi_app(server=server, path=path)
    sock, port = _bind_ephemeral_loopback_socket(host)

    host_netloc = f"[{host}]" if ":" in host and not host.startswith("[") else host
    endpoint_url = validate_mcp_loopback_url(f"http://{host_netloc}:{port}{path}")

    config = uvicorn.Config(
        app=asgi_app,
        host=host,
        port=port,
        log_level="error",
        lifespan="on",
        access_log=False,
    )
    uvicorn_server = _NoSignalUvicornServer(config)
    serve_task: asyncio.Task[None] = asyncio.create_task(uvicorn_server.serve(sockets=[sock]))

    deadline = time.monotonic() + startup_timeout_s
    try:
        while not uvicorn_server.started:
            if serve_task.done():
                exc = serve_task.exception()
                if exc is not None:
                    raise RuntimeError(f"Ephemeral MCP server failed to start: {exc}") from exc
                raise RuntimeError("Ephemeral MCP server exited before becoming ready.")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Ephemeral MCP server did not start within {startup_timeout_s:.1f}s."
                )
            await asyncio.sleep(0.02)
        yield endpoint_url
    finally:
        uvicorn_server.should_exit = True
        try:
            await asyncio.wait_for(serve_task, timeout=startup_timeout_s)
        except TimeoutError:
            uvicorn_server.force_exit = True
            serve_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await serve_task
        finally:
            sock.close()


def _parse_jsonrpc_response(response: httpx.Response) -> dict[str, Any] | None:
    """Parse a JSON-RPC payload from either ``application/json`` or SSE ``data:`` lines."""
    content_type = response.headers.get("content-type", "").lower()
    raw_text = response.text.strip()
    if not raw_text:
        return None

    if "text/event-stream" in content_type:
        data_lines: list[str] = []
        for line in raw_text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    data_lines.append(payload)
            elif not line.strip() and data_lines:
                candidate = "\n".join(data_lines)
                data_lines.clear()
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    return parsed
        if data_lines:
            try:
                parsed = json.loads("\n".join(data_lines))
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, dict):
                return parsed
        return None

    try:
        parsed = response.json()
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _build_legacy_sse_url(endpoint_url: str) -> str:
    parsed = urlparse(endpoint_url)
    return urlunparse((parsed.scheme, parsed.netloc, "/sse", "", "", ""))


def _extract_tool_output(call_result: Any) -> str:
    data = getattr(call_result, "data", None)
    if data is not None:
        if isinstance(data, str):
            return data
        try:
            return json.dumps(data, sort_keys=True)
        except TypeError:
            return str(data)

    structured = getattr(call_result, "structured_content", None)
    if structured is not None:
        return json.dumps(structured, sort_keys=True)

    content = getattr(call_result, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
        if parts:
            return "\n".join(parts)

    return str(call_result)


class McpStreamableHttpComplianceProbe:
    """L3 compliance probe implementing L0 ``HealthProbeProtocol`` for MCP Streamable HTTP."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8765/mcp",
        *,
        service_name: str = "mcp_streamable_http",
        asgi_app: Any | None = None,
        tool_name: str = "ping",
        tool_arguments: Mapping[str, object] | None = None,
        protocol_version: str = DEFAULT_MCP_PROTOCOL_VERSION,
        timeout_s: float = 10.0,
        manage_asgi_lifespan: bool = True,
    ) -> None:
        self._endpoint = validate_mcp_loopback_url(endpoint)
        if not service_name.strip():
            msg = "service_name must be a non-empty string."
            raise ValueError(msg)
        if timeout_s <= 0.0:
            msg = f"timeout_s must be positive; got {timeout_s}."
            raise ValueError(msg)

        self._service_name = service_name
        self._asgi_app = asgi_app
        self._tool_name = tool_name
        self._tool_arguments: dict[str, object] = (
            dict(tool_arguments) if tool_arguments is not None else {"message": "compliance-check"}
        )
        self._protocol_version = protocol_version
        self._timeout_s = timeout_s
        self._manage_asgi_lifespan = manage_asgi_lifespan

    @property
    def endpoint(self) -> str:
        """Validated loopback Streamable HTTP endpoint URL."""
        return self._endpoint

    @property
    def service_name(self) -> str:
        """Logical service name emitted in C5 ``ServiceHealthProbe``."""
        return self._service_name

    def _build_asgi_httpx_factory(self, asgi_app: Any) -> Any:
        timeout_s = self._timeout_s

        def _factory(**kwargs: Any) -> httpx.AsyncClient:
            kwargs.setdefault("timeout", httpx.Timeout(timeout_s, read=None))
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=asgi_app),
                **kwargs,
            )

        return _factory

    async def run_compliance_check(self) -> McpComplianceReport:
        """Execute full Streamable HTTP compliance suite and return an immutable report."""
        started_monotonic = time.monotonic()
        errors: list[str] = []
        unreachable = False

        initialize_ok = False
        session_id: str | None = None
        negotiated_protocol_version: str | None = None
        server_name: str | None = None
        server_version: str | None = None

        delete_session_ok = False
        delete_status_code: int | None = None

        tools_discovered: tuple[str, ...] = ()
        tool_call_ok = False
        tool_call_name: str | None = None
        tool_call_output: str | None = None

        legacy_sse_rejected = False
        legacy_sse_status_code: int | None = None

        async with contextlib.AsyncExitStack() as stack:
            if self._asgi_app is not None and self._manage_asgi_lifespan:
                router = getattr(self._asgi_app, "router", None)
                lifespan_context = getattr(router, "lifespan_context", None)
                if callable(lifespan_context):
                    lifespan_cm = cast(
                        contextlib.AbstractAsyncContextManager[Any],
                        lifespan_context(self._asgi_app),
                    )
                    await stack.enter_async_context(lifespan_cm)

            if self._asgi_app is not None:
                raw_client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=self._asgi_app),
                        timeout=httpx.Timeout(self._timeout_s),
                    )
                )
            else:
                raw_client = await stack.enter_async_context(
                    httpx.AsyncClient(timeout=httpx.Timeout(self._timeout_s))
                )

            # 1. Raw POST /mcp initialize (verify mcp-session-id + protocol version)
            init_payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": self._protocol_version,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "dbx-local-mcp-compliance-probe",
                        "version": "0.1.0",
                    },
                },
            }
            try:
                init_resp = await raw_client.post(
                    self._endpoint,
                    json=init_payload,
                    headers={
                        "accept": "application/json, text/event-stream",
                        "content-type": "application/json",
                    },
                )
            except (httpx.ConnectError, httpx.ConnectTimeout, OSError) as exc:
                unreachable = True
                errors.append(f"initialize connection failed: {exc}")
            except httpx.HTTPError as exc:
                errors.append(f"initialize HTTP error: {exc}")
            else:
                if init_resp.status_code != 200:
                    errors.append(
                        f"initialize returned HTTP {init_resp.status_code} (expected 200)."
                    )
                session_id = init_resp.headers.get("mcp-session-id")
                header_protocol_version = init_resp.headers.get("mcp-protocol-version")
                parsed_body = _parse_jsonrpc_response(init_resp)
                body_result = (
                    parsed_body.get("result")
                    if isinstance(parsed_body, dict) and isinstance(parsed_body.get("result"), dict)
                    else None
                )
                body_protocol_version = (
                    body_result.get("protocolVersion")
                    if isinstance(body_result, dict)
                    and isinstance(body_result.get("protocolVersion"), str)
                    else None
                )
                negotiated_protocol_version = header_protocol_version or body_protocol_version

                if isinstance(body_result, dict):
                    server_info = body_result.get("serverInfo")
                    if isinstance(server_info, dict):
                        raw_name = server_info.get("name")
                        raw_version = server_info.get("version")
                        if isinstance(raw_name, str):
                            server_name = raw_name
                        if isinstance(raw_version, str):
                            server_version = raw_version

                if not session_id:
                    errors.append("initialize response missing 'mcp-session-id' header.")
                if not negotiated_protocol_version:
                    errors.append(
                        "initialize response missing protocol version "
                        "(neither 'mcp-protocol-version' header nor result.protocolVersion)."
                    )

                initialize_ok = (
                    init_resp.status_code == 200
                    and bool(session_id)
                    and bool(negotiated_protocol_version)
                )

                # Send standard initialized notification before raw DELETE teardown.
                if initialize_ok and session_id and negotiated_protocol_version:
                    with contextlib.suppress(httpx.HTTPError):
                        await raw_client.post(
                            self._endpoint,
                            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                            headers={
                                "accept": "application/json, text/event-stream",
                                "content-type": "application/json",
                                "mcp-session-id": session_id,
                                "mcp-protocol-version": negotiated_protocol_version,
                            },
                        )

            # 2. Raw DELETE /mcp session teardown
            if not unreachable and session_id:
                try:
                    del_resp = await raw_client.delete(
                        self._endpoint,
                        headers={
                            "mcp-session-id": session_id,
                            "mcp-protocol-version": (
                                negotiated_protocol_version or self._protocol_version
                            ),
                        },
                    )
                except httpx.HTTPError as exc:
                    errors.append(f"DELETE session teardown error: {exc}")
                else:
                    delete_status_code = del_resp.status_code
                    delete_session_ok = del_resp.status_code in {200, 202, 204}
                    if not delete_session_ok:
                        errors.append(
                            f"DELETE session teardown returned HTTP {del_resp.status_code} "
                            "(expected 200/202/204)."
                        )
            elif not unreachable:
                errors.append("skipped DELETE session teardown because no session id was issued.")

            # 3. FastMCP Client(StreamableHttpTransport(...)) list_tools + call_tool
            if not unreachable:
                try:
                    if self._asgi_app is not None:
                        transport = StreamableHttpTransport(
                            url=self._endpoint,
                            httpx_client_factory=cast(
                                Any, self._build_asgi_httpx_factory(self._asgi_app)
                            ),
                        )
                    else:
                        transport = StreamableHttpTransport(url=self._endpoint)

                    async with Client(
                        transport,
                        timeout=self._timeout_s,
                        mode="legacy",
                    ) as client:
                        tools = await client.list_tools()
                        tools_discovered = tuple(sorted(tool.name for tool in tools))

                        if client.initialize_result is not None:
                            init_res = client.initialize_result
                            if negotiated_protocol_version is None:
                                negotiated_protocol_version = init_res.protocol_version
                            if server_name is None:
                                server_name = init_res.server_info.name
                            if server_version is None:
                                server_version = init_res.server_info.version

                        if not tools_discovered:
                            errors.append("FastMCP Client list_tools returned zero tools.")
                        elif self._tool_name not in tools_discovered:
                            errors.append(
                                f"Target tool {self._tool_name!r} not found in "
                                f"{list(tools_discovered)}."
                            )
                        else:
                            tool_call_name = self._tool_name
                            call_result = await client.call_tool(
                                self._tool_name,
                                self._tool_arguments,
                            )
                            tool_call_output = _extract_tool_output(call_result)
                            tool_call_ok = not bool(getattr(call_result, "is_error", False))
                            if not tool_call_ok:
                                errors.append(
                                    f"Tool call {self._tool_name!r} returned an MCP tool error."
                                )
                except Exception as exc:
                    errors.append(f"FastMCP Client StreamableHttpTransport check failed: {exc}")

            # 4. Negative legacy GET /sse rejection (404 / 405)
            if not unreachable:
                sse_url = _build_legacy_sse_url(self._endpoint)
                try:
                    sse_resp = await raw_client.get(sse_url)
                except httpx.HTTPError as exc:
                    errors.append(f"GET /sse negative check failed: {exc}")
                else:
                    legacy_sse_status_code = sse_resp.status_code
                    legacy_sse_rejected = sse_resp.status_code in {404, 405}
                    if not legacy_sse_rejected:
                        errors.append(
                            f"Legacy GET /sse returned HTTP {sse_resp.status_code} "
                            "(expected 404 or 405)."
                        )

        latency_ms = max(0.0, (time.monotonic() - started_monotonic) * 1000.0)
        compliant = (
            not unreachable
            and initialize_ok
            and delete_session_ok
            and bool(tools_discovered)
            and tool_call_ok
            and legacy_sse_rejected
            and not errors
        )

        if unreachable:
            status = ServiceStatus.UNREACHABLE
        elif compliant:
            status = ServiceStatus.HEALTHY
        else:
            status = ServiceStatus.DEGRADED

        return McpComplianceReport(
            endpoint=self._endpoint,
            compliant=compliant,
            status=status,
            initialize_ok=initialize_ok,
            session_id=session_id,
            protocol_version=negotiated_protocol_version,
            tools_discovered=tools_discovered,
            tool_call_ok=tool_call_ok,
            tool_call_name=tool_call_name,
            tool_call_output=tool_call_output,
            delete_session_ok=delete_session_ok,
            delete_status_code=delete_status_code,
            legacy_sse_rejected=legacy_sse_rejected,
            legacy_sse_status_code=legacy_sse_status_code,
            server_name=server_name,
            server_version=server_version,
            latency_ms=latency_ms,
            checked_at_utc=datetime.now(tz=UTC),
            errors=tuple(errors),
        )

    async def probe(self) -> ServiceHealthProbe:
        """Implement L0 ``HealthProbeProtocol`` returning a frozen C5 health probe."""
        report = await self.run_compliance_check()

        version_parts: list[str] = []
        if report.protocol_version:
            version_parts.append(f"mcp={report.protocol_version}")
        if report.server_name:
            srv = (
                f"{report.server_name}/{report.server_version}"
                if report.server_version
                else report.server_name
            )
            version_parts.append(f"server={srv}")
        version_info = "; ".join(version_parts) if version_parts else None

        remediation_hint: str | None = None
        if report.status == ServiceStatus.UNREACHABLE:
            remediation_hint = (
                f"Start a stateful MCP Streamable HTTP server on {report.endpoint} "
                "(loopback only, never legacy /sse)."
            )
        elif report.status == ServiceStatus.DEGRADED:
            detail = "; ".join(report.errors) if report.errors else "compliance check failed"
            remediation_hint = f"Fix MCP Streamable HTTP compliance failures: {detail}"

        return ServiceHealthProbe(
            service_name=self._service_name,
            endpoint=report.endpoint,
            status=report.status,
            latency_ms=report.latency_ms,
            version_info=version_info,
            checked_at_utc=report.checked_at_utc,
            remediation_hint=remediation_hint,
        )


__all__ = [
    "McpComplianceReport",
    "McpStreamableHttpComplianceProbe",
    "create_reference_mcp_server",
    "create_streamable_http_asgi_app",
    "run_ephemeral_mcp_server",
    "validate_mcp_loopback_url",
]
