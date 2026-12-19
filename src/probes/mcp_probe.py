"""Self-contained L2 lightweight MCP Streamable HTTP probe (ZERO src.harnesses imports)."""

from __future__ import annotations

import ipaddress
import json
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from src.contracts.enums import ServiceStatus
from src.contracts.health import ServiceHealthProbe
from src.contracts.platform import FORBIDDEN_PORTS
from src.probes.models import McpLightweightProbeResult

DEFAULT_MCP_PROTOCOL_VERSION = "2025-11-25"


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower().strip("[]")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _has_legacy_sse_segment(path: str) -> bool:
    return any(segment.lower() == "sse" for segment in path.split("/") if segment)


def validate_mcp_endpoint_url(url: str) -> str:
    """Validate an MCP Streamable HTTP URL for strict loopback and non-SSE hygiene."""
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
    if _has_legacy_sse_segment(parsed.path):
        msg = (
            f"Legacy HTTP+SSE endpoint path {parsed.path!r} is rejected; "
            "use Streamable HTTP (e.g. '/mcp')."
        )
        raise ValueError(msg)

    return cleaned


def _parse_jsonrpc_payload(response: httpx.Response) -> dict[str, Any] | None:
    """Parse JSON-RPC object from ``application/json`` or SSE ``data:`` lines."""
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
            return parsed if isinstance(parsed, dict) else None
        return None

    try:
        parsed = response.json()
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _build_legacy_sse_url(endpoint_url: str) -> str:
    parsed = urlparse(endpoint_url)
    return urlunparse((parsed.scheme, parsed.netloc, "/sse", "", "", ""))


class LightweightMcpStreamableHttpProbe:
    """L2 self-contained ``httpx`` probe implementing L0 ``HealthProbeProtocol``.

    Verifies MCP Streamable HTTP session lifecycle without importing ``src.harnesses``:
    1. ``POST <endpoint>`` JSON-RPC ``initialize`` (expects HTTP 200, ``mcp-session-id``,
       and negotiated protocol version).
    2. ``DELETE <endpoint>`` session teardown carrying ``mcp-session-id`` and
       ``mcp-protocol-version`` headers (expects HTTP 200/202/204).
    3. Negative legacy ``GET /sse`` rejection (expects HTTP 404 or 405).
    """

    service_name: str = "mcp_streamable_http"

    def __init__(
        self,
        endpoint: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        protocol_version: str = DEFAULT_MCP_PROTOCOL_VERSION,
        timeout_s: float = 5.0,
    ) -> None:
        self._endpoint = validate_mcp_endpoint_url(endpoint)
        if timeout_s <= 0.0:
            msg = f"timeout_s must be positive; got {timeout_s}."
            raise ValueError(msg)
        self._transport = transport
        self._protocol_version = protocol_version
        self._timeout_s = timeout_s

    @property
    def endpoint(self) -> str:
        """Validated loopback Streamable HTTP endpoint URL."""
        return self._endpoint

    async def run_check(self) -> McpLightweightProbeResult:
        """Execute lightweight Streamable HTTP handshake and return structured result."""
        started = time.monotonic()
        errors: list[str] = []
        unreachable = False

        initialize_ok = False
        session_id: str | None = None
        negotiated_protocol_version: str | None = None
        server_name: str | None = None
        server_version: str | None = None

        delete_session_ok = False
        delete_status_code: int | None = None

        legacy_sse_rejected = False
        legacy_sse_status_code: int | None = None

        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": self._protocol_version,
                "capabilities": {},
                "clientInfo": {
                    "name": "dbx-doctor-lightweight-mcp-probe",
                    "version": "1.0.0",
                },
            },
        }

        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=httpx.Timeout(self._timeout_s),
        ) as client:
            # 1. POST initialize
            try:
                init_resp = await client.post(
                    self._endpoint,
                    json=init_payload,
                    headers={
                        "accept": "application/json, text/event-stream",
                        "content-type": "application/json",
                    },
                )
            except (httpx.ConnectError, httpx.TimeoutException, OSError) as exc:
                unreachable = True
                errors.append(f"initialize connection failed: {exc}")
            except httpx.HTTPError as exc:
                errors.append(f"initialize HTTP error: {exc}")
            else:
                if init_resp.status_code != 200:
                    errors.append(
                        f"initialize returned HTTP {init_resp.status_code} (expected 200)."
                    )
                session_id = (init_resp.headers.get("mcp-session-id") or "").strip() or None
                header_version = (
                    init_resp.headers.get("mcp-protocol-version") or ""
                ).strip() or None
                parsed_body = _parse_jsonrpc_payload(init_resp)
                body_error = (
                    parsed_body.get("error")
                    if isinstance(parsed_body, dict) and parsed_body.get("error") is not None
                    else None
                )
                body_result = (
                    parsed_body.get("result")
                    if isinstance(parsed_body, dict)
                    and body_error is None
                    and isinstance(parsed_body.get("result"), dict)
                    else None
                )
                body_version = (
                    body_result.get("protocolVersion")
                    if isinstance(body_result, dict)
                    and isinstance(body_result.get("protocolVersion"), str)
                    else None
                )
                negotiated_protocol_version = header_version or body_version

                if isinstance(body_result, dict):
                    srv_info = body_result.get("serverInfo")
                    if isinstance(srv_info, dict):
                        if isinstance(srv_info.get("name"), str):
                            server_name = srv_info["name"]
                        if isinstance(srv_info.get("version"), str):
                            server_version = srv_info["version"]

                if body_error is not None:
                    errors.append(f"initialize returned JSON-RPC error: {body_error!r}.")
                elif body_result is None:
                    errors.append(
                        "initialize response body is not a valid JSON-RPC 'result' object."
                    )
                if not session_id:
                    errors.append("initialize response missing 'mcp-session-id' header.")
                if not negotiated_protocol_version:
                    errors.append("initialize response missing negotiated protocol version.")

                initialize_ok = (
                    init_resp.status_code == 200
                    and body_error is None
                    and body_result is not None
                    and bool(session_id)
                    and bool(negotiated_protocol_version)
                )

            # 2. DELETE session teardown
            if not unreachable and session_id:
                try:
                    del_resp = await client.delete(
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
                errors.append("skipped DELETE teardown because no mcp-session-id was issued.")

            # 3. Negative GET /sse check
            if not unreachable:
                sse_url = _build_legacy_sse_url(self._endpoint)
                try:
                    sse_resp = await client.get(sse_url)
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

        latency_ms = max(0.0, (time.monotonic() - started) * 1000.0)
        if unreachable:
            status = ServiceStatus.UNREACHABLE
        elif initialize_ok and delete_session_ok and legacy_sse_rejected and not errors:
            status = ServiceStatus.HEALTHY
        else:
            status = ServiceStatus.DEGRADED

        return McpLightweightProbeResult(
            endpoint=self._endpoint,
            status=status,
            initialize_ok=initialize_ok,
            session_id=session_id,
            protocol_version=negotiated_protocol_version,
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
        """Implement frozen L0 ``HealthProbeProtocol``."""
        result = await self.run_check()

        version_parts: list[str] = []
        if result.protocol_version:
            version_parts.append(f"mcp={result.protocol_version}")
        if result.server_name:
            srv = (
                f"{result.server_name}/{result.server_version}"
                if result.server_version
                else result.server_name
            )
            version_parts.append(f"server={srv}")
        version_info = "; ".join(version_parts) if version_parts else None

        remediation_hint: str | None = None
        if result.status == ServiceStatus.UNREACHABLE:
            remediation_hint = (
                f"Start a stateful MCP Streamable HTTP server at {result.endpoint} "
                "(loopback only, never legacy /sse)."
            )
        elif result.status == ServiceStatus.DEGRADED:
            detail = "; ".join(result.errors) if result.errors else "protocol mismatch"
            remediation_hint = f"Fix MCP Streamable HTTP issues: {detail}"

        return ServiceHealthProbe(
            service_name=self.service_name,
            endpoint=result.endpoint,
            status=result.status,
            latency_ms=result.latency_ms,
            version_info=version_info,
            checked_at_utc=result.checked_at_utc,
            remediation_hint=remediation_hint,
        )


__all__ = [
    "DEFAULT_MCP_PROTOCOL_VERSION",
    "LightweightMcpStreamableHttpProbe",
    "validate_mcp_endpoint_url",
]
