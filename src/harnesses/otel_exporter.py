"""Loopback-only Arize Phoenix OTLP/HTTP protobuf span exporter and MLflow 3 trace bridge."""

from __future__ import annotations

import gzip
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

import httpx
import mlflow.tracing
from opentelemetry.context import Context
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from opentelemetry.proto.common.v1 import common_pb2
from opentelemetry.proto.resource.v1 import resource_pb2
from opentelemetry.proto.trace.v1 import trace_pb2
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import SpanKind, StatusCode
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.contracts.platform import FORBIDDEN_PORTS, PlatformConfig

__all__ = [
    "InvalidOtlpEndpointError",
    "PhoenixExportMetrics",
    "PhoenixOtlpHttpSpanExporter",
    "phoenix_mlflow_trace_bridge",
    "serialize_spans_to_otlp_request",
    "validate_phoenix_otlp_endpoint",
]

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_PHOENIX_PROJECT_NAME: str = "databricks-local-platform-mirror"
_OPENINFERENCE_PROJECT_ATTR: str = "openinference.project.name"

# Explicit +1 SpanKind mapping: OTel Python enum (INTERNAL=0..CONSUMER=4) -> OTLP proto (1..5).
_SPAN_KIND_MAP: dict[SpanKind, Any] = {
    SpanKind.INTERNAL: trace_pb2.Span.SPAN_KIND_INTERNAL,
    SpanKind.SERVER: trace_pb2.Span.SPAN_KIND_SERVER,
    SpanKind.CLIENT: trace_pb2.Span.SPAN_KIND_CLIENT,
    SpanKind.PRODUCER: trace_pb2.Span.SPAN_KIND_PRODUCER,
    SpanKind.CONSUMER: trace_pb2.Span.SPAN_KIND_CONSUMER,
}

_STATUS_CODE_MAP: dict[StatusCode, Any] = {
    StatusCode.UNSET: trace_pb2.Status.STATUS_CODE_UNSET,
    StatusCode.OK: trace_pb2.Status.STATUS_CODE_OK,
    StatusCode.ERROR: trace_pb2.Status.STATUS_CODE_ERROR,
}


class InvalidOtlpEndpointError(ValueError):
    """Raised when an OTLP endpoint violates loopback HTTP(S) or forbidden-port guardrails."""


def validate_phoenix_otlp_endpoint(endpoint: str) -> str:
    """Validate that an Arize Phoenix OTLP endpoint uses loopback-only HTTP(S) on an allowed port.

    Rejects gRPC schemes (e.g. ``grpc://``), wildcard/external hosts (e.g. ``0.0.0.0``),
    and all ``FORBIDDEN_PORTS`` (including ``:4317`` and ``:6006``).
    """
    cleaned = endpoint.strip()
    if not cleaned:
        msg = "OTLP endpoint must be a non-empty HTTP(S) loopback URL."
        raise InvalidOtlpEndpointError(msg)

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        msg = (
            f"OTLP endpoint scheme {parsed.scheme!r} is forbidden; only HTTP(S) is permitted "
            f"(gRPC schemes such as 'grpc://' are disallowed): {cleaned!r}"
        )
        raise InvalidOtlpEndpointError(msg)

    if parsed.username is not None or parsed.password is not None:
        msg = f"OTLP endpoint must not embed credentials: {cleaned!r}"
        raise InvalidOtlpEndpointError(msg)

    hostname = (parsed.hostname or "").lower()
    if hostname not in _LOOPBACK_HOSTS:
        msg = (
            f"OTLP endpoint host {parsed.hostname!r} is forbidden; only loopback hosts "
            f"{sorted(_LOOPBACK_HOSTS)} are permitted (0.0.0.0 and external hosts are blocked)."
        )
        raise InvalidOtlpEndpointError(msg)

    try:
        explicit_port = parsed.port
    except ValueError as exc:
        msg = f"OTLP endpoint contains an invalid port: {cleaned!r}"
        raise InvalidOtlpEndpointError(msg) from exc

    effective_port = (
        explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    )
    if effective_port in FORBIDDEN_PORTS:
        msg = (
            f"OTLP endpoint port {effective_port} is in FORBIDDEN_PORTS "
            f"{sorted(FORBIDDEN_PORTS)}: {cleaned!r}"
        )
        raise InvalidOtlpEndpointError(msg)

    if not parsed.path or not parsed.path.startswith("/"):
        msg = f"OTLP endpoint must include an explicit path such as '/v1/traces': {cleaned!r}"
        raise InvalidOtlpEndpointError(msg)

    return cleaned


class PhoenixExportMetrics(BaseModel):
    """Frozen telemetry snapshot for ``PhoenixOtlpHttpSpanExporter``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    export_calls: int = Field(default=0, ge=0)
    successful_exports: int = Field(default=0, ge=0)
    failed_exports: int = Field(default=0, ge=0)
    spans_attempted: int = Field(default=0, ge=0)
    spans_exported: int = Field(default=0, ge=0)
    spans_dropped: int = Field(default=0, ge=0)
    last_status_code: int | None = None
    last_error: str | None = None
    last_export_at_utc: datetime | None = None

    @field_validator("last_export_at_utc")
    @classmethod
    def _validate_utc_datetime(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            msg = "last_export_at_utc must be timezone-aware UTC."
            raise ValueError(msg)
        return value

    @property
    def has_failures(self) -> bool:
        """Whether any export batch has failed."""
        return self.failed_exports > 0


def _encode_any_value(value: object) -> common_pb2.AnyValue:
    """Encode a Python value into OTLP ``AnyValue`` (checking ``bool`` before ``int``)."""
    if value is None:
        return common_pb2.AnyValue()
    if isinstance(value, bool):
        return common_pb2.AnyValue(bool_value=value)
    if isinstance(value, int):
        return common_pb2.AnyValue(int_value=value)
    if isinstance(value, float):
        return common_pb2.AnyValue(double_value=value)
    if isinstance(value, str):
        return common_pb2.AnyValue(string_value=value)
    if isinstance(value, (bytes, bytearray)):
        return common_pb2.AnyValue(bytes_value=bytes(value))
    if isinstance(value, Sequence):
        return common_pb2.AnyValue(
            array_value=common_pb2.ArrayValue(values=[_encode_any_value(item) for item in value])
        )
    if isinstance(value, Mapping):
        return common_pb2.AnyValue(
            kvlist_value=common_pb2.KeyValueList(
                values=[
                    common_pb2.KeyValue(key=str(k), value=_encode_any_value(v))
                    for k, v in value.items()
                ]
            )
        )
    return common_pb2.AnyValue(string_value=str(value))


def _encode_attributes(attributes: Mapping[str, Any] | None) -> list[common_pb2.KeyValue]:
    if not attributes:
        return []
    encoded: list[common_pb2.KeyValue] = []
    for key, value in attributes.items():
        if value is None:
            continue
        encoded.append(common_pb2.KeyValue(key=str(key), value=_encode_any_value(value)))
    return encoded


def _encode_span(span: ReadableSpan) -> trace_pb2.Span:
    ctx = span.context
    if ctx is None:
        msg = f"ReadableSpan {span.name!r} has no SpanContext."
        raise ValueError(msg)

    trace_id_bytes = int(ctx.trace_id).to_bytes(16, byteorder="big")
    span_id_bytes = int(ctx.span_id).to_bytes(8, byteorder="big")
    parent_span_id_bytes = (
        int(span.parent.span_id).to_bytes(8, byteorder="big")
        if span.parent is not None and int(span.parent.span_id) != 0
        else b""
    )
    trace_state_str = ctx.trace_state.to_header() if ctx.trace_state else ""
    kind_proto = _SPAN_KIND_MAP.get(span.kind, trace_pb2.Span.SPAN_KIND_UNSPECIFIED)

    status_code_proto = _STATUS_CODE_MAP.get(
        span.status.status_code if span.status is not None else StatusCode.UNSET,
        trace_pb2.Status.STATUS_CODE_UNSET,
    )
    status_message = (span.status.description or "") if span.status is not None else ""

    events_proto = [
        trace_pb2.Span.Event(
            time_unix_nano=int(event.timestamp),
            name=event.name,
            attributes=_encode_attributes(event.attributes),
            dropped_attributes_count=int(getattr(event, "dropped_attributes", 0) or 0),
        )
        for event in (span.events or ())
    ]

    links_proto = [
        trace_pb2.Span.Link(
            trace_id=int(link.context.trace_id).to_bytes(16, byteorder="big"),
            span_id=int(link.context.span_id).to_bytes(8, byteorder="big"),
            trace_state=link.context.trace_state.to_header() if link.context.trace_state else "",
            attributes=_encode_attributes(link.attributes),
            dropped_attributes_count=int(getattr(link, "dropped_attributes", 0) or 0),
            flags=int(link.context.trace_flags),
        )
        for link in (span.links or ())
    ]

    return trace_pb2.Span(
        trace_id=trace_id_bytes,
        span_id=span_id_bytes,
        trace_state=trace_state_str,
        parent_span_id=parent_span_id_bytes,
        flags=int(ctx.trace_flags),
        name=span.name,
        kind=kind_proto,
        start_time_unix_nano=int(span.start_time or 0),
        end_time_unix_nano=int(span.end_time or 0),
        attributes=_encode_attributes(span.attributes),
        dropped_attributes_count=int(span.dropped_attributes or 0),
        events=events_proto,
        dropped_events_count=int(span.dropped_events or 0),
        links=links_proto,
        dropped_links_count=int(span.dropped_links or 0),
        status=trace_pb2.Status(code=status_code_proto, message=status_message),
    )


def _resolve_resource_attributes(
    resource: Resource | None,
    *,
    project_name: str | None,
    override_project_name: bool = False,
) -> dict[str, Any]:
    attrs: dict[str, Any] = dict(resource.attributes) if resource is not None else {}
    existing = attrs.get(_OPENINFERENCE_PROJECT_ATTR)
    has_existing = existing is not None and (
        not isinstance(existing, str) or bool(existing.strip())
    )
    if override_project_name:
        if project_name is not None:
            attrs[_OPENINFERENCE_PROJECT_ATTR] = project_name
        elif not has_existing:
            attrs[_OPENINFERENCE_PROJECT_ATTR] = _DEFAULT_PHOENIX_PROJECT_NAME
    elif not has_existing:
        attrs[_OPENINFERENCE_PROJECT_ATTR] = (
            project_name if project_name is not None else _DEFAULT_PHOENIX_PROJECT_NAME
        )
    return attrs


def _resource_group_key(
    resource: Resource | None,
    project_name: str | None,
    *,
    override_project_name: bool = False,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    schema_url = resource.schema_url if resource is not None else ""
    attrs = _resolve_resource_attributes(
        resource,
        project_name=project_name,
        override_project_name=override_project_name,
    )
    canonical = tuple(sorted((str(k), repr(v)) for k, v in attrs.items()))
    return (schema_url or "", canonical)


def _scope_group_key(
    scope: InstrumentationScope | None,
) -> tuple[str, str, str]:
    if scope is None:
        return ("", "", "")
    return (scope.name or "", scope.version or "", scope.schema_url or "")


def serialize_spans_to_otlp_request(
    spans: Sequence[ReadableSpan],
    *,
    project_name: str | None = None,
    override_project_name: bool = False,
) -> trace_service_pb2.ExportTraceServiceRequest:
    """Serialize OpenTelemetry ``ReadableSpan`` objects into an OTLP ``ExportTraceServiceRequest``.

    Ensures 16-byte ``trace_id``, 8-byte ``span_id`` / ``parent_span_id``, explicit ``+1``
    ``SpanKind`` enum mapping, ``bool``-before-``int`` ``AnyValue`` encoding, ``ArrayValue``,
    events, links, and the ``openinference.project.name`` resource attribute (preserving caller-set
    project names unless ``override_project_name=True``).
    """
    if project_name is not None and not project_name.strip():
        msg = "project_name must be a non-empty string when provided."
        raise ValueError(msg)

    grouped_resources: dict[
        tuple[str, tuple[tuple[str, str], ...]],
        tuple[
            dict[str, Any],
            str,
            dict[tuple[str, str, str], tuple[InstrumentationScope | None, list[trace_pb2.Span]]],
        ],
    ] = {}

    for span in spans:
        resource = span.resource
        res_key = _resource_group_key(
            resource,
            project_name,
            override_project_name=override_project_name,
        )
        if res_key not in grouped_resources:
            attrs = _resolve_resource_attributes(
                resource,
                project_name=project_name,
                override_project_name=override_project_name,
            )
            grouped_resources[res_key] = (
                attrs,
                (resource.schema_url or "") if resource is not None else "",
                {},
            )

        _res_attrs, _res_schema, scopes_map = grouped_resources[res_key]
        scope = span.instrumentation_scope
        sc_key = _scope_group_key(scope)
        if sc_key not in scopes_map:
            scopes_map[sc_key] = (scope, [])
        scopes_map[sc_key][1].append(_encode_span(span))

    resource_spans_list: list[trace_pb2.ResourceSpans] = []
    for res_attrs, res_schema_url, scopes_map in grouped_resources.values():
        scope_spans_list: list[trace_pb2.ScopeSpans] = []
        for scope, encoded_spans in scopes_map.values():
            scope_proto = common_pb2.InstrumentationScope(
                name=(scope.name or "") if scope is not None else "",
                version=(scope.version or "") if scope is not None else "",
                attributes=_encode_attributes(
                    getattr(scope, "attributes", None) if scope is not None else None
                ),
            )
            scope_spans_list.append(
                trace_pb2.ScopeSpans(
                    scope=scope_proto,
                    spans=encoded_spans,
                    schema_url=(scope.schema_url or "") if scope is not None else "",
                )
            )

        resource_spans_list.append(
            trace_pb2.ResourceSpans(
                resource=resource_pb2.Resource(attributes=_encode_attributes(res_attrs)),
                scope_spans=scope_spans_list,
                schema_url=res_schema_url,
            )
        )

    return trace_service_pb2.ExportTraceServiceRequest(resource_spans=resource_spans_list)


class PhoenixOtlpHttpSpanExporter(SpanExporter):
    """Fail-open OTLP/HTTP protobuf ``SpanExporter`` targeting loopback Arize Phoenix."""

    def __init__(
        self,
        endpoint: str | None = None,
        *,
        project_name: str | None = _DEFAULT_PHOENIX_PROJECT_NAME,
        override_project_name: bool = False,
        timeout_sec: float = 5.0,
        compress_gzip: bool = False,
        headers: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        raw_endpoint = endpoint if endpoint is not None else PlatformConfig().phoenix_otlp_endpoint
        self._endpoint = validate_phoenix_otlp_endpoint(raw_endpoint)
        if project_name is not None and not project_name.strip():
            msg = "project_name must be a non-empty string when provided."
            raise ValueError(msg)
        self._project_name = project_name
        self._override_project_name = override_project_name
        self._compress_gzip = compress_gzip
        self._timeout_sec = timeout_sec
        self._headers = dict(headers) if headers else {}

        self._lock = threading.Lock()
        self._shutdown = False
        self._export_calls = 0
        self._successful_exports = 0
        self._failed_exports = 0
        self._spans_attempted = 0
        self._spans_exported = 0
        self._spans_dropped = 0
        self._last_status_code: int | None = None
        self._last_error: str | None = None
        self._last_export_at_utc: datetime | None = None

        self._client = httpx.Client(timeout=timeout_sec, transport=transport)

    @property
    def endpoint(self) -> str:
        """Validated loopback OTLP/HTTP endpoint URL."""
        return self._endpoint

    @property
    def project_name(self) -> str:
        """Configured Phoenix OpenInference project name."""
        return self._project_name or _DEFAULT_PHOENIX_PROJECT_NAME

    @property
    def compress_gzip(self) -> bool:
        """Whether outgoing protobuf payloads are gzip-compressed."""
        return self._compress_gzip

    @property
    def metrics(self) -> PhoenixExportMetrics:
        """Return a thread-safe immutable ``PhoenixExportMetrics`` snapshot."""
        with self._lock:
            return PhoenixExportMetrics(
                export_calls=self._export_calls,
                successful_exports=self._successful_exports,
                failed_exports=self._failed_exports,
                spans_attempted=self._spans_attempted,
                spans_exported=self._spans_exported,
                spans_dropped=self._spans_dropped,
                last_status_code=self._last_status_code,
                last_error=self._last_error,
                last_export_at_utc=self._last_export_at_utc,
            )

    def _record_success(self, span_count: int, status_code: int) -> None:
        now_utc = datetime.now(tz=UTC)
        with self._lock:
            self._export_calls += 1
            self._successful_exports += 1
            self._spans_attempted += span_count
            self._spans_exported += span_count
            self._last_status_code = status_code
            self._last_error = None
            self._last_export_at_utc = now_utc

    def _record_failure(
        self,
        span_count: int,
        *,
        status_code: int | None,
        error_message: str,
    ) -> None:
        now_utc = datetime.now(tz=UTC)
        with self._lock:
            self._export_calls += 1
            self._failed_exports += 1
            self._spans_attempted += span_count
            self._spans_dropped += span_count
            self._last_status_code = status_code
            self._last_error = error_message
            self._last_export_at_utc = now_utc

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Export spans to Phoenix OTLP/HTTP; strictly fail-open on any HTTP/transport error."""
        if not spans:
            return SpanExportResult.SUCCESS

        span_count = len(spans)
        with self._lock:
            if self._shutdown:
                self._export_calls += 1
                self._failed_exports += 1
                self._spans_attempted += span_count
                self._spans_dropped += span_count
                self._last_status_code = None
                self._last_error = "Exporter is shut down."
                self._last_export_at_utc = datetime.now(tz=UTC)
                return SpanExportResult.FAILURE

        try:
            request_proto = serialize_spans_to_otlp_request(
                spans,
                project_name=self._project_name,
                override_project_name=self._override_project_name,
            )
            payload_bytes = request_proto.SerializeToString()

            req_headers = dict(self._headers)
            req_headers["Content-Type"] = "application/x-protobuf"
            if self._compress_gzip:
                payload_bytes = gzip.compress(payload_bytes)
                req_headers["Content-Encoding"] = "gzip"

            response = self._client.post(
                self._endpoint,
                content=payload_bytes,
                headers=req_headers,
            )
        except Exception as exc:
            self._record_failure(
                span_count,
                status_code=None,
                error_message=f"{type(exc).__name__}: {exc}",
            )
            return SpanExportResult.FAILURE

        if 200 <= response.status_code < 300:
            self._record_success(span_count, response.status_code)
            return SpanExportResult.SUCCESS

        self._record_failure(
            span_count,
            status_code=response.status_code,
            error_message=f"HTTP {response.status_code}",
        )
        return SpanExportResult.FAILURE

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Synchronous exporter flushes inline; returns True unless already shut down."""
        _ = timeout_millis
        with self._lock:
            return not self._shutdown

    def shutdown(self) -> None:
        """Close the underlying ``httpx.Client`` and mark exporter shut down."""
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
        with suppress(Exception):
            self._client.close()


class _MultiplexingSpanProcessor(SpanProcessor):
    """Single OTel ``SpanProcessor`` installed once per bridged MLflow ``TracerProvider``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._delegates: list[SpanProcessor] = []

    def add_delegate(self, processor: SpanProcessor) -> None:
        with self._lock:
            self._delegates.append(processor)

    def remove_delegate(self, processor: SpanProcessor) -> None:
        with self._lock:
            self._delegates = [item for item in self._delegates if item is not processor]

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        with self._lock:
            delegates = tuple(self._delegates)
        for delegate in delegates:
            with suppress(Exception):
                delegate.on_start(span, parent_context=parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        with self._lock:
            delegates = tuple(self._delegates)
        for delegate in delegates:
            with suppress(Exception):
                delegate.on_end(span)

    def shutdown(self) -> None:
        with self._lock:
            delegates = tuple(self._delegates)
            self._delegates.clear()
        for delegate in delegates:
            with suppress(Exception):
                delegate.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        with self._lock:
            delegates = tuple(self._delegates)
        all_ok = True
        for delegate in delegates:
            try:
                if not delegate.force_flush(timeout_millis):
                    all_ok = False
            except Exception:
                all_ok = False
        return all_ok


_BRIDGE_LOCK = threading.Lock()
_PROVIDER_MULTIPLEXERS: WeakKeyDictionary[TracerProvider, _MultiplexingSpanProcessor] = (
    WeakKeyDictionary()
)


def _get_or_install_multiplexer(provider: TracerProvider) -> _MultiplexingSpanProcessor:
    with _BRIDGE_LOCK:
        multiplexer = _PROVIDER_MULTIPLEXERS.get(provider)
        if multiplexer is None:
            multiplexer = _MultiplexingSpanProcessor()
            provider.add_span_processor(multiplexer)
            _PROVIDER_MULTIPLEXERS[provider] = multiplexer
        return multiplexer


@contextmanager
def phoenix_mlflow_trace_bridge(
    exporter: PhoenixOtlpHttpSpanExporter | None = None,
    *,
    endpoint: str | None = None,
    project_name: str | None = _DEFAULT_PHOENIX_PROJECT_NAME,
    override_project_name: bool = False,
    timeout_sec: float = 5.0,
    compress_gzip: bool = False,
    headers: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    shutdown_exporter_on_exit: bool | None = None,
) -> Iterator[PhoenixOtlpHttpSpanExporter]:
    """Attach a ``PhoenixOtlpHttpSpanExporter`` to MLflow's bridged ``TracerProvider``.

    Uses a single ``WeakKeyDictionary``-tracked multiplexing ``SpanProcessor`` per provider,
    flushes and detaches cleanly on exit, and never mutates the global OTel tracer provider.
    """
    owns_exporter = exporter is None
    active_exporter = (
        PhoenixOtlpHttpSpanExporter(
            endpoint=endpoint,
            project_name=project_name,
            override_project_name=override_project_name,
            timeout_sec=timeout_sec,
            compress_gzip=compress_gzip,
            headers=headers,
            transport=transport,
        )
        if exporter is None
        else exporter
    )
    should_shutdown = (
        owns_exporter if shutdown_exporter_on_exit is None else shutdown_exporter_on_exit
    )

    bridged_provider = mlflow.tracing.get_bridged_tracer_provider()
    if not isinstance(bridged_provider, TracerProvider):
        if should_shutdown:
            active_exporter.shutdown()
        msg = (
            "mlflow.tracing.get_bridged_tracer_provider() did not return an SDK TracerProvider "
            f"(got {type(bridged_provider).__name__}); ensure MLflow tracing is enabled."
        )
        raise RuntimeError(msg)

    multiplexer = _get_or_install_multiplexer(bridged_provider)
    delegate = SimpleSpanProcessor(active_exporter)
    multiplexer.add_delegate(delegate)
    try:
        yield active_exporter
    finally:
        with suppress(Exception):
            delegate.force_flush()
        with suppress(Exception):
            active_exporter.force_flush()
        multiplexer.remove_delegate(delegate)
        if should_shutdown:
            with suppress(Exception):
                active_exporter.shutdown()
