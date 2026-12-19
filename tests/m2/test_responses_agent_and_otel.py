"""Offline and live tests for Phoenix OTLP/HTTP exporter and ResponsesAgent smoke harness."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import os
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
import mlflow
import mlflow.tracking.fluent as mlflow_fluent
import pytest
from mlflow.tracking import MlflowClient
from mlflow.types.responses import ResponsesAgentStreamEvent
from opentelemetry import trace as otel_trace
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from opentelemetry.proto.trace.v1 import trace_pb2
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Link, SpanContext, SpanKind, Status, StatusCode, TraceFlags
from pydantic import ValidationError

from src.contracts.platform import FORBIDDEN_PORTS, PlatformConfig
from src.harnesses import otel_exporter, responses_agent_smoke
from src.harnesses.otel_exporter import (
    InvalidOtlpEndpointError,
    PhoenixExportMetrics,
    PhoenixOtlpHttpSpanExporter,
    phoenix_mlflow_trace_bridge,
    serialize_spans_to_otlp_request,
    validate_phoenix_otlp_endpoint,
)
from src.harnesses.responses_agent_smoke import (
    CompletionBackend,
    DeterministicOfflineBackend,
    PlatformSmokeResponsesAgent,
    ResponsesAgentSmokeReceipt,
    UnityGatewayHttpBackend,
    run_responses_agent_smoke,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _InMemoryCollector(SpanExporter):
    """Test helper SpanExporter capturing finished OTel ReadableSpan instances."""

    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def _make_sample_spans(
    *,
    resource_attrs: dict[str, Any] | None = None,
) -> list[ReadableSpan]:
    """Produce a parent+child ReadableSpan pair with rich attributes, events, links, and status."""
    collector = _InMemoryCollector()
    resource = Resource.create(resource_attrs or {"service.name": "m2-unit-test"})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(SimpleSpanProcessor(collector))
    tracer = provider.get_tracer("m2.otel.test", "1.2.3")

    linked_ctx = SpanContext(
        trace_id=0x0123456789ABCDEF0123456789ABCDEF,
        span_id=0x1122334455667788,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )

    with tracer.start_as_current_span(
        "root-server-span",
        kind=SpanKind.SERVER,
        attributes={
            "flag_true": True,
            "flag_false": False,
            "int_zero": 0,
            "int_one": 1,
            "int_answer": 42,
            "ratio": 0.75,
            "label": "phoenix",
            "bool_seq": [True, False],
            "int_seq": [1, 2, 3],
            "str_seq": ["alpha", "beta"],
        },
        links=[Link(linked_ctx, attributes={"link_bool": True, "link_rank": 7})],
    ) as root_span:
        root_span.add_event(
            "checkpoint.reached",
            attributes={"event_flag": True, "event_step": 2, "event_note": "ok"},
        )
        root_span.set_status(Status(StatusCode.OK))

        with tracer.start_as_current_span(
            "child-client-span",
            kind=SpanKind.CLIENT,
            attributes={"nested": True},
        ) as child_span:
            child_span.set_status(Status(StatusCode.ERROR, "upstream timeout"))

    provider.shutdown()
    return collector.spans


def _decode_otlp_payload(request: httpx.Request) -> trace_service_pb2.ExportTraceServiceRequest:
    raw = request.content
    if request.headers.get("content-encoding", "").lower() == "gzip":
        raw = gzip.decompress(raw)
    decoded = trace_service_pb2.ExportTraceServiceRequest()
    decoded.ParseFromString(raw)
    return decoded


def _assert_no_repo_root_mlflow_artifacts() -> None:
    for name in ("mlruns", "mlflow.db", "mlartifacts", "lakehouse"):
        assert not (REPO_ROOT / name).exists(), f"Unexpected repo-root artifact found: {name}"


def _create_scoped_experiment(
    *,
    tracking_uri: str,
    experiment_name: str,
    tmp_path: Path,
) -> str:
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        return existing.experiment_id
    return client.create_experiment(
        name=experiment_name,
        artifact_location=(tmp_path / "mlartifacts").as_uri(),
    )


def _select_scoped_experiment(
    *,
    tracking_uri: str,
    experiment_name: str,
    tmp_path: Path,
) -> str:
    exp_id = _create_scoped_experiment(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        tmp_path=tmp_path,
    )
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


# ---------------------------------------------------------------------------
# Locked Export Surface Tests
# ---------------------------------------------------------------------------


def test_locked_public_exports() -> None:
    assert set(otel_exporter.__all__) == {
        "InvalidOtlpEndpointError",
        "PhoenixExportMetrics",
        "PhoenixOtlpHttpSpanExporter",
        "phoenix_mlflow_trace_bridge",
        "serialize_spans_to_otlp_request",
        "validate_phoenix_otlp_endpoint",
    }
    assert set(responses_agent_smoke.__all__) == {
        "CompletionBackend",
        "DeterministicOfflineBackend",
        "PlatformSmokeResponsesAgent",
        "ResponsesAgentSmokeReceipt",
        "UnityGatewayHttpBackend",
        "run_responses_agent_smoke",
    }


# ---------------------------------------------------------------------------
# Endpoint Validation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_endpoint",
    [
        "http://127.0.0.1:6007/v1/traces",
        "http://localhost:6007/v1/traces",
        "http://[::1]:6007/v1/traces",
        "https://127.0.0.1:6007/v1/traces",
        "  http://127.0.0.1:6007/v1/traces  ",
    ],
)
def test_validate_phoenix_otlp_endpoint_accepts_loopback_http(valid_endpoint: str) -> None:
    validated = validate_phoenix_otlp_endpoint(valid_endpoint)
    assert validated == valid_endpoint.strip()


@pytest.mark.parametrize(
    "invalid_endpoint",
    [
        "",
        "   ",
        "grpc://127.0.0.1:4317",
        "grpc://127.0.0.1:6007/v1/traces",
        "grpcs://localhost:6007/v1/traces",
        "http://127.0.0.1:4317/v1/traces",
        "http://127.0.0.1:6006/v1/traces",
        "http://0.0.0.0:6007/v1/traces",
        "http://phoenix.example.com:6007/v1/traces",
        "https://10.0.0.5:6007/v1/traces",
        "http://user:pass@127.0.0.1:6007/v1/traces",
        "http://127.0.0.1:6007",
        "http://127.0.0.1:99999/v1/traces",
    ],
)
def test_validate_phoenix_otlp_endpoint_rejects_disallowed(invalid_endpoint: str) -> None:
    with pytest.raises(InvalidOtlpEndpointError):
        validate_phoenix_otlp_endpoint(invalid_endpoint)


def test_validate_phoenix_otlp_endpoint_rejects_every_forbidden_port() -> None:
    for port in FORBIDDEN_PORTS:
        with pytest.raises(InvalidOtlpEndpointError):
            validate_phoenix_otlp_endpoint(f"http://127.0.0.1:{port}/v1/traces")


# ---------------------------------------------------------------------------
# OTLP Protobuf Wire Serialization Tests
# ---------------------------------------------------------------------------


def test_serialize_spans_to_otlp_request_wire_roundtrip_all_fields() -> None:
    spans = _make_sample_spans()
    request_proto = serialize_spans_to_otlp_request(spans, project_name="m2-wire-test")
    wire_bytes = request_proto.SerializeToString()

    decoded = trace_service_pb2.ExportTraceServiceRequest.FromString(wire_bytes)
    assert len(decoded.resource_spans) == 1
    res_spans = decoded.resource_spans[0]

    res_attr_map = {kv.key: kv.value for kv in res_spans.resource.attributes}
    assert res_attr_map["openinference.project.name"].string_value == "m2-wire-test"
    assert res_attr_map["service.name"].string_value == "m2-unit-test"

    assert len(res_spans.scope_spans) == 1
    scope_spans = res_spans.scope_spans[0]
    assert scope_spans.scope.name == "m2.otel.test"
    assert scope_spans.scope.version == "1.2.3"
    assert len(scope_spans.spans) == 2

    spans_by_name = {sp.name: sp for sp in scope_spans.spans}
    root_pb = spans_by_name["root-server-span"]
    child_pb = spans_by_name["child-client-span"]

    # 16B trace_id, 8B span_id, 0B/8B parent_span_id
    assert len(root_pb.trace_id) == 16
    assert len(root_pb.span_id) == 8
    assert root_pb.parent_span_id == b""
    assert len(child_pb.trace_id) == 16
    assert len(child_pb.span_id) == 8
    assert child_pb.trace_id == root_pb.trace_id
    assert child_pb.parent_span_id == root_pb.span_id

    # Explicit +1 SpanKind mapping and StatusCode mapping
    assert root_pb.kind == trace_pb2.Span.SPAN_KIND_SERVER
    assert root_pb.kind == 2
    assert root_pb.status.code == trace_pb2.Status.STATUS_CODE_OK
    assert child_pb.kind == trace_pb2.Span.SPAN_KIND_CLIENT
    assert child_pb.kind == 3
    assert child_pb.status.code == trace_pb2.Status.STATUS_CODE_ERROR
    assert child_pb.status.message == "upstream timeout"

    # bool checked strictly BEFORE int in AnyValue, plus ArrayValue
    attrs = {kv.key: kv.value for kv in root_pb.attributes}
    assert attrs["flag_true"].WhichOneof("value") == "bool_value"
    assert attrs["flag_true"].bool_value is True
    assert attrs["flag_false"].WhichOneof("value") == "bool_value"
    assert attrs["flag_false"].bool_value is False
    assert attrs["int_zero"].WhichOneof("value") == "int_value"
    assert attrs["int_zero"].int_value == 0
    assert attrs["int_one"].WhichOneof("value") == "int_value"
    assert attrs["int_one"].int_value == 1
    assert attrs["int_answer"].WhichOneof("value") == "int_value"
    assert attrs["int_answer"].int_value == 42
    assert attrs["ratio"].WhichOneof("value") == "double_value"
    assert attrs["ratio"].double_value == pytest.approx(0.75)
    assert attrs["label"].WhichOneof("value") == "string_value"
    assert attrs["label"].string_value == "phoenix"

    assert attrs["bool_seq"].WhichOneof("value") == "array_value"
    assert [
        (val.WhichOneof("value"), val.bool_value) for val in attrs["bool_seq"].array_value.values
    ] == [("bool_value", True), ("bool_value", False)]
    assert [
        (val.WhichOneof("value"), val.int_value) for val in attrs["int_seq"].array_value.values
    ] == [("int_value", 1), ("int_value", 2), ("int_value", 3)]
    assert [val.string_value for val in attrs["str_seq"].array_value.values] == ["alpha", "beta"]

    # Events
    assert len(root_pb.events) == 1
    event_pb = root_pb.events[0]
    assert event_pb.name == "checkpoint.reached"
    assert event_pb.time_unix_nano > 0
    ev_attrs = {kv.key: kv.value for kv in event_pb.attributes}
    assert ev_attrs["event_flag"].WhichOneof("value") == "bool_value"
    assert ev_attrs["event_flag"].bool_value is True
    assert ev_attrs["event_step"].WhichOneof("value") == "int_value"
    assert ev_attrs["event_step"].int_value == 2

    # Links
    assert len(root_pb.links) == 1
    link_pb = root_pb.links[0]
    assert link_pb.trace_id == bytes.fromhex("0123456789abcdef0123456789abcdef")
    assert link_pb.span_id == bytes.fromhex("1122334455667788")
    link_attrs = {kv.key: kv.value for kv in link_pb.attributes}
    assert link_attrs["link_bool"].WhichOneof("value") == "bool_value"
    assert link_attrs["link_bool"].bool_value is True
    assert link_attrs["link_rank"].int_value == 7


def test_serialize_spans_all_five_span_kinds_plus_one_mapping() -> None:
    collector = _InMemoryCollector()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(collector))
    tracer = provider.get_tracer("m2.spankind")

    expected = [
        (SpanKind.INTERNAL, 1),
        (SpanKind.SERVER, 2),
        (SpanKind.CLIENT, 3),
        (SpanKind.PRODUCER, 4),
        (SpanKind.CONSUMER, 5),
    ]
    for kind, _proto_val in expected:
        with tracer.start_as_current_span(f"span-{kind.name}", kind=kind):
            pass
    provider.shutdown()

    decoded = trace_service_pb2.ExportTraceServiceRequest.FromString(
        serialize_spans_to_otlp_request(collector.spans).SerializeToString()
    )
    proto_spans = {sp.name: sp.kind for sp in decoded.resource_spans[0].scope_spans[0].spans}
    for kind, expected_proto_val in expected:
        assert proto_spans[f"span-{kind.name}"] == expected_proto_val


def test_serialize_spans_preserves_caller_openinference_project_name_by_default() -> None:
    caller_spans = _make_sample_spans(
        resource_attrs={
            "service.name": "caller-service",
            "openinference.project.name": "caller-owned-project",
        }
    )
    unlabeled_spans = _make_sample_spans(resource_attrs={"service.name": "unlabeled-service"})

    # Default behavior (override_project_name=False) preserves caller attribute.
    preserved_proto = serialize_spans_to_otlp_request(
        caller_spans,
        project_name="fallback-project",
    )
    preserved_attrs = {
        kv.key: kv.value.string_value
        for kv in preserved_proto.resource_spans[0].resource.attributes
    }
    assert preserved_attrs["openinference.project.name"] == "caller-owned-project"

    # Explicit override_project_name=True replaces caller attribute.
    overridden_proto = serialize_spans_to_otlp_request(
        caller_spans,
        project_name="forced-project",
        override_project_name=True,
    )
    overridden_attrs = {
        kv.key: kv.value.string_value
        for kv in overridden_proto.resource_spans[0].resource.attributes
    }
    assert overridden_attrs["openinference.project.name"] == "forced-project"

    # Mixed batch groups caller-labeled spans separately and applies default to unlabeled spans.
    mixed_proto = serialize_spans_to_otlp_request(
        [*caller_spans, *unlabeled_spans],
        project_name=None,
    )
    project_by_service: dict[str, str] = {}
    for res_sp in mixed_proto.resource_spans:
        res_map = {kv.key: kv.value.string_value for kv in res_sp.resource.attributes}
        project_by_service[res_map["service.name"]] = res_map["openinference.project.name"]
    assert project_by_service == {
        "caller-service": "caller-owned-project",
        "unlabeled-service": "databricks-local-platform-mirror",
    }

    # Exporter also preserves caller openinference.project.name by default.
    captured_reqs: list[httpx.Request] = []
    exporter = PhoenixOtlpHttpSpanExporter(
        endpoint="http://127.0.0.1:6007/v1/traces",
        project_name="exporter-default-project",
        transport=httpx.MockTransport(
            lambda req: (captured_reqs.append(req), httpx.Response(200))[1]
        ),
    )
    try:
        assert exporter.export(caller_spans) == SpanExportResult.SUCCESS
    finally:
        exporter.shutdown()

    decoded = _decode_otlp_payload(captured_reqs[0])
    exported_attrs = {
        kv.key: kv.value.string_value for kv in decoded.resource_spans[0].resource.attributes
    }
    assert exported_attrs["openinference.project.name"] == "caller-owned-project"


# ---------------------------------------------------------------------------
# PhoenixOtlpHttpSpanExporter Tests (Gzip, Fail-Open, Metrics, Thread Safety)
# ---------------------------------------------------------------------------


def test_exporter_gzip_and_protobuf_headers() -> None:
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, content=b"")

    spans = _make_sample_spans()
    exporter = PhoenixOtlpHttpSpanExporter(
        endpoint="http://127.0.0.1:6007/v1/traces",
        project_name="gzip-project",
        compress_gzip=True,
        transport=httpx.MockTransport(handler),
    )
    try:
        assert exporter.export([]) == SpanExportResult.SUCCESS
        assert len(captured_requests) == 0

        result = exporter.export(spans)
        assert result == SpanExportResult.SUCCESS
        assert len(captured_requests) == 1
        req = captured_requests[0]
        assert req.headers["content-type"] == "application/x-protobuf"
        assert req.headers["content-encoding"] == "gzip"
        # Raw wire body starts with gzip magic header bytes 1f 8b
        assert req.content[:2] == b"\x1f\x8b"

        decoded = _decode_otlp_payload(req)
        res_attrs = {
            kv.key: kv.value.string_value for kv in decoded.resource_spans[0].resource.attributes
        }
        assert res_attrs["openinference.project.name"] == "gzip-project"
        assert len(decoded.resource_spans[0].scope_spans[0].spans) == 2

        metrics = exporter.metrics
        assert metrics.export_calls == 1
        assert metrics.successful_exports == 1
        assert metrics.failed_exports == 0
        assert metrics.spans_attempted == 2
        assert metrics.spans_exported == 2
        assert metrics.spans_dropped == 0
        assert metrics.last_status_code == 200
        assert metrics.last_error is None
        assert metrics.last_export_at_utc is not None
        assert metrics.last_export_at_utc.utcoffset() == timedelta(0)
        assert metrics.has_failures is False
    finally:
        exporter.shutdown()


def test_exporter_fail_open_on_http_and_transport_errors() -> None:
    spans = _make_sample_spans()

    http_err_exporter = PhoenixOtlpHttpSpanExporter(
        endpoint="http://127.0.0.1:6007/v1/traces",
        transport=httpx.MockTransport(lambda _req: httpx.Response(503, text="unavailable")),
    )
    try:
        res = http_err_exporter.export(spans)
        assert res == SpanExportResult.FAILURE
        metrics = http_err_exporter.metrics
        assert metrics.export_calls == 1
        assert metrics.failed_exports == 1
        assert metrics.spans_dropped == 2
        assert metrics.spans_exported == 0
        assert metrics.last_status_code == 503
        assert metrics.last_error == "HTTP 503"
        assert metrics.has_failures is True
    finally:
        http_err_exporter.shutdown()

    def raise_connect_error(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    net_err_exporter = PhoenixOtlpHttpSpanExporter(
        endpoint="http://127.0.0.1:6007/v1/traces",
        transport=httpx.MockTransport(raise_connect_error),
    )
    try:
        res = net_err_exporter.export(spans)
        assert res == SpanExportResult.FAILURE
        metrics = net_err_exporter.metrics
        assert metrics.export_calls == 1
        assert metrics.failed_exports == 1
        assert metrics.spans_dropped == 2
        assert metrics.last_status_code is None
        assert metrics.last_error is not None
        assert "ConnectError" in metrics.last_error
    finally:
        net_err_exporter.shutdown()
        # Exporting after shutdown fails open cleanly.
        assert net_err_exporter.export(spans) == SpanExportResult.FAILURE


def test_exporter_thread_safe_metrics_and_model_contracts() -> None:
    spans = _make_sample_spans()
    exporter = PhoenixOtlpHttpSpanExporter(
        endpoint="http://127.0.0.1:6007/v1/traces",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
    )
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _i: exporter.export(spans), range(12)))
        assert all(r == SpanExportResult.SUCCESS for r in results)
        snap = exporter.metrics
        assert snap.export_calls == 12
        assert snap.successful_exports == 12
        assert snap.spans_exported == 24
        # Round-trip under extra="forbid", frozen=True
        rebuilt = PhoenixExportMetrics.model_validate(snap.model_dump())
        assert rebuilt == snap
    finally:
        exporter.shutdown()

    with pytest.raises(ValidationError):
        PhoenixExportMetrics(
            last_export_at_utc=datetime(2026, 1, 1, 12, 0, 0)
        )  # naive UTC rejected

    with pytest.raises(ValidationError):
        PhoenixExportMetrics(
            last_export_at_utc=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=2)))
        )

    with pytest.raises(ValidationError):
        PhoenixExportMetrics.model_validate({"unknown_extra_field": 1})


# ---------------------------------------------------------------------------
# Backend Protocol & UnityGatewayHttpBackend Tests
# ---------------------------------------------------------------------------


def test_completion_backends_and_unity_gateway_http_backend() -> None:
    offline = DeterministicOfflineBackend(model_alias="edge-router-local")
    assert isinstance(offline, CompletionBackend)
    text = offline.complete(messages=[{"role": "user", "content": "ping"}])
    assert "edge-router-local" in text
    assert "ping" in text
    assert offline.call_count == 1

    captured: list[httpx.Request] = []

    def gateway_handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test-1",
                "object": "chat.completion",
                "model": "edge-router-local",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Gateway reply OK"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
            },
        )

    with UnityGatewayHttpBackend(
        gateway_base_url="http://127.0.0.1:4000/v1/",
        model_alias="edge-router-local",
        requester="m2-test-suite",
        request_tags={"suite": "m2", "env": "offline"},
        transport=httpx.MockTransport(gateway_handler),
    ) as gw_backend:
        assert isinstance(gw_backend, CompletionBackend)
        assert gw_backend.completions_url == "http://127.0.0.1:4000/v1/chat/completions"
        reply = gw_backend.complete(
            messages=[{"role": "user", "content": "Check gateway route"}],
            max_tokens=128,
            temperature=0.0,
        )

    assert reply == "Gateway reply OK"
    assert len(captured) == 1
    req = captured[0]
    assert str(req.url) == "http://127.0.0.1:4000/v1/chat/completions"
    assert req.headers["x-databricks-requester"] == "m2-test-suite"
    assert json.loads(req.headers["x-request-tags"]) == {"env": "offline", "suite": "m2"}
    sent_body = json.loads(req.content.decode("utf-8"))
    assert sent_body["model"] == "edge-router-local"
    assert sent_body["stream"] is False
    assert sent_body["messages"] == [{"role": "user", "content": "Check gateway route"}]

    with (
        UnityGatewayHttpBackend(
            gateway_base_url="http://127.0.0.1:4000/v1",
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"choices": []})),
        ) as bad_backend,
        pytest.raises(ValueError, match="choices"),
    ):
        bad_backend.complete(messages=[{"role": "user", "content": "x"}])


@pytest.mark.parametrize("status_code", [400, 401, 429, 500, 503])
def test_unity_gateway_http_backend_propagates_http_4xx_and_5xx_errors(status_code: int) -> None:
    with (
        UnityGatewayHttpBackend(
            gateway_base_url="http://127.0.0.1:4000/v1",
            transport=httpx.MockTransport(
                lambda _r, code=status_code: httpx.Response(code, json={"error": "failed"})
            ),
        ) as backend,
        pytest.raises(httpx.HTTPStatusError) as exc_info,
    ):
        backend.complete(messages=[{"role": "user", "content": "trigger error"}])

    assert exc_info.value.response.status_code == status_code


# ---------------------------------------------------------------------------
# Bridged MLflow 3 + PlatformSmokeResponsesAgent End-to-End Offline Tests
# ---------------------------------------------------------------------------


def test_phoenix_mlflow_trace_bridge_detach_and_global_otel_isolation(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'bridge_test.db'}"
    prior_tracking = mlflow.get_tracking_uri()
    prior_registry = mlflow.get_registry_uri()
    prior_exp_id = mlflow_fluent._active_experiment_id
    prior_global_provider = otel_trace.get_tracer_provider()

    received_batches: list[trace_service_pb2.ExportTraceServiceRequest] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received_batches.append(_decode_otlp_payload(request))
        return httpx.Response(200)

    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        _select_scoped_experiment(
            tracking_uri=tracking_uri,
            experiment_name="bridge-detach-test",
            tmp_path=tmp_path,
        )

        @mlflow.trace(name="bridge_probe_op")
        def traced_op(x: int) -> int:
            return x + 1

        # Re-entering the bridge on the same provider must reuse the single multiplexer
        with phoenix_mlflow_trace_bridge(
            endpoint="http://127.0.0.1:6007/v1/traces",
            project_name="detach-proj",
            transport=httpx.MockTransport(handler),
        ) as exp1:
            assert traced_op(1) == 2
        assert exp1.metrics.spans_exported == 1

        batches_after_exit = len(received_batches)
        # Span emitted AFTER exiting the context manager must NOT reach detached exporter
        assert traced_op(2) == 3
        assert len(received_batches) == batches_after_exit
        assert exp1.metrics.spans_exported == 1

        # Global OTel tracer provider must remain untouched
        assert otel_trace.get_tracer_provider() is prior_global_provider
    finally:
        mlflow.flush_trace_async_logging()
        mlflow.set_tracking_uri(prior_tracking)
        mlflow.set_registry_uri(prior_registry)
        mlflow_fluent._active_experiment_id = prior_exp_id

    _assert_no_repo_root_mlflow_artifacts()


def test_phoenix_mlflow_trace_bridge_nested_and_concurrent_contexts(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'bridge_nested_concurrent.db'}"
    env_keys = (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_REGISTRY_URI",
        "MLFLOW_EXPERIMENT_ID",
        "MLFLOW_EXPERIMENT_NAME",
    )
    prior_tracking = mlflow.get_tracking_uri()
    prior_registry = mlflow.get_registry_uri()
    prior_exp_id = mlflow_fluent._active_experiment_id
    prior_env = {key: os.environ.get(key) for key in env_keys}

    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        _select_scoped_experiment(
            tracking_uri=tracking_uri,
            experiment_name="bridge-nested-concurrent",
            tmp_path=tmp_path,
        )

        @mlflow.trace(name="nested_bridge_probe")
        def traced_add(val: int) -> int:
            return val + 1

        # 1. Nested contexts: both receive inner span; only outer receives span after inner exits.
        with phoenix_mlflow_trace_bridge(
            endpoint="http://127.0.0.1:6007/v1/traces",
            project_name="outer-proj",
            transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
        ) as outer_exp:
            with phoenix_mlflow_trace_bridge(
                endpoint="http://127.0.0.1:6007/v1/traces",
                project_name="inner-proj",
                transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
            ) as inner_exp:
                assert traced_add(1) == 2
            inner_after_exit = inner_exp.metrics.spans_exported
            assert inner_after_exit == 1
            assert outer_exp.metrics.spans_exported == 1

            assert traced_add(2) == 3
            assert inner_exp.metrics.spans_exported == inner_after_exit
            assert outer_exp.metrics.spans_exported == 2

        # After outer exits, neither exporter receives subsequent spans.
        assert traced_add(3) == 4
        assert outer_exp.metrics.spans_exported == 2

        # 2. Concurrent contexts across worker threads overlap safely and detach cleanly.
        barrier = threading.Barrier(2)

        def _worker(worker_idx: int) -> PhoenixExportMetrics:
            with phoenix_mlflow_trace_bridge(
                endpoint="http://127.0.0.1:6007/v1/traces",
                project_name=f"concurrent-proj-{worker_idx}",
                transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
            ) as exp:
                barrier.wait(timeout=5.0)
                assert traced_add(worker_idx) == worker_idx + 1
                barrier.wait(timeout=5.0)
            return exp.metrics

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_worker, 0)
            f1 = pool.submit(_worker, 1)
            m0 = f0.result(timeout=10.0)
            m1 = f1.result(timeout=10.0)

        assert m0.spans_exported >= 1
        assert m1.spans_exported >= 1
        assert m0.failed_exports == 0
        assert m1.failed_exports == 0
    finally:
        mlflow.flush_trace_async_logging()
        mlflow.set_tracking_uri(prior_tracking)
        mlflow.set_registry_uri(prior_registry)
        mlflow_fluent._active_experiment_id = prior_exp_id
        for key, val in prior_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    _assert_no_repo_root_mlflow_artifacts()


def test_run_responses_agent_smoke_offline_e2e_and_uri_restoration(tmp_path: Path) -> None:
    scoped_uri = f"sqlite:///{tmp_path / 'smoke_mlflow.db'}"
    prior_tracking = mlflow.get_tracking_uri()
    prior_registry = mlflow.get_registry_uri()
    prior_global_provider = otel_trace.get_tracer_provider()

    decoded_requests: list[trace_service_pb2.ExportTraceServiceRequest] = []

    def phoenix_mock(request: httpx.Request) -> httpx.Response:
        assert request.headers["content-type"] == "application/x-protobuf"
        decoded_requests.append(_decode_otlp_payload(request))
        return httpx.Response(200)

    receipt = run_responses_agent_smoke(
        prompt="Inspect Unity Gateway and Phoenix OTLP health.",
        tracking_uri=scoped_uri,
        experiment_name="m2-offline-smoke",
        phoenix_otlp_endpoint="http://127.0.0.1:6007/v1/traces",
        phoenix_project_name="m2-offline-project",
        exporter_transport=httpx.MockTransport(phoenix_mock),
        verify_stream=True,
    )

    # Prior MLflow URIs and global OTel provider restored cleanly; zero repo-root artifacts
    assert mlflow.get_tracking_uri() == prior_tracking
    assert mlflow.get_registry_uri() == prior_registry
    assert otel_trace.get_tracer_provider() is prior_global_provider
    _assert_no_repo_root_mlflow_artifacts()

    # Receipt contract assertions & frozen round-trip
    assert receipt.passed is True
    assert receipt.output_item_types == ("function_call", "function_call_output", "message")
    assert receipt.stream_delta_count >= 1
    assert receipt.has_streaming_deltas is True
    assert receipt.span_count_exported == 6  # 3 spans from predict + 3 spans from predict_stream
    assert receipt.export_metrics.failed_exports == 0
    assert receipt.export_metrics.last_status_code == 200
    assert receipt.generated_at_utc.utcoffset() == timedelta(0)
    assert ResponsesAgentSmokeReceipt.model_validate(receipt.model_dump()) == receipt

    # Inspect exported wire protobuf spans for the predict() trace_id
    all_spans: list[trace_pb2.Span] = []
    project_names: set[str] = set()
    for req_pb in decoded_requests:
        for res_sp in req_pb.resource_spans:
            for kv in res_sp.resource.attributes:
                if kv.key == "openinference.project.name":
                    project_names.add(kv.value.string_value)
            for sc_sp in res_sp.scope_spans:
                all_spans.extend(sc_sp.spans)

    assert project_names == {"m2-offline-project"}

    predict_trace_bytes = bytes.fromhex(receipt.otel_trace_id_hex)
    predict_spans = [sp for sp in all_spans if sp.trace_id == predict_trace_bytes]
    assert len(predict_spans) == 3

    span_types: dict[str, trace_pb2.Span] = {}
    for sp in predict_spans:
        attrs = {kv.key: kv.value.string_value for kv in sp.attributes}
        raw_span_type = attrs.get("mlflow.spanType", "").strip('"')
        span_types[raw_span_type] = sp

    assert set(span_types.keys()) == {"AGENT", "TOOL", "LLM"}
    agent_span = span_types["AGENT"]
    tool_span = span_types["TOOL"]
    llm_span = span_types["LLM"]
    assert agent_span.parent_span_id == b""
    assert tool_span.parent_span_id == agent_span.span_id
    assert llm_span.parent_span_id == agent_span.span_id


def test_platform_smoke_agent_predict_stream_reducer_parity(tmp_path: Path) -> None:
    scoped_uri = f"sqlite:///{tmp_path / 'stream_mlflow.db'}"
    prior_tracking = mlflow.get_tracking_uri()
    prior_registry = mlflow.get_registry_uri()
    prior_exp_id = mlflow_fluent._active_experiment_id

    try:
        mlflow.set_tracking_uri(scoped_uri)
        mlflow.set_registry_uri(scoped_uri)
        _select_scoped_experiment(
            tracking_uri=scoped_uri,
            experiment_name="m2-stream-parity",
            tmp_path=tmp_path,
        )

        agent = PlatformSmokeResponsesAgent(stream_chunk_size=8)
        events = list(
            agent.predict_stream(
                {"input": [{"role": "user", "content": "Stream test message"}]}  # type: ignore[arg-type]
            )
        )
        deltas = [ev for ev in events if ev.type == "response.output_text.delta"]
        done_items = [ev for ev in events if ev.type == "response.output_item.done"]
        assert len(deltas) >= 2
        assert len(done_items) == 3

        reduced_chunks: list[ResponsesAgentStreamEvent | dict[str, Any]] = list(events)
        reduced = PlatformSmokeResponsesAgent.responses_agent_output_reducer(reduced_chunks)
        reduced_types = [item["type"] for item in reduced["output"]]
        assert reduced_types == ["function_call", "function_call_output", "message"]
        reconstructed = "".join(str(getattr(ev, "delta", "")) for ev in deltas)
        final_text = reduced["output"][2]["content"][0]["text"]
        assert reconstructed == final_text
    finally:
        mlflow.flush_trace_async_logging()
        mlflow.set_tracking_uri(prior_tracking)
        mlflow.set_registry_uri(prior_registry)
        mlflow_fluent._active_experiment_id = prior_exp_id

    _assert_no_repo_root_mlflow_artifacts()


def test_run_responses_agent_smoke_fail_open_and_receipt_invariant(tmp_path: Path) -> None:
    scoped_uri = f"sqlite:///{tmp_path / 'failopen_mlflow.db'}"
    prior_tracking = mlflow.get_tracking_uri()
    prior_registry = mlflow.get_registry_uri()

    receipt = run_responses_agent_smoke(
        tracking_uri=scoped_uri,
        experiment_name="m2-fail-open",
        phoenix_otlp_endpoint="http://127.0.0.1:6007/v1/traces",
        exporter_transport=httpx.MockTransport(lambda _req: httpx.Response(503)),
        verify_stream=False,
    )
    assert mlflow.get_tracking_uri() == prior_tracking
    assert mlflow.get_registry_uri() == prior_registry
    _assert_no_repo_root_mlflow_artifacts()

    assert receipt.passed is False
    assert receipt.span_count_exported == 0
    assert receipt.export_metrics.failed_exports >= 3

    with pytest.raises(ValidationError):
        ResponsesAgentSmokeReceipt(
            experiment_name="bad",
            tracking_uri=scoped_uri,
            phoenix_otlp_endpoint="http://127.0.0.1:6007/v1/traces",
            phoenix_project_name="proj",
            model_alias="edge-router-local",
            mlflow_trace_id="tr-" + "a" * 32,
            otel_trace_id_hex="a" * 32,
            output_item_types=("function_call", "function_call_output", "message"),
            stream_delta_count=0,
            assistant_text="ok",
            span_count_exported=0,
            export_metrics=PhoenixExportMetrics(failed_exports=1, spans_dropped=3),
            passed=True,  # violates invariant because export failed
            generated_at_utc=datetime.now(tz=UTC),
        )


def test_run_responses_agent_smoke_restores_experiment_id_env_vars_and_start_run(
    tmp_path: Path,
) -> None:
    env_keys = (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_REGISTRY_URI",
        "MLFLOW_EXPERIMENT_ID",
        "MLFLOW_EXPERIMENT_NAME",
    )
    orig_tracking = mlflow.get_tracking_uri()
    orig_registry = mlflow.get_registry_uri()
    orig_active_exp_id = mlflow_fluent._active_experiment_id
    orig_env = {key: os.environ.get(key) for key in env_keys}

    caller_db = f"sqlite:///{tmp_path / 'caller_smoke_orig.db'}"
    smoke_db = f"sqlite:///{tmp_path / 'scoped_smoke.db'}"

    class _ExplodingBackend:
        @property
        def model_alias(self) -> str:
            return "exploding-local"

        def complete(
            self,
            *,
            messages: Sequence[Mapping[str, str]],
            model: str | None = None,
            max_tokens: int = 256,
            temperature: float = 0.0,
        ) -> str:
            _ = (messages, model, max_tokens, temperature)
            raise RuntimeError("simulated backend failure")

    try:
        # Seed smoke_db with extra experiments so the smoke experiment ID is absent in caller_db.
        _create_scoped_experiment(
            tracking_uri=smoke_db,
            experiment_name="smoke-seed-1",
            tmp_path=tmp_path,
        )
        _create_scoped_experiment(
            tracking_uri=smoke_db,
            experiment_name="smoke-seed-2",
            tmp_path=tmp_path,
        )

        mlflow.set_tracking_uri(caller_db)
        mlflow.set_registry_uri(caller_db)
        caller_client = MlflowClient(tracking_uri=caller_db, registry_uri=caller_db)
        caller_exp_id = _select_scoped_experiment(
            tracking_uri=caller_db,
            experiment_name="caller-smoke-exp",
            tmp_path=tmp_path,
        )
        os.environ["MLFLOW_EXPERIMENT_NAME"] = "caller-smoke-exp"
        expected_env = {key: os.environ.get(key) for key in env_keys}

        receipt = run_responses_agent_smoke(
            tracking_uri=smoke_db,
            experiment_name="scoped-smoke-exp",
            phoenix_otlp_endpoint="http://127.0.0.1:6007/v1/traces",
            exporter_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
            verify_stream=False,
        )
        assert receipt.passed is True
        assert mlflow.get_tracking_uri() == caller_db
        assert mlflow.get_registry_uri() == caller_db
        assert mlflow_fluent._active_experiment_id == caller_exp_id
        assert {key: os.environ.get(key) for key in env_keys} == expected_env

        # Subsequent mlflow.start_run() against caller's store succeeds in caller's experiment.
        caller_run_id = ""
        with mlflow.start_run(run_name="post-smoke-caller-run") as active_run:
            assert active_run.info.experiment_id == caller_exp_id
            caller_run_id = active_run.info.run_id
        assert caller_client.get_run(caller_run_id).info.experiment_id == caller_exp_id

        # Restoration also holds when env vars are unset and backend raises mid-flight.
        mlflow_fluent._active_experiment_id = None
        for key in env_keys:
            os.environ.pop(key, None)

        with pytest.raises(RuntimeError, match="simulated backend failure"):
            run_responses_agent_smoke(
                tracking_uri=smoke_db,
                experiment_name="scoped-smoke-boom",
                phoenix_otlp_endpoint="http://127.0.0.1:6007/v1/traces",
                backend=_ExplodingBackend(),
                exporter_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
                verify_stream=False,
            )

        assert mlflow.get_tracking_uri() == caller_db
        assert mlflow.get_registry_uri() == caller_db
        assert mlflow_fluent._active_experiment_id is None
        for key in env_keys:
            assert key not in os.environ
    finally:
        mlflow.set_tracking_uri(orig_tracking)
        mlflow.set_registry_uri(orig_registry)
        mlflow_fluent._active_experiment_id = orig_active_exp_id
        for key, val in orig_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    _assert_no_repo_root_mlflow_artifacts()


def test_run_responses_agent_smoke_scopes_sqlite_experiment_artifact_location(
    tmp_path: Path,
) -> None:
    # Verify _derive_sqlite_artifact_location handles absolute, relative, :memory:, and HTTP URIs.
    abs_db = tmp_path / "nested" / "abs_smoke.db"
    assert responses_agent_smoke._derive_sqlite_artifact_location(f"sqlite:///{abs_db}") == (
        (abs_db.resolve().parent / "mlartifacts").as_uri()
    )
    rel_uri = "sqlite:///rel_subdir/rel_smoke.db"
    assert responses_agent_smoke._derive_sqlite_artifact_location(rel_uri) == (
        (Path("rel_subdir/rel_smoke.db").resolve().parent / "mlartifacts").as_uri()
    )
    assert responses_agent_smoke._derive_sqlite_artifact_location("sqlite:///:memory:") is None
    assert responses_agent_smoke._derive_sqlite_artifact_location("sqlite:///") is None
    assert responses_agent_smoke._derive_sqlite_artifact_location("http://127.0.0.1:5050") is None

    # Verify run_responses_agent_smoke scopes SQLite experiment artifact_location inside tmp_path.
    scoped_db_uri = f"sqlite:///{tmp_path / 'artifact_scope_smoke.db'}"
    experiment_name = "m2-artifact-scope-regression"
    receipt = run_responses_agent_smoke(
        prompt="Verify SQLite artifact_location stays inside tmp_path.",
        tracking_uri=scoped_db_uri,
        experiment_name=experiment_name,
        phoenix_otlp_endpoint="http://127.0.0.1:6007/v1/traces",
        exporter_transport=httpx.MockTransport(lambda _req: httpx.Response(200)),
        verify_stream=False,
    )
    assert receipt.passed is True

    client = MlflowClient(tracking_uri=scoped_db_uri, registry_uri=scoped_db_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    assert experiment is not None
    assert experiment.artifact_location is not None
    parsed = urlparse(experiment.artifact_location)
    assert parsed.scheme == "file"
    artifact_path = Path(unquote(parsed.path)).resolve()
    expected_artifact_path = (tmp_path / "mlartifacts").resolve()
    assert artifact_path == expected_artifact_path
    assert artifact_path.is_relative_to(tmp_path.resolve())
    assert not artifact_path.is_relative_to((REPO_ROOT / "mlruns").resolve())
    _assert_no_repo_root_mlflow_artifacts()


# ---------------------------------------------------------------------------
# Live Arize Phoenix OTLP/HTTP Export + Readback Test
# ---------------------------------------------------------------------------


def _poll_phoenix_for_trace_id(
    *,
    base_url: str,
    project_name: str,
    target_trace_id_hex: str,
    timeout_sec: float = 15.0,
    poll_interval_sec: float = 0.5,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Bounded-poll Phoenix REST and GraphQL APIs until the exported hex trace_id appears."""
    deadline = time.monotonic() + timeout_sec
    rest_url = f"{base_url}/v1/projects/{project_name}/spans"
    graphql_url = f"{base_url}/graphql"
    graphql_query = {
        "query": (
            "query LookupTraceSpans { "
            "projects(first: 50) { edges { node { name "
            "spans(first: 100) { edges { node { name context { traceId spanId } } } } "
            "} } } }"
        )
    }

    with httpx.Client(timeout=5.0, transport=transport) as client:
        while time.monotonic() < deadline:
            # 1. Try Phoenix REST spans endpoint with bounded limit and cursor pagination
            try:
                cursor: str | None = None
                for _ in range(5):
                    params: dict[str, Any] = {"limit": 200}
                    if cursor is not None:
                        params["cursor"] = cursor
                    rest_resp = client.get(rest_url, params=params)
                    if rest_resp.status_code != 200:
                        break
                    payload = rest_resp.json()
                    if not isinstance(payload, dict):
                        break
                    rows = payload.get("data") or []
                    if isinstance(rows, list):
                        matches = [
                            row
                            for row in rows
                            if isinstance(row, dict)
                            and isinstance(row.get("context"), dict)
                            and str(row["context"].get("trace_id", "")).lower()
                            == target_trace_id_hex
                        ]
                        if matches:
                            return matches
                    next_cursor = payload.get("next_cursor")
                    if not isinstance(next_cursor, str) or not next_cursor:
                        break
                    cursor = next_cursor
            except (httpx.HTTPError, ValueError):
                pass

            # 2. Fallback to Phoenix GraphQL spans query (handling {"data": null} safely)
            try:
                gql_resp = client.post(graphql_url, json=graphql_query)
                if gql_resp.status_code == 200:
                    gql_body = gql_resp.json()
                    gql_data = (gql_body.get("data") or {}) if isinstance(gql_body, dict) else {}
                    project_edges = (gql_data.get("projects") or {}).get("edges") or []
                    gql_matches: list[dict[str, Any]] = []
                    for proj_edge in project_edges:
                        proj_node = (
                            (proj_edge.get("node") or {}) if isinstance(proj_edge, dict) else {}
                        )
                        for span_edge in (proj_node.get("spans") or {}).get("edges") or []:
                            span_node = (
                                (span_edge.get("node") or {}) if isinstance(span_edge, dict) else {}
                            )
                            ctx = span_node.get("context") or {}
                            if (
                                isinstance(ctx, dict)
                                and str(ctx.get("traceId", "")).lower() == target_trace_id_hex
                            ):
                                gql_matches.append(span_node)
                    if gql_matches:
                        return gql_matches
            except (httpx.HTTPError, ValueError):
                pass

            time.sleep(poll_interval_sec)

    return []


def test_poll_phoenix_helper_handles_null_graphql_data_and_rest_cursor_pagination() -> None:
    target_trace = "0123456789abcdef0123456789abcdef"
    rest_calls: list[dict[str, str]] = []

    def _paginated_rest_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/spans"):
            params = dict(request.url.params)
            rest_calls.append(params)
            if "cursor" not in params:
                return httpx.Response(
                    200,
                    json={
                        "data": [{"context": {"trace_id": "ffffffffffffffffffffffffffffffff"}}],
                        "next_cursor": "page-2",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": [{"name": "found-span", "context": {"trace_id": target_trace}}],
                    "next_cursor": None,
                },
            )
        return httpx.Response(200, json={"data": None, "errors": [{"message": "not ready"}]})

    found = _poll_phoenix_for_trace_id(
        base_url="http://127.0.0.1:6007",
        project_name="test-proj",
        target_trace_id_hex=target_trace,
        timeout_sec=1.0,
        poll_interval_sec=0.01,
        transport=httpx.MockTransport(_paginated_rest_handler),
    )
    assert len(found) == 1
    assert found[0]["name"] == "found-span"
    assert rest_calls == [{"limit": "200"}, {"limit": "200", "cursor": "page-2"}]

    # GraphQL {"data": null} must not raise AttributeError when REST returns 404.
    def _null_gql_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/graphql"):
            return httpx.Response(200, json={"data": None, "errors": [{"message": "err"}]})
        return httpx.Response(404)

    empty = _poll_phoenix_for_trace_id(
        base_url="http://127.0.0.1:6007",
        project_name="test-proj",
        target_trace_id_hex=target_trace,
        timeout_sec=0.05,
        poll_interval_sec=0.01,
        transport=httpx.MockTransport(_null_gql_handler),
    )
    assert empty == []


@pytest.mark.live
def test_live_phoenix_otlp_export_and_readback(tmp_path: Path) -> None:
    """Export 3-span ResponsesAgent trace to 127.0.0.1:6007/v1/traces and read back hex trace_id."""
    cfg = PlatformConfig()
    base_url = f"http://{cfg.phoenix_host}:{cfg.phoenix_port}"
    health_url = f"{base_url}/healthz"

    try:
        health_resp = httpx.get(health_url, timeout=5.0)
    except httpx.HTTPError as exc:
        pytest.fail(f"Arize Phoenix healthz unreachable at {health_url}: {exc}")

    if health_resp.status_code != 200:
        pytest.fail(
            f"Arize Phoenix healthz returned HTTP {health_resp.status_code} at {health_url}"
        )

    project_name = "databricks-local-platform-mirror"
    receipt = run_responses_agent_smoke(
        prompt="Live M2 Phoenix OTLP/HTTP trace export verification.",
        tracking_uri=f"sqlite:///{tmp_path / 'live_phoenix_mlflow.db'}",
        experiment_name="m2-live-phoenix-smoke",
        phoenix_otlp_endpoint=cfg.phoenix_otlp_endpoint,
        phoenix_project_name=project_name,
        verify_stream=False,
        platform_config=cfg,
    )

    assert receipt.passed is True
    assert receipt.export_metrics.last_status_code == 200
    assert receipt.export_metrics.spans_exported >= 3
    assert receipt.export_metrics.failed_exports == 0

    matched_spans = _poll_phoenix_for_trace_id(
        base_url=base_url,
        project_name=project_name,
        target_trace_id_hex=receipt.otel_trace_id_hex,
        timeout_sec=15.0,
        poll_interval_sec=0.5,
    )
    assert len(matched_spans) >= 3, (
        f"Expected >= 3 spans for trace_id={receipt.otel_trace_id_hex} in Phoenix "
        f"project={project_name!r}, found {len(matched_spans)}."
    )
    _assert_no_repo_root_mlflow_artifacts()
