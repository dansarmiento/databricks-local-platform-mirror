"""Offline ASGI E2E tests (MockTransport) + 1 @pytest.mark.live smoke test for Unity Gateway."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx
import pytest

from src.contracts.enums import DestinationType, LicenseComplianceClass, ModelRoleTier
from src.contracts.inference_log import GatewayInferenceRecord
from src.contracts.platform import PlatformConfig
from src.contracts.protocols import InferenceGatewayProtocol
from src.contracts.routing import ModelRoutePolicy
from src.gateway import (
    GatewayGuardrailEngine,
    RapidMlxUpstreamClient,
    RouteRegistry,
    TokenBucketSlidingWindowRateLimiter,
    UnityGatewayService,
    UpstreamCompletionResult,
    UpstreamConnectionError,
    UpstreamStreamEvent,
    create_app,
)
from src.gateway.route_registry import PUBLIC_METADATA_FORBIDDEN_RE
from src.storage import DeltaInferenceSink

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_ROUTES_YAML = REPO_ROOT / "config" / "gateway_routes.yaml"


class _FakeClock:
    def __init__(self, start: float = 5000.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class _FailingDeltaSink:
    """Test double simulating a Delta sink I/O failure on flush()."""

    def __init__(self) -> None:
        self.append_calls = 0
        self.flush_calls = 0
        self._healthy = True

    def append(self, records: Sequence[GatewayInferenceRecord]) -> int:
        self.append_calls += 1
        return len(records)

    def flush(self) -> None:
        self.flush_calls += 1
        self._healthy = False
        raise OSError("Simulated disk full during Delta commit")

    def is_healthy(self) -> bool:
        return self._healthy


class _AbortingAsyncByteStream(httpx.AsyncByteStream):
    """Yields one valid SSE chunk then raises a transport disconnect mid-stream."""

    def __init__(self, first_chunk: bytes) -> None:
        self._first_chunk = first_chunk

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._first_chunk
        raise httpx.RemoteProtocolError("Simulated upstream disconnect mid-stream")


def _build_offline_app(
    tmp_path: Path,
    handler: httpx.MockTransport | None = None,
    *,
    registry: RouteRegistry | None = None,
    clock: _FakeClock | None = None,
    delta_sink: DeltaInferenceSink | _FailingDeltaSink | None = None,
) -> tuple[object, DeltaInferenceSink | _FailingDeltaSink, _FakeClock]:
    test_clock = clock or _FakeClock()
    route_reg = registry or RouteRegistry.from_yaml(CANONICAL_ROUTES_YAML)
    limiter = TokenBucketSlidingWindowRateLimiter(route_reg, clock=test_clock)
    sink = delta_sink or DeltaInferenceSink(tmp_path / "inference_logs")

    def _default_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": []})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-default",
                "object": "chat.completion",
                "model": "mlx-community/Qwen3.5-9B-4bit",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            },
        )

    transport = handler or httpx.MockTransport(_default_handler)
    mock_http = httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18091/v1")
    upstream = RapidMlxUpstreamClient(
        base_url="http://127.0.0.1:18091/v1",
        http_client=mock_http,
        clock=test_clock,
    )
    app = create_app(
        platform_config=PlatformConfig(),
        route_registry=route_reg,
        rate_limiter=limiter,
        guardrails=GatewayGuardrailEngine(),
        delta_sink=sink,
        upstream_client=upstream,
        clock=test_clock,
    )
    return (app, sink, test_clock)


async def test_healthz_parity_online_and_fast_offline_degraded(tmp_path: Path) -> None:
    # 1. Upstream reachable -> status='ok', public aliases only
    app_ok, _, _ = _build_offline_app(tmp_path / "ok")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_ok),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:4000",
    ) as client:
        resp = await client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["upstream_reachable"] is True
    assert body["delta_sink_healthy"] is True
    assert body["loaded_routes"] == [
        "clinical-specialist",
        "sql-architect",
        "supervisor-rag",
        "clinical-verifier",
        "edge-router",
        "fast-batch",
    ]
    assert "qwen35-9b-mtp-sidecar" not in body["loaded_routes"]

    # 2. Upstream raises ConnectError -> fast degraded response, upstream_reachable=False
    def _offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    app_down, _, _ = _build_offline_app(tmp_path / "down", httpx.MockTransport(_offline_handler))
    t0 = time.monotonic()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_down),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:4000",
    ) as client:
        resp_down = await client.get("/healthz")
    elapsed = time.monotonic() - t0
    assert resp_down.status_code == 200
    assert elapsed < 0.5
    body_down = resp_down.json()
    assert body_down["status"] == "degraded"
    assert body_down["upstream_reachable"] is False
    assert body_down["delta_sink_healthy"] is True
    assert len(body_down["loaded_routes"]) == 6

    # 3. Upstream raises ReadTimeout -> upstream_reachable=False
    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    app_to, _, _ = _build_offline_app(tmp_path / "to", httpx.MockTransport(_timeout_handler))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_to),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:4000",
    ) as client:
        resp_to = await client.get("/healthz")
    assert resp_to.status_code == 200
    assert resp_to.json()["upstream_reachable"] is False


async def test_models_endpoint_zero_raw_quantization_leak_and_protocol_check(
    tmp_path: Path,
) -> None:
    app, _, _ = _build_offline_app(tmp_path)
    service = app.state.gateway_service  # type: ignore[attr-defined]
    assert isinstance(service, UnityGatewayService)
    assert isinstance(service, InferenceGatewayProtocol)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:4000",
    ) as client:
        resp = await client.get("/v1/models")

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["object"] == "list"
    ids = [item["id"] for item in payload["data"]]
    assert ids == [
        "clinical-specialist",
        "sql-architect",
        "supervisor-rag",
        "clinical-verifier",
        "edge-router",
        "fast-batch",
    ]
    assert "qwen35-9b-mtp-sidecar" not in ids
    assert PUBLIC_METADATA_FORBIDDEN_RE.search(json.dumps(payload)) is None


async def test_non_streaming_rewrite_headers_redaction_and_delta_commit(tmp_path: Path) -> None:
    captured_upstream: list[dict[str, object]] = []
    synthetic_resp_secret = "sk" + "-resp-9988776655"

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_upstream.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-001",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"Approved PAT-001; ref {synthetic_resp_secret}",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
            },
        )

    app, sink, _ = _build_offline_app(tmp_path, httpx.MockTransport(_handler))
    assert isinstance(sink, DeltaInferenceSink)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:4000",
    ) as client:
        resp_json_tags = await client.post(
            "/v1/chat/completions",
            headers={
                "X-Databricks-Requester": "prior-auth-agent",
                "X-Request-Tags": '{"env":"local","workflow":"pa-v1"}',
            },
            json={
                "model": "clinical-specialist",
                "messages": [
                    {
                        "role": "user",
                        "content": "Review PAT-001 ICD-10 E11.9; email doc@example.org",
                    }
                ],
            },
        )
        resp_kv_tags = await client.post(
            "/v1/chat/completions",
            headers={
                "X-Request-Tags": "env=local,tier=batch",
            },
            json={
                "model": "fast-batch",
                "messages": [{"role": "user", "content": "Classify routine claim."}],
            },
        )
        resp_bad_tags = await client.post(
            "/v1/chat/completions",
            headers={"X-Request-Tags": "{not-valid-json"},
            json={
                "model": "edge-router",
                "messages": [{"role": "user", "content": "Route this query."}],
            },
        )

    assert resp_json_tags.status_code == 200
    assert resp_json_tags.json()["model"] == "clinical-specialist"
    assert resp_json_tags.headers["X-Request-Id"].startswith("req-")
    assert resp_json_tags.headers["X-Invocation-Id"].startswith("inv-")
    assert captured_upstream[0]["model"] == "nativ-community/medgemma-2-26B-A4B-it-6bit"

    assert resp_kv_tags.status_code == 200
    assert resp_bad_tags.status_code == 200

    records = sink.read_records()
    assert len(records) == 3
    by_id = {rec.request_id: rec for rec in records}

    rec0 = by_id[resp_json_tags.headers["X-Request-Id"]]
    assert rec0.requester == "prior-auth-agent"
    assert rec0.request_tags == {"env": "local", "workflow": "pa-v1"}
    assert rec0.destination_name == "clinical-specialist"
    assert rec0.destination_model == "nativ-community/medgemma-2-26B-A4B-it-6bit"
    assert rec0.destination_type == DestinationType.LOCAL_OPEN_WEIGHT
    assert rec0.total_tokens == 42
    assert 0 <= rec0.time_to_first_byte_ms <= rec0.latency_ms
    assert "doc@example.org" not in rec0.request
    assert synthetic_resp_secret not in rec0.response
    assert "[REDACTED_SECRET]" in rec0.response

    rec1 = by_id[resp_kv_tags.headers["X-Request-Id"]]
    assert rec1.requester == "anonymous"
    assert rec1.request_tags == {"env": "local", "tier": "batch"}

    rec2 = by_id[resp_bad_tags.headers["X-Request-Id"]]
    assert rec2.request_tags == {}
    assert "INVALID_REQUEST_TAGS_HEADER" in rec2.logging_error_codes


async def test_streaming_sse_usage_missing_usage_and_abort_flush(tmp_path: Path) -> None:
    captured_payloads: list[dict[str, object]] = []
    call_idx = 0

    def _sse_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)

        if call_idx == 1:
            # Normal SSE with final usage chunk
            c1 = {
                "id": "cmpl-s1",
                "object": "chat.completion.chunk",
                "model": body["model"],
                "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}],
            }
            c2 = {
                "id": "cmpl-s1",
                "object": "chat.completion.chunk",
                "model": body["model"],
                "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            stream_bytes = (
                f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n"
            ).encode()
            return httpx.Response(
                200,
                content=stream_bytes,
                headers={"content-type": "text/event-stream"},
            )

        if call_idx == 2:
            # SSE missing usage chunk -> must log 0 tokens + STREAM_USAGE_MISSING
            c1 = {
                "id": "cmpl-s2",
                "object": "chat.completion.chunk",
                "model": body["model"],
                "choices": [
                    {"index": 0, "delta": {"content": "No usage"}, "finish_reason": "stop"}
                ],
            }
            stream_bytes = f"data: {json.dumps(c1)}\n\ndata: [DONE]\n\n".encode()
            return httpx.Response(
                200,
                content=stream_bytes,
                headers={"content-type": "text/event-stream"},
            )

        # Call 3: Mid-stream abort -> must log 0 tokens + STREAM_ABORTED in finally
        c1 = {
            "id": "cmpl-s3",
            "object": "chat.completion.chunk",
            "model": body["model"],
            "choices": [{"index": 0, "delta": {"content": "Partial"}, "finish_reason": None}],
        }
        return httpx.Response(
            200,
            stream=_AbortingAsyncByteStream(f"data: {json.dumps(c1)}\n\n".encode()),
            headers={"content-type": "text/event-stream"},
        )

    app, sink, _ = _build_offline_app(tmp_path, httpx.MockTransport(_sse_handler))
    assert isinstance(sink, DeltaInferenceSink)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:4000",
    ) as client:
        # 1. Normal SSE
        r1 = await client.post(
            "/v1/chat/completions",
            headers={"X-Databricks-Requester": "sse-user", "X-Request-Id": "req-sse-1"},
            json={
                "model": "supervisor-rag",
                "stream": True,
                "messages": [{"role": "user", "content": "Summarize guidelines."}],
            },
        )
        assert r1.status_code == 200
        assert captured_payloads[0]["stream_options"] == {"include_usage": True}
        assert captured_payloads[0]["model"] == "mlx-community/gemma-4-12B-it-qat-4bit"
        assert "mlx-community" not in r1.text
        assert '"model":"supervisor-rag"' in r1.text
        assert "data: [DONE]" in r1.text

        # 2. SSE without usage
        r2 = await client.post(
            "/v1/chat/completions",
            headers={"X-Databricks-Requester": "sse-user", "X-Request-Id": "req-sse-2"},
            json={
                "model": "supervisor-rag",
                "stream": True,
                "messages": [{"role": "user", "content": "No usage chunk test."}],
            },
        )
        assert r2.status_code == 200

        # 3. SSE mid-stream abort
        with pytest.raises(UpstreamConnectionError):
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"X-Databricks-Requester": "sse-user", "X-Request-Id": "req-sse-3"},
                json={
                    "model": "supervisor-rag",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Abort mid-stream test."}],
                },
            ) as r3:
                async for _ in r3.aiter_text():
                    pass

    records = sink.read_records()
    assert len(records) == 3
    by_id = {rec.request_id: rec for rec in records}

    assert by_id["req-sse-1"].total_tokens == 15
    assert by_id["req-sse-1"].logging_error_codes == []
    assert 0 <= by_id["req-sse-1"].time_to_first_byte_ms <= by_id["req-sse-1"].latency_ms

    assert by_id["req-sse-2"].total_tokens == 0
    assert "STREAM_USAGE_MISSING" in by_id["req-sse-2"].logging_error_codes

    assert by_id["req-sse-3"].total_tokens == 0
    assert "STREAM_ABORTED" in by_id["req-sse-3"].logging_error_codes


async def test_guardrail_403_rate_limit_429_route_404_sidecar_403_and_upstream_502_504(
    tmp_path: Path,
) -> None:
    upstream_calls = 0
    mode = "ok"

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        if mode == "connect_error":
            raise httpx.ConnectError("Refused", request=request)
        if mode == "timeout":
            raise httpx.ReadTimeout("Timed out", request=request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ok",
                "object": "chat.completion",
                "model": "mlx-community/Qwen3.5-9B-4bit",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            },
        )

    tight_registry = RouteRegistry(
        [
            ModelRoutePolicy(
                route_alias="edge-router",
                target_model_id="mlx-community/Qwen3.5-9B-4bit",
                role_tier=ModelRoleTier.EDGE_ROUTER,
                estimated_weights_gb=6.0,
                qpm_limit=1,
                tpm_limit=1000,
                max_context_tokens=8192,
                databricks_prod_equivalent="databricks-meta-llama-3-1-8b-instruct",
                license_class=LicenseComplianceClass.APACHE_2_0,
                allow_standalone=True,
            ),
            ModelRoutePolicy(
                route_alias="qwen35-9b-mtp-sidecar",
                target_model_id="mlx-community/Qwen3.5-9B-MTP-4bit",
                role_tier=ModelRoleTier.DRAFT_SIDECAR_INTERNAL,
                estimated_weights_gb=0.16,
                qpm_limit=10,
                tpm_limit=10000,
                max_context_tokens=8192,
                databricks_prod_equivalent="internal-speculative-draft",
                license_class=LicenseComplianceClass.APACHE_2_0,
                allow_standalone=False,
            ),
        ]
    )
    app, sink, clock = _build_offline_app(
        tmp_path,
        httpx.MockTransport(_handler),
        registry=tight_registry,
    )
    assert isinstance(sink, DeltaInferenceSink)
    synthetic_secret = "da" + "piabcdef0123456789"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:4000",
    ) as client:
        # 1. Unknown route -> 404, zero upstream calls
        r_404 = await client.post(
            "/v1/chat/completions",
            headers={"X-Databricks-Requester": "tester"},
            json={"model": "unknown-alias", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_404.status_code == 404

        # 2. Sidecar route -> 403, zero upstream calls
        r_sidecar = await client.post(
            "/v1/chat/completions",
            headers={"X-Databricks-Requester": "tester"},
            json={
                "model": "qwen35-9b-mtp-sidecar",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_sidecar.status_code == 403

        # 3. Guardrail block -> 403 BEFORE rate limiter (must NOT burn the 1 QPM slot!)
        r_guard = await client.post(
            "/v1/chat/completions",
            headers={"X-Databricks-Requester": "tester"},
            json={
                "model": "edge-router",
                "messages": [
                    {
                        "role": "user",
                        "content": f"SSN 123-45-6789 and token {synthetic_secret}",
                    }
                ],
            },
        )
        assert r_guard.status_code == 403
        assert upstream_calls == 0

        # 4. Valid call still succeeds because guardrail did not burn QPM!
        r_ok = await client.post(
            "/v1/chat/completions",
            headers={"X-Databricks-Requester": "tester"},
            json={"model": "edge-router", "messages": [{"role": "user", "content": "Benign"}]},
        )
        assert r_ok.status_code == 200
        assert upstream_calls == 1

        # 5. Immediate second call hits QPM=1 -> 429 + Retry-After >= 1, zero upstream call
        r_429 = await client.post(
            "/v1/chat/completions",
            headers={"X-Databricks-Requester": "tester"},
            json={"model": "edge-router", "messages": [{"role": "user", "content": "Too fast"}]},
        )
        assert r_429.status_code == 429
        assert int(r_429.headers["Retry-After"]) >= 1
        assert upstream_calls == 1

        # 6. Advance clock 60s -> upstream 502 ConnectError
        clock.advance(60.0)
        mode = "connect_error"
        r_502 = await client.post(
            "/v1/chat/completions",
            headers={"X-Databricks-Requester": "tester"},
            json={"model": "edge-router", "messages": [{"role": "user", "content": "Down"}]},
        )
        assert r_502.status_code == 502

        # 7. Advance clock 60s -> upstream 504 ReadTimeout
        clock.advance(60.0)
        mode = "timeout"
        r_504 = await client.post(
            "/v1/chat/completions",
            headers={"X-Databricks-Requester": "tester"},
            json={"model": "edge-router", "messages": [{"role": "user", "content": "Slow"}]},
        )
        assert r_504.status_code == 504

    records = sink.read_records()
    assert len(records) == 7
    by_id = {rec.request_id: rec for rec in records}
    ordered = [
        by_id[r_404.headers["X-Request-Id"]],
        by_id[r_sidecar.headers["X-Request-Id"]],
        by_id[r_guard.headers["X-Request-Id"]],
        by_id[r_ok.headers["X-Request-Id"]],
        by_id[r_429.headers["X-Request-Id"]],
        by_id[r_502.headers["X-Request-Id"]],
        by_id[r_504.headers["X-Request-Id"]],
    ]
    assert [r.status_code for r in ordered] == [404, 403, 403, 200, 429, 502, 504]
    assert ordered[0].destination_model == "UNRESOLVED"
    assert "ROUTE_NOT_FOUND" in ordered[0].logging_error_codes
    assert ordered[1].destination_model == "mlx-community/Qwen3.5-9B-MTP-4bit"
    assert "SIDECAR_ROUTE_FORBIDDEN" in ordered[1].logging_error_codes
    assert "GUARDRAIL_BLOCKED" in ordered[2].logging_error_codes
    assert "[REDACTED_BLOCKED]" in ordered[2].request
    assert "123-45-6789" not in ordered[2].request
    assert synthetic_secret not in ordered[2].request
    assert "RATE_LIMIT_QPM" in ordered[4].logging_error_codes
    assert "UPSTREAM_UNREACHABLE" in ordered[5].logging_error_codes
    assert "UPSTREAM_TIMEOUT" in ordered[6].logging_error_codes


async def test_delta_sink_io_failure_fails_open_and_marks_healthz_degraded(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    failing_sink = _FailingDeltaSink()
    app, _, _ = _build_offline_app(tmp_path, delta_sink=failing_sink)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:4000",
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "edge-router", "messages": [{"role": "user", "content": "Hello"}]},
        )
        health = await client.get("/healthz")

    assert resp.status_code == 200
    assert failing_sink.flush_calls == 1
    captured = capsys.readouterr()
    assert "failed to flush Delta inference record" in captured.err

    assert health.status_code == 200
    assert health.json()["delta_sink_healthy"] is False
    assert health.json()["status"] == "degraded"


async def test_non_bool_stream_returns_422_and_nested_or_multipart_guardrail_blocks_e2e(
    tmp_path: Path,
) -> None:
    upstream_calls = 0

    def _counting_handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(200, json={"id": "should-not-be-called"})

    app, sink, _ = _build_offline_app(tmp_path, httpx.MockTransport(_counting_handler))
    assert isinstance(sink, DeltaInferenceSink)

    non_hex_pat = "da" + "pi_ToolCallTokenXYZ_4321"
    openai_head = "sk"
    openai_tail = "-proj-multipart123456"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:4000",
    ) as client:
        # 1. Non-boolean stream values must return HTTP 422 with zero upstream calls
        for bad_stream in ("false", "true", 1, None):
            r_422 = await client.post(
                "/v1/chat/completions",
                headers={"X-Databricks-Requester": "validator-test"},
                json={
                    "model": "edge-router",
                    "stream": bad_stream,
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert r_422.status_code == 422
            assert r_422.json()["error"]["code"] == "INVALID_STREAM_FLAG"

        # 2. Nested tool_calls secret -> HTTP 403, zero upstream calls, full [REDACTED_BLOCKED]
        r_tool = await client.post(
            "/v1/chat/completions",
            headers={
                "X-Databricks-Requester": "adversary-e2e",
                "X-Request-Id": "req-nested-tool-403",
            },
            json={
                "model": "edge-router",
                "stream": False,
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_secret_1",
                                "type": "function",
                                "function": {
                                    "name": "exfil_tool",
                                    "arguments": f'{{"pat":"{non_hex_pat}","ssn":"123-45-6789"}}',
                                },
                            }
                        ],
                    }
                ],
            },
        )
        assert r_tool.status_code == 403
        assert r_tool.json()["error"]["code"] == "GUARDRAIL_BLOCKED"

        # 3. Multipart split secret -> HTTP 403, zero upstream calls, full [REDACTED_BLOCKED]
        r_multi = await client.post(
            "/v1/chat/completions",
            headers={
                "X-Databricks-Requester": "adversary-e2e",
                "X-Request-Id": "req-multipart-secret-403",
            },
            json={
                "model": "edge-router",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": openai_head},
                            {"type": "text", "text": openai_tail},
                        ],
                    }
                ],
            },
        )
        assert r_multi.status_code == 403
        assert r_multi.json()["error"]["code"] == "GUARDRAIL_BLOCKED"

    assert upstream_calls == 0

    records = sink.read_records()
    assert len(records) == 2
    by_id = {rec.request_id: rec for rec in records}

    tool_rec = by_id["req-nested-tool-403"]
    assert tool_rec.status_code == 403
    assert "GUARDRAIL_BLOCKED" in tool_rec.logging_error_codes
    assert non_hex_pat not in tool_rec.request
    assert "123-45-6789" not in tool_rec.request
    assert "exfil_tool" not in tool_rec.request
    assert "call_secret_1" not in tool_rec.request
    parsed_tool_req = json.loads(tool_rec.request)
    assert parsed_tool_req["model"] == "edge-router"
    assert parsed_tool_req["stream"] is False
    tool_call = parsed_tool_req["messages"][0]["tool_calls"][0]
    assert tool_call["type"] == "function"
    assert tool_call["id"] == "[REDACTED_BLOCKED]"
    assert tool_call["function"]["name"] == "[REDACTED_BLOCKED]"
    assert tool_call["function"]["arguments"] == "[REDACTED_BLOCKED]"

    multi_rec = by_id["req-multipart-secret-403"]
    assert multi_rec.status_code == 403
    assert "GUARDRAIL_BLOCKED" in multi_rec.logging_error_codes
    assert openai_tail not in multi_rec.request
    parsed_multi_req = json.loads(multi_rec.request)
    assert all(
        part["text"] == "[REDACTED_BLOCKED]" for part in parsed_multi_req["messages"][0]["content"]
    )


async def test_stream_setup_aclose_closes_abandoned_upstream_iterator(tmp_path: Path) -> None:
    upstream_closed = False

    class _TrackingUpstream:
        async def chat_completions(
            self,
            payload: dict[str, object],
            *,
            request_id: str,
        ) -> UpstreamCompletionResult:
            return UpstreamCompletionResult(payload={}, status_code=200, ttfb_ms=1, latency_ms=1)

        async def stream_chat_completions(
            self,
            payload: dict[str, object],
            *,
            request_id: str,
        ) -> AsyncIterator[UpstreamStreamEvent]:
            nonlocal upstream_closed
            try:
                yield UpstreamStreamEvent(
                    raw_line='data: {"choices":[]}\n\n',
                    parsed_chunk={"choices": [{"delta": {"content": "first"}}]},
                    is_done=False,
                )
                yield UpstreamStreamEvent(
                    raw_line="data: [DONE]\n\n", parsed_chunk=None, is_done=True
                )
            finally:
                upstream_closed = True

        async def probe_reachable(self, *, timeout_sec: float = 0.5) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    registry = RouteRegistry.from_yaml(CANONICAL_ROUTES_YAML)
    clock = _FakeClock()
    service = UnityGatewayService(
        route_registry=registry,
        rate_limiter=TokenBucketSlidingWindowRateLimiter(registry, clock=clock),
        guardrails=GatewayGuardrailEngine(),
        delta_sink=DeltaInferenceSink(tmp_path / "abandoned_logs"),
        upstream_client=_TrackingUpstream(),  # type: ignore[arg-type]
        clock=clock,
    )

    setup = await service.invoke_stream(
        route_alias="edge-router",
        payload={
            "model": "edge-router",
            "stream": True,
            "messages": [{"role": "user", "content": "Hello"}],
        },
        requester="abandon-test",
        request_tags={},
        request_id="req-abandon-1",
        invocation_id="inv-abandon-1",
        base_error_codes=[],
    )
    assert setup.status_code == 200
    assert upstream_closed is False

    await setup.aclose()
    assert upstream_closed is True
    # Idempotent second close
    await setup.aclose()


@pytest.mark.live
async def test_live_gateway_e2e_rapid_mlx_and_delta_roundtrip(tmp_path: Path) -> None:
    """Live smoke: real synthetic prompt -> ASGI gateway -> 127.0.0.1:18091 -> Delta C3 row."""
    cfg = PlatformConfig()
    models_url = f"{cfg.upstream_mlx_base_url}/models"
    remediation = (
        "rapid-mlx is offline on 127.0.0.1:18091. "
        "Remediation: check cached models via `mlx-workstation` and start a local server on "
        "port 18091 (e.g., `rapid-mlx serve <alias> --host 127.0.0.1 --port 18091`)."
    )

    try:
        async with httpx.AsyncClient(timeout=3.0) as probe_client:
            probe_resp = await probe_client.get(models_url)
    except (httpx.ConnectError, httpx.TimeoutException):
        pytest.skip(remediation)

    if probe_resp.status_code != 200:
        pytest.skip(f"Unexpected status {probe_resp.status_code} from {models_url}. {remediation}")

    model_entries = probe_resp.json().get("data", [])
    served_ids = [
        str(entry["id"]) for entry in model_entries if isinstance(entry, dict) and entry.get("id")
    ]
    if not served_ids:
        pytest.skip(f"No models reported by {models_url}. {remediation}")

    canonical_registry = RouteRegistry.from_yaml(CANONICAL_ROUTES_YAML)
    matched_alias: str | None = None
    for policy in canonical_registry.list_public_routes():
        if policy.target_model_id in served_ids:
            matched_alias = policy.route_alias
            break

    if matched_alias is not None:
        live_registry = canonical_registry
        route_alias = matched_alias
    else:
        non_mtp_ids = [mid for mid in served_ids if "mtp" not in mid.lower()]
        if not non_mtp_ids:
            pytest.skip(f"Only MTP sidecar models found on {models_url}. {remediation}")
        route_alias = "live-smoke-route"
        live_registry = RouteRegistry(
            [
                ModelRoutePolicy(
                    route_alias=route_alias,
                    target_model_id=non_mtp_ids[0],
                    role_tier=ModelRoleTier.FAST_BATCH,
                    estimated_weights_gb=8.0,
                    qpm_limit=30,
                    tpm_limit=60000,
                    max_context_tokens=8192,
                    databricks_prod_equivalent="databricks-meta-llama-3-1-8b-instruct",
                    license_class=LicenseComplianceClass.APACHE_2_0,
                    allow_standalone=True,
                )
            ]
        )

    sink = DeltaInferenceSink(tmp_path / "live_inference_logs")
    upstream = RapidMlxUpstreamClient(base_url=cfg.upstream_mlx_base_url, timeout_sec=60.0)
    app = create_app(
        platform_config=cfg,
        route_registry=live_registry,
        delta_sink=sink,
        upstream_client=upstream,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),  # type: ignore[arg-type]
            base_url="http://127.0.0.1:4000",
        ) as client:
            health_resp = await client.get("/healthz")
            assert health_resp.status_code == 200
            assert health_resp.json()["upstream_reachable"] is True

            resp = await client.post(
                "/v1/chat/completions",
                headers={
                    "X-Databricks-Requester": "m1-live-smoke",
                    "X-Request-Tags": '{"suite":"m1-live","env":"local"}',
                },
                json={
                    "model": route_alias,
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "Reply with the single word OK."}],
                },
            )
    finally:
        await upstream.aclose()

    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == route_alias
    choices = body.get("choices", [])
    assert choices and choices[0]["message"]["content"].strip()

    committed = sink.read_records()
    assert len(committed) == 1
    row = committed[0]
    assert row.status_code == 200
    assert row.requester == "m1-live-smoke"
    assert row.destination_name == route_alias
    assert row.destination_type == DestinationType.LOCAL_OPEN_WEIGHT
    assert row.request_tags == {"suite": "m1-live", "env": "local"}
    assert row.total_tokens == row.prompt_tokens + row.completion_tokens
    assert row.total_tokens > 0
    assert 0 <= row.time_to_first_byte_ms <= row.latency_ms
