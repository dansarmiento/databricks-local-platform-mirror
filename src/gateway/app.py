"""FastAPI local Unity Gateway mirror (127.0.0.1:4000) implementing InferenceGatewayProtocol."""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from src.config import load_platform_config
from src.contracts.enums import DestinationType, RateLimitKind
from src.contracts.inference_log import GatewayInferenceRecord
from src.contracts.platform import PlatformConfig
from src.contracts.protocols import InferenceLogSinkProtocol, RateLimiterProtocol
from src.contracts.routing import ModelRoutePolicy
from src.gateway.guardrails import GatewayGuardrailEngine, extract_payload_strings
from src.gateway.rate_limiter import TokenBucketSlidingWindowRateLimiter
from src.gateway.route_registry import (
    RouteNotFoundError,
    RouteRegistry,
    SidecarRouteForbiddenError,
)
from src.gateway.upstream_client import (
    RapidMlxUpstreamClient,
    UpstreamClientProtocol,
    UpstreamConnectionError,
    UpstreamHttpError,
    UpstreamStreamEvent,
    UpstreamTimeoutError,
)
from src.storage.delta_inference_sink import DeltaInferenceSink

DEFAULT_ROUTES_YAML_PATH: Path = (
    Path(__file__).resolve().parents[2] / "config" / "gateway_routes.yaml"
)


def parse_requester_header(raw_header: str | None) -> str:
    """Resolve requester identity from X-Databricks-Requester (defaulting to 'anonymous')."""
    if raw_header is None:
        return "anonymous"
    cleaned = raw_header.strip()
    return cleaned if cleaned else "anonymous"


def parse_request_tags_header(raw_header: str | None) -> tuple[dict[str, str], list[str]]:
    """Parse X-Request-Tags as a JSON object or comma-separated k=v pairs without crashing."""
    if raw_header is None or not raw_header.strip():
        return ({}, [])

    text = raw_header.strip()
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return ({}, ["INVALID_REQUEST_TAGS_HEADER"])
        if not isinstance(parsed, dict):
            return ({}, ["INVALID_REQUEST_TAGS_HEADER"])
        tags: dict[str, str] = {}
        for k, v in parsed.items():
            key_str = str(k).strip()
            if not key_str or v is None:
                return ({}, ["INVALID_REQUEST_TAGS_HEADER"])
            tags[key_str] = str(v)
        return (tags, [])

    tags = {}
    for pair in text.split(","):
        segment = pair.strip()
        if not segment:
            continue
        if "=" not in segment:
            return ({}, ["INVALID_REQUEST_TAGS_HEADER"])
        key_part, val_part = segment.split("=", 1)
        key_clean = key_part.strip()
        val_clean = val_part.strip()
        if not key_clean:
            return ({}, ["INVALID_REQUEST_TAGS_HEADER"])
        tags[key_clean] = val_clean
    return (tags, [])


def estimate_request_tokens(payload: Mapping[str, object]) -> int:
    """Deterministically estimate pre-call prompt token count (~4 chars/token, >= 1)."""
    char_count = sum(len(text) for text in extract_payload_strings(payload))
    return max(1, math.ceil(char_count / 4))


def _coerce_non_neg_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def extract_usage_tokens(
    response_payload: Mapping[str, object],
) -> tuple[int, int, int, list[str]]:
    """Extract C3-compliant (prompt, completion, total, error_codes) from an OpenAI response."""
    raw_usage = response_payload.get("usage")
    if not isinstance(raw_usage, Mapping):
        return (0, 0, 0, [])

    prompt = _coerce_non_neg_int(raw_usage.get("prompt_tokens"))
    completion = _coerce_non_neg_int(raw_usage.get("completion_tokens"))
    if prompt is None or completion is None:
        return (0, 0, 0, ["USAGE_MALFORMED"])

    expected_total = prompt + completion
    reported_total = _coerce_non_neg_int(raw_usage.get("total_tokens"))
    error_codes: list[str] = []
    if reported_total is not None and reported_total != expected_total:
        error_codes.append("USAGE_NORMALIZED")
    return (prompt, completion, expected_total, error_codes)


def _error_payload(
    code: str,
    message: str,
    *,
    error_type: str = "gateway_error",
) -> dict[str, object]:
    return {
        "error": {
            "code": code,
            "type": error_type,
            "message": message,
        }
    }


def _rewrite_public_model_alias(
    payload: Mapping[str, object],
    route_alias: str,
) -> dict[str, object]:
    rewritten = dict(payload)
    rewritten["model"] = route_alias
    return rewritten


def _extract_delta_text(chunk: Mapping[str, object]) -> str:
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return ""
    fragments: list[str] = []
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        delta = choice.get("delta")
        if isinstance(delta, Mapping):
            content = delta.get("content")
            if isinstance(content, str):
                fragments.append(content)
    return "".join(fragments)


@dataclass(frozen=True)
class _InvokeOutcome:
    status_code: int
    body: dict[str, object]
    record: GatewayInferenceRecord
    retry_after_sec: float = 0.0


@dataclass(frozen=True)
class _StreamSetup:
    status_code: int
    request_id: str
    invocation_id: str
    retry_after_sec: float
    error_body: dict[str, object] | None = None
    stream_generator: AsyncIterator[str] | None = None
    _close_hook: Callable[[], Awaitable[None]] | None = None

    async def aclose(self) -> None:
        """Close any eagerly opened upstream iterator or unstarted stream generator."""
        if self.stream_generator is not None:
            gen_aclose = getattr(self.stream_generator, "aclose", None)
            if callable(gen_aclose):
                with suppress(Exception):
                    await gen_aclose()  # type: ignore[misc]
        if self._close_hook is not None:
            with suppress(Exception):
                await self._close_hook()


class UnityGatewayService:
    """Core Unity Gateway service implementing InferenceGatewayProtocol + SSE streaming."""

    def __init__(
        self,
        *,
        route_registry: RouteRegistry,
        rate_limiter: RateLimiterProtocol,
        guardrails: GatewayGuardrailEngine,
        delta_sink: InferenceLogSinkProtocol,
        upstream_client: UpstreamClientProtocol,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._registry = route_registry
        self._rate_limiter = rate_limiter
        self._guardrails = guardrails
        self._delta_sink = delta_sink
        self._upstream_client = upstream_client
        self._clock = clock

    @property
    def route_registry(self) -> RouteRegistry:
        return self._registry

    @property
    def upstream_client(self) -> UpstreamClientProtocol:
        return self._upstream_client

    @property
    def delta_sink(self) -> InferenceLogSinkProtocol:
        return self._delta_sink

    def list_routes(self) -> Sequence[ModelRoutePolicy]:
        """Return standalone public route policies (excluding internal sidecars)."""
        return self._registry.list_public_routes()

    def is_delta_sink_healthy(self) -> bool:
        """Query sink health non-mutatingly (defaults to True for minimal protocol doubles)."""
        health_fn = getattr(self._delta_sink, "is_healthy", None)
        if callable(health_fn):
            try:
                return bool(health_fn())
            except Exception:
                return False
        return True

    def _safe_log_record(self, record: GatewayInferenceRecord) -> None:
        """Append and flush a C3 record, failing open with stderr warning on sink I/O errors."""
        try:
            self._delta_sink.append([record])
            self._delta_sink.flush()
        except Exception as exc:
            sys.stderr.write(
                f"[unity-gateway] WARNING: failed to flush Delta inference record "
                f"request_id={record.request_id}: {exc}\n"
            )
            sys.stderr.flush()

    def _peek_limits(self, *, requester: str, route_alias: str) -> tuple[int, int]:
        peek_fn = getattr(self._rate_limiter, "peek_remaining", None)
        if callable(peek_fn):
            result = peek_fn(requester=requester, route_alias=route_alias)
            if isinstance(result, tuple) and len(result) == 2:
                return (int(result[0]), int(result[1]))
        return (0, 0)

    def _reconcile_tokens(
        self,
        *,
        requester: str,
        route_alias: str,
        estimated_tokens: int,
        actual_tokens: int,
        started_at: float | None = None,
    ) -> None:
        reconcile_fn = getattr(self._rate_limiter, "reconcile_tokens", None)
        if callable(reconcile_fn):
            reconcile_fn(
                requester=requester,
                route_alias=route_alias,
                estimated_tokens=estimated_tokens,
                actual_tokens=actual_tokens,
                started_at=started_at,
            )

    def _build_record(
        self,
        *,
        request_id: str,
        invocation_id: str,
        request_tags: Mapping[str, str],
        status_code: int,
        latency_ms: int,
        ttfb_ms: int,
        payload: Mapping[str, object],
        response_payload: Mapping[str, object] | str,
        destination_name: str,
        destination_model: str,
        logging_error_codes: Sequence[str],
        requester: str,
        prompt_tokens: int,
        completion_tokens: int,
        blocked: bool = False,
    ) -> GatewayInferenceRecord:
        safe_ttfb = int(max(0, ttfb_ms))
        safe_latency = int(max(safe_ttfb, latency_ms))
        safe_prompt = int(max(0, prompt_tokens))
        safe_completion = int(max(0, completion_tokens))
        safe_dest_name = destination_name.strip() if destination_name.strip() else "unknown"
        safe_dest_model = destination_model.strip() if destination_model.strip() else "UNRESOLVED"

        return GatewayInferenceRecord(
            request_id=request_id,
            invocation_id=invocation_id,
            request_tags=dict(request_tags),
            event_time=datetime.now(tz=UTC),
            status_code=status_code,
            sampling_fraction=1.0,
            latency_ms=safe_latency,
            time_to_first_byte_ms=safe_ttfb,
            request=self._guardrails.redact_payload_for_log(payload, blocked=blocked),
            response=self._guardrails.redact_response_for_log(response_payload),
            destination_type=DestinationType.LOCAL_OPEN_WEIGHT,
            destination_name=safe_dest_name,
            destination_model=safe_dest_model,
            logging_error_codes=list(logging_error_codes),
            requester=requester,
            prompt_tokens=safe_prompt,
            completion_tokens=safe_completion,
            total_tokens=safe_prompt + safe_completion,
        )

    def _run_admission(
        self,
        *,
        route_alias: str,
        payload: Mapping[str, object],
        requester: str,
        request_tags: Mapping[str, str],
        request_id: str,
        invocation_id: str,
        base_error_codes: list[str],
        started_at: float,
    ) -> tuple[ModelRoutePolicy, int, float] | _InvokeOutcome:
        # 1. Route lookup
        try:
            policy = self._registry.resolve(route_alias)
        except RouteNotFoundError:
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            body = _error_payload("ROUTE_NOT_FOUND", f"Unknown model route alias: {route_alias!r}")
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=404,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=route_alias or "unknown",
                destination_model="UNRESOLVED",
                logging_error_codes=[*base_error_codes, "ROUTE_NOT_FOUND"],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
            )
            self._safe_log_record(record)
            return _InvokeOutcome(status_code=404, body=body, record=record)
        except SidecarRouteForbiddenError as exc:
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            body = _error_payload(
                "SIDECAR_ROUTE_FORBIDDEN",
                f"Route alias {route_alias!r} is an internal sidecar and cannot be called.",
            )
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=403,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=exc.policy.route_alias,
                destination_model=exc.policy.target_model_id,
                logging_error_codes=[*base_error_codes, "SIDECAR_ROUTE_FORBIDDEN"],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
            )
            self._safe_log_record(record)
            return _InvokeOutcome(status_code=403, body=body, record=record)

        # 2. Input Guardrails BEFORE Rate Limiter (blocked calls never burn QPM/TPM)
        rem_qpm, rem_tpm = self._peek_limits(requester=requester, route_alias=policy.route_alias)
        guard_decision = self._guardrails.evaluate_request(
            payload=payload,
            requester=requester,
            route_alias=policy.route_alias,
            remaining_qpm=rem_qpm,
            remaining_tpm=rem_tpm,
        )
        if not guard_decision.allowed:
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            body = _error_payload(
                RateLimitKind.GUARDRAIL_BLOCKED.value,
                guard_decision.blocked_reason or "Request blocked by gateway input guardrail.",
                error_type="guardrail_error",
            )
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=403,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=policy.route_alias,
                destination_model=policy.target_model_id,
                logging_error_codes=[*base_error_codes, RateLimitKind.GUARDRAIL_BLOCKED.value],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
                blocked=True,
            )
            self._safe_log_record(record)
            return _InvokeOutcome(status_code=403, body=body, record=record)

        # 3. Atomic QPM/TPM Rate Limiter
        estimated_tokens = estimate_request_tokens(payload)
        rate_limit_checked_at = float(self._clock())
        limit_decision = self._rate_limiter.check_and_consume(
            requester=requester,
            route_alias=policy.route_alias,
            estimated_tokens=estimated_tokens,
        )
        if not limit_decision.allowed:
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            code = f"RATE_LIMIT_{limit_decision.limit_kind.value}"
            body = _error_payload(
                code,
                limit_decision.blocked_reason or "Gateway rate limit exceeded.",
                error_type="rate_limit_error",
            )
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=429,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=policy.route_alias,
                destination_model=policy.target_model_id,
                logging_error_codes=[*base_error_codes, code],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
            )
            self._safe_log_record(record)
            return _InvokeOutcome(
                status_code=429,
                body=body,
                record=record,
                retry_after_sec=limit_decision.retry_after_sec,
            )

        return (policy, estimated_tokens, rate_limit_checked_at)

    async def invoke(
        self,
        *,
        route_alias: str,
        payload: Mapping[str, object],
        requester: str,
        request_tags: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, object], GatewayInferenceRecord]:
        """Execute non-streaming gateway pipeline conforming to InferenceGatewayProtocol."""
        outcome = await self._invoke_non_streaming(
            route_alias=route_alias,
            payload=payload,
            requester=requester,
            request_tags=request_tags or {},
            request_id=f"req-{uuid4().hex}",
            invocation_id=f"inv-{uuid4().hex}",
            base_error_codes=[],
        )
        return (outcome.body, outcome.record)

    async def _invoke_non_streaming(
        self,
        *,
        route_alias: str,
        payload: Mapping[str, object],
        requester: str,
        request_tags: Mapping[str, str],
        request_id: str,
        invocation_id: str,
        base_error_codes: list[str],
    ) -> _InvokeOutcome:
        started_at = float(self._clock())
        admission = self._run_admission(
            route_alias=route_alias,
            payload=payload,
            requester=requester,
            request_tags=request_tags,
            request_id=request_id,
            invocation_id=invocation_id,
            base_error_codes=base_error_codes,
            started_at=started_at,
        )
        if isinstance(admission, _InvokeOutcome):
            return admission

        policy, estimated_tokens, rate_limit_checked_at = admission
        upstream_payload = dict(payload)
        upstream_payload["model"] = policy.target_model_id
        upstream_payload["stream"] = False

        try:
            result = await self._upstream_client.chat_completions(
                upstream_payload,
                request_id=request_id,
            )
        except UpstreamTimeoutError as exc:
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            body = _error_payload("UPSTREAM_TIMEOUT", str(exc), error_type="upstream_error")
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=504,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=policy.route_alias,
                destination_model=policy.target_model_id,
                logging_error_codes=[*base_error_codes, "UPSTREAM_TIMEOUT"],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
            )
            self._safe_log_record(record)
            return _InvokeOutcome(status_code=504, body=body, record=record)
        except UpstreamConnectionError as exc:
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            body = _error_payload("UPSTREAM_UNREACHABLE", str(exc), error_type="upstream_error")
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=502,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=policy.route_alias,
                destination_model=policy.target_model_id,
                logging_error_codes=[*base_error_codes, "UPSTREAM_UNREACHABLE"],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
            )
            self._safe_log_record(record)
            return _InvokeOutcome(status_code=502, body=body, record=record)
        except UpstreamHttpError as exc:
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            status = exc.status_code if 400 <= exc.status_code <= 599 else 502
            code = f"UPSTREAM_HTTP_{status}"
            body = _error_payload(code, str(exc), error_type="upstream_error")
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=status,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=policy.route_alias,
                destination_model=policy.target_model_id,
                logging_error_codes=[*base_error_codes, code],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
            )
            self._safe_log_record(record)
            return _InvokeOutcome(status_code=status, body=body, record=record)

        public_response = _rewrite_public_model_alias(result.payload, policy.route_alias)
        prompt_tokens, completion_tokens, total_tokens, usage_errors = extract_usage_tokens(
            result.payload
        )
        if total_tokens > 0:
            self._reconcile_tokens(
                requester=requester,
                route_alias=policy.route_alias,
                estimated_tokens=estimated_tokens,
                actual_tokens=total_tokens,
                started_at=rate_limit_checked_at,
            )

        record = self._build_record(
            request_id=request_id,
            invocation_id=invocation_id,
            request_tags=request_tags,
            status_code=result.status_code,
            latency_ms=result.latency_ms,
            ttfb_ms=result.ttfb_ms,
            payload=payload,
            response_payload=public_response,
            destination_name=policy.route_alias,
            destination_model=policy.target_model_id,
            logging_error_codes=[*base_error_codes, *usage_errors],
            requester=requester,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        self._safe_log_record(record)
        return _InvokeOutcome(status_code=result.status_code, body=public_response, record=record)

    async def invoke_stream(
        self,
        *,
        route_alias: str,
        payload: Mapping[str, object],
        requester: str,
        request_tags: Mapping[str, str],
        request_id: str,
        invocation_id: str,
        base_error_codes: list[str],
    ) -> _StreamSetup:
        """Prepare an SSE stream with upfront checks and guaranteed finally Delta flush."""
        started_at = float(self._clock())
        admission = self._run_admission(
            route_alias=route_alias,
            payload=payload,
            requester=requester,
            request_tags=request_tags,
            request_id=request_id,
            invocation_id=invocation_id,
            base_error_codes=base_error_codes,
            started_at=started_at,
        )
        if isinstance(admission, _InvokeOutcome):
            return _StreamSetup(
                status_code=admission.status_code,
                request_id=request_id,
                invocation_id=invocation_id,
                retry_after_sec=admission.retry_after_sec,
                error_body=admission.body,
            )

        policy, estimated_tokens, rate_limit_checked_at = admission
        upstream_payload = dict(payload)
        upstream_payload["model"] = policy.target_model_id
        upstream_payload["stream"] = True
        existing_stream_opts = upstream_payload.get("stream_options")
        merged_stream_opts: dict[str, object] = (
            dict(existing_stream_opts) if isinstance(existing_stream_opts, Mapping) else {}
        )
        merged_stream_opts["include_usage"] = True
        upstream_payload["stream_options"] = merged_stream_opts

        stream_iter = self._upstream_client.stream_chat_completions(
            upstream_payload,
            request_id=request_id,
        )
        upstream_closed = False

        async def _close_upstream() -> None:
            nonlocal upstream_closed
            if upstream_closed:
                return
            upstream_closed = True
            aclose_fn = getattr(stream_iter, "aclose", None)
            if callable(aclose_fn):
                with suppress(Exception):
                    await aclose_fn()  # type: ignore[misc]

        # Pull the first event eagerly so initial connect/timeout/HTTP errors return proper status.
        first_event: UpstreamStreamEvent | None = None
        try:
            first_event = await anext(stream_iter)
            first_chunk_ts = float(self._clock())
        except StopAsyncIteration:
            first_chunk_ts = float(self._clock())
            first_event = None
            await _close_upstream()
        except UpstreamTimeoutError as exc:
            await _close_upstream()
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            body = _error_payload("UPSTREAM_TIMEOUT", str(exc), error_type="upstream_error")
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=504,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=policy.route_alias,
                destination_model=policy.target_model_id,
                logging_error_codes=[*base_error_codes, "UPSTREAM_TIMEOUT"],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
            )
            self._safe_log_record(record)
            return _StreamSetup(
                status_code=504,
                request_id=request_id,
                invocation_id=invocation_id,
                retry_after_sec=0.0,
                error_body=body,
            )
        except UpstreamConnectionError as exc:
            await _close_upstream()
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            body = _error_payload("UPSTREAM_UNREACHABLE", str(exc), error_type="upstream_error")
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=502,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=policy.route_alias,
                destination_model=policy.target_model_id,
                logging_error_codes=[*base_error_codes, "UPSTREAM_UNREACHABLE"],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
            )
            self._safe_log_record(record)
            return _StreamSetup(
                status_code=502,
                request_id=request_id,
                invocation_id=invocation_id,
                retry_after_sec=0.0,
                error_body=body,
            )
        except UpstreamHttpError as exc:
            await _close_upstream()
            elapsed = int(max(0, round((float(self._clock()) - started_at) * 1000.0)))
            status = exc.status_code if 400 <= exc.status_code <= 599 else 502
            code = f"UPSTREAM_HTTP_{status}"
            body = _error_payload(code, str(exc), error_type="upstream_error")
            record = self._build_record(
                request_id=request_id,
                invocation_id=invocation_id,
                request_tags=request_tags,
                status_code=status,
                latency_ms=elapsed,
                ttfb_ms=elapsed,
                payload=payload,
                response_payload=body,
                destination_name=policy.route_alias,
                destination_model=policy.target_model_id,
                logging_error_codes=[*base_error_codes, code],
                requester=requester,
                prompt_tokens=0,
                completion_tokens=0,
            )
            self._safe_log_record(record)
            return _StreamSetup(
                status_code=status,
                request_id=request_id,
                invocation_id=invocation_id,
                retry_after_sec=0.0,
                error_body=body,
            )

        ttfb_ms = int(max(0, round((first_chunk_ts - started_at) * 1000.0)))

        async def _sse_generator() -> AsyncIterator[str]:
            accumulated_text: list[str] = []
            error_codes: list[str] = list(base_error_codes)
            prompt_tokens = 0
            completion_tokens = 0
            usage_seen = False
            aborted = False

            def _process_event(event: UpstreamStreamEvent) -> str:
                nonlocal prompt_tokens, completion_tokens, usage_seen
                if event.is_done:
                    return "data: [DONE]\n\n"
                if event.parsed_chunk is None:
                    return event.raw_line

                rewritten = _rewrite_public_model_alias(event.parsed_chunk, policy.route_alias)
                delta_text = _extract_delta_text(rewritten)
                if delta_text:
                    accumulated_text.append(delta_text)

                if isinstance(event.parsed_chunk.get("usage"), Mapping):
                    p_tok, c_tok, _tot, u_errs = extract_usage_tokens(event.parsed_chunk)
                    prompt_tokens = p_tok
                    completion_tokens = c_tok
                    usage_seen = True
                    error_codes.extend(u_errs)

                encoded = json.dumps(rewritten, ensure_ascii=True, separators=(",", ":"))
                return f"data: {encoded}\n\n"

            try:
                if first_event is not None:
                    yield _process_event(first_event)
                    if not first_event.is_done:
                        async for event in stream_iter:
                            yield _process_event(event)
                            if event.is_done:
                                break
            except BaseException:
                aborted = True
                if "STREAM_ABORTED" not in error_codes:
                    error_codes.append("STREAM_ABORTED")
                raise
            finally:
                await _close_upstream()

                if not usage_seen and not aborted and "STREAM_USAGE_MISSING" not in error_codes:
                    error_codes.append("STREAM_USAGE_MISSING")

                final_prompt = prompt_tokens if usage_seen else 0
                final_completion = completion_tokens if usage_seen else 0
                final_total = final_prompt + final_completion
                if usage_seen and final_total > 0:
                    self._reconcile_tokens(
                        requester=requester,
                        route_alias=policy.route_alias,
                        estimated_tokens=estimated_tokens,
                        actual_tokens=final_total,
                        started_at=rate_limit_checked_at,
                    )

                end_ts = float(self._clock())
                latency_ms = int(max(ttfb_ms, round((end_ts - started_at) * 1000.0)))
                stream_summary_payload: dict[str, object] = {
                    "object": "chat.completion.stream",
                    "model": policy.route_alias,
                    "content": "".join(accumulated_text),
                    "aborted": aborted,
                }
                record = self._build_record(
                    request_id=request_id,
                    invocation_id=invocation_id,
                    request_tags=request_tags,
                    status_code=200,
                    latency_ms=latency_ms,
                    ttfb_ms=ttfb_ms,
                    payload=payload,
                    response_payload=stream_summary_payload,
                    destination_name=policy.route_alias,
                    destination_model=policy.target_model_id,
                    logging_error_codes=error_codes,
                    requester=requester,
                    prompt_tokens=final_prompt,
                    completion_tokens=final_completion,
                )
                self._safe_log_record(record)

        return _StreamSetup(
            status_code=200,
            request_id=request_id,
            invocation_id=invocation_id,
            retry_after_sec=0.0,
            stream_generator=_sse_generator(),
            _close_hook=_close_upstream,
        )


def create_app(
    *,
    platform_config: PlatformConfig | None = None,
    route_registry: RouteRegistry | None = None,
    rate_limiter: RateLimiterProtocol | None = None,
    guardrails: GatewayGuardrailEngine | None = None,
    delta_sink: InferenceLogSinkProtocol | None = None,
    upstream_client: UpstreamClientProtocol | None = None,
    routes_yaml_path: str | Path | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Create a dependency-injectable FastAPI Unity Gateway app (zero disk/network side effects)."""
    cfg = platform_config or load_platform_config()
    resolved_routes_path = Path(routes_yaml_path) if routes_yaml_path else DEFAULT_ROUTES_YAML_PATH
    registry = route_registry or RouteRegistry.from_yaml(
        resolved_routes_path,
        ram_ceiling_gb=cfg.ram_ceiling_gb,
    )
    limiter: RateLimiterProtocol = rate_limiter or TokenBucketSlidingWindowRateLimiter(
        registry,
        clock=clock,
    )
    guardrail_engine = guardrails or GatewayGuardrailEngine()
    sink: InferenceLogSinkProtocol = delta_sink or DeltaInferenceSink(cfg.delta_inference_table_dir)
    owns_upstream = upstream_client is None
    upstream: UpstreamClientProtocol = upstream_client or RapidMlxUpstreamClient(
        base_url=cfg.upstream_mlx_base_url,
        clock=clock,
    )

    service = UnityGatewayService(
        route_registry=registry,
        rate_limiter=limiter,
        guardrails=guardrail_engine,
        delta_sink=sink,
        upstream_client=upstream,
        clock=clock,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            try:
                sink.flush()
            except Exception as exc:
                sys.stderr.write(f"[unity-gateway] WARNING: shutdown flush failed: {exc}\n")
                sys.stderr.flush()
            if owns_upstream:
                await upstream.aclose()

    fastapi_app = FastAPI(
        title="Databricks Local Unity Gateway Mirror",
        version="0.1.0",
        lifespan=_lifespan,
    )
    fastapi_app.state.gateway_service = service
    fastapi_app.state.platform_config = cfg

    @fastapi_app.get("/healthz")
    async def healthz() -> dict[str, object]:
        upstream_reachable = await service.upstream_client.probe_reachable(timeout_sec=0.5)
        delta_sink_healthy = service.is_delta_sink_healthy()
        status = "ok" if (upstream_reachable and delta_sink_healthy) else "degraded"
        return {
            "status": status,
            "loaded_routes": [route.route_alias for route in service.list_routes()],
            "upstream_reachable": upstream_reachable,
            "delta_sink_healthy": delta_sink_healthy,
        }

    @fastapi_app.get(f"{cfg.gateway_api_prefix}/models")
    async def list_models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [
                service.route_registry.to_public_model_card(policy)
                for policy in service.list_routes()
            ],
        }

    @fastapi_app.post(f"{cfg.gateway_api_prefix}/chat/completions")
    async def chat_completions(request: Request) -> Response:
        try:
            raw_body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content=_error_payload("INVALID_JSON", "Request body must be valid JSON."),
            )

        if not isinstance(raw_body, Mapping):
            return JSONResponse(
                status_code=400,
                content=_error_payload("INVALID_PAYLOAD", "Request body must be a JSON object."),
            )

        raw_model = raw_body.get("model")
        if not isinstance(raw_model, str) or not raw_model.strip():
            return JSONResponse(
                status_code=400,
                content=_error_payload(
                    "MISSING_MODEL",
                    "Field 'model' must be a non-empty string.",
                ),
            )
        route_alias = raw_model.strip()

        raw_messages = raw_body.get("messages")
        if not isinstance(raw_messages, list):
            return JSONResponse(
                status_code=400,
                content=_error_payload("MISSING_MESSAGES", "Field 'messages' must be a list."),
            )

        raw_stream = raw_body.get("stream", False)
        if not isinstance(raw_stream, bool):
            return JSONResponse(
                status_code=422,
                content=_error_payload(
                    "INVALID_STREAM_FLAG",
                    "Field 'stream' must be a boolean.",
                    error_type="validation_error",
                ),
            )

        requester = parse_requester_header(request.headers.get("X-Databricks-Requester"))
        request_tags, header_errors = parse_request_tags_header(
            request.headers.get("X-Request-Tags")
        )
        incoming_req_id = (request.headers.get("X-Request-Id") or "").strip()
        request_id = incoming_req_id if incoming_req_id else f"req-{uuid4().hex}"
        invocation_id = f"inv-{uuid4().hex}"

        is_stream = raw_stream
        if is_stream:
            setup = await service.invoke_stream(
                route_alias=route_alias,
                payload=raw_body,
                requester=requester,
                request_tags=request_tags,
                request_id=request_id,
                invocation_id=invocation_id,
                base_error_codes=header_errors,
            )
            headers: dict[str, str] = {
                "X-Request-Id": setup.request_id,
                "X-Invocation-Id": setup.invocation_id,
            }
            if setup.status_code == 429:
                headers["Retry-After"] = str(max(1, math.ceil(setup.retry_after_sec)))
            if setup.error_body is not None or setup.stream_generator is None:
                await setup.aclose()
                return JSONResponse(
                    status_code=setup.status_code,
                    content=setup.error_body
                    or _error_payload("STREAM_ERROR", "Unable to initialize SSE stream."),
                    headers=headers,
                )
            return StreamingResponse(
                setup.stream_generator,
                status_code=200,
                media_type="text/event-stream",
                headers=headers,
            )

        outcome = await service._invoke_non_streaming(
            route_alias=route_alias,
            payload=raw_body,
            requester=requester,
            request_tags=request_tags,
            request_id=request_id,
            invocation_id=invocation_id,
            base_error_codes=header_errors,
        )
        response_headers: dict[str, str] = {
            "X-Request-Id": outcome.record.request_id,
            "X-Invocation-Id": outcome.record.invocation_id,
        }
        if outcome.status_code == 429:
            response_headers["Retry-After"] = str(max(1, math.ceil(outcome.retry_after_sec)))

        return JSONResponse(
            status_code=outcome.status_code,
            content=outcome.body,
            headers=response_headers,
        )

    return fastapi_app


app = create_app()
