"""MLflow 3 ResponsesAgent smoke harness with 3-span OTel tracing and Phoenix OTLP bridge."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Generator, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

import httpx
import mlflow
import mlflow.tracking.fluent as mlflow_fluent
from mlflow.entities import SpanType
from mlflow.pyfunc.model import ResponsesAgent
from mlflow.tracking import MlflowClient
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.contracts.platform import PlatformConfig
from src.harnesses.otel_exporter import (
    PhoenixExportMetrics,
    phoenix_mlflow_trace_bridge,
    validate_phoenix_otlp_endpoint,
)

__all__ = [
    "CompletionBackend",
    "DeterministicOfflineBackend",
    "PlatformSmokeResponsesAgent",
    "ResponsesAgentSmokeReceipt",
    "UnityGatewayHttpBackend",
    "run_responses_agent_smoke",
]

_HEX32_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_REQUIRED_OUTPUT_ITEM_TYPES: tuple[str, ...] = (
    "function_call",
    "function_call_output",
    "message",
)
_MLFLOW_RESTORE_ENV_KEYS: tuple[str, ...] = (
    "MLFLOW_TRACKING_URI",
    "MLFLOW_REGISTRY_URI",
    "MLFLOW_EXPERIMENT_ID",
    "MLFLOW_EXPERIMENT_NAME",
)


@runtime_checkable
class CompletionBackend(Protocol):
    """Protocol for chat-completion backends invoked by ``PlatformSmokeResponsesAgent``."""

    @property
    def model_alias(self) -> str:
        """Logical model route alias served by this backend."""
        ...

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        model: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        """Generate assistant text for the given OpenAI-style chat messages."""
        ...


class DeterministicOfflineBackend:
    """Zero-network deterministic completion backend for offline M2 verification."""

    def __init__(
        self,
        *,
        model_alias: str = "edge-router-local",
        response_prefix: str = "Platform mirror verification",
    ) -> None:
        if not model_alias.strip():
            msg = "model_alias must be a non-empty string."
            raise ValueError(msg)
        self._model_alias = model_alias.strip()
        self._response_prefix = response_prefix
        self._call_count = 0

    @property
    def model_alias(self) -> str:
        """Logical model route alias served by this backend."""
        return self._model_alias

    @property
    def call_count(self) -> int:
        """Number of completion calls executed."""
        return self._call_count

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        model: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        """Return a deterministic synthesis without any network or disk I/O."""
        _ = (max_tokens, temperature)
        self._call_count += 1
        active_model = (model or self._model_alias).strip()
        user_text = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_text = str(msg.get("content", "")).strip()
                break
        if not user_text and messages:
            user_text = str(messages[-1].get("content", "")).strip()
        return f"{self._response_prefix} [{active_model}]: {user_text or 'ok'}"


class UnityGatewayHttpBackend:
    """HTTP completion backend calling ``{gateway_base_url}/chat/completions``."""

    def __init__(
        self,
        *,
        gateway_base_url: str | None = None,
        model_alias: str = "edge-router-local",
        requester: str = "m2-responses-agent-smoke",
        request_tags: Mapping[str, str] | None = None,
        timeout_sec: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not model_alias.strip():
            msg = "model_alias must be a non-empty string."
            raise ValueError(msg)
        raw_base = (
            gateway_base_url if gateway_base_url is not None else PlatformConfig().gateway_base_url
        )
        self._gateway_base_url = raw_base.rstrip("/")
        self._completions_url = f"{self._gateway_base_url}/chat/completions"
        self._model_alias = model_alias.strip()
        self._requester = requester.strip() or "m2-responses-agent-smoke"
        self._request_tags = dict(request_tags) if request_tags else {}
        self._client = httpx.Client(timeout=timeout_sec, transport=transport)

    @property
    def model_alias(self) -> str:
        """Logical model route alias routed through Unity Gateway."""
        return self._model_alias

    @property
    def gateway_base_url(self) -> str:
        """Normalized Unity Gateway base URL (without trailing slash)."""
        return self._gateway_base_url

    @property
    def completions_url(self) -> str:
        """Full chat-completions endpoint URL."""
        return self._completions_url

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        model: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        """POST an OpenAI chat-completions request to Unity Gateway and extract assistant text."""
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "X-Databricks-Requester": self._requester,
        }
        if self._request_tags:
            headers["X-Request-Tags"] = json.dumps(self._request_tags, sort_keys=True)

        payload: dict[str, Any] = {
            "model": (model or self._model_alias).strip(),
            "messages": [dict(m) for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        response = self._client.post(self._completions_url, json=payload, headers=headers)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, Mapping):
            msg = "Unity Gateway returned a non-object JSON payload."
            raise ValueError(msg)
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            msg = "Unity Gateway response missing non-empty 'choices' list."
            raise ValueError(msg)
        first_choice = choices[0]
        if not isinstance(first_choice, Mapping):
            msg = "Unity Gateway response choice is not a JSON object."
            raise ValueError(msg)
        message_obj = first_choice.get("message")
        if not isinstance(message_obj, Mapping):
            msg = "Unity Gateway response choice missing 'message' object."
            raise ValueError(msg)
        content = message_obj.get("content")
        if not isinstance(content, str):
            msg = "Unity Gateway response message missing string 'content'."
            raise ValueError(msg)
        return content

    def close(self) -> None:
        """Close the underlying ``httpx.Client``."""
        self._client.close()

    def __enter__(self) -> UnityGatewayHttpBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _extract_prompt_text(request: ResponsesAgentRequest) -> str:
    """Extract the latest user text prompt from a ``ResponsesAgentRequest``."""
    for item in reversed(request.input):
        role = getattr(item, "role", None)
        if role != "user":
            continue
        content = getattr(item, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, Mapping):
                    text_val = block.get("text")
                    if isinstance(text_val, str) and text_val.strip():
                        parts.append(text_val.strip())
                else:
                    text_val = getattr(block, "text", None)
                    if isinstance(text_val, str) and text_val.strip():
                        parts.append(text_val.strip())
            if parts:
                return " ".join(parts)
    return "Verify platform mirror topology."


class PlatformSmokeResponsesAgent(ResponsesAgent):
    """MLflow 3 ``ResponsesAgent`` emitting a 3-span ``AGENT -> TOOL -> LLM`` trace hierarchy."""

    TOOL_NAME: str = "lookup_platform_route"

    def __init__(
        self,
        backend: CompletionBackend | None = None,
        *,
        model_alias: str | None = None,
        platform_config: PlatformConfig | None = None,
        stream_chunk_size: int = 24,
    ) -> None:
        if stream_chunk_size < 1:
            msg = f"stream_chunk_size must be >= 1, got {stream_chunk_size}."
            raise ValueError(msg)
        self._platform_config = platform_config or PlatformConfig()
        self._backend: CompletionBackend = (
            backend
            if backend is not None
            else DeterministicOfflineBackend(model_alias=model_alias or "edge-router-local")
        )
        self._model_alias = (model_alias or self._backend.model_alias).strip()
        self._stream_chunk_size = stream_chunk_size

    @property
    def backend(self) -> CompletionBackend:
        """Active completion backend."""
        return self._backend

    @property
    def model_alias(self) -> str:
        """Model route alias used by this agent."""
        return self._model_alias

    @mlflow.trace(name="lookup_platform_route", span_type=SpanType.TOOL)
    def _run_platform_lookup_tool(self, *, query: str, route_alias: str) -> str:
        """Deterministic platform route-metadata lookup traced as ``SpanType.TOOL``."""
        result = {
            "route_alias": route_alias,
            "gateway_base_url": self._platform_config.gateway_base_url,
            "phoenix_otlp_endpoint": self._platform_config.phoenix_otlp_endpoint,
            "query_echo": query,
        }
        return json.dumps(result, sort_keys=True)

    @mlflow.trace(name="gateway_chat_completion", span_type=SpanType.LLM)
    def _invoke_completion_backend(
        self,
        *,
        user_prompt: str,
        tool_output: str,
    ) -> str:
        """Invoke the configured completion backend traced as ``SpanType.LLM``."""
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are the Databricks local platform mirror smoke agent. "
                    f"Tool context: {tool_output}"
                ),
            },
            {"role": "user", "content": user_prompt},
        ]
        return self._backend.complete(
            messages=messages,
            model=self._model_alias,
            max_tokens=256,
            temperature=0.0,
        )

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """Execute ``AGENT -> TOOL -> LLM`` pipeline and return Responses output items."""
        user_prompt = _extract_prompt_text(request)
        run_tag = uuid4().hex[:12]
        call_id = f"call_{run_tag}"
        fc_id = f"fc_{run_tag}"
        msg_id = f"msg_{run_tag}"

        tool_args_json = json.dumps(
            {"query": user_prompt, "route_alias": self._model_alias},
            sort_keys=True,
        )
        tool_output = self._run_platform_lookup_tool(
            query=user_prompt,
            route_alias=self._model_alias,
        )
        assistant_text = self._invoke_completion_backend(
            user_prompt=user_prompt,
            tool_output=tool_output,
        )

        output_items: list[dict[str, Any]] = [
            self.create_function_call_item(
                id=fc_id,
                call_id=call_id,
                name=self.TOOL_NAME,
                arguments=tool_args_json,
            ),
            self.create_function_call_output_item(
                call_id=call_id,
                output=tool_output,
            ),
            self.create_text_output_item(
                text=assistant_text,
                id=msg_id,
            ),
        ]
        return ResponsesAgentResponse(
            output=output_items,  # type: ignore[arg-type]
            custom_outputs={
                "model_alias": self._model_alias,
                "tool_name": self.TOOL_NAME,
            },
        )

    def predict_stream(
        self,
        request: ResponsesAgentRequest,
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """Stream ``function_call``, ``function_call_output``, text deltas, and ``message``."""
        user_prompt = _extract_prompt_text(request)
        run_tag = uuid4().hex[:12]
        call_id = f"call_{run_tag}"
        fc_id = f"fc_{run_tag}"
        msg_id = f"msg_{run_tag}"

        tool_args_json = json.dumps(
            {"query": user_prompt, "route_alias": self._model_alias},
            sort_keys=True,
        )
        fn_call_item = self.create_function_call_item(
            id=fc_id,
            call_id=call_id,
            name=self.TOOL_NAME,
            arguments=tool_args_json,
        )
        yield ResponsesAgentStreamEvent.model_validate(
            {"type": "response.output_item.done", "item": fn_call_item}
        )

        tool_output = self._run_platform_lookup_tool(
            query=user_prompt,
            route_alias=self._model_alias,
        )
        fn_output_item = self.create_function_call_output_item(
            call_id=call_id,
            output=tool_output,
        )
        yield ResponsesAgentStreamEvent.model_validate(
            {"type": "response.output_item.done", "item": fn_output_item}
        )

        assistant_text = self._invoke_completion_backend(
            user_prompt=user_prompt,
            tool_output=tool_output,
        )
        for offset in range(0, len(assistant_text), self._stream_chunk_size):
            chunk = assistant_text[offset : offset + self._stream_chunk_size]
            yield ResponsesAgentStreamEvent.model_validate(
                self.create_text_delta(delta=chunk, item_id=msg_id)
            )

        text_item = self.create_text_output_item(text=assistant_text, id=msg_id)
        yield ResponsesAgentStreamEvent.model_validate(
            {"type": "response.output_item.done", "item": text_item}
        )


class ResponsesAgentSmokeReceipt(BaseModel):
    """Frozen UTC-validated receipt produced by ``run_responses_agent_smoke``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    experiment_name: str = Field(min_length=1)
    tracking_uri: str = Field(min_length=1)
    phoenix_otlp_endpoint: str = Field(min_length=1)
    phoenix_project_name: str = Field(min_length=1)
    model_alias: str = Field(min_length=1)
    mlflow_trace_id: str = Field(min_length=1)
    otel_trace_id_hex: str = Field(min_length=32, max_length=32)
    output_item_types: tuple[str, ...]
    stream_delta_count: int = Field(ge=0)
    assistant_text: str = Field(min_length=1)
    span_count_exported: int = Field(ge=0)
    export_metrics: PhoenixExportMetrics
    passed: bool
    generated_at_utc: datetime

    @field_validator("otel_trace_id_hex")
    @classmethod
    def _validate_otel_trace_id_hex(cls, value: str) -> str:
        if not _HEX32_PATTERN.fullmatch(value):
            msg = f"otel_trace_id_hex must be 32 lowercase hex characters; got {value!r}."
            raise ValueError(msg)
        return value

    @field_validator("generated_at_utc")
    @classmethod
    def _validate_utc_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            msg = "generated_at_utc must be timezone-aware UTC."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_passed_invariant(self) -> ResponsesAgentSmokeReceipt:
        has_all_items = all(
            item_type in self.output_item_types for item_type in _REQUIRED_OUTPUT_ITEM_TYPES
        )
        export_ok = (
            self.span_count_exported >= 3
            and self.export_metrics.spans_exported >= 3
            and self.export_metrics.failed_exports == 0
        )
        expected_passed = has_all_items and export_ok
        if self.passed != expected_passed:
            msg = (
                f"passed={self.passed} violates smoke receipt invariant: expected "
                f"{expected_passed} (has_all_items={has_all_items}, export_ok={export_ok})."
            )
            raise ValueError(msg)
        return self

    @property
    def has_streaming_deltas(self) -> bool:
        """Whether at least one ``response.output_text.delta`` event was observed."""
        return self.stream_delta_count > 0


def _extract_assistant_text(response: ResponsesAgentResponse) -> str:
    for item in reversed(response.output):
        item_dict = item.model_dump() if hasattr(item, "model_dump") else dict(item)
        if item_dict.get("type") != "message":
            continue
        content = item_dict.get("content")
        if isinstance(content, list):
            parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, Mapping) and isinstance(block.get("text"), str)
            ]
            joined = "".join(parts).strip()
            if joined:
                return joined
        elif isinstance(content, str) and content.strip():
            return content.strip()
    return ""


def _resolve_otel_trace_id_hex(mlflow_trace_id: str) -> str:
    candidate = mlflow_trace_id.removeprefix("tr-").lower()
    if _HEX32_PATTERN.fullmatch(candidate):
        return candidate
    trace_obj = mlflow.get_trace(mlflow_trace_id)
    if trace_obj is not None and trace_obj.data.spans:
        span_trace_id = trace_obj.data.spans[0].trace_id
        normalized = str(span_trace_id).removeprefix("tr-").lower()
        if _HEX32_PATTERN.fullmatch(normalized):
            return normalized
    msg = f"Unable to resolve 32-char hex OTel trace_id from MLflow trace {mlflow_trace_id!r}."
    raise RuntimeError(msg)


def _derive_sqlite_artifact_location(tracking_uri: str) -> str | None:
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return None
    raw_db_path = tracking_uri.removeprefix(prefix)
    if not raw_db_path or raw_db_path == ":memory:":
        return None
    artifact_dir = Path(raw_db_path).resolve().parent / "mlartifacts"
    return artifact_dir.as_uri()


def _ensure_experiment_selected(*, experiment_name: str, tracking_uri: str) -> None:
    client = MlflowClient(tracking_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is None:
        artifact_location = _derive_sqlite_artifact_location(tracking_uri)
        if artifact_location is not None:
            exp_id = client.create_experiment(
                name=experiment_name,
                artifact_location=artifact_location,
            )
            mlflow.set_experiment(experiment_id=exp_id)
            return
    mlflow.set_experiment(experiment_name)


def run_responses_agent_smoke(
    *,
    prompt: str = "Verify local Databricks platform mirror topology.",
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
    experiment_name: str = "m2-responses-agent-smoke",
    phoenix_otlp_endpoint: str | None = None,
    phoenix_project_name: str = "databricks-local-platform-mirror",
    backend: CompletionBackend | None = None,
    exporter_transport: httpx.BaseTransport | None = None,
    compress_gzip: bool = False,
    verify_stream: bool = True,
    platform_config: PlatformConfig | None = None,
) -> ResponsesAgentSmokeReceipt:
    """Run ``PlatformSmokeResponsesAgent`` under URI-scoped MLflow + Phoenix OTLP bridge.

    Unconditionally flushes MLflow async trace logging and restores prior MLflow tracking
    and registry URIs in ``finally`` so callers leave zero repo-root MLflow artifacts.
    """
    cfg = platform_config or PlatformConfig()
    target_tracking_uri = tracking_uri or cfg.mlflow_tracking_uri
    target_registry_uri = registry_uri or target_tracking_uri
    target_phoenix_endpoint = validate_phoenix_otlp_endpoint(
        phoenix_otlp_endpoint or cfg.phoenix_otlp_endpoint
    )
    active_backend: CompletionBackend = backend or DeterministicOfflineBackend()

    prior_tracking_uri = mlflow.get_tracking_uri()
    prior_registry_uri = mlflow.get_registry_uri()
    prior_active_experiment_id = mlflow_fluent._active_experiment_id
    prior_mlflow_env = {key: os.environ.get(key) for key in _MLFLOW_RESTORE_ENV_KEYS}

    try:
        mlflow.set_tracking_uri(target_tracking_uri)
        mlflow.set_registry_uri(target_registry_uri)
        _ensure_experiment_selected(
            experiment_name=experiment_name,
            tracking_uri=target_tracking_uri,
        )

        with phoenix_mlflow_trace_bridge(
            endpoint=target_phoenix_endpoint,
            project_name=phoenix_project_name,
            compress_gzip=compress_gzip,
            transport=exporter_transport,
        ) as exporter:
            agent = PlatformSmokeResponsesAgent(
                backend=active_backend,
                platform_config=cfg,
            )
            request = ResponsesAgentRequest(
                input=[{"role": "user", "content": prompt}],  # type: ignore[list-item]
            )
            response = agent.predict(request)
            mlflow_trace_id = mlflow.get_last_active_trace_id()
            if not mlflow_trace_id:
                msg = "MLflow did not record an active trace_id for PlatformSmokeResponsesAgent."
                raise RuntimeError(msg)
            otel_trace_id_hex = _resolve_otel_trace_id_hex(mlflow_trace_id)

            stream_delta_count = 0
            if verify_stream:
                stream_events = list(agent.predict_stream(request))
                stream_delta_count = sum(
                    1 for event in stream_events if event.type == "response.output_text.delta"
                )

        metrics_snapshot = exporter.metrics
        output_item_types = tuple(str(getattr(item, "type", "")) for item in response.output)
        assistant_text = _extract_assistant_text(response)
        has_all_items = all(
            item_type in output_item_types for item_type in _REQUIRED_OUTPUT_ITEM_TYPES
        )
        export_ok = metrics_snapshot.spans_exported >= 3 and metrics_snapshot.failed_exports == 0

        return ResponsesAgentSmokeReceipt(
            experiment_name=experiment_name,
            tracking_uri=target_tracking_uri,
            phoenix_otlp_endpoint=target_phoenix_endpoint,
            phoenix_project_name=phoenix_project_name,
            model_alias=agent.model_alias,
            mlflow_trace_id=mlflow_trace_id,
            otel_trace_id_hex=otel_trace_id_hex,
            output_item_types=output_item_types,
            stream_delta_count=stream_delta_count,
            assistant_text=assistant_text,
            span_count_exported=metrics_snapshot.spans_exported,
            export_metrics=metrics_snapshot,
            passed=has_all_items and export_ok,
            generated_at_utc=datetime.now(tz=UTC),
        )
    finally:
        with suppress(Exception):
            mlflow.flush_trace_async_logging()
        try:
            mlflow.set_tracking_uri(prior_tracking_uri)
            mlflow.set_registry_uri(prior_registry_uri)
        finally:
            mlflow_fluent._active_experiment_id = prior_active_experiment_id
            for env_key, env_val in prior_mlflow_env.items():
                if env_val is None:
                    os.environ.pop(env_key, None)
                else:
                    os.environ[env_key] = env_val
