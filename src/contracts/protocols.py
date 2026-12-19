"""Canonical L0 typing.Protocol interfaces for databricks-local-platform-mirror."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from src.contracts.health import ServiceHealthProbe
from src.contracts.inference_log import GatewayInferenceRecord
from src.contracts.rate_limit import RateLimitDecision
from src.contracts.routing import ModelRoutePolicy


@runtime_checkable
class InferenceGatewayProtocol(Protocol):
    """Dispatches OpenAI-compatible inference requests through route policies."""

    async def invoke(
        self,
        *,
        route_alias: str,
        payload: Mapping[str, object],
        requester: str,
        request_tags: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, object], GatewayInferenceRecord]: ...

    def list_routes(self) -> Sequence[ModelRoutePolicy]: ...


@runtime_checkable
class InferenceLogSinkProtocol(Protocol):
    """Persists Unity Gateway Zerobus inference records (e.g., Delta Lake)."""

    def append(self, records: Sequence[GatewayInferenceRecord]) -> int: ...

    def flush(self) -> None: ...


@runtime_checkable
class RateLimiterProtocol(Protocol):
    """Evaluates QPM/TPM and guardrail admission decisions per requester and route."""

    def check_and_consume(
        self,
        *,
        requester: str,
        route_alias: str,
        estimated_tokens: int,
    ) -> RateLimitDecision: ...


@runtime_checkable
class PromptRegistryProtocol(Protocol):
    """Registers and resolves versioned prompts against MLflow 3 / Unity Catalog."""

    def register_prompt(
        self,
        *,
        name: str,
        template: str,
        tags: Mapping[str, str] | None = None,
    ) -> str: ...

    def load_prompt(self, *, name: str, alias: str = "production") -> str: ...


@runtime_checkable
class HealthProbeProtocol(Protocol):
    """Executes non-mutating health probes for local or remote services."""

    async def probe(self) -> ServiceHealthProbe: ...
