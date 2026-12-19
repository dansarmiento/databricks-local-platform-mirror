"""Contract C7: ParitySmokeReceipt (L0 frozen)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.contracts.enums import RuntimeEnv, ServiceStatus
from src.contracts.health import ServiceHealthProbe

OPTIONAL_PROBE_SERVICES: frozenset[str] = frozenset({"rapid-mlx", "rapid_mlx"})


class ParitySmokeReceipt(BaseModel):
    """C7 immutable platform parity smoke verification receipt."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    run_id: str = Field(min_length=1)
    env: RuntimeEnv
    probes: list[ServiceHealthProbe] = Field(min_length=1)
    databases_verified: list[str]
    prompt_registry_verified: bool
    otel_trace_verified: bool
    mcp_streamable_http_verified: bool
    free_edition_quota_ok: bool
    passed: bool
    generated_at_utc: datetime

    @field_validator("generated_at_utc")
    @classmethod
    def _validate_utc_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            msg = "generated_at_utc must be timezone-aware UTC."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_passed_invariant(self) -> ParitySmokeReceipt:
        mandatory_checks_ok = (
            len(self.databases_verified) > 0
            and self.prompt_registry_verified
            and self.otel_trace_verified
            and self.mcp_streamable_http_verified
            and self.free_edition_quota_ok
        )
        has_unreachable_required = any(
            probe.status == ServiceStatus.UNREACHABLE
            for probe in self.probes
            if probe.service_name not in OPTIONAL_PROBE_SERVICES
        )
        expected_passed = mandatory_checks_ok and not has_unreachable_required
        if self.passed != expected_passed:
            msg = (
                f"passed={self.passed} violates receipt invariant: expected {expected_passed} "
                f"(mandatory_checks_ok={mandatory_checks_ok}, "
                f"has_unreachable_required={has_unreachable_required})."
            )
            raise ValueError(msg)
        return self
