"""Contract C5: ServiceHealthProbe (L0 frozen)."""

from __future__ import annotations

from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.contracts.enums import ServiceStatus


class ServiceHealthProbe(BaseModel):
    """C5 non-mutating health check result for a platform service."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    service_name: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    status: ServiceStatus
    latency_ms: float = Field(ge=0.0)
    version_info: str | None = None
    checked_at_utc: datetime
    remediation_hint: str | None = None

    @field_validator("checked_at_utc")
    @classmethod
    def _validate_utc_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            msg = "checked_at_utc must be timezone-aware UTC."
            raise ValueError(msg)
        return value
