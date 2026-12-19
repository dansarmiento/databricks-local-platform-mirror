"""Immutable Pydantic v2 result models for L2 platform probes and doctor audits."""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.contracts.enums import RuntimeEnv, ServiceStatus
from src.contracts.health import ServiceHealthProbe
from src.contracts.receipt import OPTIONAL_PROBE_SERVICES


def validate_utc_datetime(value: datetime) -> datetime:
    """Validate that a datetime is timezone-aware UTC."""
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        msg = "Timestamp must be timezone-aware UTC."
        raise ValueError(msg)
    return value


class DoctorMode(StrEnum):
    """Execution mode for platform doctor verification."""

    OFFLINE = "offline"
    LIVE = "live"


class PostgresCredentialResolution(BaseModel):
    """Result of resolving Lakebase PostgreSQL 17 credentials without mutating system state."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    user: str = Field(min_length=1)
    password: str | None = None
    source: Literal["env", "dotenv", "missing", "placeholder"]
    remediation_hint: str | None = None

    @property
    def is_usable(self) -> bool:
        """Return True only when a non-placeholder password was resolved."""
        return self.source in {"env", "dotenv"} and bool(self.password)


class MemoryRecipeAuditItem(BaseModel):
    """Audit result for a single Apple Silicon unified memory recipe."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    recipe_name: str = Field(min_length=1)
    active_models: tuple[str, ...] = Field(min_length=1)
    resolved_model_ids: tuple[str, ...] = ()
    declared_weights_gb: float = Field(ge=0.0)
    computed_weights_gb: float = Field(ge=0.0)
    kv_headroom_gb: float = Field(ge=0.0)
    spark_stopped_verified: bool
    spark_currently_active: bool = False
    within_ceiling: bool
    passed: bool
    registry_cached_models: tuple[str, ...] = ()
    registry_missing_models: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()


class MemoryAuditReport(BaseModel):
    """Aggregate memory budget and route-policy audit report."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    ram_ceiling_gb: float = Field(gt=0.0, le=44.0)
    routes_validated: int = Field(ge=0)
    sidecar_routes_guarded: int = Field(ge=0)
    spark_process_detected: bool
    workstation_registry_enriched: bool
    recipes: tuple[MemoryRecipeAuditItem, ...] = ()
    errors: tuple[str, ...] = ()
    passed: bool
    checked_at_utc: datetime

    @field_validator("checked_at_utc")
    @classmethod
    def _check_utc(cls, value: datetime) -> datetime:
        return validate_utc_datetime(value)


class QuotaViolation(BaseModel):
    """Single Free Edition quota ledger invariant violation."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    field_path: str | None = None


class PortfolioUsageSummary(BaseModel):
    """Declared portfolio resource usage compared against Free Edition ceilings."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    total_databricks_apps: int = Field(ge=0)
    max_databricks_apps: int = Field(ge=0)
    total_ai_search_endpoints: int = Field(ge=0)
    max_ai_search_endpoints: int = Field(ge=0)
    total_lakebase_projects: int = Field(ge=0)
    max_lakebase_projects: int = Field(ge=0)
    total_active_lakeflow_pipelines: int = Field(ge=0)
    max_active_lakeflow_pipelines_per_type: int = Field(ge=0)

    @property
    def within_all_caps(self) -> bool:
        """Return True when every portfolio usage counter is within its hard ceiling."""
        return (
            self.total_databricks_apps <= self.max_databricks_apps
            and self.total_ai_search_endpoints <= self.max_ai_search_endpoints
            and self.total_lakebase_projects <= self.max_lakebase_projects
            and self.total_active_lakeflow_pipelines <= self.max_active_lakeflow_pipelines_per_type
        )


class QuotaAuditReport(BaseModel):
    """Immutable audit report for ``config/free_edition_quotas.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    edition: str = Field(min_length=1)
    spend_ceiling_usd: float = Field(ge=0.0)
    usage: PortfolioUsageSummary
    violations: tuple[QuotaViolation, ...] = ()
    passed: bool
    checked_at_utc: datetime

    @field_validator("checked_at_utc")
    @classmethod
    def _check_utc(cls, value: datetime) -> datetime:
        return validate_utc_datetime(value)


class McpLightweightProbeResult(BaseModel):
    """Immutable result of the L2 lightweight MCP Streamable HTTP probe."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    endpoint: str = Field(min_length=1)
    status: ServiceStatus
    initialize_ok: bool
    session_id: str | None = None
    protocol_version: str | None = None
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
    def _check_utc(cls, value: datetime) -> datetime:
        return validate_utc_datetime(value)

    @property
    def compliant(self) -> bool:
        """Return True when initialize, DELETE teardown, and legacy /sse rejection all passed."""
        return (
            self.status == ServiceStatus.HEALTHY
            and self.initialize_ok
            and self.delete_session_ok
            and self.legacy_sse_rejected
            and not self.errors
        )


class DoctorReport(BaseModel):
    """Aggregate offline or live platform doctor report."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    run_id: str = Field(min_length=1)
    mode: DoctorMode
    env: RuntimeEnv
    platform_config_valid: bool
    probes: tuple[ServiceHealthProbe, ...] = ()
    quota_audit: QuotaAuditReport
    memory_audit: MemoryAuditReport
    databases_verified: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    passed: bool
    strict_passed: bool
    receipt_passed: bool | None = None
    generated_at_utc: datetime

    @field_validator("generated_at_utc")
    @classmethod
    def _check_utc(cls, value: datetime) -> datetime:
        return validate_utc_datetime(value)

    @property
    def has_unreachable_required_probe(self) -> bool:
        """Return True if any non-optional service probe reported UNREACHABLE."""
        return any(
            probe.status == ServiceStatus.UNREACHABLE
            for probe in self.probes
            if probe.service_name not in OPTIONAL_PROBE_SERVICES
        )

    @property
    def has_degraded_required_probe(self) -> bool:
        """Return True if any non-optional service probe reported DEGRADED."""
        return any(
            probe.status == ServiceStatus.DEGRADED
            for probe in self.probes
            if probe.service_name not in OPTIONAL_PROBE_SERVICES
        )


__all__ = [
    "DoctorMode",
    "DoctorReport",
    "McpLightweightProbeResult",
    "MemoryAuditReport",
    "MemoryRecipeAuditItem",
    "PortfolioUsageSummary",
    "PostgresCredentialResolution",
    "QuotaAuditReport",
    "QuotaViolation",
    "validate_utc_datetime",
]
