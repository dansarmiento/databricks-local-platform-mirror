"""Strict Pydantic v2 loader and auditor for config/free_edition_quotas.yaml."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.contracts.platform import FORBIDDEN_PORTS, PlatformConfig
from src.probes.models import PortfolioUsageSummary, QuotaAuditReport, QuotaViolation

DEFAULT_QUOTAS_YAML_PATH: Path = (
    Path(__file__).resolve().parents[2] / "config" / "free_edition_quotas.yaml"
)

REQUIRED_FORBIDDEN_PAID_RESOURCES: tuple[str, ...] = (
    "new_cluster",
    "job_cluster_key",
    "existing_cluster_id",
    "init_scripts",
    "provisioned_throughput",
    "gpu_serving_endpoint",
)

CANONICAL_MANAGED_DATABASES: tuple[str, ...] = (
    "mlflow_db",
    "lakebase_sessions",
    "prior_auth",
    "lakehouse_apps",
)

FREE_EDITION_MAX_APPS = 3
FREE_EDITION_MAX_AI_SEARCH = 1
FREE_EDITION_MAX_LAKEBASE_PROJECTS = 1
FREE_EDITION_MAX_ACTIVE_PIPELINES = 1
FREE_EDITION_MAX_JOB_TIMEOUT_SECONDS = 900


class ComputeQuotaPolicy(BaseModel):
    """Serverless-only compute policy section of the Free Edition quota ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    compute_mode: str = Field(min_length=1)
    classic_clusters_allowed: bool
    init_scripts_allowed: bool
    serverless_environment_version: str = Field(min_length=1)
    default_performance_target: str = Field(min_length=1)


class PortfolioCaps(BaseModel):
    """Hard portfolio resource ceilings for Databricks Free Edition."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    max_databricks_apps: int = Field(ge=0)
    max_ai_search_endpoints: int = Field(ge=0)
    max_lakebase_projects: int = Field(ge=0)
    max_active_lakeflow_pipelines_per_type: int = Field(ge=0)


class PortfolioProjectDeclaration(BaseModel):
    """Declared Free Edition resource allocation for a single portfolio project."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    project_id: str = Field(min_length=1)
    logical_name: str = Field(min_length=1)
    databricks_apps: int = Field(ge=0)
    ai_search_endpoints: int = Field(ge=0)
    lakebase_projects: int = Field(ge=0)
    active_lakeflow_pipelines: int = Field(ge=0)
    notes: str = ""


class JobsQuotaPolicy(BaseModel):
    """Lakeflow Jobs concurrency, schedule, and task guardrails."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    max_concurrent_runs: int = Field(ge=1)
    pause_status: str = Field(min_length=1)
    max_job_timeout_seconds: int = Field(ge=1)
    allowed_task_types: tuple[str, ...] = Field(min_length=1)


class StorageQuotaPolicy(BaseModel):
    """Unity Catalog / Delta storage guardrails."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    default_catalog: str = Field(min_length=1)
    managed_table_format: str = Field(min_length=1)
    ansi_sql_enabled: bool
    dbfs_root_allowed: bool
    volumes_allowed: bool


class LakebaseQuotaPolicy(BaseModel):
    """Lakebase PostgreSQL 17 database allocation guardrails."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    postgres_major_version: int = Field(ge=1)
    max_projects: int = Field(ge=0)
    local_loopback_port: int = Field(ge=1, le=65535)
    managed_databases: tuple[str, ...] = Field(min_length=1)


class MlflowQuotaPolicy(BaseModel):
    """MLflow 3 tracking, prompt registry, and OTLP/HTTP guardrails."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    major_version: int = Field(ge=1)
    tracking_uri_cloud: str = Field(min_length=1)
    tracking_uri_local: str = Field(min_length=1)
    prompt_registry_enabled: bool
    otel_http_tracing_enabled: bool
    otel_grpc_port_4317_allowed: bool


class ModelServingQuotaPolicy(BaseModel):
    """Model serving cost and endpoint ceilings."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    provisioned_gpu_endpoints_allowed: bool
    max_provisioned_gpu_endpoints: int = Field(ge=0)
    pay_per_token_allowed: bool
    custom_gpu_serving_allowed: bool
    local_gateway_port: int = Field(ge=1, le=65535)


class FreeEditionQuotaLedger(BaseModel):
    """Strict frozen Pydantic v2 model for ``config/free_edition_quotas.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    edition: str = Field(min_length=1)
    spend_ceiling_usd: float = Field(ge=0.0)
    compute: ComputeQuotaPolicy
    portfolio_caps: PortfolioCaps
    portfolio_declarations: tuple[PortfolioProjectDeclaration, ...] = Field(min_length=1)
    jobs: JobsQuotaPolicy
    storage: StorageQuotaPolicy
    lakebase: LakebaseQuotaPolicy
    mlflow: MlflowQuotaPolicy
    model_serving: ModelServingQuotaPolicy
    forbidden_paid_resources: tuple[str, ...] = Field(min_length=1)

    @property
    def total_databricks_apps(self) -> int:
        """Total Databricks Apps declared across portfolio projects."""
        return sum(item.databricks_apps for item in self.portfolio_declarations)

    @property
    def total_ai_search_endpoints(self) -> int:
        """Total AI Search endpoints declared across portfolio projects."""
        return sum(item.ai_search_endpoints for item in self.portfolio_declarations)

    @property
    def total_lakebase_projects(self) -> int:
        """Total Lakebase projects declared across portfolio projects."""
        return sum(item.lakebase_projects for item in self.portfolio_declarations)

    @property
    def total_active_lakeflow_pipelines(self) -> int:
        """Total active Lakeflow pipelines declared across portfolio projects."""
        return sum(item.active_lakeflow_pipelines for item in self.portfolio_declarations)


def load_quota_ledger(path: str | Path | None = None) -> FreeEditionQuotaLedger:
    """Load and structurally validate ``config/free_edition_quotas.yaml``."""
    resolved_path = Path(path) if path is not None else DEFAULT_QUOTAS_YAML_PATH
    raw_text = resolved_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        msg = f"Quota ledger YAML must be a mapping; got {type(parsed).__name__}."
        raise ValueError(msg)
    return FreeEditionQuotaLedger.model_validate(parsed)


def audit_quota_ledger(
    ledger: FreeEditionQuotaLedger,
    *,
    platform_config: PlatformConfig | None = None,
) -> QuotaAuditReport:
    """Audit a validated quota ledger against all Free Edition invariants."""
    violations: list[QuotaViolation] = []
    caps = ledger.portfolio_caps

    usage = PortfolioUsageSummary(
        total_databricks_apps=ledger.total_databricks_apps,
        max_databricks_apps=caps.max_databricks_apps,
        total_ai_search_endpoints=ledger.total_ai_search_endpoints,
        max_ai_search_endpoints=caps.max_ai_search_endpoints,
        total_lakebase_projects=ledger.total_lakebase_projects,
        max_lakebase_projects=caps.max_lakebase_projects,
        total_active_lakeflow_pipelines=ledger.total_active_lakeflow_pipelines,
        max_active_lakeflow_pipelines_per_type=caps.max_active_lakeflow_pipelines_per_type,
    )

    if ledger.edition != "databricks_free_edition":
        violations.append(
            QuotaViolation(
                code="INVALID_EDITION",
                message=(f"Expected edition 'databricks_free_edition'; got {ledger.edition!r}."),
                field_path="edition",
            )
        )

    if ledger.spend_ceiling_usd != 0.0:
        violations.append(
            QuotaViolation(
                code="NON_ZERO_SPEND_CEILING",
                message=(
                    f"Free Edition spend_ceiling_usd must be 0.0; got {ledger.spend_ceiling_usd}."
                ),
                field_path="spend_ceiling_usd",
            )
        )

    # Compute policy invariants
    if ledger.compute.compute_mode != "SERVERLESS_ONLY":
        violations.append(
            QuotaViolation(
                code="COMPUTE_MODE_NOT_SERVERLESS",
                message=(
                    "compute.compute_mode must be 'SERVERLESS_ONLY'; "
                    f"got {ledger.compute.compute_mode!r}."
                ),
                field_path="compute.compute_mode",
            )
        )
    if ledger.compute.classic_clusters_allowed:
        violations.append(
            QuotaViolation(
                code="CLASSIC_CLUSTERS_FORBIDDEN",
                message="compute.classic_clusters_allowed must be false on Free Edition.",
                field_path="compute.classic_clusters_allowed",
            )
        )
    if ledger.compute.init_scripts_allowed:
        violations.append(
            QuotaViolation(
                code="INIT_SCRIPTS_FORBIDDEN",
                message="compute.init_scripts_allowed must be false on Free Edition.",
                field_path="compute.init_scripts_allowed",
            )
        )
    if ledger.compute.serverless_environment_version != "4":
        violations.append(
            QuotaViolation(
                code="UNEXPECTED_ENVIRONMENT_VERSION",
                message=(
                    "compute.serverless_environment_version must be '4'; "
                    f"got {ledger.compute.serverless_environment_version!r}."
                ),
                field_path="compute.serverless_environment_version",
            )
        )
    if ledger.compute.default_performance_target != "STANDARD":
        violations.append(
            QuotaViolation(
                code="UNEXPECTED_PERFORMANCE_TARGET",
                message=(
                    "compute.default_performance_target must be 'STANDARD'; "
                    f"got {ledger.compute.default_performance_target!r}."
                ),
                field_path="compute.default_performance_target",
            )
        )

    # Hard Free Edition portfolio cap ceilings
    if caps.max_databricks_apps > FREE_EDITION_MAX_APPS:
        violations.append(
            QuotaViolation(
                code="CAP_EXCEEDS_FREE_EDITION_APPS",
                message=(
                    f"portfolio_caps.max_databricks_apps={caps.max_databricks_apps} exceeds "
                    f"Free Edition ceiling {FREE_EDITION_MAX_APPS}."
                ),
                field_path="portfolio_caps.max_databricks_apps",
            )
        )
    if caps.max_ai_search_endpoints > FREE_EDITION_MAX_AI_SEARCH:
        violations.append(
            QuotaViolation(
                code="CAP_EXCEEDS_FREE_EDITION_AI_SEARCH",
                message=(
                    f"portfolio_caps.max_ai_search_endpoints={caps.max_ai_search_endpoints} "
                    f"exceeds Free Edition ceiling {FREE_EDITION_MAX_AI_SEARCH}."
                ),
                field_path="portfolio_caps.max_ai_search_endpoints",
            )
        )
    if caps.max_lakebase_projects > FREE_EDITION_MAX_LAKEBASE_PROJECTS:
        violations.append(
            QuotaViolation(
                code="CAP_EXCEEDS_FREE_EDITION_LAKEBASE",
                message=(
                    f"portfolio_caps.max_lakebase_projects={caps.max_lakebase_projects} "
                    f"exceeds Free Edition ceiling {FREE_EDITION_MAX_LAKEBASE_PROJECTS}."
                ),
                field_path="portfolio_caps.max_lakebase_projects",
            )
        )
    if caps.max_active_lakeflow_pipelines_per_type > FREE_EDITION_MAX_ACTIVE_PIPELINES:
        violations.append(
            QuotaViolation(
                code="CAP_EXCEEDS_FREE_EDITION_PIPELINES",
                message=(
                    "portfolio_caps.max_active_lakeflow_pipelines_per_type="
                    f"{caps.max_active_lakeflow_pipelines_per_type} exceeds Free Edition ceiling "
                    f"{FREE_EDITION_MAX_ACTIVE_PIPELINES}."
                ),
                field_path="portfolio_caps.max_active_lakeflow_pipelines_per_type",
            )
        )

    # Portfolio declarations uniqueness and cap totals
    seen_project_ids: set[str] = set()
    for decl in ledger.portfolio_declarations:
        if decl.project_id in seen_project_ids:
            violations.append(
                QuotaViolation(
                    code="DUPLICATE_PROJECT_ID",
                    message=f"Duplicate portfolio project_id {decl.project_id!r}.",
                    field_path="portfolio_declarations",
                )
            )
        seen_project_ids.add(decl.project_id)

    if usage.total_databricks_apps > usage.max_databricks_apps:
        violations.append(
            QuotaViolation(
                code="DATABRICKS_APPS_CAP_EXCEEDED",
                message=(
                    f"Declared Databricks Apps ({usage.total_databricks_apps}) exceed "
                    f"cap ({usage.max_databricks_apps})."
                ),
                field_path="portfolio_declarations",
            )
        )
    if usage.total_ai_search_endpoints > usage.max_ai_search_endpoints:
        violations.append(
            QuotaViolation(
                code="AI_SEARCH_CAP_EXCEEDED",
                message=(
                    f"Declared AI Search endpoints ({usage.total_ai_search_endpoints}) exceed "
                    f"cap ({usage.max_ai_search_endpoints})."
                ),
                field_path="portfolio_declarations",
            )
        )
    if usage.total_lakebase_projects > usage.max_lakebase_projects:
        violations.append(
            QuotaViolation(
                code="LAKEBASE_PROJECTS_CAP_EXCEEDED",
                message=(
                    f"Declared Lakebase projects ({usage.total_lakebase_projects}) exceed "
                    f"cap ({usage.max_lakebase_projects})."
                ),
                field_path="portfolio_declarations",
            )
        )
    if usage.total_active_lakeflow_pipelines > usage.max_active_lakeflow_pipelines_per_type:
        violations.append(
            QuotaViolation(
                code="LAKEFLOW_PIPELINES_CAP_EXCEEDED",
                message=(
                    "Declared active Lakeflow pipelines "
                    f"({usage.total_active_lakeflow_pipelines}) exceed cap "
                    f"({usage.max_active_lakeflow_pipelines_per_type})."
                ),
                field_path="portfolio_declarations",
            )
        )

    # Jobs guardrails
    if ledger.jobs.max_concurrent_runs != 1:
        violations.append(
            QuotaViolation(
                code="JOB_CONCURRENCY_EXCEEDED",
                message=(
                    f"jobs.max_concurrent_runs must be 1; got {ledger.jobs.max_concurrent_runs}."
                ),
                field_path="jobs.max_concurrent_runs",
            )
        )
    if ledger.jobs.pause_status != "PAUSED":
        violations.append(
            QuotaViolation(
                code="JOB_SCHEDULE_NOT_PAUSED",
                message=f"jobs.pause_status must be 'PAUSED'; got {ledger.jobs.pause_status!r}.",
                field_path="jobs.pause_status",
            )
        )
    if ledger.jobs.max_job_timeout_seconds > FREE_EDITION_MAX_JOB_TIMEOUT_SECONDS:
        violations.append(
            QuotaViolation(
                code="JOB_TIMEOUT_EXCEEDED",
                message=(
                    f"jobs.max_job_timeout_seconds={ledger.jobs.max_job_timeout_seconds} "
                    f"exceeds {FREE_EDITION_MAX_JOB_TIMEOUT_SECONDS}s."
                ),
                field_path="jobs.max_job_timeout_seconds",
            )
        )
    if "spark_python_task" not in ledger.jobs.allowed_task_types:
        violations.append(
            QuotaViolation(
                code="MISSING_SPARK_PYTHON_TASK",
                message="jobs.allowed_task_types must include 'spark_python_task'.",
                field_path="jobs.allowed_task_types",
            )
        )

    # Storage guardrails
    if ledger.storage.managed_table_format.upper() != "DELTA":
        violations.append(
            QuotaViolation(
                code="NON_DELTA_STORAGE",
                message=(
                    "storage.managed_table_format must be 'DELTA'; "
                    f"got {ledger.storage.managed_table_format!r}."
                ),
                field_path="storage.managed_table_format",
            )
        )
    if not ledger.storage.ansi_sql_enabled:
        violations.append(
            QuotaViolation(
                code="ANSI_SQL_DISABLED",
                message="storage.ansi_sql_enabled must be true.",
                field_path="storage.ansi_sql_enabled",
            )
        )
    if ledger.storage.dbfs_root_allowed:
        violations.append(
            QuotaViolation(
                code="DBFS_ROOT_FORBIDDEN",
                message="storage.dbfs_root_allowed must be false on Free Edition.",
                field_path="storage.dbfs_root_allowed",
            )
        )

    # Lakebase guardrails
    if ledger.lakebase.postgres_major_version != 17:
        violations.append(
            QuotaViolation(
                code="POSTGRES_VERSION_MISMATCH",
                message=(
                    "lakebase.postgres_major_version must be 17; "
                    f"got {ledger.lakebase.postgres_major_version}."
                ),
                field_path="lakebase.postgres_major_version",
            )
        )
    if ledger.lakebase.max_projects > FREE_EDITION_MAX_LAKEBASE_PROJECTS:
        violations.append(
            QuotaViolation(
                code="LAKEBASE_MAX_PROJECTS_EXCEEDED",
                message=(
                    f"lakebase.max_projects={ledger.lakebase.max_projects} exceeds "
                    f"{FREE_EDITION_MAX_LAKEBASE_PROJECTS}."
                ),
                field_path="lakebase.max_projects",
            )
        )
    if ledger.lakebase.local_loopback_port in FORBIDDEN_PORTS:
        violations.append(
            QuotaViolation(
                code="LAKEBASE_FORBIDDEN_PORT",
                message=(
                    f"lakebase.local_loopback_port={ledger.lakebase.local_loopback_port} "
                    f"is in FORBIDDEN_PORTS {sorted(FORBIDDEN_PORTS)}."
                ),
                field_path="lakebase.local_loopback_port",
            )
        )
    expected_dbs = (
        set(platform_config.managed_databases)
        if platform_config is not None
        else set(CANONICAL_MANAGED_DATABASES)
    )
    missing_dbs = sorted(expected_dbs - set(ledger.lakebase.managed_databases))
    if missing_dbs:
        violations.append(
            QuotaViolation(
                code="LAKEBASE_MISSING_DATABASES",
                message=f"lakebase.managed_databases is missing required databases: {missing_dbs}.",
                field_path="lakebase.managed_databases",
            )
        )

    # MLflow guardrails
    if ledger.mlflow.major_version != 3:
        violations.append(
            QuotaViolation(
                code="MLFLOW_VERSION_MISMATCH",
                message=f"mlflow.major_version must be 3; got {ledger.mlflow.major_version}.",
                field_path="mlflow.major_version",
            )
        )
    if ledger.mlflow.otel_grpc_port_4317_allowed:
        violations.append(
            QuotaViolation(
                code="OTEL_GRPC_4317_FORBIDDEN",
                message="mlflow.otel_grpc_port_4317_allowed must be false (use OTLP/HTTP only).",
                field_path="mlflow.otel_grpc_port_4317_allowed",
            )
        )

    # Model serving guardrails
    if ledger.model_serving.provisioned_gpu_endpoints_allowed:
        violations.append(
            QuotaViolation(
                code="PROVISIONED_GPU_FORBIDDEN",
                message="model_serving.provisioned_gpu_endpoints_allowed must be false.",
                field_path="model_serving.provisioned_gpu_endpoints_allowed",
            )
        )
    if ledger.model_serving.max_provisioned_gpu_endpoints != 0:
        violations.append(
            QuotaViolation(
                code="NON_ZERO_PROVISIONED_GPU_CAP",
                message=(
                    "model_serving.max_provisioned_gpu_endpoints must be 0; "
                    f"got {ledger.model_serving.max_provisioned_gpu_endpoints}."
                ),
                field_path="model_serving.max_provisioned_gpu_endpoints",
            )
        )
    if ledger.model_serving.custom_gpu_serving_allowed:
        violations.append(
            QuotaViolation(
                code="CUSTOM_GPU_SERVING_FORBIDDEN",
                message="model_serving.custom_gpu_serving_allowed must be false.",
                field_path="model_serving.custom_gpu_serving_allowed",
            )
        )
    if ledger.model_serving.local_gateway_port in FORBIDDEN_PORTS:
        violations.append(
            QuotaViolation(
                code="GATEWAY_FORBIDDEN_PORT",
                message=(
                    f"model_serving.local_gateway_port={ledger.model_serving.local_gateway_port} "
                    f"is in FORBIDDEN_PORTS {sorted(FORBIDDEN_PORTS)}."
                ),
                field_path="model_serving.local_gateway_port",
            )
        )

    # Forbidden paid resources list completeness
    declared_forbidden = set(ledger.forbidden_paid_resources)
    missing_forbidden = [
        res for res in REQUIRED_FORBIDDEN_PAID_RESOURCES if res not in declared_forbidden
    ]
    if missing_forbidden:
        violations.append(
            QuotaViolation(
                code="MISSING_FORBIDDEN_PAID_RESOURCES",
                message=(
                    f"forbidden_paid_resources is missing mandatory entries: {missing_forbidden}."
                ),
                field_path="forbidden_paid_resources",
            )
        )

    return QuotaAuditReport(
        edition=ledger.edition,
        spend_ceiling_usd=ledger.spend_ceiling_usd,
        usage=usage,
        violations=tuple(violations),
        passed=len(violations) == 0,
        checked_at_utc=datetime.now(tz=UTC),
    )


def audit_quota_file(
    path: str | Path | None = None,
    *,
    platform_config: PlatformConfig | None = None,
) -> QuotaAuditReport:
    """Load and audit a quota YAML file, returning a structured failure report on load errors."""
    try:
        ledger = load_quota_ledger(path)
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        empty_usage = PortfolioUsageSummary(
            total_databricks_apps=0,
            max_databricks_apps=FREE_EDITION_MAX_APPS,
            total_ai_search_endpoints=0,
            max_ai_search_endpoints=FREE_EDITION_MAX_AI_SEARCH,
            total_lakebase_projects=0,
            max_lakebase_projects=FREE_EDITION_MAX_LAKEBASE_PROJECTS,
            total_active_lakeflow_pipelines=0,
            max_active_lakeflow_pipelines_per_type=FREE_EDITION_MAX_ACTIVE_PIPELINES,
        )
        return QuotaAuditReport(
            edition="unknown",
            spend_ceiling_usd=0.0,
            usage=empty_usage,
            violations=(
                QuotaViolation(
                    code="QUOTA_LEDGER_LOAD_ERROR",
                    message=f"Failed to load quota ledger: {exc}",
                    field_path=str(path or DEFAULT_QUOTAS_YAML_PATH),
                ),
            ),
            passed=False,
            checked_at_utc=datetime.now(tz=UTC),
        )
    return audit_quota_ledger(ledger, platform_config=platform_config)


__all__ = [
    "CANONICAL_MANAGED_DATABASES",
    "DEFAULT_QUOTAS_YAML_PATH",
    "REQUIRED_FORBIDDEN_PAID_RESOURCES",
    "ComputeQuotaPolicy",
    "FreeEditionQuotaLedger",
    "JobsQuotaPolicy",
    "LakebaseQuotaPolicy",
    "MlflowQuotaPolicy",
    "ModelServingQuotaPolicy",
    "PortfolioCaps",
    "PortfolioProjectDeclaration",
    "StorageQuotaPolicy",
    "audit_quota_file",
    "audit_quota_ledger",
    "load_quota_ledger",
]
