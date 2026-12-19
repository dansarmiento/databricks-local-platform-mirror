"""Canonical enumerations for databricks-local-platform-mirror (L0 frozen)."""

from __future__ import annotations

from enum import StrEnum


class RuntimeEnv(StrEnum):
    """Execution target environment."""

    LOCAL = "LOCAL"
    DATABRICKS = "DATABRICKS"


class ModelRoleTier(StrEnum):
    """Logical model serving role tiers across the platform."""

    CLINICAL_SPECIALIST = "CLINICAL_SPECIALIST"
    SQL_ARCHITECT_JUDGE = "SQL_ARCHITECT_JUDGE"
    SUPERVISOR_RAG = "SUPERVISOR_RAG"
    CLINICAL_VERIFIER = "CLINICAL_VERIFIER"
    EDGE_ROUTER = "EDGE_ROUTER"
    FAST_BATCH = "FAST_BATCH"
    BIOMEDICAL_EMBEDDER = "BIOMEDICAL_EMBEDDER"
    DRAFT_SIDECAR_INTERNAL = "DRAFT_SIDECAR_INTERNAL"


class DestinationType(StrEnum):
    """Unity Gateway destination backend classification."""

    LOCAL_OPEN_WEIGHT = "LOCAL_OPEN_WEIGHT"
    PAY_PER_TOKEN_FOUNDATION_MODEL = "PAY_PER_TOKEN_FOUNDATION_MODEL"
    PROVISIONED_THROUGHPUT = "PROVISIONED_THROUGHPUT"
    CUSTOM_GPU_SERVING = "CUSTOM_GPU_SERVING"


class RateLimitKind(StrEnum):
    """Classification of gateway rate-limit or guardrail enforcement."""

    NONE = "NONE"
    QPM = "QPM"
    TPM = "TPM"
    GUARDRAIL_BLOCKED = "GUARDRAIL_BLOCKED"


class ServiceStatus(StrEnum):
    """Health status emitted by service probes."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNREACHABLE = "UNREACHABLE"


class LicenseComplianceClass(StrEnum):
    """Model weight license governance classification."""

    APACHE_2_0 = "APACHE_2_0"
    GEMMA_TERMS = "GEMMA_TERMS"
    HAI_DEF_TERMS = "HAI_DEF_TERMS"
    MIT = "MIT"
