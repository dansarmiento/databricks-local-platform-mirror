"""Comprehensive invariant tests for canonical enums, C1-C7 contracts, protocols, and L1 config."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from src.config import load_platform_config
from src.contracts import (
    FORBIDDEN_PORTS,
    DestinationType,
    GatewayInferenceRecord,
    HealthProbeProtocol,
    InferenceGatewayProtocol,
    InferenceLogSinkProtocol,
    LicenseComplianceClass,
    MemoryBudgetPlan,
    ModelRoleTier,
    ModelRoutePolicy,
    ParitySmokeReceipt,
    PlatformConfig,
    PromptRegistryProtocol,
    RateLimitDecision,
    RateLimiterProtocol,
    RateLimitKind,
    RuntimeEnv,
    ServiceHealthProbe,
    ServiceStatus,
)

pytestmark = pytest.mark.contracts


def test_canonical_enums_exact_members() -> None:
    assert [e.value for e in RuntimeEnv] == ["LOCAL", "DATABRICKS"]
    assert [e.value for e in ModelRoleTier] == [
        "CLINICAL_SPECIALIST",
        "SQL_ARCHITECT_JUDGE",
        "SUPERVISOR_RAG",
        "CLINICAL_VERIFIER",
        "EDGE_ROUTER",
        "FAST_BATCH",
        "BIOMEDICAL_EMBEDDER",
        "DRAFT_SIDECAR_INTERNAL",
    ]
    assert [e.value for e in DestinationType] == [
        "LOCAL_OPEN_WEIGHT",
        "PAY_PER_TOKEN_FOUNDATION_MODEL",
        "PROVISIONED_THROUGHPUT",
        "CUSTOM_GPU_SERVING",
    ]
    assert [e.value for e in RateLimitKind] == [
        "NONE",
        "QPM",
        "TPM",
        "GUARDRAIL_BLOCKED",
    ]
    assert [e.value for e in ServiceStatus] == ["HEALTHY", "DEGRADED", "UNREACHABLE"]
    assert [e.value for e in LicenseComplianceClass] == [
        "APACHE_2_0",
        "GEMMA_TERMS",
        "HAI_DEF_TERMS",
        "MIT",
    ]


# --- C1: PlatformConfig ---


def test_c1_platform_config_defaults_and_round_trip(
    default_platform_config: PlatformConfig,
) -> None:
    cfg = default_platform_config
    assert cfg.schema_version == "1.0.0"
    assert cfg.env == RuntimeEnv.LOCAL
    assert cfg.gateway_port == 4000
    assert cfg.gateway_api_prefix == "/v1"
    assert cfg.gateway_base_url == "http://127.0.0.1:4000/v1"
    assert cfg.upstream_mlx_port == 18091
    assert cfg.upstream_mlx_base_url == "http://127.0.0.1:18091/v1"
    assert cfg.mlflow_port == 5050
    assert cfg.mlflow_tracking_uri == "http://127.0.0.1:5050"
    assert cfg.postgres_port == 5434
    assert cfg.postgres_major_version == 17
    assert cfg.managed_databases == (
        "mlflow_db",
        "lakebase_sessions",
        "prior_auth",
        "lakehouse_apps",
    )
    assert cfg.phoenix_port == 6007
    assert cfg.phoenix_otlp_endpoint == "http://127.0.0.1:6007/v1/traces"
    assert cfg.ram_ceiling_gb == 44.0

    # Round-trip serialization works with extra='forbid'
    reloaded = PlatformConfig.model_validate(cfg.model_dump())
    assert reloaded == cfg

    # Frozen immutability
    with pytest.raises(ValidationError):
        cfg.gateway_port = 4001  # type: ignore[misc]

    # Databricks mode tracking URI
    dbx_cfg = PlatformConfig(env=RuntimeEnv.DATABRICKS)
    assert dbx_cfg.mlflow_tracking_uri == "databricks"


@pytest.mark.parametrize("bad_port", sorted(FORBIDDEN_PORTS))
def test_c1_rejects_all_forbidden_ports(bad_port: int) -> None:
    expected = frozenset({8080, 18080, 18081, 18090, 5000, 5432, 6006, 4317})
    assert expected == FORBIDDEN_PORTS
    with pytest.raises(ValidationError):
        PlatformConfig(gateway_port=bad_port)


def test_c1_rejects_duplicate_ports_ram_ceiling_and_extra() -> None:
    with pytest.raises(ValidationError):
        PlatformConfig(gateway_port=5050, mlflow_port=5050)

    with pytest.raises(ValidationError):
        PlatformConfig(ram_ceiling_gb=44.1)

    with pytest.raises(ValidationError):
        PlatformConfig(ram_ceiling_gb=float("nan"))

    with pytest.raises(ValidationError):
        PlatformConfig(ram_ceiling_gb=float("inf"))

    with pytest.raises(ValidationError):
        PlatformConfig.model_validate({"unknown_key": 123})


@pytest.mark.parametrize(
    "bad_path",
    [
        "/Users/alice/lakehouse",
        "/home/bob/lakehouse",
        "~/lakehouse/logs",
        "file:///Users/alice/lakehouse",
        "../outside/lakehouse",
        "lakehouse/../../secret",
    ],
)
def test_c1_rejects_forbidden_paths(bad_path: str) -> None:
    with pytest.raises(ValidationError):
        PlatformConfig(delta_inference_table_dir=bad_path)


# --- C2: ModelRoutePolicy ---


def test_c2_model_route_policy_invariants() -> None:
    valid = ModelRoutePolicy(
        route_alias="clinical-primary",
        target_model_id="mlx-community/gemma-4-12B-it-qat-4bit",
        role_tier=ModelRoleTier.CLINICAL_SPECIALIST,
        estimated_weights_gb=8.2,
        qpm_limit=30,
        tpm_limit=60000,
        max_context_tokens=8192,
        databricks_prod_equivalent="databricks-meta-llama-3-3-70b-instruct",
        license_class=LicenseComplianceClass.GEMMA_TERMS,
        allow_standalone=True,
    )
    assert valid.allow_standalone is True

    # DRAFT_SIDECAR_INTERNAL allowed only when allow_standalone=False
    sidecar = ModelRoutePolicy(
        route_alias="draft-internal",
        target_model_id="mlx-community/gemma-4-31b-MTP-head",
        role_tier=ModelRoleTier.DRAFT_SIDECAR_INTERNAL,
        estimated_weights_gb=1.2,
        qpm_limit=10,
        tpm_limit=10000,
        max_context_tokens=4096,
        databricks_prod_equivalent="internal-speculative-draft",
        license_class=LicenseComplianceClass.GEMMA_TERMS,
        allow_standalone=False,
    )
    assert sidecar.allow_standalone is False

    # Reject standalone DRAFT_SIDECAR_INTERNAL
    with pytest.raises(ValidationError):
        ModelRoutePolicy(
            route_alias="bad-draft",
            target_model_id="mlx-community/draft-small",
            role_tier=ModelRoleTier.DRAFT_SIDECAR_INTERNAL,
            estimated_weights_gb=1.0,
            qpm_limit=10,
            tpm_limit=10000,
            max_context_tokens=2048,
            databricks_prod_equivalent="none",
            license_class=LicenseComplianceClass.MIT,
            allow_standalone=True,
        )

    # Reject standalone MTP model ID regardless of case or role tier
    for mtp_id in ("gemma-4-MTP-draft", "custom-mtp-v1", "MtpHead"):
        with pytest.raises(ValidationError):
            ModelRoutePolicy(
                route_alias="bad-mtp",
                target_model_id=mtp_id,
                role_tier=ModelRoleTier.FAST_BATCH,
                estimated_weights_gb=2.0,
                qpm_limit=10,
                tpm_limit=10000,
                max_context_tokens=2048,
                databricks_prod_equivalent="none",
                license_class=LicenseComplianceClass.APACHE_2_0,
                allow_standalone=True,
            )

    # Reject NaN weights
    with pytest.raises(ValidationError):
        ModelRoutePolicy(
            route_alias="nan-weights",
            target_model_id="mlx-community/qwen-9b",
            role_tier=ModelRoleTier.EDGE_ROUTER,
            estimated_weights_gb=float("nan"),
            qpm_limit=10,
            tpm_limit=10000,
            max_context_tokens=2048,
            databricks_prod_equivalent="none",
            license_class=LicenseComplianceClass.APACHE_2_0,
            allow_standalone=True,
        )


# --- C3: GatewayInferenceRecord ---


def test_c3_gateway_inference_record_strict_int_and_invariants(utc_now: datetime) -> None:
    base_kwargs = {
        "request_id": "req-001",
        "invocation_id": "inv-001",
        "request_tags": {"env": "local"},
        "event_time": utc_now,
        "status_code": 200,
        "sampling_fraction": 1.0,
        "latency_ms": 145,
        "time_to_first_byte_ms": 42,
        "request": '{"messages":[{"role":"user","content":"[REDACTED]"}]}',
        "response": '{"choices":[{"message":{"content":"[REDACTED]"}}]}',
        "destination_type": DestinationType.LOCAL_OPEN_WEIGHT,
        "destination_name": "clinical-primary",
        "destination_model": "mlx-community/gemma-4-12B-it-qat-4bit",
        "logging_error_codes": [],
        "requester": "harness-smoke",
        "prompt_tokens": 50,
        "completion_tokens": 25,
        "total_tokens": 75,
    }
    rec = GatewayInferenceRecord(**base_kwargs)  # type: ignore[arg-type]
    assert rec.schema_version == "1.0.0"
    assert isinstance(rec.latency_ms, int)
    assert isinstance(rec.time_to_first_byte_ms, int)

    # Strict int check: float or bool rejected for latency_ms & time_to_first_byte_ms
    for bad_latency in (145.0, 145.5, True):
        with pytest.raises(ValidationError):
            GatewayInferenceRecord(**{**base_kwargs, "latency_ms": bad_latency})  # type: ignore[arg-type]

    for bad_ttfb in (42.0, 42.5, False):
        with pytest.raises(ValidationError):
            GatewayInferenceRecord(**{**base_kwargs, "time_to_first_byte_ms": bad_ttfb})  # type: ignore[arg-type]

    # TTFB > latency_ms rejected
    with pytest.raises(ValidationError):
        GatewayInferenceRecord(**{**base_kwargs, "time_to_first_byte_ms": 146})  # type: ignore[arg-type]

    # Token mismatch rejected
    with pytest.raises(ValidationError):
        GatewayInferenceRecord(**{**base_kwargs, "total_tokens": 76})  # type: ignore[arg-type]

    # Naive or non-UTC datetime rejected
    with pytest.raises(ValidationError):
        GatewayInferenceRecord(**{**base_kwargs, "event_time": datetime(2026, 1, 1, 12, 0, 0)})  # type: ignore[arg-type]

    non_utc = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=-8)))
    with pytest.raises(ValidationError):
        GatewayInferenceRecord(**{**base_kwargs, "event_time": non_utc})  # type: ignore[arg-type]

    # NaN sampling_fraction rejected
    with pytest.raises(ValidationError):
        GatewayInferenceRecord(**{**base_kwargs, "sampling_fraction": float("nan")})  # type: ignore[arg-type]


# --- C4: RateLimitDecision ---


def test_c4_rate_limit_decision_invariants() -> None:
    allowed = RateLimitDecision(
        allowed=True,
        requester="svc-a",
        route_alias="clinical-primary",
        limit_kind=RateLimitKind.NONE,
        remaining_qpm=29,
        remaining_tpm=59000,
        retry_after_sec=0.0,
        blocked_reason=None,
    )
    assert allowed.allowed is True

    throttled = RateLimitDecision(
        allowed=False,
        requester="svc-a",
        route_alias="clinical-primary",
        limit_kind=RateLimitKind.QPM,
        remaining_qpm=0,
        remaining_tpm=59000,
        retry_after_sec=4.5,
        blocked_reason="QPM exceeded",
    )
    assert throttled.retry_after_sec == 4.5

    # QPM/TPM block with retry_after_sec == 0.0 rejected
    for kind in (RateLimitKind.QPM, RateLimitKind.TPM):
        with pytest.raises(ValidationError):
            RateLimitDecision(
                allowed=False,
                requester="svc-a",
                route_alias="clinical-primary",
                limit_kind=kind,
                remaining_qpm=0,
                remaining_tpm=0,
                retry_after_sec=0.0,
                blocked_reason="limit hit",
            )

    # Guardrail block can have retry_after_sec == 0.0
    guardrail = RateLimitDecision(
        allowed=False,
        requester="svc-a",
        route_alias="clinical-primary",
        limit_kind=RateLimitKind.GUARDRAIL_BLOCKED,
        remaining_qpm=10,
        remaining_tpm=10000,
        retry_after_sec=0.0,
        blocked_reason="PHI guardrail triggered",
    )
    assert guardrail.limit_kind == RateLimitKind.GUARDRAIL_BLOCKED

    # allowed=True with non-NONE limit_kind rejected
    with pytest.raises(ValidationError):
        RateLimitDecision(
            allowed=True,
            requester="svc-a",
            route_alias="clinical-primary",
            limit_kind=RateLimitKind.QPM,
            remaining_qpm=1,
            remaining_tpm=100,
            retry_after_sec=0.0,
        )


# --- C5: ServiceHealthProbe ---


def test_c5_service_health_probe_invariants(utc_now: datetime) -> None:
    probe = ServiceHealthProbe(
        service_name="dbx-lakebase-mirror",
        endpoint="127.0.0.1:5434",
        status=ServiceStatus.HEALTHY,
        latency_ms=3.2,
        version_info="PostgreSQL 17.2",
        checked_at_utc=utc_now,
        remediation_hint=None,
    )
    assert probe.status == ServiceStatus.HEALTHY

    with pytest.raises(ValidationError):
        ServiceHealthProbe(
            service_name="dbx-lakebase-mirror",
            endpoint="127.0.0.1:5434",
            status=ServiceStatus.HEALTHY,
            latency_ms=-1.0,
            checked_at_utc=utc_now,
        )

    with pytest.raises(ValidationError):
        ServiceHealthProbe(
            service_name="dbx-lakebase-mirror",
            endpoint="127.0.0.1:5434",
            status=ServiceStatus.HEALTHY,
            latency_ms=float("inf"),
            checked_at_utc=utc_now,
        )


# --- C6: MemoryBudgetPlan ---


@pytest.mark.parametrize(
    ("weights", "spark_stopped", "expected"),
    [
        (18.0, False, True),
        (19.9, False, True),
        (20.0, False, False),
        (20.0, True, True),
        (38.6, True, True),
        (44.0, True, True),
        (44.1, True, False),
    ],
)
def test_c6_memory_budget_plan_truth_table(
    weights: float,
    spark_stopped: bool,
    expected: bool,
) -> None:
    plan = MemoryBudgetPlan(
        recipe_name="test-recipe",
        active_models=["mlx-community/gemma-4-12B-it-qat-4bit"],
        total_weights_gb=weights,
        kv_headroom_gb=4.0,
        spark_stopped_verified=spark_stopped,
        within_ceiling=expected,
    )
    assert plan.within_ceiling is expected

    with pytest.raises(ValidationError):
        MemoryBudgetPlan(
            recipe_name="test-recipe",
            active_models=["mlx-community/gemma-4-12B-it-qat-4bit"],
            total_weights_gb=weights,
            kv_headroom_gb=4.0,
            spark_stopped_verified=spark_stopped,
            within_ceiling=not expected,
        )


def test_c6_rejects_empty_models() -> None:
    with pytest.raises(ValidationError):
        MemoryBudgetPlan(
            recipe_name="empty",
            active_models=[],
            total_weights_gb=0.0,
            kv_headroom_gb=4.0,
            spark_stopped_verified=True,
            within_ceiling=True,
        )


# --- C7: ParitySmokeReceipt ---


def test_c7_parity_smoke_receipt_invariants(utc_now: datetime) -> None:
    healthy_pg = ServiceHealthProbe(
        service_name="dbx-lakebase-mirror",
        endpoint="127.0.0.1:5434",
        status=ServiceStatus.HEALTHY,
        latency_ms=2.0,
        checked_at_utc=utc_now,
    )
    offline_mlx = ServiceHealthProbe(
        service_name="rapid-mlx",
        endpoint="http://127.0.0.1:18091/v1/models",
        status=ServiceStatus.UNREACHABLE,
        latency_ms=1.0,
        checked_at_utc=utc_now,
        remediation_hint="Start rapid-mlx on 18091",
    )
    unreachable_mlflow = ServiceHealthProbe(
        service_name="dbx-mlflow3-mirror",
        endpoint="http://127.0.0.1:5050/health",
        status=ServiceStatus.UNREACHABLE,
        latency_ms=5.0,
        checked_at_utc=utc_now,
    )

    # Passes when all required checks pass even if optional rapid-mlx is unreachable
    receipt = ParitySmokeReceipt(
        run_id="run-001",
        env=RuntimeEnv.LOCAL,
        probes=[healthy_pg, offline_mlx],
        databases_verified=["mlflow_db", "lakebase_sessions", "prior_auth", "lakehouse_apps"],
        prompt_registry_verified=True,
        otel_trace_verified=True,
        mcp_streamable_http_verified=True,
        free_edition_quota_ok=True,
        passed=True,
        generated_at_utc=utc_now,
    )
    assert receipt.passed is True

    # Rejects passed=True when a required probe is UNREACHABLE
    with pytest.raises(ValidationError):
        ParitySmokeReceipt(
            run_id="run-002",
            env=RuntimeEnv.LOCAL,
            probes=[healthy_pg, unreachable_mlflow],
            databases_verified=["mlflow_db"],
            prompt_registry_verified=True,
            otel_trace_verified=True,
            mcp_streamable_http_verified=True,
            free_edition_quota_ok=True,
            passed=True,
            generated_at_utc=utc_now,
        )

    # Rejects passed=True when a mandatory boolean check is False
    with pytest.raises(ValidationError):
        ParitySmokeReceipt(
            run_id="run-003",
            env=RuntimeEnv.LOCAL,
            probes=[healthy_pg],
            databases_verified=["mlflow_db"],
            prompt_registry_verified=False,
            otel_trace_verified=True,
            mcp_streamable_http_verified=True,
            free_edition_quota_ok=True,
            passed=True,
            generated_at_utc=utc_now,
        )


# --- Protocols & L1 Config ---


def test_protocols_are_runtime_checkable_and_l1_config_loads() -> None:
    class _DummyGateway:
        async def invoke(
            self,
            *,
            route_alias: str,
            payload: Mapping[str, object],
            requester: str,
            request_tags: Mapping[str, str] | None = None,
        ) -> tuple[dict[str, object], GatewayInferenceRecord]:
            raise NotImplementedError

        def list_routes(self) -> Sequence[ModelRoutePolicy]:
            return ()

    class _DummySink:
        def append(self, records: Sequence[GatewayInferenceRecord]) -> int:
            return len(records)

        def flush(self) -> None:
            return None

    class _DummyLimiter:
        def check_and_consume(
            self,
            *,
            requester: str,
            route_alias: str,
            estimated_tokens: int,
        ) -> RateLimitDecision:
            raise NotImplementedError

    class _DummyPromptRegistry:
        def register_prompt(
            self,
            *,
            name: str,
            template: str,
            tags: Mapping[str, str] | None = None,
        ) -> str:
            return "1"

        def load_prompt(self, *, name: str, alias: str = "production") -> str:
            return "hello"

    class _DummyProbe:
        async def probe(self) -> ServiceHealthProbe:
            return ServiceHealthProbe(
                service_name="dummy",
                endpoint="127.0.0.1:4000",
                status=ServiceStatus.HEALTHY,
                latency_ms=0.5,
                checked_at_utc=datetime.now(tz=UTC),
            )

    assert isinstance(_DummyGateway(), InferenceGatewayProtocol)
    assert isinstance(_DummySink(), InferenceLogSinkProtocol)
    assert isinstance(_DummyLimiter(), RateLimiterProtocol)
    assert isinstance(_DummyPromptRegistry(), PromptRegistryProtocol)
    assert isinstance(_DummyProbe(), HealthProbeProtocol)

    cfg = load_platform_config(env_file=None)
    assert isinstance(cfg, PlatformConfig)
    assert cfg.gateway_port == 4000
