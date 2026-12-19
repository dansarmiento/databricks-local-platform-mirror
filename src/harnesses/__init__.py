"""L3 Milestone M2 harnesses package (MLflow 3, Phoenix OTLP, MCP, hybrid search)."""

from __future__ import annotations

from src.harnesses.eval_template import (
    EvaluationRunReceipt,
    expected_facts_coverage,
    guardrail_safety_compliance,
    make_gateway_judge_scorer,
    run_genai_evaluation,
    structured_output_validity,
)
from src.harnesses.mcp_compliance_probe import (
    McpComplianceReport,
    McpStreamableHttpComplianceProbe,
    create_reference_mcp_server,
    create_streamable_http_asgi_app,
    run_ephemeral_mcp_server,
    validate_mcp_loopback_url,
)
from src.harnesses.otel_exporter import (
    InvalidOtlpEndpointError,
    PhoenixExportMetrics,
    PhoenixOtlpHttpSpanExporter,
    phoenix_mlflow_trace_bridge,
    serialize_spans_to_otlp_request,
    validate_phoenix_otlp_endpoint,
)
from src.harnesses.prompt_registry import (
    AliasTransitionReceipt,
    MlflowPromptRegistryHarness,
    PromptRegistryError,
    PromptRollbackUnavailableError,
    PromptVersionRecord,
)
from src.harnesses.responses_agent_smoke import (
    CompletionBackend,
    DeterministicOfflineBackend,
    PlatformSmokeResponsesAgent,
    ResponsesAgentSmokeReceipt,
    UnityGatewayHttpBackend,
    run_responses_agent_smoke,
)
from src.harnesses.search_parity_stub import (
    EmbeddingFn,
    HashingEmbeddingBackend,
    LocalHybridSearchIndex,
    QueryType,
    SearchDocument,
    SearchHit,
    SearchQueryResult,
)

__all__ = [
    "AliasTransitionReceipt",
    "CompletionBackend",
    "DeterministicOfflineBackend",
    "EmbeddingFn",
    "EvaluationRunReceipt",
    "HashingEmbeddingBackend",
    "InvalidOtlpEndpointError",
    "LocalHybridSearchIndex",
    "McpComplianceReport",
    "McpStreamableHttpComplianceProbe",
    "MlflowPromptRegistryHarness",
    "PhoenixExportMetrics",
    "PhoenixOtlpHttpSpanExporter",
    "PlatformSmokeResponsesAgent",
    "PromptRegistryError",
    "PromptRollbackUnavailableError",
    "PromptVersionRecord",
    "QueryType",
    "ResponsesAgentSmokeReceipt",
    "SearchDocument",
    "SearchHit",
    "SearchQueryResult",
    "UnityGatewayHttpBackend",
    "create_reference_mcp_server",
    "create_streamable_http_asgi_app",
    "expected_facts_coverage",
    "guardrail_safety_compliance",
    "make_gateway_judge_scorer",
    "phoenix_mlflow_trace_bridge",
    "run_ephemeral_mcp_server",
    "run_genai_evaluation",
    "run_responses_agent_smoke",
    "serialize_spans_to_otlp_request",
    "structured_output_validity",
    "validate_mcp_loopback_url",
    "validate_phoenix_otlp_endpoint",
]
