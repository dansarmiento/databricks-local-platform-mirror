"""Offline and loopback tests for MCP Streamable HTTP compliance and hybrid search stub."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from src.contracts.enums import ServiceStatus
from src.contracts.health import ServiceHealthProbe
from src.contracts.platform import FORBIDDEN_PORTS
from src.contracts.protocols import HealthProbeProtocol
from src.harnesses.mcp_compliance_probe import (
    McpComplianceReport,
    McpStreamableHttpComplianceProbe,
    create_reference_mcp_server,
    create_streamable_http_asgi_app,
    run_ephemeral_mcp_server,
    validate_mcp_loopback_url,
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

# ---------------------------------------------------------------------------
# MCP Streamable HTTP URL Validation & Contract Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_url",
    [
        "http://127.0.0.1:8765/mcp",
        "http://localhost:9001/mcp",
        "http://[::1]:9002/mcp",
        "https://127.0.0.1:9443/v1/mcp",
    ],
)
def test_validate_mcp_loopback_url_accepts_valid_loopback(valid_url: str) -> None:
    assert validate_mcp_loopback_url(valid_url) == valid_url


@pytest.mark.parametrize(
    "invalid_url",
    [
        "",
        "   ",
        "http://127.0.0.1:8765/mcp with space",
        "ws://127.0.0.1:8765/mcp",
        "ftp://127.0.0.1:8765/mcp",
        "http://0.0.0.0:8765/mcp",
        "http://[::]:8765/mcp",
        "http://example.com:8765/mcp",
        "http://192.168.1.10:8765/mcp",
        "http://user:pass@127.0.0.1:8765/mcp",
        "http://127.0.0.1:8765/",
        "http://127.0.0.1:8765",
        "http://127.0.0.1:8765/sse",
        "http://127.0.0.1:8765/sse/",
        "http://127.0.0.1:8765/v1/sse",
        "http://127.0.0.1:8765/SSE",
    ],
)
def test_validate_mcp_loopback_url_rejects_invalid_and_legacy_sse(invalid_url: str) -> None:
    with pytest.raises(ValueError):
        validate_mcp_loopback_url(invalid_url)


@pytest.mark.parametrize("forbidden_port", sorted(FORBIDDEN_PORTS))
def test_validate_mcp_loopback_url_rejects_all_forbidden_ports(forbidden_port: int) -> None:
    with pytest.raises(ValueError, match="FORBIDDEN_PORTS"):
        validate_mcp_loopback_url(f"http://127.0.0.1:{forbidden_port}/mcp")


def test_mcp_probe_satisfies_l0_health_probe_protocol() -> None:
    asgi_app = create_streamable_http_asgi_app()
    probe = McpStreamableHttpComplianceProbe(
        endpoint="http://127.0.0.1:8765/mcp",
        asgi_app=asgi_app,
    )
    assert isinstance(probe, HealthProbeProtocol)
    assert probe.endpoint == "http://127.0.0.1:8765/mcp"
    assert probe.service_name == "mcp_streamable_http"


def test_mcp_compliance_report_pydantic_invariants() -> None:
    now = datetime.now(tz=UTC)
    report = McpComplianceReport(
        endpoint="http://127.0.0.1:8765/mcp",
        compliant=True,
        status=ServiceStatus.HEALTHY,
        initialize_ok=True,
        session_id="sess-123",
        protocol_version="2025-11-25",
        tools_discovered=("describe_mirror_topology", "ping"),
        tool_call_ok=True,
        tool_call_name="ping",
        tool_call_output='{"reply": "pong"}',
        delete_session_ok=True,
        delete_status_code=200,
        legacy_sse_rejected=True,
        legacy_sse_status_code=404,
        server_name="dbx-local-mcp-reference",
        server_version="4.2.10",
        latency_ms=12.5,
        checked_at_utc=now,
    )
    assert report.is_healthy is True

    # Round-trip under extra="forbid" proves no @computed_field leakage.
    rehydrated = McpComplianceReport.model_validate(report.model_dump())
    assert rehydrated == report

    # Frozen immutability
    with pytest.raises(ValidationError):
        report.compliant = False  # type: ignore[misc]

    # Extra fields forbidden
    dumped = report.model_dump()
    dumped["unexpected_field"] = 1
    with pytest.raises(ValidationError):
        McpComplianceReport.model_validate(dumped)

    # Naive datetime rejected
    with pytest.raises(ValidationError):
        McpComplianceReport.model_validate(
            {**report.model_dump(), "checked_at_utc": datetime.now()}
        )

    # Non-UTC timezone rejected
    non_utc = datetime.now(tz=timezone(timedelta(hours=2)))
    with pytest.raises(ValidationError):
        McpComplianceReport.model_validate({**report.model_dump(), "checked_at_utc": non_utc})

    # NaN / Inf latency rejected
    with pytest.raises(ValidationError):
        McpComplianceReport.model_validate({**report.model_dump(), "latency_ms": float("nan")})


# ---------------------------------------------------------------------------
# Zero-Socket ASGITransport MCP Streamable HTTP Compliance Tests (Offline)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("json_response", [False, True])
async def test_mcp_probe_offline_asgi_transport_full_compliance(json_response: bool) -> None:
    server = create_reference_mcp_server("dbx-mirror-ref-test")
    asgi_app = create_streamable_http_asgi_app(server, path="/mcp", json_response=json_response)

    probe = McpStreamableHttpComplianceProbe(
        endpoint="http://127.0.0.1:8765/mcp",
        asgi_app=asgi_app,
        tool_name="ping",
        tool_arguments={"message": "hello-asgi"},
    )

    report = await probe.run_compliance_check()
    assert report.compliant is True
    assert report.is_healthy is True
    assert report.status == ServiceStatus.HEALTHY
    assert report.initialize_ok is True
    assert report.session_id is not None and len(report.session_id) > 0
    assert report.protocol_version is not None and len(report.protocol_version) > 0
    assert report.delete_session_ok is True
    assert report.delete_status_code in {200, 202, 204}
    assert "ping" in report.tools_discovered
    assert "describe_mirror_topology" in report.tools_discovered
    assert report.tool_call_ok is True
    assert report.tool_call_name == "ping"
    assert report.tool_call_output is not None and "hello-asgi" in report.tool_call_output
    assert report.legacy_sse_rejected is True
    assert report.legacy_sse_status_code in {404, 405}
    assert report.server_name == "dbx-mirror-ref-test"
    assert report.errors == ()
    assert report.checked_at_utc.tzinfo == UTC

    health = await probe.probe()
    assert isinstance(health, ServiceHealthProbe)
    assert health.service_name == "mcp_streamable_http"
    assert health.endpoint == "http://127.0.0.1:8765/mcp"
    assert health.status == ServiceStatus.HEALTHY
    assert health.remediation_hint is None
    assert health.version_info is not None and "mcp=" in health.version_info


async def test_mcp_probe_reports_degraded_when_target_tool_missing() -> None:
    asgi_app = create_streamable_http_asgi_app()
    probe = McpStreamableHttpComplianceProbe(
        endpoint="http://127.0.0.1:8765/mcp",
        asgi_app=asgi_app,
        tool_name="does_not_exist",
    )

    report = await probe.run_compliance_check()
    assert report.compliant is False
    assert report.status == ServiceStatus.DEGRADED
    assert report.initialize_ok is True
    assert report.delete_session_ok is True
    assert report.legacy_sse_rejected is True
    assert report.tool_call_ok is False
    assert any("does_not_exist" in err for err in report.errors)

    health = await probe.probe()
    assert health.status == ServiceStatus.DEGRADED
    assert health.remediation_hint is not None


async def test_mcp_probe_reports_degraded_when_legacy_sse_exposed_or_headers_missing() -> None:
    async def broken_mcp(_request: Request) -> JSONResponse:
        # Missing mcp-session-id header and wrong status on DELETE.
        if _request.method == "DELETE":
            return JSONResponse({"error": "not allowed"}, status_code=405)
        return JSONResponse({"jsonrpc": "2.0", "id": 1, "result": {}})

    async def legacy_sse(_request: Request) -> PlainTextResponse:
        return PlainTextResponse("event: endpoint\ndata: /messages\n\n", status_code=200)

    bad_app = Starlette(
        routes=[
            Route("/mcp", broken_mcp, methods=["POST", "DELETE", "GET"]),
            Route("/sse", legacy_sse, methods=["GET"]),
        ]
    )

    probe = McpStreamableHttpComplianceProbe(
        endpoint="http://127.0.0.1:8765/mcp",
        asgi_app=bad_app,
        manage_asgi_lifespan=False,
    )

    report = await probe.run_compliance_check()
    assert report.compliant is False
    assert report.status == ServiceStatus.DEGRADED
    assert report.initialize_ok is False
    assert report.delete_session_ok is False
    assert report.legacy_sse_rejected is False
    assert report.legacy_sse_status_code == 200
    assert len(report.errors) >= 3

    health = await probe.probe()
    assert health.status == ServiceStatus.DEGRADED
    assert health.remediation_hint is not None


def test_create_streamable_http_asgi_app_rejects_legacy_sse_path() -> None:
    with pytest.raises(ValueError, match="Legacy"):
        create_streamable_http_asgi_app(path="/sse")


# ---------------------------------------------------------------------------
# Live Ephemeral Loopback TCP Compliance Test (Excluded from `-m "not live"`)
# ---------------------------------------------------------------------------


@pytest.mark.live
async def test_mcp_probe_live_ephemeral_loopback_tcp() -> None:
    async with run_ephemeral_mcp_server() as endpoint_url:
        assert endpoint_url.startswith("http://127.0.0.1:")
        assert endpoint_url.endswith("/mcp")
        validated = validate_mcp_loopback_url(endpoint_url)
        assert validated == endpoint_url

        probe = McpStreamableHttpComplianceProbe(
            endpoint=endpoint_url,
            tool_name="ping",
            tool_arguments={"message": "live-loopback"},
        )
        report = await probe.run_compliance_check()
        assert report.compliant is True
        assert report.status == ServiceStatus.HEALTHY
        assert report.initialize_ok is True
        assert report.delete_session_ok is True
        assert report.tool_call_ok is True
        assert report.legacy_sse_rejected is True
        assert report.tool_call_output is not None and "live-loopback" in report.tool_call_output

        health = await probe.probe()
        assert health.status == ServiceStatus.HEALTHY


# ---------------------------------------------------------------------------
# Local Hybrid Search Parity Stub Tests (Offline)
# ---------------------------------------------------------------------------


class _FixedMapEmbedder:
    """Deterministic test embedder mapping text keywords to exact 3D vectors."""

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if "cardiac" in lower or "heart" in lower:
                rows.append([1.0, 0.0, 0.0])
            elif "oncology" in lower or "tumor" in lower:
                rows.append([0.0, 1.0, 0.0])
            elif "delta" in lower or "spark" in lower:
                rows.append([0.0, 0.0, 1.0])
            else:
                rows.append([0.6, 0.8, 0.0])
        return np.asarray(rows, dtype=np.float64)


def test_hashing_embedding_backend_protocol_and_determinism() -> None:
    backend = HashingEmbeddingBackend(dim=64)
    assert isinstance(backend, EmbeddingFn)
    assert backend.dim == 64

    empty = backend([])
    assert empty.shape == (0, 64)

    m1 = backend(["prior authorization clinical guideline", "delta lake unity catalog"])
    m2 = backend(["prior authorization clinical guideline", "delta lake unity catalog"])
    assert m1.shape == (2, 64)
    assert m1.dtype == np.float64
    assert np.allclose(m1, m2)
    assert np.allclose(np.linalg.norm(m1, axis=1), np.ones(2))

    with pytest.raises(ValueError):
        HashingEmbeddingBackend(dim=0)
    with pytest.raises(ValueError):
        HashingEmbeddingBackend(dim=16, ngram_range=(2, 1))


def test_search_pydantic_models_invariants_and_roundtrip() -> None:
    doc = SearchDocument(
        doc_id="doc-1",
        text="Prior authorization criteria for cardiac MRI.",
        metadata={"dept": "cardiology", "year": 2025, "score": 0.95, "active": True, "note": None},
        embedding=(0.6, 0.8),
    )
    assert SearchDocument.model_validate(doc.model_dump()) == doc

    hit = SearchHit(
        doc_id="doc-1",
        text=doc.text,
        score=0.88,
        rank=1,
        metadata=dict(doc.metadata),
        ann_score=0.9,
        bm25_score=1.4,
        rrf_score=0.88,
    )
    assert SearchHit.model_validate(hit.model_dump()) == hit

    result = SearchQueryResult(
        query_text="cardiac MRI",
        query_type=QueryType.HYBRID,
        hits=(hit,),
        total_candidates=5,
        filtered_candidates=2,
        filters_applied={"dept": "cardiology"},
        executed_at_utc=datetime.now(tz=UTC),
    )
    assert result.hit_ids == ("doc-1",)
    assert SearchQueryResult.model_validate(result.model_dump()) == result

    # Extra fields forbidden & frozen enforced
    with pytest.raises(ValidationError):
        SearchDocument.model_validate({**doc.model_dump(), "extra_key": "nope"})
    with pytest.raises(ValidationError):
        doc.doc_id = "mutated"  # type: ignore[misc]

    # Naive datetime rejected
    with pytest.raises(ValidationError):
        SearchQueryResult.model_validate({**result.model_dump(), "executed_at_utc": datetime.now()})

    # NaN/Inf embeddings rejected
    with pytest.raises(ValidationError):
        SearchDocument(doc_id="bad-nan", text="text", embedding=(float("nan"), 1.0))
    with pytest.raises(ValidationError):
        SearchDocument(doc_id="bad-inf", text="text", embedding=(float("inf"), 1.0))
    with pytest.raises(ValidationError):
        SearchDocument(doc_id="bad-empty", text="text", embedding=())


def test_ann_full_text_and_hybrid_rrf_ranking_and_zero_lexical_hits() -> None:
    embedder = _FixedMapEmbedder()
    assert isinstance(embedder, EmbeddingFn)

    index = LocalHybridSearchIndex(
        embedding_fn=embedder,
        embedding_dim=3,
        bm25_k1=1.5,
        bm25_b=0.75,
        rrf_k=60,
        ann_weight=0.5,
        bm25_weight=0.5,
    )

    # doc-a: semantically cardiac (vec [1,0,0]) but does NOT contain keyword "troponin"
    # doc-b: semantically oncology (vec [0,1,0]) and repeats keyword "troponin"
    # doc-c: semantically mixed ([0.6,0.8,0]) and mentions "troponin" once
    docs = [
        SearchDocument(
            doc_id="doc-a",
            text="cardiac stress imaging protocol",
            embedding=(1.0, 0.0, 0.0),
        ),
        SearchDocument(
            doc_id="doc-b",
            text="oncology biomarker troponin troponin assay",
            embedding=(0.0, 1.0, 0.0),
        ),
        SearchDocument(
            doc_id="doc-c",
            text="mixed clinical guideline mentioning troponin",
            embedding=(0.6, 0.8, 0.0),
        ),
    ]
    assert index.upsert(docs) == 3
    assert len(index) == 3

    # 1. ANN query aligned with [1, 0, 0]: doc-a (1.0) > doc-c (0.6) > doc-b (0.0)
    ann_res = index.query(
        query_text="cardiac",
        query_type=QueryType.ANN,
        query_vector=[1.0, 0.0, 0.0],
        num_results=3,
    )
    assert ann_res.hit_ids == ("doc-a", "doc-c", "doc-b")
    assert math.isclose(ann_res.hits[0].score, 1.0, abs_tol=1e-9)
    assert math.isclose(ann_res.hits[1].score, 0.6, abs_tol=1e-9)
    assert math.isclose(ann_res.hits[2].score, 0.0, abs_tol=1e-9)

    # 2. FULL_TEXT BM25 query for "troponin": doc-b (tf=2) > doc-c (tf=1); doc-a excluded (0 hits)
    ft_res = index.query(query_text="troponin", query_type=QueryType.FULL_TEXT, num_results=3)
    assert ft_res.hit_ids == ("doc-b", "doc-c")
    assert ft_res.hits[0].bm25_score is not None and ft_res.hits[1].bm25_score is not None
    assert ft_res.hits[0].bm25_score > ft_res.hits[1].bm25_score > 0.0

    # 2b. FULL_TEXT query with zero lexical matches returns empty hits cleanly
    empty_ft = index.query(
        query_text="zzz_nonexistent_token_xyz",
        query_type=QueryType.FULL_TEXT,
        num_results=3,
    )
    assert empty_ft.hits == ()
    assert empty_ft.filtered_candidates == 3

    # 3. HYBRID RRF: query vector favors doc-a (rank 1), doc-c (rank 2), doc-b (rank 3),
    # while lexical "troponin" favors doc-b (rank 1), doc-c (rank 2), doc-a (no lexical hit = 0).
    # Exact RRF scores (k=60, w_ann=0.5, w_bm25=0.5):
    #   doc-c: 0.5/62 + 0.5/62 = 1.0/62
    #   doc-b: 0.5/63 + 0.5/61
    #   doc-a: 0.5/61 + 0.0
    hybrid_res = index.query(
        query_text="troponin",
        query_type=QueryType.HYBRID,
        query_vector=[1.0, 0.0, 0.0],
        num_results=3,
    )
    expected_scores = {
        "doc-b": 0.5 / 63.0 + 0.5 / 61.0,
        "doc-c": 0.5 / 62.0 + 0.5 / 62.0,
        "doc-a": 0.5 / 61.0,
    }
    assert hybrid_res.hit_ids == ("doc-b", "doc-c", "doc-a")
    for hit in hybrid_res.hits:
        assert hit.rrf_score is not None
        assert math.isclose(hit.rrf_score, expected_scores[hit.doc_id], rel_tol=1e-12)

    # 4. HYBRID with ZERO lexical hits: degrades cleanly to ANN RRF without error
    zero_lex_hybrid = index.query(
        query_text="zzz_unmatched_vocabulary_term",
        query_type=QueryType.HYBRID,
        query_vector=[1.0, 0.0, 0.0],
        num_results=3,
    )
    assert zero_lex_hybrid.hit_ids == ("doc-a", "doc-c", "doc-b")
    for rank_idx, hit in enumerate(zero_lex_hybrid.hits, start=1):
        assert hit.bm25_score == 0.0
        assert hit.rrf_score is not None
        assert math.isclose(hit.rrf_score, 0.5 / (60 + rank_idx), rel_tol=1e-12)


def test_deterministic_tie_breaking_by_doc_id_across_all_query_types() -> None:
    index = LocalHybridSearchIndex(embedding_dim=2)
    # Insert out of lexicographical order with identical text and identical vectors.
    docs = [
        SearchDocument(doc_id="doc-z", text="exact duplicate clause", embedding=(1.0, 0.0)),
        SearchDocument(doc_id="doc-a", text="exact duplicate clause", embedding=(1.0, 0.0)),
        SearchDocument(doc_id="doc-m", text="exact duplicate clause", embedding=(1.0, 0.0)),
    ]
    index.upsert(docs)

    for qtype in (QueryType.ANN, QueryType.FULL_TEXT, QueryType.HYBRID):
        res = index.query(
            query_text="exact duplicate clause",
            query_type=qtype,
            query_vector=[1.0, 0.0],
            num_results=3,
        )
        assert res.hit_ids == ("doc-a", "doc-m", "doc-z")


def test_embedding_nan_inf_and_dimension_validation() -> None:
    index = LocalHybridSearchIndex(embedding_dim=3)
    index.upsert([SearchDocument(doc_id="ok-1", text="valid doc", embedding=(1.0, 0.0, 0.0))])

    # Dimension mismatch on upsert
    with pytest.raises(ValueError, match="dimension mismatch"):
        index.upsert([SearchDocument(doc_id="bad-dim", text="wrong dim", embedding=(1.0, 0.0))])

    # Dimension mismatch on query_vector
    with pytest.raises(ValueError, match="dimension mismatch"):
        index.query("valid", query_type=QueryType.ANN, query_vector=[1.0, 0.0])

    # NaN / Inf on query_vector
    with pytest.raises(ValueError, match="NaN or Inf"):
        index.query("valid", query_type=QueryType.ANN, query_vector=[1.0, float("nan"), 0.0])
    with pytest.raises(ValueError, match="NaN or Inf"):
        index.query("valid", query_type=QueryType.ANN, query_vector=[1.0, float("inf"), 0.0])

    # Faulty custom EmbeddingFn returning NaN
    def bad_nan_embedder(texts: Sequence[str]) -> np.ndarray:
        return np.full((len(texts), 3), np.nan, dtype=np.float64)

    bad_idx = LocalHybridSearchIndex(embedding_fn=bad_nan_embedder, embedding_dim=3)
    with pytest.raises(ValueError, match="NaN or Inf"):
        bad_idx.upsert([SearchDocument(doc_id="d1", text="hello")])

    # Faulty custom EmbeddingFn returning wrong dimension
    def bad_dim_embedder(texts: Sequence[str]) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float64)

    bad_dim_idx = LocalHybridSearchIndex(embedding_fn=bad_dim_embedder, embedding_dim=3)
    with pytest.raises(ValueError, match="dimension mismatch"):
        bad_dim_idx.upsert([SearchDocument(doc_id="d1", text="hello")])


def test_databricks_vector_search_prefilter_grammar_all_operators() -> None:
    index = LocalHybridSearchIndex(embedding_dim=2)
    index.upsert(
        [
            SearchDocument(
                doc_id="d1",
                text="cardiology clinical trial alpha",
                metadata={"dept": "cardiology", "status": "active", "year": 2023, "risk": 0.2},
                embedding=(1.0, 0.0),
            ),
            SearchDocument(
                doc_id="d2",
                text="oncology clinical trial beta",
                metadata={"dept": "oncology", "status": "active", "year": 2024, "risk": 0.5},
                embedding=(0.9, 0.1),
            ),
            SearchDocument(
                doc_id="d3",
                text="neurology clinical trial gamma",
                metadata={"dept": "neurology", "status": "archived", "year": 2025, "risk": 0.8},
                embedding=(0.8, 0.2),
            ),
            SearchDocument(
                doc_id="d4",
                text="cardiology clinical trial delta",
                metadata={"dept": "cardiology", "status": "deleted", "year": 2026, "risk": 0.95},
                embedding=(0.95, 0.05),
            ),
        ]
    )

    # Implicit '=' and explicit '='
    eq_implicit = index.query("trial", query_vector=[1.0, 0.0], filters={"dept": "cardiology"})
    assert set(eq_implicit.hit_ids) == {"d1", "d4"}
    assert eq_implicit.total_candidates == 4
    assert eq_implicit.filtered_candidates == 2

    eq_explicit = index.query("trial", query_vector=[1.0, 0.0], filters={"dept =": "oncology"})
    assert eq_explicit.hit_ids == ("d2",)

    # List-IN (implicit and explicit)
    in_implicit = index.query(
        "trial", query_vector=[1.0, 0.0], filters={"dept": ["oncology", "neurology"]}
    )
    assert set(in_implicit.hit_ids) == {"d2", "d3"}

    in_explicit = index.query(
        "trial", query_vector=[1.0, 0.0], filters={"dept IN": ["oncology", "neurology"]}
    )
    assert set(in_explicit.hit_ids) == {"d2", "d3"}

    # NOT / != / NOT IN
    not_scalar = index.query("trial", query_vector=[1.0, 0.0], filters={"status NOT": "archived"})
    assert set(not_scalar.hit_ids) == {"d1", "d2", "d4"}

    neq_scalar = index.query("trial", query_vector=[1.0, 0.0], filters={"status !=": "active"})
    assert set(neq_scalar.hit_ids) == {"d3", "d4"}

    not_list = index.query(
        "trial", query_vector=[1.0, 0.0], filters={"status NOT": ["archived", "deleted"]}
    )
    assert set(not_list.hit_ids) == {"d1", "d2"}

    not_in = index.query(
        "trial", query_vector=[1.0, 0.0], filters={"status NOT IN": ["archived", "deleted"]}
    )
    assert set(not_in.hit_ids) == {"d1", "d2"}

    # Range operators: >, >=, <, <=
    gt_res = index.query("trial", query_vector=[1.0, 0.0], filters={"year >": 2024})
    assert set(gt_res.hit_ids) == {"d3", "d4"}

    gte_res = index.query("trial", query_vector=[1.0, 0.0], filters={"year >=": 2024})
    assert set(gte_res.hit_ids) == {"d2", "d3", "d4"}

    lt_res = index.query("trial", query_vector=[1.0, 0.0], filters={"risk <": 0.5})
    assert set(lt_res.hit_ids) == {"d1"}

    lte_res = index.query("trial", query_vector=[1.0, 0.0], filters={"risk <=": 0.5})
    assert set(lte_res.hit_ids) == {"d1", "d2"}

    # Combined multi-clause pre-filter applied BEFORE num_results truncation
    combined = index.query(
        "trial",
        query_vector=[1.0, 0.0],
        num_results=1,
        filters={"status !=": "deleted", "year >=": 2024, "risk <=": 0.8},
    )
    assert combined.filtered_candidates == 2
    assert len(combined.hits) == 1
    assert combined.hits[0].doc_id == "d2"

    # Invalid filter operator rejected
    with pytest.raises(ValueError, match="Unsupported filter clause"):
        index.query("trial", query_vector=[1.0, 0.0], filters={"dept LIKE": "%cardio%"})


def test_prefilter_bool_int_non_equivalence_and_mismatched_type_ranges() -> None:
    index = LocalHybridSearchIndex(embedding_dim=2)
    index.upsert(
        [
            SearchDocument(
                doc_id="b-true",
                text="clinical record true flag count one",
                metadata={"flag": True, "count": 1, "label": "2025"},
                embedding=(1.0, 0.0),
            ),
            SearchDocument(
                doc_id="b-false",
                text="clinical record false flag count zero",
                metadata={"flag": False, "count": 0, "label": "2024"},
                embedding=(0.0, 1.0),
            ),
        ]
    )

    # bool and int must NEVER compare equal (True != 1, False != 0) across =, IN, NOT, NOT IN.
    assert index.query("record", query_vector=[1.0, 0.0], filters={"flag": 1}).hit_ids == ()
    assert index.query("record", query_vector=[1.0, 0.0], filters={"flag": 0}).hit_ids == ()
    assert index.query("record", query_vector=[1.0, 0.0], filters={"count": True}).hit_ids == ()
    assert index.query("record", query_vector=[1.0, 0.0], filters={"count": False}).hit_ids == ()
    assert index.query("record", query_vector=[1.0, 0.0], filters={"flag": True}).hit_ids == (
        "b-true",
    )
    assert index.query("record", query_vector=[1.0, 0.0], filters={"count": 1}).hit_ids == (
        "b-true",
    )
    assert index.query("record", query_vector=[1.0, 0.0], filters={"flag IN": [1, 0]}).hit_ids == ()
    assert set(
        index.query("record", query_vector=[1.0, 0.0], filters={"flag NOT IN": [1]}).hit_ids
    ) == {"b-true", "b-false"}

    # Mismatched-type range comparisons return zero matches safely instead of raising TypeError.
    assert index.query("record", query_vector=[1.0, 0.0], filters={"label >": 2020}).hit_ids == ()
    assert index.query("record", query_vector=[1.0, 0.0], filters={"count >": "0"}).hit_ids == ()
    assert index.query("record", query_vector=[1.0, 0.0], filters={"flag >": 0}).hit_ids == ()

    # Boolean values on range operators are rejected up front.
    with pytest.raises(ValueError, match="non-bool scalar"):
        index.query("record", query_vector=[1.0, 0.0], filters={"count >": True})


def test_pyarrow_table_lossless_round_trip() -> None:
    original = LocalHybridSearchIndex(
        embedding_dim=32,
        bm25_k1=1.4,
        bm25_b=0.7,
        rrf_k=50,
        ann_weight=0.6,
        bm25_weight=0.4,
    )
    docs = [
        SearchDocument(
            doc_id="p-1",
            text="Databricks Lakebase Postgres 17 operational session store",
            metadata={
                "service": "lakebase",
                "port": 5434,
                "latency_target_ms": 12.5,
                "active": True,
                "note": None,
            },
        ),
        SearchDocument(
            doc_id="p-2",
            text="MLflow 3 prompt registry aliases and GenAI evaluation harness",
            metadata={
                "service": "mlflow",
                "port": 5050,
                "latency_target_ms": 25.0,
                "active": True,
                "note": "alias-routing",
            },
        ),
        SearchDocument(
            doc_id="p-3",
            text="Arize Phoenix OTLP HTTP traces endpoint on loopback",
            metadata={
                "service": "phoenix",
                "port": 6007,
                "latency_target_ms": 8.25,
                "active": False,
                "note": None,
            },
        ),
    ]
    original.upsert(docs)

    table = original.to_arrow_table()
    assert isinstance(table, pa.Table)
    assert table.num_rows == 3
    assert set(table.column_names) == {"doc_id", "text", "metadata_json", "embedding"}

    restored = LocalHybridSearchIndex.from_arrow_table(table)
    assert len(restored) == 3
    assert restored.embedding_dim == original.embedding_dim
    assert restored.bm25_k1 == original.bm25_k1
    assert restored.bm25_b == original.bm25_b
    assert restored.rrf_k == original.rrf_k
    assert restored.ann_weight == original.ann_weight
    assert restored.bm25_weight == original.bm25_weight

    for doc_id in ("p-1", "p-2", "p-3"):
        orig_doc = original.get_document(doc_id)
        rest_doc = restored.get_document(doc_id)
        assert orig_doc is not None and rest_doc is not None
        assert rest_doc == orig_doc

    for qtype in (QueryType.ANN, QueryType.FULL_TEXT, QueryType.HYBRID):
        r1 = original.query("MLflow prompt registry traces", query_type=qtype, num_results=3)
        r2 = restored.query("MLflow prompt registry traces", query_type=qtype, num_results=3)
        assert r2.hit_ids == r1.hit_ids
        for h1, h2 in zip(r1.hits, r2.hits, strict=True):
            assert math.isclose(h1.score, h2.score, rel_tol=1e-12, abs_tol=1e-12)
            assert h1.metadata == h2.metadata

    # Empty index round-trip preserves configuration
    empty_idx = LocalHybridSearchIndex(embedding_dim=16, rrf_k=45)
    empty_restored = LocalHybridSearchIndex.from_arrow_table(empty_idx.to_arrow_table())
    assert len(empty_restored) == 0
    assert empty_restored.embedding_dim == 16
    assert empty_restored.rrf_k == 45

    # Missing required columns raises ValueError
    bad_table = pa.Table.from_pydict({"doc_id": ["x"], "text": ["y"]})
    with pytest.raises(ValueError, match="missing required columns"):
        LocalHybridSearchIndex.from_arrow_table(bad_table)


def test_from_arrow_table_infers_non_default_dim_without_schema_metadata() -> None:
    plain_schema = pa.schema(
        [
            pa.field("doc_id", pa.string(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("metadata_json", pa.string(), nullable=False),
            pa.field("embedding", pa.list_(pa.float64()), nullable=False),
        ]
    )
    plain_table = pa.Table.from_pydict(
        {
            "doc_id": ["m-1", "m-2"],
            "text": ["cardiac protocol alpha", "oncology protocol beta"],
            "metadata_json": ['{"dept": "cardiology"}', '{"dept": "oncology"}'],
            "embedding": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        },
        schema=plain_schema,
    )
    assert plain_table.schema.metadata is None

    restored = LocalHybridSearchIndex.from_arrow_table(plain_table)
    assert restored.embedding_dim == 4
    assert len(restored) == 2

    ann = restored.query(
        "cardiac",
        query_type=QueryType.ANN,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        num_results=2,
    )
    assert ann.hit_ids == ("m-1", "m-2")

    # Text-only ANN query also works because the fallback HashingEmbeddingBackend uses dim=4.
    text_ann = restored.query("cardiac protocol", query_type=QueryType.ANN, num_results=2)
    assert len(text_ann.hits) == 2

    # Inconsistent vector dimensions in a metadata-less table fail validation.
    mismatch_table = pa.Table.from_pydict(
        {
            "doc_id": ["m-1", "m-2"],
            "text": ["row one", "row two"],
            "metadata_json": ["{}", "{}"],
            "embedding": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]],
        },
        schema=plain_schema,
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        LocalHybridSearchIndex.from_arrow_table(mismatch_table)

    # Empty metadata-less table falls back to default dim=256.
    empty_plain = pa.Table.from_pydict(
        {"doc_id": [], "text": [], "metadata_json": [], "embedding": []},
        schema=plain_schema,
    )
    empty_restored = LocalHybridSearchIndex.from_arrow_table(empty_plain)
    assert len(empty_restored) == 0
    assert empty_restored.embedding_dim == 256


def test_upsert_same_batch_duplicate_doc_id_last_write_wins() -> None:
    index = LocalHybridSearchIndex(embedding_fn=_FixedMapEmbedder(), embedding_dim=3)

    # First occurrence has precomputed vector (1,0,0); later occurrence has embedding=None
    # with oncology text -> must compute fresh (0,1,0) rather than reusing stale (1,0,0).
    upserted_count = index.upsert(
        [
            SearchDocument(
                doc_id="d1",
                text="cardiac stale version",
                metadata={"rev": 1},
                embedding=(1.0, 0.0, 0.0),
            ),
            SearchDocument(
                doc_id="d1",
                text="oncology fresh version",
                metadata={"rev": 2},
                embedding=None,
            ),
        ]
    )
    assert upserted_count == 1
    assert len(index) == 1

    stored_d1 = index.get_document("d1")
    assert stored_d1 is not None
    assert stored_d1.text == "oncology fresh version"
    assert stored_d1.metadata == {"rev": 2}
    assert stored_d1.embedding == (0.0, 1.0, 0.0)

    # Reverse direction in the same batch: embedding=None superseded by explicit precomputed vector.
    index.upsert(
        [
            SearchDocument(doc_id="d2", text="cardiac draft", embedding=None),
            SearchDocument(doc_id="d2", text="delta final", embedding=(0.0, 0.0, 1.0)),
        ]
    )
    stored_d2 = index.get_document("d2")
    assert stored_d2 is not None
    assert stored_d2.text == "delta final"
    assert stored_d2.embedding == (0.0, 0.0, 1.0)


def test_upsert_overwrites_existing_doc_id_and_handles_zero_norm_vector() -> None:
    index = LocalHybridSearchIndex(embedding_dim=2)
    index.upsert(
        [
            SearchDocument(doc_id="d1", text="initial text", embedding=(0.0, 0.0)),
            SearchDocument(doc_id="d2", text="target text", embedding=(1.0, 0.0)),
        ]
    )
    res_zero = index.query("target", query_type=QueryType.ANN, query_vector=[1.0, 0.0])
    assert res_zero.hit_ids == ("d2", "d1")
    assert res_zero.hits[1].score == 0.0

    # Upsert overwrites d1
    index.upsert([SearchDocument(doc_id="d1", text="updated target", embedding=(1.0, 0.0))])
    assert len(index) == 2
    updated_doc: Any = index.get_document("d1")
    assert updated_doc is not None and updated_doc.text == "updated target"


# ---------------------------------------------------------------------------
# Package Public Export Contract Test (`src.harnesses.__all__`)
# ---------------------------------------------------------------------------


def test_harnesses_package_exports_all_36_locked_symbols() -> None:
    import src.harnesses as harnesses

    expected_exports = [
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
    assert len(expected_exports) == 36
    assert harnesses.__all__ == sorted(harnesses.__all__)
    assert harnesses.__all__ == expected_exports
    for symbol in expected_exports:
        assert hasattr(harnesses, symbol), f"Missing exported symbol: {symbol}"
        assert getattr(harnesses, symbol) is not None
