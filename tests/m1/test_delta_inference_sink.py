"""Offline tests for Worker B: ACID DeltaInferenceSink, Arrow MAP schema, and Spark ANSI SQL."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pytest
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession
from pyspark.sql.types import MapType, StringType

from src.contracts.enums import DestinationType
from src.contracts.inference_log import GatewayInferenceRecord
from src.contracts.protocols import InferenceLogSinkProtocol
from src.storage import (
    GATEWAY_INFERENCE_ARROW_SCHEMA,
    DeltaInferenceSink,
    records_to_arrow_table,
)
from tests.conftest import resolve_java17_home

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYTICS_SQL_PATH = REPO_ROOT / "sql" / "gateway_analytics" / "usage_and_latency.sql"


def _make_record(
    *,
    request_id: str,
    requester: str = "prior-auth-svc",
    destination_name: str = "clinical-specialist",
    destination_model: str = "nativ-community/medgemma-2-26B-A4B-it-6bit",
    status_code: int = 200,
    latency_ms: int = 100,
    ttfb_ms: int = 25,
    prompt_tokens: int = 40,
    completion_tokens: int = 20,
    request_tags: dict[str, str] | None = None,
    logging_error_codes: list[str] | None = None,
    event_time: datetime | None = None,
) -> GatewayInferenceRecord:
    return GatewayInferenceRecord(
        request_id=request_id,
        invocation_id=f"inv-{request_id}",
        request_tags=request_tags if request_tags is not None else {"env": "local"},
        event_time=event_time or datetime(2026, 12, 18, 20, 0, 0, tzinfo=UTC),
        status_code=status_code,
        sampling_fraction=1.0,
        latency_ms=latency_ms,
        time_to_first_byte_ms=ttfb_ms,
        request='{"messages":[{"role":"user","content":"synthetic prompt"}]}',
        response='{"choices":[{"message":{"content":"synthetic answer"}}]}',
        destination_type=DestinationType.LOCAL_OPEN_WEIGHT,
        destination_name=destination_name,
        destination_model=destination_model,
        logging_error_codes=logging_error_codes or [],
        requester=requester,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def test_arrow_schema_matches_c3_and_enforces_non_null_map_keys() -> None:
    expected_columns = list(GatewayInferenceRecord.model_fields.keys())
    assert GATEWAY_INFERENCE_ARROW_SCHEMA.names == expected_columns
    assert len(GATEWAY_INFERENCE_ARROW_SCHEMA) == 19

    tags_field = GATEWAY_INFERENCE_ARROW_SCHEMA.field("request_tags")
    assert tags_field.nullable is False
    assert isinstance(tags_field.type, pa.MapType)
    assert tags_field.type.key_field.name == "key"
    assert tags_field.type.key_field.nullable is False
    assert tags_field.type.item_field.name == "value"
    assert tags_field.type.item_field.nullable is True

    event_time_field = GATEWAY_INFERENCE_ARROW_SCHEMA.field("event_time")
    assert event_time_field.type == pa.timestamp("us", tz="UTC")

    sample = _make_record(request_id="req-schema-1", request_tags={"tier": "p1", "env": "local"})
    arrow_table = records_to_arrow_table([sample])
    assert arrow_table.schema.equals(GATEWAY_INFERENCE_ARROW_SCHEMA)


def test_delta_sink_lazy_init_multi_commit_acid_roundtrip_and_concurrency(tmp_path: Path) -> None:
    table_dir = tmp_path / "lakehouse" / "gateway" / "inference_logs"
    sink = DeltaInferenceSink(table_dir)

    assert isinstance(sink, InferenceLogSinkProtocol)
    assert not table_dir.exists()
    assert sink.is_healthy() is True
    assert sink.table_version() is None

    # Empty append & flush must remain pure no-ops with zero disk writes
    assert sink.append([]) == 0
    sink.flush()
    assert not table_dir.exists()

    # Batch 1 -> Delta version 0
    rec1 = _make_record(
        request_id="req-001",
        request_tags={"app": "pa", "env": "local"},
        logging_error_codes=[],
    )
    rec2 = _make_record(
        request_id="req-002",
        status_code=429,
        latency_ms=3,
        ttfb_ms=3,
        prompt_tokens=0,
        completion_tokens=0,
        request_tags={},
        logging_error_codes=["RATE_LIMIT_QPM"],
    )
    assert sink.append([rec1, rec2]) == 2
    assert sink.pending_count() == 2
    sink.flush()

    assert sink.pending_count() == 0
    assert sink.table_version() == 0
    assert sink.is_healthy() is True

    # Batch 2 -> Delta version 1
    rec3 = _make_record(
        request_id="req-003",
        status_code=403,
        latency_ms=2,
        ttfb_ms=2,
        prompt_tokens=0,
        completion_tokens=0,
        request_tags={"policy": "phi-guard"},
        logging_error_codes=["GUARDRAIL_BLOCKED"],
    )
    sink.append([rec3])
    sink.flush()
    assert sink.table_version() == 1

    # Concurrent multi-threaded appends + flushes
    def _write_worker(idx: int) -> None:
        rec = _make_record(request_id=f"req-thread-{idx}", latency_ms=50 + idx, ttfb_ms=10)
        sink.append([rec])
        sink.flush()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_write_worker, range(8)))

    loaded = sink.read_records()
    assert len(loaded) == 11
    by_id = {row.request_id: row for row in loaded}
    assert by_id["req-001"].request_tags == {"app": "pa", "env": "local"}
    assert by_id["req-002"].request_tags == {}
    assert by_id["req-002"].logging_error_codes == ["RATE_LIMIT_QPM"]
    assert by_id["req-003"].logging_error_codes == ["GUARDRAIL_BLOCKED"]


def test_delta_sink_and_analytics_sql_verified_offline_with_pyspark_ansi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify deltalake -> PySpark 3.5 / Delta 3.3 MAP interop and usage_and_latency.sql."""
    table_dir = tmp_path / "inference_logs"
    sink = DeltaInferenceSink(table_dir)

    base_ts = datetime(2026, 12, 18, 20, 0, 0, tzinfo=UTC)
    records = [
        # Group A: (svc-alpha, clinical-specialist)
        # 3x successful 200 + 1x 429 + 1x 403 GUARDRAIL_BLOCKED
        # + 1x 403 SIDECAR_ROUTE_FORBIDDEN + 1x 200 STREAM_ABORTED (extreme latency/TTFB)
        # Effective 2xx latencies: [100, 200, 300] -> P50 = 200.0, P95 = 290.0
        # Effective 2xx TTFBs:     [20,  40,  60]  -> P50 = 40.0,  P95 = 58.0
        _make_record(
            request_id="a-1",
            requester="svc-alpha",
            destination_name="clinical-specialist",
            status_code=200,
            latency_ms=100,
            ttfb_ms=20,
            prompt_tokens=100,
            completion_tokens=50,
            request_tags={"env": "local", "team": "hls"},
            event_time=base_ts,
        ),
        _make_record(
            request_id="a-2",
            requester="svc-alpha",
            destination_name="clinical-specialist",
            status_code=200,
            latency_ms=200,
            ttfb_ms=40,
            prompt_tokens=120,
            completion_tokens=80,
            request_tags={"env": "local"},
            event_time=base_ts + timedelta(seconds=1),
        ),
        _make_record(
            request_id="a-3",
            requester="svc-alpha",
            destination_name="clinical-specialist",
            status_code=200,
            latency_ms=300,
            ttfb_ms=60,
            prompt_tokens=80,
            completion_tokens=70,
            request_tags={},
            event_time=base_ts + timedelta(seconds=2),
        ),
        _make_record(
            request_id="a-4",
            requester="svc-alpha",
            destination_name="clinical-specialist",
            status_code=429,
            latency_ms=1,
            ttfb_ms=1,
            prompt_tokens=0,
            completion_tokens=0,
            logging_error_codes=["RATE_LIMIT_QPM"],
            event_time=base_ts + timedelta(seconds=3),
        ),
        _make_record(
            request_id="a-5",
            requester="svc-alpha",
            destination_name="clinical-specialist",
            status_code=403,
            latency_ms=2,
            ttfb_ms=2,
            prompt_tokens=0,
            completion_tokens=0,
            logging_error_codes=["GUARDRAIL_BLOCKED"],
            event_time=base_ts + timedelta(seconds=4),
        ),
        _make_record(
            request_id="a-6",
            requester="svc-alpha",
            destination_name="clinical-specialist",
            status_code=403,
            latency_ms=3,
            ttfb_ms=3,
            prompt_tokens=0,
            completion_tokens=0,
            logging_error_codes=["SIDECAR_ROUTE_FORBIDDEN"],
            event_time=base_ts + timedelta(seconds=5),
        ),
        _make_record(
            request_id="a-7",
            requester="svc-alpha",
            destination_name="clinical-specialist",
            status_code=200,
            latency_ms=99999,
            ttfb_ms=5000,
            prompt_tokens=0,
            completion_tokens=0,
            logging_error_codes=["STREAM_ABORTED"],
            event_time=base_ts + timedelta(seconds=6),
        ),
        # Group B: (svc-beta, sql-architect) -> 100% error group
        # (1x 403 GUARDRAIL_BLOCKED, 1x 502, 1x 403 UPSTREAM_HTTP_403, 1x 200 STREAM_ABORTED)
        # Verifies ANSI-safe NULL percentiles and strict guardrail/error attribution
        _make_record(
            request_id="b-1",
            requester="svc-beta",
            destination_name="sql-architect",
            destination_model="mlx-community/Qwen3.5-27B-4bit",
            status_code=403,
            latency_ms=1,
            ttfb_ms=1,
            prompt_tokens=0,
            completion_tokens=0,
            logging_error_codes=["GUARDRAIL_BLOCKED"],
            event_time=base_ts + timedelta(seconds=7),
        ),
        _make_record(
            request_id="b-2",
            requester="svc-beta",
            destination_name="sql-architect",
            destination_model="mlx-community/Qwen3.5-27B-4bit",
            status_code=502,
            latency_ms=15,
            ttfb_ms=15,
            prompt_tokens=0,
            completion_tokens=0,
            logging_error_codes=["UPSTREAM_UNREACHABLE"],
            event_time=base_ts + timedelta(seconds=8),
        ),
        _make_record(
            request_id="b-3",
            requester="svc-beta",
            destination_name="sql-architect",
            destination_model="mlx-community/Qwen3.5-27B-4bit",
            status_code=403,
            latency_ms=12,
            ttfb_ms=12,
            prompt_tokens=0,
            completion_tokens=0,
            logging_error_codes=["UPSTREAM_HTTP_403"],
            event_time=base_ts + timedelta(seconds=9),
        ),
        _make_record(
            request_id="b-4",
            requester="svc-beta",
            destination_name="sql-architect",
            destination_model="mlx-community/Qwen3.5-27B-4bit",
            status_code=200,
            latency_ms=5000,
            ttfb_ms=1000,
            prompt_tokens=0,
            completion_tokens=0,
            logging_error_codes=["STREAM_ABORTED"],
            event_time=base_ts + timedelta(seconds=10),
        ),
    ]
    sink.append(records)
    sink.flush()

    java17_home = resolve_java17_home()
    monkeypatch.setenv("JAVA_HOME", java17_home)
    monkeypatch.setenv("PATH", f"{java17_home}/bin:{os.environ.get('PATH', '')}")

    ivy_dir = REPO_ROOT / ".cache" / "ivy"
    ivy_jars_dir = ivy_dir / "jars"
    ivy_dir.mkdir(parents=True, exist_ok=True)

    builder = (
        SparkSession.Builder()
        .appName("dbx-mirror-m1-delta-sql-verification")
        .master("local[1]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.ansi.enabled", "true")
        .config("spark.jars.ivy", str(ivy_dir))
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
    )

    cached_jars = sorted(ivy_jars_dir.glob("*.jar")) if ivy_jars_dir.is_dir() else []
    has_delta_jars = any("delta-spark" in jar.name for jar in cached_jars)
    if has_delta_jars:
        jar_csv = ",".join(str(jar) for jar in cached_jars)
        spark = builder.config("spark.jars", jar_csv).getOrCreate()
    else:
        spark = configure_spark_with_delta_pip(builder).getOrCreate()

    try:
        assert spark.conf.get("spark.sql.ansi.enabled") == "true"

        df = spark.read.format("delta").load(str(table_dir))
        assert df.count() == 11

        # Verify strict MAP<STRING, STRING> Parquet/Delta schema parity
        tags_spark_type = df.schema["request_tags"].dataType
        assert isinstance(tags_spark_type, MapType)
        assert isinstance(tags_spark_type.keyType, StringType)
        assert isinstance(tags_spark_type.valueType, StringType)
        assert tags_spark_type.valueContainsNull is True

        df.createOrReplaceTempView("gateway_inference_logs")
        sql_text = ANALYTICS_SQL_PATH.read_text(encoding="utf-8")
        result_rows = spark.sql(sql_text).collect()
        by_group = {(row["requester"], row["destination_name"]): row for row in result_rows}

        alpha = by_group[("svc-alpha", "clinical-specialist")]
        assert alpha["total_requests"] == 7
        assert alpha["successful_requests"] == 3
        assert alpha["p50_latency_ms"] == pytest.approx(200.0)
        assert alpha["p95_latency_ms"] == pytest.approx(290.0)
        assert alpha["p50_ttfb_ms"] == pytest.approx(40.0)
        assert alpha["p95_ttfb_ms"] == pytest.approx(58.0)
        assert alpha["error_rate"] == pytest.approx(4.0 / 7.0)
        assert alpha["rate_429"] == pytest.approx(1.0 / 7.0)
        assert alpha["guardrail_blocked_count"] == 1
        assert alpha["total_prompt_tokens"] == 300
        assert alpha["total_completion_tokens"] == 200
        assert alpha["total_tokens"] == 500

        beta = by_group[("svc-beta", "sql-architect")]
        assert beta["total_requests"] == 4
        assert beta["successful_requests"] == 0
        assert beta["p50_latency_ms"] is None
        assert beta["p95_latency_ms"] is None
        assert beta["p50_ttfb_ms"] is None
        assert beta["p95_ttfb_ms"] is None
        assert beta["error_rate"] == pytest.approx(1.0)
        assert beta["rate_429"] == pytest.approx(0.0)
        assert beta["guardrail_blocked_count"] == 1
        assert beta["total_tokens"] == 0
    finally:
        spark.stop()

    assert SparkSession.getActiveSession() is None


def test_delta_sink_bounds_failed_flush_buffer_and_preserves_same_timestamp_order(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Bounded buffer drops oldest with stderr warning when persistent disk errors block flush
    blocked_path = tmp_path / "blocked_file"
    blocked_path.write_text("file blocking directory creation", encoding="utf-8")
    bounded_sink = DeltaInferenceSink(blocked_path, max_buffered_records=3)

    for idx in range(5):
        bounded_sink.append([_make_record(request_id=f"rec-{idx}")])
        with pytest.raises(OSError):
            bounded_sink.flush()

    assert bounded_sink.pending_count() == 3
    assert bounded_sink.dropped_count == 2
    assert bounded_sink.is_healthy() is False
    err_output = capsys.readouterr().err
    assert "max_buffered_records=3" in err_output
    assert "dropped 1 oldest record(s)" in err_output

    # Recover disk target and verify newest 3 records flush cleanly in order
    blocked_path.unlink()
    bounded_sink.flush()
    assert bounded_sink.pending_count() == 0
    assert bounded_sink.is_healthy() is True
    recovered_ids = [rec.request_id for rec in bounded_sink.read_records()]
    assert recovered_ids == ["rec-2", "rec-3", "rec-4"]

    # 2. Same microsecond event_time preserves exact insertion order across batch & multi-commit
    same_ts = datetime(2026, 12, 18, 21, 0, 0, 123456, tzinfo=UTC)
    tie_dir = tmp_path / "same_ts_table"
    tie_sink = DeltaInferenceSink(tie_dir)
    tie_sink.append(
        [
            _make_record(request_id="req-z", event_time=same_ts),
            _make_record(request_id="req-m", event_time=same_ts),
            _make_record(request_id="req-a", event_time=same_ts),
        ]
    )
    tie_sink.flush()
    for req_id in ("req-b", "req-0", "req-y"):
        tie_sink.append([_make_record(request_id=req_id, event_time=same_ts)])
        tie_sink.flush()

    fresh_reader = DeltaInferenceSink(tie_dir)
    ordered_ids = [rec.request_id for rec in fresh_reader.read_records()]
    assert ordered_ids == ["req-z", "req-m", "req-a", "req-b", "req-0", "req-y"]
