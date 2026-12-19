"""Offline PySpark 3.5 + Delta Lake smoke test (Homebrew OpenJDK 17, ANSI SQL, spark.stop())."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

from tests.conftest import resolve_java17_home

pytestmark = pytest.mark.smoke


def test_pyspark_delta_ansi_round_trip_and_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OpenJDK 17 Spark + Delta table write/read with ANSI SQL and deterministic stop."""
    java17_home = resolve_java17_home()
    monkeypatch.setenv("JAVA_HOME", java17_home)
    monkeypatch.setenv("PATH", f"{java17_home}/bin:{os.environ.get('PATH', '')}")

    repo_root = Path(__file__).resolve().parents[2]
    ivy_dir = repo_root / ".cache" / "ivy"
    ivy_jars_dir = ivy_dir / "jars"
    ivy_dir.mkdir(parents=True, exist_ok=True)

    delta_dir = tmp_path / "delta_smoke_table"
    builder = (
        SparkSession.Builder()
        .appName("dbx-mirror-m0-delta-smoke")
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

        rows = [
            ("req-1", "clinical-primary", 200, 42),
            ("req-2", "sql-architect", 200, 118),
        ]
        df = spark.createDataFrame(
            rows,
            schema=["request_id", "route_alias", "status_code", "latency_ms"],
        )
        df.write.format("delta").mode("overwrite").save(str(delta_dir))

        loaded = spark.read.format("delta").load(str(delta_dir))
        assert loaded.count() == 2
        collected = {row["request_id"]: row["latency_ms"] for row in loaded.collect()}
        assert collected == {"req-1": 42, "req-2": 118}
    finally:
        spark.stop()

    assert SparkSession.getActiveSession() is None
