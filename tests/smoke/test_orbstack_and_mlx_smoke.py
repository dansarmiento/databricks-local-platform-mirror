"""Live non-mutating smoke probes for OrbStack (:5434, :5050, :6007) and Rapid-MLX (:18091)."""

from __future__ import annotations

import os

import httpx
import psycopg
import pytest

from src.contracts.platform import PlatformConfig

pytestmark = [pytest.mark.smoke, pytest.mark.live]


def test_lakebase_postgres_four_databases(default_platform_config: PlatformConfig) -> None:
    """Verify PostgreSQL 17 on 127.0.0.1:5434 hosts all four managed databases."""
    user = os.environ.get("LAKEBASE_POSTGRES_USER", "lakebase_admin")
    password = os.environ.get("LAKEBASE_POSTGRES_PASSWORD")
    assert password, (
        "LAKEBASE_POSTGRES_PASSWORD must be exported at runtime to probe dbx-lakebase-mirror."
    )

    conninfo = (
        f"host={default_platform_config.postgres_host} "
        f"port={default_platform_config.postgres_port} "
        f"dbname=postgres user={user} password={password} connect_timeout=5"
    )
    with psycopg.connect(conninfo) as conn, conn.cursor() as cur:
        cur.execute("SHOW server_version_num;")
        version_row = cur.fetchone()
        assert version_row is not None
        assert int(version_row[0]) >= 170000, f"Expected Postgres 17+, got {version_row[0]}"

        cur.execute("SELECT datname FROM pg_database WHERE datistemplate = false;")
        existing_dbs = {str(row[0]) for row in cur.fetchall()}

    expected_dbs = set(default_platform_config.managed_databases)
    missing = expected_dbs - existing_dbs
    assert not missing, f"Missing managed databases on :5434: {sorted(missing)}"


def test_mlflow3_health(default_platform_config: PlatformConfig) -> None:
    """Verify dbx-mlflow3-mirror responds 200 OK on 127.0.0.1:5050/health."""
    url = (
        f"http://{default_platform_config.mlflow_host}:{default_platform_config.mlflow_port}/health"
    )
    response = httpx.get(url, timeout=5.0)
    assert response.status_code == 200, f"MLflow health failed ({response.status_code}): {url}"


def test_phoenix_otel_health(default_platform_config: PlatformConfig) -> None:
    """Verify dbx-phoenix-otel responds 200 OK on 127.0.0.1:6007/healthz."""
    url = (
        f"http://{default_platform_config.phoenix_host}:"
        f"{default_platform_config.phoenix_port}/healthz"
    )
    response = httpx.get(url, timeout=5.0)
    assert response.status_code == 200, f"Phoenix health failed ({response.status_code}): {url}"


def test_rapid_mlx_models_probe(default_platform_config: PlatformConfig) -> None:
    """Probe 127.0.0.1:18091/v1/models; skip gracefully with remediation hint if offline."""
    url = f"{default_platform_config.upstream_mlx_base_url}/models"
    try:
        response = httpx.get(url, timeout=3.0)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        pytest.skip(
            "rapid-mlx is offline on 127.0.0.1:18091. "
            "Remediation: check cached models via `mlx-workstation` and start a local server on "
            "port 18091 (e.g., `rapid-mlx serve <alias> --host 127.0.0.1 --port 18091`)."
        )

    assert response.status_code == 200, f"Unexpected status from {url}: {response.status_code}"
    payload = response.json()
    assert isinstance(payload, dict) and isinstance(payload.get("data"), list)
