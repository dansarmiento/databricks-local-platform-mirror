---
trigger: always_on
description: "Loopback-only OrbStack Compose networking, canonical port registry, and local secret hygiene."
---

# OrbStack Spine and Networking

## Loopback-Only Binding
- Every local service must bind strictly to `127.0.0.1` — never `0.0.0.0` on host port mappings.
- Canonical service ports:
  - Local Unity Gateway mirror: `127.0.0.1:4000` (`/v1`)
  - Upstream Rapid-MLX server: `127.0.0.1:18091` (`/v1`)
  - MLflow 3 server (`dbx-mlflow3-mirror`): `127.0.0.1:5050` -> container `:5000`
  - Lakebase Postgres 17 mirror (`dbx-lakebase-mirror`): `127.0.0.1:5434` -> container `:5432`
  - Arize Phoenix OTLP/HTTP (`dbx-phoenix-otel`): `127.0.0.1:6007` -> container `:6006` (`/v1/traces` ONLY; **never** publish `:4317`)
- Forbidden ports (rejected by C1 `PlatformConfig`): `8080`, `18080`, `18081`, `18090`, `5000`, `5432`, `6006`, `4317`.

## Container and Secret Discipline
- Never hardcode Postgres passwords or API keys in `docker/docker-compose.yml` or `.env.*.example`.
- Require `${LAKEBASE_POSTGRES_PASSWORD:?}` in Compose and supply it at runtime via environment injection, macOS Keychain, or a gitignored `.env.local`.
- Keep all four managed databases (`mlflow_db`, `lakebase_sessions`, `prior_auth`, `lakehouse_apps`) initialized idempotently via `docker/initdb.d/01_init_databases.sql` using `psql` `\gexec`.
- Serve MLflow 3 artifacts via `--serve-artifacts --artifacts-destination /mlflow/artifacts` so host `uv run` clients communicate over HTTP without host bind-mount path errors.
