# ADR-0001: Shared Loopback-Only OrbStack Container Spine & PostgreSQL 17 Topology

- **Status:** Accepted
- **Date:** 2026-12-18
- **Milestone:** M0 — Foundation, Contracts & Spine
- **Repository:** `~/Developer/databricks-local-platform-mirror`
- **Enforcing Artifacts:** `docker/docker-compose.yml`, `docker/Dockerfile.mlflow`, `docker/initdb.d/01_init_databases.sql`, `src/contracts/platform.py` (C1 `PlatformConfig`), `tests/smoke/test_orbstack_and_mlx_smoke.py`

## Context

`databricks-local-platform-mirror` provides a local, loopback-only mirror of the Databricks AI and Lakehouse platform (Unity Gateway, Lakebase PostgreSQL 17, MLflow 3 tracking and prompt registry, Arize Phoenix OTLP/HTTP trace collection, and Delta Lake on PySpark 3.5 with ANSI SQL).

The target development workstation runs macOS on Apple Silicon (64 GiB unified memory) alongside macOS system services, Homebrew-managed databases, and other isolated local projects whose host port allocations are centrally tracked in `~/.config/workstation-models/registry.yaml` under the `databricks_portfolio_suite` namespace. Default container port mappings (`5000`, `5432`, `6006`, `4317`) conflict directly with services already bound on this host:

- **`:5000`** is occupied by macOS `ControlCenter` (AirPlay Receiver).
- **`:5432`** is occupied by Homebrew `postgresql@18`.
- **`:5433`** is allocated to `ClinicalPrism`.
- **`:6006`** and **`:4317`** are allocated to `human-psych-guard` host Arize Phoenix (HTTP UI/OTLP and gRPC OTLP).

Additionally, exposing container services on wildcard `0.0.0.0` host interfaces would unnecessarily expose unauthenticated local development endpoints to the LAN, and committing database credentials into Compose files or environment templates would violate workstation secret-hygiene policy.

## Decision

Deploy a three-service, strictly loopback-bound (`127.0.0.1`) OrbStack Docker Compose spine (`docker/docker-compose.yml`, project name `databricks-local-platform-mirror`) attached to an isolated bridge network (`dbx_mirror_net`), using conflict-free host port assignments registered in `~/.config/workstation-models/registry.yaml` (`databricks_portfolio_suite`).

### 1. Container Spine Services

#### `dbx-lakebase-mirror` — Lakebase PostgreSQL 17 Mirror
- **Image:** `postgres:17-alpine` (`postgres_major_version == 17` enforced in C1 `PlatformConfig`)
- **Port Mapping:** `127.0.0.1:5434->5432/tcp`
- **Isolation Rationale:** Separates Lakebase PostgreSQL 17 cleanly from Homebrew `postgresql@18` on `:5432` and `ClinicalPrism` on `:5433`.
- **Idempotent Multi-Database Initialization:** Mounts `docker/initdb.d:/docker-entrypoint-initdb.d:ro` and executes `docker/initdb.d/01_init_databases.sql` using `psql \gexec` (necessary because PostgreSQL prohibits `CREATE DATABASE` inside a `DO` transaction block) to create four isolated databases:
  1. `mlflow_db` — MLflow 3 tracking store and prompt registry backend
  2. `lakebase_sessions` — Lakebase OLTP session and agent state store
  3. `prior_auth` — healthcare prior-authorization workflow state database
  4. `lakehouse_apps` — Databricks Apps OLTP backend mirror database
- **Secret Discipline:** Uses `${LAKEBASE_POSTGRES_USER:-lakebase_admin}` and requires `${LAKEBASE_POSTGRES_PASSWORD:?Set LAKEBASE_POSTGRES_PASSWORD via runtime env or .env.local}` at runtime. The password is supplied via macOS Keychain (`security find-generic-password`) or a gitignored `.env.local` file and is **never** hardcoded in `docker/docker-compose.yml` or `.env.*.example`.
- **Persistence & Healthcheck:** Named volume `lakebase_pgdata:/var/lib/postgresql/data`; healthcheck via `pg_isready -U "$$POSTGRES_USER" -d postgres` (`interval: 5s`, `timeout: 5s`, `retries: 12`, `start_period: 5s`).

#### `dbx-mlflow3-mirror` — MLflow 3 Tracking, Artifact Proxy & Prompt Registry
- **Image:** Local build `dbx-mlflow3-mirror:local` from `docker/Dockerfile.mlflow` (`python:3.12-slim` installing `mlflow>=3,<4` [verified `3.18.2`] and `psycopg[binary]>=3.2`).
- **Port Mapping:** `127.0.0.1:5050->5000/tcp`
- **Isolation Rationale:** Bypasses macOS `ControlCenter` AirPlay Receiver on `:5000`.
- **Backend & Artifact Configuration:**
  - Depends on `dbx-lakebase-mirror` (`condition: service_healthy`) and connects over `dbx_mirror_net` via `--backend-store-uri postgresql://${LAKEBASE_POSTGRES_USER:-lakebase_admin}:${LAKEBASE_POSTGRES_PASSWORD:?...}@dbx-lakebase-mirror:5432/mlflow_db`.
  - Runs with `--serve-artifacts --artifacts-destination /mlflow/artifacts` backed by named volume `mlflow_artifacts:/mlflow/artifacts`, allowing host `uv run` clients to read and write artifacts over HTTP (`http://127.0.0.1:5050`) without host-versus-container bind-mount path errors.
  - Constrains host headers via `MLFLOW_SERVER_ALLOWED_HOSTS="127.0.0.1:5050,localhost:5050,dbx-mlflow3-mirror:5000"`.
- **Healthcheck & Parity:** Container healthcheck hits `http://127.0.0.1:5000/health`; host probes hit `http://127.0.0.1:5050/health`. In C1 `PlatformConfig`, `mlflow_tracking_uri` resolves to `http://127.0.0.1:5050` under `RuntimeEnv.LOCAL` and `"databricks"` under `RuntimeEnv.DATABRICKS`.

#### `dbx-phoenix-otel` — Arize Phoenix OTLP/HTTP Collector
- **Image:** `arizephoenix/phoenix:latest`
- **Port Mapping:** `127.0.0.1:6007->6006/tcp` (**OTLP/HTTP `/v1/traces` ONLY**).
- **Isolation Rationale:** Never publishes host gRPC `:4317`, avoiding collision with `human-psych-guard` host Phoenix on `:6006` and `:4317`.
- **Hardening & Storage:**
  - `PHOENIX_ENABLE_AUTH=false` (loopback-only local collector)
  - `PHOENIX_ALLOW_EXTERNAL_RESOURCES=false` (blocks external resource fetches)
  - `PHOENIX_WORKING_DIR=/phoenix-data` backed by dedicated named SQLite volume `phoenix_data:/phoenix-data` so trace storage remains decoupled from Lakebase PostgreSQL.
- **Healthcheck:** Container healthcheck hits `http://127.0.0.1:6006/healthz`; host probes hit `http://127.0.0.1:6007/healthz`, and OTLP spans ingest at `http://127.0.0.1:6007/v1/traces`.

### 2. Reserved Workstation Ports Left Untouched by the Compose Spine

The following ports in the `databricks_portfolio_suite` allocation are intentionally left unbound by `docker/docker-compose.yml`:

| Host Binding | Owner / Role | Lifecycle & Guardrail |
| :--- | :--- | :--- |
| `127.0.0.1:4000` (`/v1`) | Local Unity Gateway mirror | FastAPI/uvicorn host process (Milestone M1+); configured as `PlatformConfig.gateway_port`. |
| `127.0.0.1:4040` | Ephemeral PySpark UI | Disabled in automated runs via `spark.ui.enabled=false`; every Spark session is torn down in `try`/`finally` with deterministic `spark.stop()` and `SparkSession.getActiveSession() is None`. |
| `127.0.0.1:8110` | Project 1 FastMCP server | Reserved for downstream MCP server harness; never bound by this spine. |
| `127.0.0.1:8120` | Project 2 Databricks App | Reserved for downstream Databricks App mirror; never bound by this spine. |
| `127.0.0.1:18091` (`/v1`) | External `rapid-mlx` server | Read-only upstream inference boundary managed outside this repo (see ADR-0002). |

### 3. Forbidden Ports Enforced by Contract C1

`PlatformConfig` (`src/contracts/platform.py`) rejects any configuration assigning a service port in `FORBIDDEN_PORTS = {8080, 18080, 18081, 18090, 5000, 5432, 6006, 4317}` and requires all five platform ports (`gateway_port`, `upstream_mlx_port`, `mlflow_port`, `postgres_port`, `phoenix_port`) to be pairwise distinct:

- `5000`: macOS `ControlCenter` AirPlay Receiver
- `5432`: Homebrew `postgresql@18`
- `6006`, `4317`: Host Phoenix (`human-psych-guard`) HTTP and gRPC OTLP ports
- `8080`, `18080`, `18081`, `18090`: External/sibling local LLM and proxy ports excluded from this mirror

## Consequences

### Positive
- Zero port collisions with macOS system daemons, Homebrew Postgres 18, `ClinicalPrism`, or `human-psych-guard`.
- Strict `127.0.0.1` binding prevents accidental LAN exposure of local Postgres, MLflow, or Phoenix instances.
- Single PostgreSQL 17 instance serves four logically isolated databases with idempotent startup, minimizing container memory overhead on the 64 GiB workstation while mirroring Databricks Lakebase Postgres 17.
- MLflow `--serve-artifacts` eliminates host/container filesystem coupling for `uv run` clients.
- Port and major-version invariants are statically and dynamically enforced by frozen C1 `PlatformConfig` and verified live by `tests/smoke/test_orbstack_and_mlx_smoke.py`.

### Trade-offs & Operational Requirements
- Operators must inject `LAKEBASE_POSTGRES_PASSWORD` (from macOS Keychain or gitignored `.env.local`) before `docker compose up` or running live smoke tests.
- OTLP trace exporters targeting Phoenix must use OTLP/HTTP (`http://127.0.0.1:6007/v1/traces`) rather than OTLP/gRPC (`:4317`).
- Because `docker/initdb.d/01_init_databases.sql` runs on first volume initialization, adding new databases to an existing `lakebase_pgdata` volume requires running the idempotent SQL script explicitly against `dbx-lakebase-mirror` or recreating the volume.
