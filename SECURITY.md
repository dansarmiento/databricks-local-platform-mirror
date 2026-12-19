# Security Policy

## Supported Versions

Security fixes and dependency hardening updates are maintained for the active public release series below:

| Version | Supported |
| --- | --- |
| `v1.0.x` | Yes |
| `< 1.0.0` | No |

## Security Architecture Posture

`databricks-local-platform-mirror` is designed as an isolated, developer-workstation mirror of the Databricks AI and Lakehouse platform. Its core security controls are enforced in code, contracts, and container configuration:

### 1. Strict Loopback-Only Network Isolation (`127.0.0.1`)
- Every local service binds strictly to `127.0.0.1` — never `0.0.0.0` on host port mappings:
  - Local Unity Gateway mirror: `127.0.0.1:4000`
  - Upstream local OpenAI-compatible model endpoint: `127.0.0.1:18091`
  - MLflow 3 tracking server (`dbx-mlflow3-mirror`): `127.0.0.1:5050`
  - Lakebase PostgreSQL 17 mirror (`dbx-lakebase-mirror`): `127.0.0.1:5434`
  - Arize Phoenix OTLP/HTTP collector (`dbx-phoenix-otel`): `127.0.0.1:6007` (`/v1/traces` only; gRPC port `:4317` is intentionally unpublished and forbidden)
- PySpark driver networking binds exclusively to `127.0.0.1` (`spark.driver.host=127.0.0.1`, `spark.driver.bindAddress=127.0.0.1`, `spark.ui.enabled=false`).
- Forbidden and reserved workstation ports (`8080`, `18080`, `18081`, `18090`, `5000`, `5432`, `6006`, `4317`) are rejected at contract validation time.

### 2. 100% Synthetic Data Mandate (Zero PHI/PII)
- All datasets, queries, gateway traces, and test fixtures in this repository and in local or Databricks Free Edition (`dev_free_edition`) environments **must remain 100% synthetic**.
- Real Protected Health Information (PHI), Personally Identifiable Information (PII), or regulated enterprise data must never be processed in the local mirror or Free Edition target. Production regulated workloads require an enterprise Databricks workspace (`prod_enterprise`) covered by a signed HIPAA Business Associate Agreement (BAA) and Enhanced Security and Compliance (ESC).

### 3. Fail-Closed Input Guardrails & Secret Redaction
- Frozen L0 Pydantic v2 contracts enforce `extra="forbid"`, `frozen=True`, and `allow_inf_nan=False`, rejecting malformed payloads, non-loopback endpoints, and out-of-policy configurations before execution.
- Gateway input guardrails, MCP URL validation, and non-mutating health probes operate fail-closed.
- Error hints and diagnostic outputs redact connection-string passwords and credential patterns (`[REDACTED]`), and upstream model probes expose only model counts (`models=<N>`) rather than echoing raw upstream model identifiers or local paths into health reports or parity receipts.
- Containerized services use digest-pinned upstream images, pinned Python package versions, non-root execution (`mlflow`), and environment-variable credential passing rather than exposing database passwords in container `command` arguments.

### 4. Zero Committed Credentials
- No API keys, bearer tokens, database passwords, certificates, or private keys may be committed to source files, Docker Compose manifests, or `.env.*.example` templates.
- Required runtime secrets such as `LAKEBASE_POSTGRES_PASSWORD` are enforced via `${LAKEBASE_POSTGRES_PASSWORD:?}` in Docker Compose and supplied at runtime through environment injection, OS keychain retrieval, or a gitignored `.env.local` file.
- Automated offline hygiene tests continuously verify the repository against credential prefixes, concrete home-directory paths, and unintended secret files.

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, pull requests, or discussions.

Instead, report vulnerabilities privately via **GitHub Security Advisories**:

1. Navigate to the repository's **Security** tab on GitHub.
2. Select **Advisories** -> **Report a vulnerability** (Private Vulnerability Reporting).
3. Include:
   - A clear description of the vulnerability and affected component(s) or file path(s).
   - Minimal reproduction steps or proof-of-concept using strictly synthetic data.
   - Potential impact assessment and any suggested mitigation.

### Response Expectations
- **Acknowledgement:** Within 3 business days of receiving a private advisory report.
- **Triage & Remediation:** Confirmed vulnerabilities affecting `v1.0.x` will be prioritized for a patched release and coordinated disclosure once a fix is verified.
- Please allow reasonable time for remediation before any public disclosure.
