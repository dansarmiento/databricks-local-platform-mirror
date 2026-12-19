"""Contract C1: PlatformConfig (L0 frozen)."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.contracts.enums import RuntimeEnv

FORBIDDEN_PORTS: frozenset[int] = frozenset({8080, 18080, 18081, 18090, 5000, 5432, 6006, 4317})

_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "/Users/",
    "/home/",
    "file://" + "/Users/",
    "~",
)


class PlatformConfig(BaseModel):
    """C1 immutable platform topology and guardrail configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    env: RuntimeEnv = RuntimeEnv.LOCAL

    gateway_host: str = Field(default="127.0.0.1", min_length=1)
    gateway_port: int = Field(default=4000, ge=1, le=65535)
    gateway_api_prefix: str = Field(default="/v1", min_length=1)

    upstream_mlx_host: str = Field(default="127.0.0.1", min_length=1)
    upstream_mlx_port: int = Field(default=18091, ge=1, le=65535)
    upstream_mlx_api_prefix: str = Field(default="/v1", min_length=1)

    mlflow_host: str = Field(default="127.0.0.1", min_length=1)
    mlflow_port: int = Field(default=5050, ge=1, le=65535)

    postgres_host: str = Field(default="127.0.0.1", min_length=1)
    postgres_port: int = Field(default=5434, ge=1, le=65535)
    postgres_major_version: int = Field(default=17, ge=17, le=17)
    managed_databases: tuple[str, ...] = (
        "mlflow_db",
        "lakebase_sessions",
        "prior_auth",
        "lakehouse_apps",
    )

    phoenix_host: str = Field(default="127.0.0.1", min_length=1)
    phoenix_port: int = Field(default=6007, ge=1, le=65535)
    phoenix_otlp_path: str = Field(default="/v1/traces", min_length=1)

    delta_inference_table_dir: str = Field(
        default="lakehouse/gateway/inference_logs",
        min_length=1,
    )
    ram_ceiling_gb: float = Field(default=44.0, gt=0.0, le=44.0)

    @field_validator("gateway_api_prefix", "upstream_mlx_api_prefix", "phoenix_otlp_path")
    @classmethod
    def _validate_leading_slash(cls, value: str) -> str:
        if not value.startswith("/"):
            msg = f"URL path prefix must start with '/': {value!r}"
            raise ValueError(msg)
        return value

    @field_validator("managed_databases")
    @classmethod
    def _validate_managed_databases(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            msg = "managed_databases must contain at least one database name."
            raise ValueError(msg)
        if any(not db.strip() for db in value):
            msg = "managed_databases entries must be non-empty strings."
            raise ValueError(msg)
        if len(set(value)) != len(value):
            msg = "managed_databases entries must be unique."
            raise ValueError(msg)
        return value

    @field_validator("delta_inference_table_dir")
    @classmethod
    def _validate_safe_path(cls, value: str) -> str:
        for token in _FORBIDDEN_PATH_TOKENS:
            if token in value:
                msg = f"Forbidden workstation/home path token {token!r} in path: {value!r}"
                raise ValueError(msg)
        if ".." in PurePosixPath(value).parts or ".." in value:
            msg = f"Parent traversal '..' is forbidden in path: {value!r}"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_ports(self) -> PlatformConfig:
        port_map: dict[str, int] = {
            "gateway_port": self.gateway_port,
            "upstream_mlx_port": self.upstream_mlx_port,
            "mlflow_port": self.mlflow_port,
            "postgres_port": self.postgres_port,
            "phoenix_port": self.phoenix_port,
        }
        for name, port in port_map.items():
            if port in FORBIDDEN_PORTS:
                msg = f"{name}={port} is in FORBIDDEN_PORTS {sorted(FORBIDDEN_PORTS)}."
                raise ValueError(msg)

        if len(set(port_map.values())) != len(port_map):
            msg = f"All service ports must be pairwise distinct; got {port_map}."
            raise ValueError(msg)
        return self

    @property
    def mlflow_tracking_uri(self) -> str:
        """Computed MLflow tracking URI ('databricks' in DATABRICKS env)."""
        if self.env == RuntimeEnv.DATABRICKS:
            return "databricks"
        return f"http://{self.mlflow_host}:{self.mlflow_port}"

    @property
    def gateway_base_url(self) -> str:
        """Computed OpenAI-compatible gateway base URL."""
        return f"http://{self.gateway_host}:{self.gateway_port}{self.gateway_api_prefix}"

    @property
    def upstream_mlx_base_url(self) -> str:
        """Computed upstream Rapid-MLX base URL."""
        return (
            f"http://{self.upstream_mlx_host}:{self.upstream_mlx_port}"
            f"{self.upstream_mlx_api_prefix}"
        )

    @property
    def phoenix_otlp_endpoint(self) -> str:
        """Computed Arize Phoenix OTLP/HTTP trace ingestion endpoint."""
        return f"http://{self.phoenix_host}:{self.phoenix_port}{self.phoenix_otlp_path}"
