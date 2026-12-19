"""L1 environment configuration loader producing frozen C1 PlatformConfig."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.contracts.enums import RuntimeEnv
from src.contracts.platform import PlatformConfig


class PlatformEnvSettings(BaseSettings):
    """Reads environment variables (and optional .env.local) into C1 fields."""

    model_config = SettingsConfigDict(
        env_file=".env.local",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    platform_env: RuntimeEnv = Field(default=RuntimeEnv.LOCAL)
    gateway_host: str = Field(default="127.0.0.1")
    gateway_port: int = Field(default=4000)
    gateway_api_prefix: str = Field(default="/v1")

    upstream_mlx_host: str = Field(default="127.0.0.1")
    upstream_mlx_port: int = Field(default=18091)
    upstream_mlx_api_prefix: str = Field(default="/v1")

    mlflow_host: str = Field(default="127.0.0.1")
    mlflow_port: int = Field(default=5050)

    postgres_host: str = Field(default="127.0.0.1")
    postgres_port: int = Field(default=5434)

    phoenix_host: str = Field(default="127.0.0.1")
    phoenix_port: int = Field(default=6007)
    phoenix_otlp_path: str = Field(default="/v1/traces")

    delta_inference_table_dir: str = Field(default="lakehouse/gateway/inference_logs")
    ram_ceiling_gb: float = Field(default=44.0)

    def to_platform_config(self) -> PlatformConfig:
        """Build and validate the immutable C1 PlatformConfig contract."""
        return PlatformConfig(
            env=self.platform_env,
            gateway_host=self.gateway_host,
            gateway_port=self.gateway_port,
            gateway_api_prefix=self.gateway_api_prefix,
            upstream_mlx_host=self.upstream_mlx_host,
            upstream_mlx_port=self.upstream_mlx_port,
            upstream_mlx_api_prefix=self.upstream_mlx_api_prefix,
            mlflow_host=self.mlflow_host,
            mlflow_port=self.mlflow_port,
            postgres_host=self.postgres_host,
            postgres_port=self.postgres_port,
            phoenix_host=self.phoenix_host,
            phoenix_port=self.phoenix_port,
            phoenix_otlp_path=self.phoenix_otlp_path,
            delta_inference_table_dir=self.delta_inference_table_dir,
            ram_ceiling_gb=self.ram_ceiling_gb,
        )


def load_platform_config(*, env_file: str | None = ".env.local") -> PlatformConfig:
    """Load environment configuration and return a validated frozen C1 PlatformConfig."""
    settings = PlatformEnvSettings(_env_file=env_file)  # type: ignore[call-arg]
    return settings.to_platform_config()
