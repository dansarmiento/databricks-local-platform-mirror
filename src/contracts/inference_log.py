"""Contract C3: GatewayInferenceRecord (L0 frozen)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from src.contracts.enums import DestinationType


class GatewayInferenceRecord(BaseModel):
    """C3 1:1 Unity Gateway Zerobus Inference Table record."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    request_id: str = Field(min_length=1)
    invocation_id: str = Field(min_length=1)
    request_tags: dict[str, str] = Field(default_factory=dict)
    event_time: datetime
    status_code: int = Field(ge=100, le=599)
    sampling_fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    latency_ms: StrictInt = Field(ge=0)
    time_to_first_byte_ms: StrictInt = Field(ge=0)
    request: str
    response: str
    destination_type: DestinationType
    destination_name: str = Field(min_length=1)
    destination_model: str = Field(min_length=1)
    logging_error_codes: list[str] = Field(default_factory=list)
    requester: str = Field(min_length=1)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    schema_version: Literal["1.0.0"] = "1.0.0"

    @field_validator("event_time")
    @classmethod
    def _validate_utc_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            msg = "event_time must be timezone-aware UTC."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_timing_and_tokens(self) -> GatewayInferenceRecord:
        if self.time_to_first_byte_ms > self.latency_ms:
            msg = (
                f"time_to_first_byte_ms ({self.time_to_first_byte_ms}) cannot exceed "
                f"latency_ms ({self.latency_ms})."
            )
            raise ValueError(msg)
        expected_total = self.prompt_tokens + self.completion_tokens
        if self.total_tokens != expected_total:
            msg = (
                f"total_tokens ({self.total_tokens}) must equal "
                f"prompt_tokens + completion_tokens ({expected_total})."
            )
            raise ValueError(msg)
        return self
