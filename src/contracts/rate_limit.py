"""Contract C4: RateLimitDecision (L0 frozen)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.contracts.enums import RateLimitKind


class RateLimitDecision(BaseModel):
    """C4 gateway rate-limit and guardrail admission decision."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    allowed: bool
    requester: str = Field(min_length=1)
    route_alias: str = Field(min_length=1)
    limit_kind: RateLimitKind
    remaining_qpm: int = Field(ge=0)
    remaining_tpm: int = Field(ge=0)
    retry_after_sec: float = Field(default=0.0, ge=0.0)
    blocked_reason: str | None = None

    @model_validator(mode="after")
    def _validate_decision_consistency(self) -> RateLimitDecision:
        if self.allowed:
            if self.limit_kind != RateLimitKind.NONE:
                msg = "When allowed is True, limit_kind must be RateLimitKind.NONE."
                raise ValueError(msg)
            if self.retry_after_sec != 0.0:
                msg = "When allowed is True, retry_after_sec must be 0.0."
                raise ValueError(msg)
            if self.blocked_reason is not None:
                msg = "When allowed is True, blocked_reason must be None."
                raise ValueError(msg)
        else:
            if self.limit_kind == RateLimitKind.NONE:
                msg = "When allowed is False, limit_kind cannot be RateLimitKind.NONE."
                raise ValueError(msg)
            if (
                self.limit_kind in {RateLimitKind.QPM, RateLimitKind.TPM}
                and self.retry_after_sec <= 0.0
            ):
                msg = (
                    "When allowed is False and limit_kind is QPM or TPM, "
                    "retry_after_sec must be > 0.0."
                )
                raise ValueError(msg)
        return self
