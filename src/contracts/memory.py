"""Contract C6: MemoryBudgetPlan (L0 frozen)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MemoryBudgetPlan(BaseModel):
    """C6 Apple Silicon unified memory budget and Spark co-residency gate."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    recipe_name: str = Field(min_length=1)
    active_models: list[str] = Field(min_length=1)
    total_weights_gb: float = Field(ge=0.0)
    kv_headroom_gb: float = Field(ge=0.0)
    spark_stopped_verified: bool
    within_ceiling: bool

    @field_validator("active_models")
    @classmethod
    def _validate_non_empty_models(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            msg = "active_models entries must be non-empty model identifiers."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_within_ceiling(self) -> MemoryBudgetPlan:
        expected = self.total_weights_gb <= 44.0 and (
            self.total_weights_gb < 20.0 or self.spark_stopped_verified
        )
        if self.within_ceiling != expected:
            msg = (
                f"within_ceiling={self.within_ceiling} violates invariant: expected {expected} "
                f"for total_weights_gb={self.total_weights_gb} and "
                f"spark_stopped_verified={self.spark_stopped_verified}."
            )
            raise ValueError(msg)
        return self
