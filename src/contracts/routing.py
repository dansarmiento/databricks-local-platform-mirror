"""Contract C2: ModelRoutePolicy (L0 frozen)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.contracts.enums import LicenseComplianceClass, ModelRoleTier


class ModelRoutePolicy(BaseModel):
    """C2 route policy mapping a logical alias to a governed serving model."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    route_alias: str = Field(min_length=1)
    target_model_id: str = Field(min_length=1)
    role_tier: ModelRoleTier
    estimated_weights_gb: float = Field(gt=0.0)
    qpm_limit: int = Field(ge=1)
    tpm_limit: int = Field(ge=1000)
    max_context_tokens: int = Field(ge=512)
    databricks_prod_equivalent: str = Field(min_length=1)
    license_class: LicenseComplianceClass
    allow_standalone: bool

    @model_validator(mode="after")
    def _reject_standalone_draft_or_mtp(self) -> ModelRoutePolicy:
        is_draft_sidecar = self.role_tier == ModelRoleTier.DRAFT_SIDECAR_INTERNAL
        is_mtp_model = "mtp" in self.target_model_id.lower()
        if (is_draft_sidecar or is_mtp_model) and self.allow_standalone:
            msg = (
                "allow_standalone must be False when role_tier is "
                "DRAFT_SIDECAR_INTERNAL or target_model_id contains 'MTP'."
            )
            raise ValueError(msg)
        return self
