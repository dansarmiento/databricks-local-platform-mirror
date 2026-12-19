"""Declarative route registry validated against C2 ModelRoutePolicy and C6 MemoryBudgetPlan."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from src.contracts.enums import ModelRoleTier
from src.contracts.memory import MemoryBudgetPlan
from src.contracts.routing import ModelRoutePolicy

DEFAULT_MODEL_CREATED_EPOCH = 1735689600
MAX_RAM_CEILING_GB = 44.0
RECIPE_WEIGHT_TOLERANCE_GB = 0.1

PUBLIC_METADATA_FORBIDDEN_RE = re.compile(
    r"(?:mlx-community|nativ-community|\b(?:4bit|6bit|8bit|qat|bf16|fp16|gguf|awq|gptq|mtp)\b)",
    re.IGNORECASE,
)


class RouteNotFoundError(LookupError):
    """Raised when a requested route_alias is not registered."""

    def __init__(self, route_alias: str) -> None:
        self.route_alias = route_alias
        super().__init__(f"Unknown gateway route alias: {route_alias!r}")


class SidecarRouteForbiddenError(PermissionError):
    """Raised when a caller attempts to invoke a non-standalone sidecar/MTP route."""

    def __init__(self, route_alias: str, policy: ModelRoutePolicy) -> None:
        self.route_alias = route_alias
        self.policy = policy
        super().__init__(
            f"Route alias {route_alias!r} is an internal non-standalone sidecar "
            "and cannot be invoked or published directly."
        )


def assert_no_raw_quantization_leak(metadata: Mapping[str, object]) -> None:
    """Verify public model metadata never leaks raw checkpoint or quantization tokens."""
    serialized = json.dumps(metadata, ensure_ascii=True)
    match = PUBLIC_METADATA_FORBIDDEN_RE.search(serialized)
    if match is not None:
        msg = (
            f"Public model metadata leaked forbidden raw checkpoint/quantization token "
            f"{match.group(0)!r}."
        )
        raise ValueError(msg)


def _is_forbidden_sidecar(policy: ModelRoutePolicy) -> bool:
    return (
        not policy.allow_standalone
        or policy.role_tier == ModelRoleTier.DRAFT_SIDECAR_INTERNAL
        or "mtp" in policy.target_model_id.lower()
    )


class RouteRegistry:
    """Immutable registry of C2 route policies and C6 memory budget deployment recipes."""

    def __init__(
        self,
        routes: Sequence[ModelRoutePolicy],
        *,
        memory_recipes: Sequence[MemoryBudgetPlan] = (),
        ram_ceiling_gb: float = MAX_RAM_CEILING_GB,
    ) -> None:
        if (
            not math.isfinite(ram_ceiling_gb)
            or ram_ceiling_gb <= 0.0
            or ram_ceiling_gb > MAX_RAM_CEILING_GB
        ):
            msg = (
                f"ram_ceiling_gb must be finite and within (0.0, {MAX_RAM_CEILING_GB}]; "
                f"got {ram_ceiling_gb!r}."
            )
            raise ValueError(msg)

        if not routes:
            msg = "RouteRegistry requires at least one ModelRoutePolicy."
            raise ValueError(msg)

        self._ram_ceiling_gb = float(ram_ceiling_gb)
        policies_by_alias: dict[str, ModelRoutePolicy] = {}
        policies_by_target: dict[str, ModelRoutePolicy] = {}

        for policy in routes:
            if not isinstance(policy, ModelRoutePolicy):
                msg = f"Expected ModelRoutePolicy, got {type(policy).__name__}."
                raise TypeError(msg)
            if policy.route_alias in policies_by_alias:
                msg = f"Duplicate route_alias in registry: {policy.route_alias!r}."
                raise ValueError(msg)
            if policy.estimated_weights_gb > self._ram_ceiling_gb:
                msg = (
                    f"Route {policy.route_alias!r} estimated_weights_gb="
                    f"{policy.estimated_weights_gb} exceeds ram_ceiling_gb={self._ram_ceiling_gb}."
                )
                raise ValueError(msg)
            policies_by_alias[policy.route_alias] = policy
            policies_by_target[policy.target_model_id] = policy

        validated_recipes: list[MemoryBudgetPlan] = []
        seen_recipes: set[str] = set()
        for recipe in memory_recipes:
            if not isinstance(recipe, MemoryBudgetPlan):
                msg = f"Expected MemoryBudgetPlan, got {type(recipe).__name__}."
                raise TypeError(msg)
            if recipe.recipe_name in seen_recipes:
                msg = f"Duplicate recipe_name in memory_recipes: {recipe.recipe_name!r}."
                raise ValueError(msg)
            seen_recipes.add(recipe.recipe_name)

            if not recipe.within_ceiling or recipe.total_weights_gb > self._ram_ceiling_gb:
                msg = (
                    f"Memory recipe {recipe.recipe_name!r} exceeds memory ceiling "
                    f"(total_weights_gb={recipe.total_weights_gb}, "
                    f"ram_ceiling_gb={self._ram_ceiling_gb}, "
                    f"within_ceiling={recipe.within_ceiling})."
                )
                raise ValueError(msg)

            expected_weights = 0.0
            for model_ref in recipe.active_models:
                matched = policies_by_alias.get(model_ref) or policies_by_target.get(model_ref)
                if matched is None:
                    msg = (
                        f"Memory recipe {recipe.recipe_name!r} references unknown model "
                        f"{model_ref!r}."
                    )
                    raise ValueError(msg)
                expected_weights += matched.estimated_weights_gb

            if abs(recipe.total_weights_gb - expected_weights) > RECIPE_WEIGHT_TOLERANCE_GB:
                msg = (
                    f"Memory recipe {recipe.recipe_name!r} declares total_weights_gb="
                    f"{recipe.total_weights_gb}, but referenced routes sum to "
                    f"{expected_weights:.2f} GB."
                )
                raise ValueError(msg)

            validated_recipes.append(recipe)

        self._policies_by_alias = policies_by_alias
        self._all_routes = tuple(routes)
        self._public_routes = tuple(p for p in routes if not _is_forbidden_sidecar(p))
        self._memory_recipes = tuple(validated_recipes)

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        *,
        ram_ceiling_gb: float = MAX_RAM_CEILING_GB,
    ) -> RouteRegistry:
        """Load and validate routes and C6 memory recipes from a YAML file."""
        path = Path(yaml_path)
        raw_text = path.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text)
        if not isinstance(raw_data, Mapping):
            msg = f"Route config {path} must parse to a YAML mapping."
            raise ValueError(msg)

        effective_ceiling = float(ram_ceiling_gb)
        yaml_ceiling_raw = raw_data.get("ram_ceiling_gb")
        if yaml_ceiling_raw is not None:
            if not isinstance(yaml_ceiling_raw, (int, float)) or isinstance(yaml_ceiling_raw, bool):
                msg = f"ram_ceiling_gb must be numeric; got {yaml_ceiling_raw!r}."
                raise ValueError(msg)
            yaml_ceiling = float(yaml_ceiling_raw)
            if (
                not math.isfinite(yaml_ceiling)
                or yaml_ceiling <= 0.0
                or yaml_ceiling > MAX_RAM_CEILING_GB
            ):
                msg = (
                    f"YAML ram_ceiling_gb={yaml_ceiling!r} must be in (0.0, {MAX_RAM_CEILING_GB}]."
                )
                raise ValueError(msg)
            effective_ceiling = min(effective_ceiling, yaml_ceiling)

        raw_routes = raw_data.get("routes")
        if not isinstance(raw_routes, list) or not raw_routes:
            msg = f"Route config {path} must define a non-empty 'routes' list."
            raise ValueError(msg)

        routes = [ModelRoutePolicy.model_validate(entry) for entry in raw_routes]

        raw_recipes = raw_data.get("memory_recipes") or []
        if not isinstance(raw_recipes, list):
            msg = f"Route config {path} 'memory_recipes' must be a list."
            raise ValueError(msg)
        recipes = [MemoryBudgetPlan.model_validate(entry) for entry in raw_recipes]

        return cls(routes, memory_recipes=recipes, ram_ceiling_gb=effective_ceiling)

    @property
    def ram_ceiling_gb(self) -> float:
        """Return the active unified memory ceiling in GiB."""
        return self._ram_ceiling_gb

    def resolve(self, route_alias: str) -> ModelRoutePolicy:
        """Resolve a public standalone route alias or raise RouteNotFound / SidecarForbidden."""
        policy = self._policies_by_alias.get(route_alias)
        if policy is None:
            raise RouteNotFoundError(route_alias)
        if _is_forbidden_sidecar(policy):
            raise SidecarRouteForbiddenError(route_alias, policy)
        return policy

    def get_policy(self, route_alias: str) -> ModelRoutePolicy | None:
        """Look up any route policy (including internal sidecars) without raising."""
        return self._policies_by_alias.get(route_alias)

    def list_public_routes(self) -> tuple[ModelRoutePolicy, ...]:
        """Return only standalone public route policies (excluding internal sidecars)."""
        return self._public_routes

    def list_all_routes(self) -> tuple[ModelRoutePolicy, ...]:
        """Return all registered route policies including internal non-standalone sidecars."""
        return self._all_routes

    def list_memory_recipes(self) -> tuple[MemoryBudgetPlan, ...]:
        """Return all validated C6 MemoryBudgetPlan deployment recipes."""
        return self._memory_recipes

    def to_public_model_card(self, policy: ModelRoutePolicy) -> dict[str, object]:
        """Render OpenAI-compatible public /v1/models metadata with zero raw checkpoint leaks."""
        if _is_forbidden_sidecar(policy):
            raise SidecarRouteForbiddenError(policy.route_alias, policy)

        card: dict[str, object] = {
            "id": policy.route_alias,
            "object": "model",
            "created": DEFAULT_MODEL_CREATED_EPOCH,
            "owned_by": "unity-gateway-mirror",
            "metadata": {
                "role_tier": policy.role_tier.value,
                "max_context_tokens": policy.max_context_tokens,
                "qpm_limit": policy.qpm_limit,
                "tpm_limit": policy.tpm_limit,
                "license_class": policy.license_class.value,
                "databricks_prod_equivalent": policy.databricks_prod_equivalent,
            },
        }
        assert_no_raw_quantization_leak(card)
        return card
