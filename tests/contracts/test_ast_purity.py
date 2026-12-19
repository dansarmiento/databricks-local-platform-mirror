"""AST purity and Pydantic ConfigDict invariants for L0 src/contracts/."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from src.contracts import (
    GatewayInferenceRecord,
    MemoryBudgetPlan,
    ModelRoutePolicy,
    ParitySmokeReceipt,
    PlatformConfig,
    RateLimitDecision,
    ServiceHealthProbe,
)

pytestmark = pytest.mark.contracts

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "src" / "contracts"

FORBIDDEN_ROOT_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "pydantic_settings",
        "httpx",
        "psycopg",
        "mlflow",
        "pyspark",
        "deltalake",
        "fastapi",
        "fastmcp",
    }
)

ALLOWED_THIRD_PARTY_ROOTS: frozenset[str] = frozenset({"pydantic"})

ALL_CONTRACT_MODELS: tuple[type[BaseModel], ...] = (
    PlatformConfig,
    ModelRoutePolicy,
    GatewayInferenceRecord,
    RateLimitDecision,
    ServiceHealthProbe,
    MemoryBudgetPlan,
    ParitySmokeReceipt,
)


def _iter_contract_files() -> list[Path]:
    files = sorted(CONTRACTS_DIR.glob("*.py"))
    assert files, f"No Python modules found under {CONTRACTS_DIR}"
    return files


def test_contracts_ast_imports_are_pure() -> None:
    """Every file in src/contracts/ may import only stdlib, pydantic, or src.contracts.*."""
    allowed_stdlib = frozenset(sys.stdlib_module_names) - FORBIDDEN_ROOT_MODULES

    for path in _iter_contract_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_ROOT_MODULES, (
                        f"{path.name}: forbidden import {alias.name!r}"
                    )
                    if root == "src":
                        assert alias.name.startswith("src.contracts"), (
                            f"{path.name}: cross-layer import {alias.name!r}"
                        )
                    else:
                        assert root in allowed_stdlib or root in ALLOWED_THIRD_PARTY_ROOTS, (
                            f"{path.name}: disallowed external import {alias.name!r}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                module = node.module or ""
                root = module.split(".")[0]
                assert root not in FORBIDDEN_ROOT_MODULES, (
                    f"{path.name}: forbidden from-import {module!r}"
                )
                if root == "src":
                    assert module.startswith("src.contracts"), (
                        f"{path.name}: cross-layer from-import {module!r}"
                    )
                else:
                    assert root in allowed_stdlib or root in ALLOWED_THIRD_PARTY_ROOTS, (
                        f"{path.name}: disallowed external from-import {module!r}"
                    )


@pytest.mark.parametrize("model_cls", ALL_CONTRACT_MODELS, ids=lambda cls: cls.__name__)
def test_contract_models_forbid_extra_frozen_no_inf_nan(model_cls: type[BaseModel]) -> None:
    """All C1-C7 models must set extra='forbid', frozen=True, and allow_inf_nan=False."""
    cfg = model_cls.model_config
    assert cfg.get("extra") == "forbid", f"{model_cls.__name__} must set extra='forbid'"
    assert cfg.get("frozen") is True, f"{model_cls.__name__} must set frozen=True"
    assert cfg.get("allow_inf_nan") is False, f"{model_cls.__name__} must set allow_inf_nan=False"
