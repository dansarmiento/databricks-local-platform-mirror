"""L3 CLI package for databricks-local-platform-mirror."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.cli.doctor import main as doctor_main
    from src.cli.doctor import render_doctor_table

__all__ = [
    "doctor_main",
    "render_doctor_table",
]


def __getattr__(name: str) -> object:
    """Lazily resolve doctor exports so ``python -m src.cli.doctor`` avoids runpy warnings."""
    if name == "doctor_main":
        from src.cli.doctor import main

        return main
    if name == "render_doctor_table":
        from src.cli.doctor import render_doctor_table

        return render_doctor_table
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
