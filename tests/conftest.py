"""Shared pytest fixtures and Homebrew OpenJDK 17 discovery helper."""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.contracts.platform import PlatformConfig

_HOMEBREW_JDK17_CANDIDATES: tuple[Path, ...] = (
    Path("/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
    Path("/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
)


def _is_java_17_home(java_home: Path) -> bool:
    java_bin = java_home / "bin" / "java"
    if not java_bin.is_file():
        return False
    try:
        proc = subprocess.run(
            [str(java_bin), "-version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except OSError:
        return False
    version_output = f"{proc.stdout}\n{proc.stderr}"
    return '"17.' in version_output or "version 17" in version_output


def resolve_java17_home() -> str:
    """Resolve OpenJDK 17 JAVA_HOME (env -> Homebrew keg -> macOS java_home)."""
    env_home = os.environ.get("JAVA_HOME")
    if env_home and _is_java_17_home(Path(env_home)):
        return env_home

    for candidate in _HOMEBREW_JDK17_CANDIDATES:
        if _is_java_17_home(candidate):
            return str(candidate)

    java_home_tool = Path("/usr/libexec/java_home")
    if java_home_tool.is_file():
        proc = subprocess.run(
            [str(java_home_tool), "-v", "17"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        resolved = proc.stdout.strip()
        if proc.returncode == 0 and resolved and _is_java_17_home(Path(resolved)):
            return resolved

    pytest.fail(
        "OpenJDK 17 not found for PySpark 3.5 + Delta smoke test. "
        "Install with `brew install openjdk@17` or export JAVA_HOME pointing to JDK 17."
    )


@pytest.fixture
def default_platform_config() -> PlatformConfig:
    """Return the canonical default C1 PlatformConfig."""
    return PlatformConfig()


@pytest.fixture
def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(tz=UTC)
