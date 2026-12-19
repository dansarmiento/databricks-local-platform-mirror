"""Subprocess contract tests for PreToolUse hook guard scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.contracts

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOKS_DIR = REPO_ROOT / ".agents" / "hooks"

CONTRACT_GUARD = HOOKS_DIR / "contract_immutability_guard.py"
SHELL_GUARD = HOOKS_DIR / "shell_guard.py"
LEAKAGE_GUARD = HOOKS_DIR / "leakage_guard.py"

FROZEN_FENCES: tuple[str, ...] = (
    "src/contracts/enums.py",
    ".importlinter",
    "pyproject.toml",
    "uv.lock",
    ".agents/hooks.json",
)

# Assemble secret-prefix test fixtures dynamically so this test file never stores
# raw credential-like prefixes in source text.
_SECRET_FIXTURES: tuple[tuple[str, str], ...] = (
    ("openai_key_prefix", "sk" + "-proj-test1234567890"),
    ("google_key_prefix", "AI" + "zaSyTestKey1234567890"),
    ("databricks_pat_prefix", "da" + "pi0123456789abcdef0123"),
)

_SIBLING_REPO_FIXTURES: tuple[tuple[str, str], ...] = (
    ("prior_auth", "databricks-hls-" + "prior-auth-agent"),
    ("migration_kit", "lakehouse-pyspark-" + "migration-kit"),
    ("gauntlet", "databricks-interview-" + "gauntlet"),
    ("local_agent_lab", "Local" + "AgentLab"),
    ("clinical_prism", "Clinical" + "Prism"),
    ("psych_guard", "human-psych-" + "guard"),
)


def _run_hook(script: Path, payload: dict[str, Any]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert proc.returncode == 0, (
        f"{script.name} exited with {proc.returncode}; stderr={proc.stderr!r}"
    )
    assert proc.stderr == "", f"{script.name} wrote unexpected stderr: {proc.stderr!r}"
    parsed = json.loads(proc.stdout)
    assert isinstance(parsed, dict)
    return parsed


def _assert_allowed(response: dict[str, Any]) -> None:
    assert response == {}


def _assert_denied(response: dict[str, Any], expected_substring: str | None = None) -> None:
    assert response.get("decision") == "deny", f"Expected deny, got {response!r}"
    reason = response.get("reason")
    assert isinstance(reason, str) and reason.strip(), f"Missing deny reason: {response!r}"
    assert set(response.keys()) == {"decision", "reason"}
    if expected_substring is not None:
        assert expected_substring in reason, (
            f"Expected {expected_substring!r} in deny reason {reason!r}"
        )


def _pre_tool_payload(
    tool_name: str,
    args: dict[str, Any],
    *,
    cwd: str | None = None,
) -> dict[str, Any]:
    return {
        "hook_event_name": "PreToolUse",
        "cwd": str(REPO_ROOT) if cwd is None else cwd,
        "toolCall": {
            "name": tool_name,
            "args": args,
        },
    }


def _frozen_path_variants() -> list[tuple[str, str]]:
    variants: list[tuple[str, str]] = []
    for fence in FROZEN_FENCES:
        variants.append((f"relative:{fence}", fence))
        variants.append((f"dot_slash:{fence}", f"./{fence}"))
        variants.append((f"absolute:{fence}", str(REPO_ROOT / fence)))
        variants.append((f"traversal:{fence}", f"tests/../{fence}"))
    return variants


@pytest.mark.parametrize(
    ("case_id", "target_path"),
    _frozen_path_variants(),
    ids=lambda item: item if isinstance(item, str) else None,
)
def test_contract_guard_denies_all_frozen_fences_across_path_forms(
    case_id: str,
    target_path: str,
) -> None:
    """All 5 frozen fences must be denied via relative, ./, absolute, and traversal paths."""
    _ = case_id
    for tool_name in ("write_file", "edit_file"):
        payload = _pre_tool_payload(tool_name, {"Path": target_path, "Content": "x"})
        response = _run_hook(CONTRACT_GUARD, payload)
        _assert_denied(response, "frozen fence")


@pytest.mark.parametrize(
    "target_path",
    [
        "src/config/settings.py",
        "./tests/contracts/test_hooks_guards.py",
        str(REPO_ROOT / ".gitignore"),
        "tests/../src/gateway/app.py",
    ],
)
def test_contract_guard_allows_non_frozen_paths(target_path: str) -> None:
    """Writes/edits outside the 5 frozen fences must be allowed."""
    payload = _pre_tool_payload("write_file", {"Path": target_path, "Content": "ok"})
    _assert_allowed(_run_hook(CONTRACT_GUARD, payload))


@pytest.mark.parametrize(
    "command",
    [
        "uv add httpx",
        "uv remove pydantic",
        "uv lock",
        "uv lock --upgrade",
        "uv lock --check && uv lock",
        "uv lock && echo --check",
        "uv lock --check-only",
        "touch .importlinter",
        "echo x > pyproject.toml",
        "rm -f uv.lock",
        "git checkout -- src/contracts/enums.py",
    ],
)
def test_contract_guard_denies_mutating_shell_commands(command: str) -> None:
    """Mutating uv dependency commands and frozen-fence shell writes must be denied."""
    payload = _pre_tool_payload("run_command", {"CommandLine": command})
    _assert_denied(_run_hook(CONTRACT_GUARD, payload), "Contract Immutability Guard")


@pytest.mark.parametrize(
    "command",
    [
        "uv lock --check",
        "uv lock --check --offline",
        "uv lock --check && uv run pytest -v -m 'not live'",
        "uv run pytest -v -m 'not live'",
        "cat pyproject.toml",
    ],
)
def test_contract_guard_allows_readonly_uv_lock_check_and_safe_commands(command: str) -> None:
    """Read-only `uv lock --check` and non-mutating commands must be allowed."""
    payload = _pre_tool_payload("run_command", {"CommandLine": command})
    _assert_allowed(_run_hook(CONTRACT_GUARD, payload))


@pytest.mark.parametrize(
    ("command", "expected_reason"),
    [
        ("sudo ls", "sudo"),
        ("/usr/bin/sudo id", "sudo"),
        ("echo ok && /usr/bin/sudo -n true", "sudo"),
        ("sysctl hw.memsize", "sysctl"),
        ("/usr/sbin/sysctl hw.memsize", "sysctl"),
        ("echo ok; /usr/sbin/sysctl -a", "sysctl"),
        ("pkill rapid-mlx", "rapid-mlx"),
        ("kill -9 rapid-mlx", "rapid-mlx"),
        ("pip install requests", "pip install"),
        ("pip3 install requests", "pip install"),
        ("python3 -m pip install requests", "pip install"),
        *[(f"ls ../{repo_name}", repo_name) for _, repo_name in _SIBLING_REPO_FIXTURES],
    ],
)
def test_shell_guard_denies_forbidden_commands(command: str, expected_reason: str) -> None:
    """Shell guard must block sudo/sysctl (bare or full path), rapid-mlx kills, pip, siblings."""
    payload = _pre_tool_payload("run_command", {"CommandLine": command})
    _assert_denied(_run_hook(SHELL_GUARD, payload), expected_reason)


@pytest.mark.parametrize(
    "command",
    [
        "uv run pytest",
        "uv run ruff check src tests .agents/hooks",
        "cat /etc/sysctl.conf",
        "ls /tmp/pseudocode",
    ],
)
def test_shell_guard_allows_safe_commands(command: str) -> None:
    """Shell guard must allow standard uv commands and non-privileged paths."""
    payload = _pre_tool_payload("run_command", {"CommandLine": command})
    _assert_allowed(_run_hook(SHELL_GUARD, payload))


@pytest.mark.parametrize("target_path", ["src/config/settings.py", ".env.local.example"])
@pytest.mark.parametrize(
    ("case_id", "content"),
    [
        ("home_path", "HOME_DIR=/Users/alice/x"),
        ("home_uri", "LINK=" + "file://" + "/Users/alice/x"),
        *_SECRET_FIXTURES,
    ],
    ids=lambda item: item if isinstance(item, str) else None,
)
def test_leakage_guard_denies_home_paths_and_secrets_in_src_and_env_example(
    target_path: str,
    case_id: str,
    content: str,
) -> None:
    """Home paths and API secret prefixes must be blocked in src/ and .env.*.example."""
    _ = case_id
    payload = _pre_tool_payload("write_file", {"Path": target_path, "Content": content})
    _assert_denied(_run_hook(LEAKAGE_GUARD, payload), "Leakage Guard")


@pytest.mark.parametrize(
    ("case_id", "secret_value"),
    _SECRET_FIXTURES,
    ids=lambda item: item if isinstance(item, str) else None,
)
def test_leakage_guard_still_denies_secret_prefixes_in_tests(
    case_id: str,
    secret_value: str,
) -> None:
    """Secret prefixes must still be denied inside tests/."""
    _ = case_id
    payload = _pre_tool_payload(
        "write_file",
        {
            "Path": "tests/contracts/test_example.py",
            "Content": f'TOKEN = "{secret_value}"\n',
        },
    )
    _assert_denied(_run_hook(LEAKAGE_GUARD, payload), "API secret prefix")


@pytest.mark.parametrize(
    "target_path",
    [
        "tests/contracts/test_example.py",
        "./tests/contracts/test_example.py",
        str(REPO_ROOT / "tests/contracts/test_example.py"),
    ],
)
def test_leakage_guard_allows_synthetic_home_path_in_tests_only(target_path: str) -> None:
    """Synthetic /Users/<user> fixtures must be allowed only under tests/."""
    payload = _pre_tool_payload(
        "write_file",
        {
            "Path": target_path,
            "Content": 'FIXTURE_PATH = "/Users/alice/lakehouse"\n',
        },
    )
    _assert_allowed(_run_hook(LEAKAGE_GUARD, payload))


def test_leakage_guard_denies_traversal_out_of_tests_for_home_path() -> None:
    """Path traversal tests/../src/... must not inherit the tests/ home-path exemption."""
    payload = _pre_tool_payload(
        "write_file",
        {
            "Path": "tests/../src/config/settings.py",
            "Content": 'FIXTURE_PATH = "/Users/alice/lakehouse"\n',
        },
    )
    _assert_denied(_run_hook(LEAKAGE_GUARD, payload), "/Users/<user>")


def test_leakage_guard_denies_edit_file_edits_and_run_command() -> None:
    """Leakage guard must inspect edit_file Edits arrays and run_command CommandLine."""
    edit_payload = _pre_tool_payload(
        "edit_file",
        {
            "Path": ".env.local.example",
            "Edits": [
                {"Target": "A=1", "Replacement": f"API_KEY={_SECRET_FIXTURES[0][1]}"},
            ],
        },
    )
    _assert_denied(_run_hook(LEAKAGE_GUARD, edit_payload), "API secret prefix")

    cmd_payload = _pre_tool_payload(
        "run_command",
        {"CommandLine": "echo /Users/alice/x"},
    )
    _assert_denied(_run_hook(LEAKAGE_GUARD, cmd_payload), "/Users/<user>")


@pytest.mark.parametrize("target_path", ["src/config/settings.py", ".env.local.example"])
def test_leakage_guard_allows_clean_content(target_path: str) -> None:
    """Clean content without home paths or secret prefixes must be allowed."""
    payload = _pre_tool_payload(
        "write_file",
        {"Path": target_path, "Content": "LAKEBASE_HOST=127.0.0.1\nLAKEBASE_PORT=5434\n"},
    )
    _assert_allowed(_run_hook(LEAKAGE_GUARD, payload))
