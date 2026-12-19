"""PreToolUse Contract Immutability Guard for databricks-local-platform-mirror.

Hard-blocks writes, edits, and mutating shell commands targeting any of the
five frozen fences: src/contracts/, .importlinter, pyproject.toml, uv.lock,
and .agents/hooks.json. Zero environment-variable bypasses exist.
"""

from __future__ import annotations

import json
import posixpath
import re
import sys
from pathlib import Path

FROZEN_FILES: frozenset[str] = frozenset(
    {
        ".importlinter",
        "pyproject.toml",
        "uv.lock",
        ".agents/hooks.json",
    }
)

FROZEN_DIR_PREFIX = "src/contracts"

MUTATING_UV_ADD_REMOVE_RE = re.compile(r"\buv\s+(?:add|remove)\b")
UV_LOCK_SEGMENT_RE = re.compile(r"\buv\s+lock\b([^\n;&|)]*)")
UV_LOCK_CHECK_FLAG_RE = re.compile(r"(?:^|\s)--check(?:\s|$)")

FENCE_TOKENS: tuple[str, ...] = (
    "src/contracts",
    ".importlinter",
    "pyproject.toml",
    "uv.lock",
    ".agents/hooks.json",
)

SHELL_MUTATION_VERBS = re.compile(
    r"(?:>>?|<<|\b(?:tee|rm|mv|cp|touch|truncate|chmod|chown|install|patch|"
    r"sed\s+-i|perl\s+-i|git\s+(?:checkout|restore|reset|apply))\b)"
)


def _emit(payload: dict[str, str]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _normalize_rel_path(raw_path: str, cwd: str) -> str:
    p = Path(raw_path)
    if cwd:
        base = Path(cwd).resolve()
        target = p.resolve() if p.is_absolute() else (base / p).resolve()
        try:
            rel = target.relative_to(base)
        except ValueError:
            rel = target
        return rel.as_posix().removeprefix("./")
    return posixpath.normpath(p.as_posix()).removeprefix("./")


def _is_frozen_path(rel_path: str) -> bool:
    if rel_path in FROZEN_FILES:
        return True
    return rel_path == FROZEN_DIR_PREFIX or rel_path.startswith(f"{FROZEN_DIR_PREFIX}/")


def _check_shell_command(command: str) -> str | None:
    if MUTATING_UV_ADD_REMOVE_RE.search(command):
        return (
            "Contract Immutability Guard: dependency lock/manifest mutation "
            "('uv add/remove/lock') is blocked by frozen fence policy."
        )

    for match in UV_LOCK_SEGMENT_RE.finditer(command):
        if not UV_LOCK_CHECK_FLAG_RE.search(match.group(1)):
            return (
                "Contract Immutability Guard: dependency lock/manifest mutation "
                "('uv add/remove/lock') is blocked by frozen fence policy."
            )

    if SHELL_MUTATION_VERBS.search(command):
        for token in FENCE_TOKENS:
            if token in command:
                return (
                    f"Contract Immutability Guard: shell mutation targeting frozen fence "
                    f"'{token}' is forbidden."
                )
    return None


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        _emit({})
        return 0

    try:
        event = json.loads(raw)
    except json.JSONDecodeError:
        _emit({})
        return 0

    tool_call = event.get("toolCall", {})
    tool_name = str(tool_call.get("name", ""))
    args = tool_call.get("args", {})
    cwd = str(event.get("cwd", ""))

    if not isinstance(args, dict):
        _emit({})
        return 0

    if tool_name == "run_command":
        cmd = args.get("CommandLine") or args.get("commandLine") or ""
        if isinstance(cmd, str):
            reason = _check_shell_command(cmd)
            if reason:
                _emit({"decision": "deny", "reason": reason})
                return 0
        _emit({})
        return 0

    target_path = str(args.get("Path") or args.get("path") or "")
    if target_path:
        rel_path = _normalize_rel_path(target_path, cwd)
        if _is_frozen_path(rel_path):
            _emit(
                {
                    "decision": "deny",
                    "reason": (
                        f"Contract Immutability Guard: '{rel_path}' is inside a frozen fence "
                        "(src/contracts/, .importlinter, pyproject.toml, uv.lock, "
                        ".agents/hooks.json)."
                    ),
                }
            )
            return 0

    _emit({})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
