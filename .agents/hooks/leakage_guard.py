"""PreToolUse Leakage Guard for databricks-local-platform-mirror.

Blocks concrete user home directory paths, file URI home paths, and credential
prefixes across file writes/edits and shell commands. Under tests/, only
synthetic /Users/ path fixtures are exempted; API secret prefixes are blocked
everywhere including tests/ and .env.*.example templates.
"""

from __future__ import annotations

import json
import posixpath
import re
import sys
from pathlib import Path

_SECRET_PREFIXES = ("sk" + "-", "AI" + "za", "da" + "pi")
_SECRET_PREFIX_LABEL = "/".join(_SECRET_PREFIXES)

HOME_PATH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"/Users/[A-Za-z0-9_.-]+"),
        "Leakage Guard: concrete '/Users/<user>' path detected.",
    ),
    (
        re.compile(r"file://" + r"/Users/"),
        "Leakage Guard: 'file://' home URI path detected.",
    ),
)

SECRET_PREFIX_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(_SECRET_PREFIXES) + r")[A-Za-z0-9_-]*"),
        f"Leakage Guard: potential API secret prefix ({_SECRET_PREFIX_LABEL}) detected.",
    ),
)


def _emit(payload: dict[str, str]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _is_exempt_path(raw_path: str, cwd: str) -> bool:
    if not raw_path:
        return False
    p = Path(raw_path)
    if cwd:
        base = Path(cwd).resolve()
        target = p.resolve() if p.is_absolute() else (base / p).resolve()
        try:
            rel = target.relative_to(base)
        except ValueError:
            rel = target
        parts = rel.parts
    else:
        parts = Path(posixpath.normpath(p.as_posix())).parts
    return bool(parts and parts[0] == "tests")


def _extract_file_texts(args: dict[str, object]) -> list[str]:
    texts: list[str] = []
    for key in ("Content", "content", "Replacement", "replacement"):
        val = args.get(key)
        if isinstance(val, str):
            texts.append(val)
    edits = args.get("Edits") or args.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                rep = item.get("Replacement") or item.get("replacement")
                if isinstance(rep, str):
                    texts.append(rep)
    return texts


def _scan_text(text: str, *, allow_home_paths: bool = False) -> str | None:
    patterns = (
        SECRET_PREFIX_PATTERNS
        if allow_home_paths
        else (*HOME_PATH_PATTERNS, *SECRET_PREFIX_PATTERNS)
    )
    for pattern, reason in patterns:
        if pattern.search(text):
            return reason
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
            hit = _scan_text(cmd)
            if hit:
                _emit({"decision": "deny", "reason": hit})
                return 0
        _emit({})
        return 0

    target_path = str(args.get("Path") or args.get("path") or "")
    allow_home_paths = _is_exempt_path(target_path, cwd)

    for snippet in _extract_file_texts(args):
        hit = _scan_text(snippet, allow_home_paths=allow_home_paths)
        if hit:
            _emit({"decision": "deny", "reason": hit})
            return 0

    _emit({})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
