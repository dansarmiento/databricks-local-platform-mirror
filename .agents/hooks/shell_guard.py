"""PreToolUse Shell Guard for databricks-local-platform-mirror.

Blocks privileged system commands, rapid-mlx process kills, raw pip installs,
and any command referencing isolated sibling workstation repositories.
"""

from __future__ import annotations

import json
import re
import sys

SIBLING_REPOS: tuple[str, ...] = (
    "databricks-hls-prior-auth-agent",
    "lakehouse-pyspark-migration-kit",
    "databricks-interview-gauntlet",
    "LocalAgentLab",
    "ClinicalPrism",
    "human-psych-guard",
)

BLOCKED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|[;&|(\s/])sudo(?:\s|$)"), "Shell Guard: 'sudo' is forbidden."),
    (re.compile(r"(?:^|[;&|(\s/])sysctl(?:\s|$)"), "Shell Guard: 'sysctl' is forbidden."),
    (
        re.compile(r"\b(?:kill|pkill|killall)\b[^\n;|&]*\brapid[-_]?mlx\b", re.IGNORECASE),
        "Shell Guard: terminating 'rapid-mlx' processes is forbidden.",
    ),
    (
        re.compile(r"\b(?:pip3?|python3?\s+-m\s+pip)\s+install\b"),
        "Shell Guard: 'pip install' is forbidden; use uv dependencies instead.",
    ),
)


def _emit(payload: dict[str, str]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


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
    args = tool_call.get("args", {})
    command = args.get("CommandLine") or args.get("commandLine") or ""
    if not isinstance(command, str) or not command:
        _emit({})
        return 0

    for pattern, reason in BLOCKED_PATTERNS:
        if pattern.search(command):
            _emit({"decision": "deny", "reason": reason})
            return 0

    for repo in SIBLING_REPOS:
        if repo in command:
            _emit(
                {
                    "decision": "deny",
                    "reason": (
                        f"Shell Guard: referencing sibling repository '{repo}' is forbidden."
                    ),
                }
            )
            return 0

    _emit({})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
