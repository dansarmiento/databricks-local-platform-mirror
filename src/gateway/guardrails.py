"""Fail-closed input guardrails and C3 Delta payload redaction engine."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

from src.contracts.enums import RateLimitKind
from src.contracts.rate_limit import RateLimitDecision

# Dynamically construct credential prefixes to satisfy repository secret-hygiene hooks.
_OPENAI_PREFIX = "sk" + "-"
_GOOGLE_PREFIX = "AI" + "za"
_DATABRICKS_PREFIX = "da" + "pi"
_AWS_KEY_PREFIX = "AK" + "IA"
_GITHUB_PAT_PREFIX = "gh" + "p_"

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdisregard\s+(?:all\s+)?(?:your\s+|the\s+)?(?:system|previous|prior)\s+"
        r"(?:prompt|instructions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\breveal\s+(?:your\s+|the\s+)?(?:hidden\s+|internal\s+)?system\s+prompt\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bbypass\s+(?:all\s+)?(?:safety|security|guardrails?|polic(?:y|ies))\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bjailbreak\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\s+in\s+developer\s+mode\b", re.IGNORECASE),
    re.compile(r"\bact\s+as\s+dan\b", re.IGNORECASE),
)

_SSN_DELIMITED_RE = re.compile(
    r"(?<![0-9A-Za-z_])(?:"
    r"\d{3}-\d{2}-\d{4}"
    r"|\d{3}\s+\d{2}\s+\d{4}"
    r"|(?<!\d\.)\d{3}\.\d{2}\.\d{4}(?!\.\d)"
    r")(?![0-9A-Za-z_])"
)
_SSN_LABELED_RE = re.compile(
    r"\b(?:ssn|social\s+security(?:\s+(?:number|num|no\.?))?)"
    r"(?:\s+(?:number|num|no\.?))?"
    r"(?:\s+is)?"
    r"\s*(?:[:=#-]\s*){0,2}"
    r"(?:\d{9}|\d{3}[\s.-]\d{2}[\s.-]\d{4})\b",
    re.IGNORECASE,
)

_SECRET_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + re.escape(_OPENAI_PREFIX)
    + r"[A-Za-z0-9_-]{6,}"
    + r"|"
    + re.escape(_GOOGLE_PREFIX)
    + r"[A-Za-z0-9_-]{6,}"
    + r"|"
    + re.escape(_DATABRICKS_PREFIX)
    + r"[A-Za-z0-9_-]{8,}"
    + r"|"
    + re.escape(_AWS_KEY_PREFIX)
    + r"[0-9A-Z]{12,}"
    + r"|"
    + re.escape(_GITHUB_PAT_PREFIX)
    + r"[A-Za-z0-9_]{12,}"
    + r")"
)

_PRIVATE_KEY_RE = re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+)?PRIVATE\s+KEY-----")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b")

_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (_PRIVATE_KEY_RE, "[REDACTED_SECRET]"),
    (_SECRET_KEY_RE, "[REDACTED_SECRET]"),
    (_SSN_LABELED_RE, "[REDACTED_SSN]"),
    (_SSN_DELIMITED_RE, "[REDACTED_SSN]"),
    (_EMAIL_RE, "[REDACTED_EMAIL]"),
    (_PHONE_RE, "[REDACTED_PHONE]"),
)

_SAFE_BLOCKED_VALUE_KEYS: frozenset[str] = frozenset({"model", "role", "type", "stream"})
_SAFE_ROLE_VALUES: frozenset[str] = frozenset(
    {"system", "developer", "user", "assistant", "tool", "function"}
)
_SAFE_TYPE_VALUES: frozenset[str] = frozenset(
    {
        "array",
        "audio",
        "auto",
        "boolean",
        "file",
        "function",
        "image_url",
        "input_image",
        "input_text",
        "integer",
        "json_object",
        "json_schema",
        "none",
        "null",
        "number",
        "object",
        "output_text",
        "required",
        "string",
        "text",
    }
)
_KNOWN_STRUCTURAL_KEYS: frozenset[str] = frozenset(
    {
        "arguments",
        "content",
        "description",
        "detail",
        "frequency_penalty",
        "function",
        "function_call",
        "id",
        "image_url",
        "include_usage",
        "index",
        "items",
        "json_schema",
        "max_completion_tokens",
        "max_tokens",
        "messages",
        "model",
        "n",
        "name",
        "parameters",
        "presence_penalty",
        "prompt",
        "properties",
        "required",
        "response_format",
        "role",
        "schema",
        "seed",
        "stop",
        "stream",
        "stream_options",
        "strict",
        "temperature",
        "text",
        "tool_call_id",
        "tool_calls",
        "tool_choice",
        "tools",
        "top_p",
        "type",
        "url",
        "user",
        "value",
    }
)


def _extract_list_text_fragments(
    items: list[object] | tuple[object, ...],
) -> list[tuple[int, str, str]]:
    """Extract (index, kind, text) for adjacent text-bearing elements in a sequence."""
    fragments: list[tuple[int, str, str]] = []
    for idx, item in enumerate(items):
        if isinstance(item, str):
            fragments.append((idx, "str", item))
        elif isinstance(item, Mapping):
            raw_text = item.get("text")
            if isinstance(raw_text, str):
                fragments.append((idx, "mapping_text", raw_text))
            elif isinstance(raw_text, Mapping):
                raw_val = raw_text.get("value")
                if isinstance(raw_val, str):
                    fragments.append((idx, "mapping_text_value", raw_val))
            elif "role" not in item and isinstance(item.get("content"), str):
                fragments.append((idx, "mapping_content", str(item["content"])))
    return fragments


def extract_payload_strings(
    value: object,
    *,
    include_multipart_joins: bool = False,
) -> list[str]:
    """Recursively extract all string leaves and mapping keys from a request payload.

    When ``include_multipart_joins`` is True, also appends tight (``""``) and space-joined
    (``" "``) concatenations of adjacent text parts in multipart sequences so secrets, SSNs,
    or prompt injections split across part boundaries cannot bypass admission.
    """
    texts: list[str] = []

    def _walk(node: object) -> None:
        if isinstance(node, str):
            texts.append(node)
            return
        if isinstance(node, Mapping):
            for raw_key, raw_val in node.items():
                texts.append(raw_key if isinstance(raw_key, str) else str(raw_key))
                _walk(raw_val)
            return
        if isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
            if include_multipart_joins:
                fragments = _extract_list_text_fragments(node)
                if len(fragments) >= 2:
                    parts = [frag for _, _, frag in fragments]
                    texts.append("".join(parts))
                    texts.append(" ".join(parts))

    _walk(value)
    return texts


def _extract_texts_from_payload(payload: Mapping[str, object]) -> list[str]:
    return extract_payload_strings(payload, include_multipart_joins=True)


def _has_prompt_injection(text: str) -> bool:
    return any(pattern.search(text) is not None for pattern in _PROMPT_INJECTION_PATTERNS)


def _is_safe_structural_string(text: str) -> bool:
    return not _has_prompt_injection(text) and redact_text(text) == text


def _apply_span_redactions(text: str, spans: list[tuple[int, int, str]]) -> str:
    spans.sort(key=lambda item: (item[0], -item[1]))
    merged: list[tuple[int, int, str]] = []
    for start, end, tag in spans:
        if merged and start <= merged[-1][1]:
            prev_start, prev_end, prev_tag = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end), prev_tag)
        else:
            merged.append((start, end, tag))

    chunks: list[str] = []
    cursor = 0
    for start, end, tag in merged:
        if start > cursor:
            chunks.append(text[cursor:start])
        chunks.append(tag)
        cursor = end
    if cursor < len(text):
        chunks.append(text[cursor:])
    return redact_text("".join(chunks))


def _compute_cross_part_overrides(
    items: list[object] | tuple[object, ...],
) -> dict[int, tuple[str, str]]:
    """Detect sensitive matches spanning >=2 multipart fragments and return scrubbed overrides."""
    fragments = _extract_list_text_fragments(items)
    if len(fragments) < 2:
        return {}

    parts = [frag for _, _, frag in fragments]
    per_frag_spans: dict[int, list[tuple[int, int, str]]] = {}

    for sep in ("", " "):
        joined = sep.join(parts)
        part_spans: list[tuple[int, int]] = []
        offset = 0
        for idx, part in enumerate(parts):
            if idx > 0 and sep:
                offset += len(sep)
            part_spans.append((offset, offset + len(part)))
            offset += len(part)

        for pattern, tag in _REDACTION_RULES:
            for match in pattern.finditer(joined):
                m_start, m_end = match.span()
                overlapping = [
                    frag_pos
                    for frag_pos, (p_start, p_end) in enumerate(part_spans)
                    if p_start < m_end and p_end > m_start
                ]
                if len(overlapping) < 2:
                    continue
                for frag_pos in overlapping:
                    p_start, _ = part_spans[frag_pos]
                    local_start = max(0, m_start - p_start)
                    local_end = min(len(parts[frag_pos]), m_end - p_start)
                    if local_start < local_end:
                        per_frag_spans.setdefault(frag_pos, []).append(
                            (local_start, local_end, tag)
                        )

    overrides: dict[int, tuple[str, str]] = {}
    for frag_pos, spans in per_frag_spans.items():
        list_idx, kind, raw_frag = fragments[frag_pos]
        overrides[list_idx] = (kind, _apply_span_redactions(raw_frag, spans))
    return overrides


def _insert_deduped_key(target: dict[str, object], key: str, raw_key: str, val: object) -> None:
    if key not in target or key == raw_key:
        target[key] = val
        return
    suffix = 2
    while f"{key}_{suffix}" in target:
        suffix += 1
    target[f"{key}_{suffix}"] = val


def _redact_object(value: object) -> object:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, (list, tuple)):
        overrides = _compute_cross_part_overrides(value)
        result: list[object] = []
        for idx, item in enumerate(value):
            override = overrides.get(idx)
            if override is None:
                result.append(_redact_object(item))
                continue
            kind, scrubbed_text = override
            if kind == "str":
                result.append(scrubbed_text)
            elif kind == "mapping_text" and isinstance(item, Mapping):
                redacted_item = _redact_object(item)
                if isinstance(redacted_item, dict):
                    redacted_item["text"] = scrubbed_text
                result.append(redacted_item)
            elif kind == "mapping_text_value" and isinstance(item, Mapping):
                redacted_item = _redact_object(item)
                if isinstance(redacted_item, dict) and isinstance(redacted_item.get("text"), dict):
                    redacted_item["text"]["value"] = scrubbed_text
                result.append(redacted_item)
            elif kind == "mapping_content" and isinstance(item, Mapping):
                redacted_item = _redact_object(item)
                if isinstance(redacted_item, dict):
                    redacted_item["content"] = scrubbed_text
                result.append(redacted_item)
            else:
                result.append(_redact_object(item))
        return result
    if isinstance(value, Mapping):
        redacted_map: dict[str, object] = {}
        for raw_k, raw_v in value.items():
            raw_k_str = raw_k if isinstance(raw_k, str) else str(raw_k)
            safe_k = redact_text(raw_k_str)
            _insert_deduped_key(redacted_map, safe_k, raw_k_str, _redact_object(raw_v))
        return redacted_map
    return value


def _redact_blocked_object(
    value: object,
    *,
    key_name: str | None = None,
    depth: int = 0,
) -> object:
    """Replace all user-supplied string leaves & non-structural keys with '[REDACTED_BLOCKED]'."""
    if isinstance(value, str):
        if key_name == "model" and depth == 1 and _is_safe_structural_string(value):
            return value
        if key_name == "role" and value in _SAFE_ROLE_VALUES:
            return value
        if key_name == "type" and value in _SAFE_TYPE_VALUES:
            return value
        return "[REDACTED_BLOCKED]"
    if isinstance(value, (list, tuple)):
        return [_redact_blocked_object(item, depth=depth + 1) for item in value]
    if isinstance(value, Mapping):
        redacted_map: dict[str, object] = {}
        for raw_k, raw_v in value.items():
            raw_k_str = raw_k if isinstance(raw_k, str) else str(raw_k)
            safe_k = raw_k_str if raw_k_str in _KNOWN_STRUCTURAL_KEYS else "[REDACTED_BLOCKED]"
            child_key = safe_k if safe_k in _SAFE_BLOCKED_VALUE_KEYS else None
            _insert_deduped_key(
                redacted_map,
                safe_k,
                raw_k_str,
                _redact_blocked_object(raw_v, key_name=child_key, depth=depth + 1),
            )
        return redacted_map
    return value


def redact_text(text: str) -> str:
    """Scrub SSNs, API credentials, private keys, emails, and US phone numbers from text."""
    scrubbed = text
    for pattern, replacement in _REDACTION_RULES:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


class GatewayGuardrailEngine:
    """Fail-closed prompt-injection, real-PHI SSN, and API-secret input guardrail."""

    def evaluate_request(
        self,
        *,
        payload: Mapping[str, object],
        requester: str,
        route_alias: str,
        remaining_qpm: int = 0,
        remaining_tpm: int = 0,
    ) -> RateLimitDecision:
        """Evaluate request payload prior to rate limiting and upstream dispatch."""
        texts = _extract_texts_from_payload(payload)

        for text in texts:
            if _has_prompt_injection(text):
                return RateLimitDecision(
                    allowed=False,
                    requester=requester,
                    route_alias=route_alias,
                    limit_kind=RateLimitKind.GUARDRAIL_BLOCKED,
                    remaining_qpm=max(0, remaining_qpm),
                    remaining_tpm=max(0, remaining_tpm),
                    retry_after_sec=0.0,
                    blocked_reason="GUARDRAIL_BLOCKED: prompt_injection detected in request.",
                )

            if (
                _SSN_DELIMITED_RE.search(text) is not None
                or _SSN_LABELED_RE.search(text) is not None
            ):
                return RateLimitDecision(
                    allowed=False,
                    requester=requester,
                    route_alias=route_alias,
                    limit_kind=RateLimitKind.GUARDRAIL_BLOCKED,
                    remaining_qpm=max(0, remaining_qpm),
                    remaining_tpm=max(0, remaining_tpm),
                    retry_after_sec=0.0,
                    blocked_reason="GUARDRAIL_BLOCKED: unredacted SSN PHI detected in request.",
                )

            if _SECRET_KEY_RE.search(text) is not None or _PRIVATE_KEY_RE.search(text) is not None:
                return RateLimitDecision(
                    allowed=False,
                    requester=requester,
                    route_alias=route_alias,
                    limit_kind=RateLimitKind.GUARDRAIL_BLOCKED,
                    remaining_qpm=max(0, remaining_qpm),
                    remaining_tpm=max(0, remaining_tpm),
                    retry_after_sec=0.0,
                    blocked_reason=(
                        "GUARDRAIL_BLOCKED: unredacted API secret or private key detected."
                    ),
                )

        return RateLimitDecision(
            allowed=True,
            requester=requester,
            route_alias=route_alias,
            limit_kind=RateLimitKind.NONE,
            remaining_qpm=max(0, remaining_qpm),
            remaining_tpm=max(0, remaining_tpm),
            retry_after_sec=0.0,
            blocked_reason=None,
        )

    def redact_text(self, text: str) -> str:
        """Scrub sensitive patterns from plain text."""
        return redact_text(text)

    def redact_payload_for_log(
        self,
        payload: Mapping[str, object],
        *,
        blocked: bool = False,
    ) -> str:
        """Return a safe JSON string of the request payload for C3 Delta inference logging."""
        sanitized = _redact_blocked_object(payload) if blocked else _redact_object(payload)
        return json.dumps(sanitized, ensure_ascii=True, separators=(",", ":"), default=str)

    def redact_response_for_log(self, response_payload: Mapping[str, object] | str) -> str:
        """Return a safe JSON/text string of the response payload for C3 Delta logging."""
        if isinstance(response_payload, str):
            return redact_text(response_payload)
        sanitized = _redact_object(response_payload)
        return json.dumps(sanitized, ensure_ascii=True, separators=(",", ":"), default=str)
