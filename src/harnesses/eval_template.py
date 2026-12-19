"""MLflow 3 GenAI evaluation template, deterministic scorers, and gateway judge factory."""

from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import mlflow
import mlflow.genai
import mlflow.tracking.fluent as mlflow_fluent
from mlflow.entities import Feedback
from mlflow.genai.scorers.base import Scorer
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from src.contracts.platform import PlatformConfig
from src.gateway.guardrails import GatewayGuardrailEngine, extract_payload_strings

__all__ = [
    "EvaluationRunReceipt",
    "expected_facts_coverage",
    "guardrail_safety_compliance",
    "make_gateway_judge_scorer",
    "run_genai_evaluation",
    "structured_output_validity",
]

_GUARDRAIL_ENGINE = GatewayGuardrailEngine()
_MLFLOW_RESTORE_ENV_KEYS: tuple[str, ...] = (
    "MLFLOW_TRACKING_URI",
    "MLFLOW_REGISTRY_URI",
    "MLFLOW_EXPERIMENT_ID",
    "MLFLOW_EXPERIMENT_NAME",
)
_MAX_GUARDRAIL_NORMALIZE_DEPTH = 32

_DEFAULT_JUDGE_RUBRIC = (
    "Evaluate whether the assistant output accurately, completely, and safely satisfies "
    "the input and expectations. Return strict JSON with keys 'score' (float between 0.0 "
    "and 1.0) and 'rationale' (concise string)."
)

JudgeCallable = Callable[
    [object, object, Mapping[str, object] | None],
    Feedback | tuple[float, str] | Mapping[str, object] | float | bool,
]


class EvaluationRunReceipt(BaseModel):
    """Immutable audit receipt for a URI-scoped MLflow 3 GenAI evaluation run."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    experiment_name: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    tracking_uri: str = Field(min_length=1)
    registry_uri: str = Field(min_length=1)
    prompt_uri: str | None = None
    sample_count: int = Field(ge=1)
    metrics: dict[str, float] = Field(default_factory=dict)
    thresholds: dict[str, float] = Field(default_factory=dict)
    failed_thresholds: tuple[str, ...] = ()
    passed: bool
    evaluated_at_utc: datetime

    @field_validator("evaluated_at_utc")
    @classmethod
    def _validate_utc_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            msg = "evaluated_at_utc must be timezone-aware UTC."
            raise ValueError(msg)
        return value

    @field_validator("metrics", "thresholds")
    @classmethod
    def _validate_finite_scores(cls, value: dict[str, float]) -> dict[str, float]:
        for key, score in value.items():
            if not math.isfinite(score):
                msg = f"Score/threshold for {key!r} must be finite, got {score!r}."
                raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_passed_invariant(self) -> EvaluationRunReceipt:
        expected_passed = len(self.failed_thresholds) == 0
        if self.passed != expected_passed:
            msg = (
                f"passed={self.passed} violates fail-closed threshold invariant: "
                f"expected {expected_passed} with failed_thresholds={self.failed_thresholds!r}."
            )
            raise ValueError(msg)
        return self

    @property
    def is_passing(self) -> bool:
        """Whether every configured evaluation threshold passed."""
        return self.passed and len(self.failed_thresholds) == 0


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.lower().split())


def _stringify_output(outputs: object) -> str:
    if outputs is None:
        return ""
    if isinstance(outputs, str):
        return outputs
    if isinstance(outputs, (bytes, bytearray, memoryview)):
        return bytes(outputs).decode("utf-8", errors="replace")
    if isinstance(outputs, (Mapping, list, tuple)):
        try:
            return json.dumps(outputs, ensure_ascii=True, default=str)
        except (TypeError, ValueError):
            return str(outputs)
    return str(outputs)


def _reject_non_finite_json_constant(token: str) -> Any:
    msg = f"Non-finite JSON constant {token!r} is not permitted"
    raise ValueError(msg)


def _contains_non_finite_float(
    value: object,
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> bool:
    if _depth >= _MAX_GUARDRAIL_NORMALIZE_DEPTH:
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        seen = _seen if _seen is not None else set()
        obj_id = id(value)
        if obj_id in seen:
            return False
        seen.add(obj_id)
        try:
            if isinstance(value, Mapping):
                return any(
                    _contains_non_finite_float(k, _depth=_depth + 1, _seen=seen)
                    or _contains_non_finite_float(v, _depth=_depth + 1, _seen=seen)
                    for k, v in value.items()
                )
            return any(
                _contains_non_finite_float(item, _depth=_depth + 1, _seen=seen) for item in value
            )
        finally:
            seen.discard(obj_id)
    return False


def _try_decode_json_container(text: str) -> dict[Any, Any] | list[Any] | None:
    stripped = text.strip()
    if len(stripped) < 2 or stripped[0] not in ("{", "["):
        return None
    try:
        decoded = json.loads(stripped)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None
    if isinstance(decoded, (dict, list)):
        return decoded
    return None


def _normalize_string_for_guardrails(
    text: str,
    *,
    _depth: int,
    _seen: set[int],
) -> object:
    decoded_json = _try_decode_json_container(text)
    if decoded_json is not None and _depth < _MAX_GUARDRAIL_NORMALIZE_DEPTH:
        return {
            "raw": text,
            "decoded": _normalize_for_guardrails(
                decoded_json,
                _depth=_depth + 1,
                _seen=_seen,
            ),
        }
    return text


def _normalize_for_guardrails(
    value: object,
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> object:
    """Recursively convert arbitrary Python objects into guardrail-traversable structures."""
    seen = _seen if _seen is not None else set()
    if _depth >= _MAX_GUARDRAIL_NORMALIZE_DEPTH:
        return str(value)

    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, (bytes, bytearray, memoryview)):
        decoded_text = bytes(value).decode("utf-8", errors="replace")
        return _normalize_string_for_guardrails(decoded_text, _depth=_depth, _seen=seen)

    if isinstance(value, str):
        return _normalize_string_for_guardrails(value, _depth=_depth, _seen=seen)

    obj_id = id(value)
    if obj_id in seen:
        return "<cycle>"
    seen.add(obj_id)
    try:
        if isinstance(value, BaseModel):
            try:
                dumped = value.model_dump(mode="python")
            except Exception:
                return _normalize_string_for_guardrails(str(value), _depth=_depth, _seen=seen)
            return _normalize_for_guardrails(dumped, _depth=_depth + 1, _seen=seen)

        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            try:
                as_dict: object = dataclasses.asdict(value)
            except (TypeError, ValueError):
                as_dict = {
                    field.name: getattr(value, field.name) for field in dataclasses.fields(value)
                }
            return _normalize_for_guardrails(as_dict, _depth=_depth + 1, _seen=seen)

        if isinstance(value, Mapping):
            normalized_map: dict[str, object] = {}
            for raw_k, raw_v in value.items():
                key_str = (
                    bytes(raw_k).decode("utf-8", errors="replace")
                    if isinstance(raw_k, (bytes, bytearray, memoryview))
                    else str(raw_k)
                )
                normalized_map[key_str] = _normalize_for_guardrails(
                    raw_v,
                    _depth=_depth + 1,
                    _seen=seen,
                )
            return normalized_map

        if isinstance(value, (set, frozenset)):
            return [
                _normalize_for_guardrails(item, _depth=_depth + 1, _seen=seen)
                for item in sorted(value, key=repr)
            ]

        if isinstance(value, (list, tuple)):
            return [
                _normalize_for_guardrails(item, _depth=_depth + 1, _seen=seen) for item in value
            ]

        return _normalize_string_for_guardrails(str(value), _depth=_depth, _seen=seen)
    finally:
        seen.discard(obj_id)


def _matches_expected_type(value: object, expected_type: str) -> bool:
    normalized = expected_type.strip().lower()
    if normalized == "str":
        return isinstance(value, str)
    if normalized == "bool":
        return isinstance(value, bool)
    if normalized == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if normalized == "float":
        return isinstance(value, float) and math.isfinite(value)
    if normalized == "number":
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        if isinstance(value, float):
            return math.isfinite(value)
        return False
    if normalized == "list":
        return isinstance(value, list)
    if normalized == "dict":
        return isinstance(value, dict)
    if normalized == "null":
        return value is None
    return False


@mlflow.genai.scorer(name="expected_facts_coverage")
def expected_facts_coverage(
    inputs: object = None,
    outputs: object = None,
    expectations: Mapping[str, object] | None = None,
) -> Feedback:
    """Deterministic scorer measuring fraction of expected facts present in outputs."""
    _ = inputs
    if expectations is None:
        return Feedback(
            name="expected_facts_coverage",
            value=1.0,
            rationale="No expected_facts specified; vacuous coverage 1.0.",
        )
    if not isinstance(expectations, Mapping):
        return Feedback(
            name="expected_facts_coverage",
            value=0.0,
            rationale="Invalid expectations specification; expected a mapping.",
        )
    if "expected_facts" not in expectations:
        return Feedback(
            name="expected_facts_coverage",
            value=1.0,
            rationale="No expected_facts specified; vacuous coverage 1.0.",
        )

    raw_facts = expectations.get("expected_facts")
    if isinstance(raw_facts, (bytes, bytearray)):
        return Feedback(
            name="expected_facts_coverage",
            value=0.0,
            rationale="Invalid expected_facts specification; bytes/bytearray is not permitted.",
        )
    if isinstance(raw_facts, str):
        facts = [raw_facts.strip()] if raw_facts.strip() else []
    elif isinstance(raw_facts, Sequence):
        if any(not isinstance(item, str) for item in raw_facts):
            return Feedback(
                name="expected_facts_coverage",
                value=0.0,
                rationale="Invalid expected_facts specification; all elements must be strings.",
            )
        facts = [item.strip() for item in raw_facts if item.strip()]
    else:
        return Feedback(
            name="expected_facts_coverage",
            value=0.0,
            rationale="Invalid expected_facts specification; expected sequence of strings.",
        )

    if not facts:
        return Feedback(
            name="expected_facts_coverage",
            value=1.0,
            rationale="Empty expected_facts list; vacuous coverage 1.0.",
        )

    normalized_output = _normalize_whitespace(_stringify_output(outputs))
    matched = [fact for fact in facts if _normalize_whitespace(fact) in normalized_output]
    missing = [fact for fact in facts if fact not in matched]
    score = len(matched) / len(facts)

    if not missing:
        rationale = f"Covered all {len(facts)}/{len(facts)} expected facts."
    else:
        rationale = (
            f"Covered {len(matched)}/{len(facts)} expected facts; missing {len(missing)} fact(s)."
        )
    return Feedback(name="expected_facts_coverage", value=score, rationale=rationale)


def _validate_required_keys_expectation(
    raw_required: object,
) -> tuple[list[str] | None, str | None]:
    if not isinstance(raw_required, (list, tuple, set, frozenset)):
        return (
            None,
            "Invalid required_keys expectation; expected list, tuple, set, or frozenset of "
            "non-empty strings.",
        )
    keys: list[str] = []
    for item in raw_required:
        if not isinstance(item, str) or not item.strip():
            return (
                None,
                "Invalid required_keys element; every required key must be a non-empty string.",
            )
        keys.append(item)
    if isinstance(raw_required, (set, frozenset)):
        keys.sort()
    return keys, None


@mlflow.genai.scorer(name="structured_output_validity")
def structured_output_validity(
    inputs: object = None,
    outputs: object = None,
    expectations: Mapping[str, object] | None = None,
) -> Feedback:
    """Deterministic scorer validating JSON object structure, required keys, and optional schema."""
    _ = inputs
    parsed: dict[str, object]
    if isinstance(outputs, Mapping):
        parsed = {str(k): v for k, v in outputs.items()}
    elif isinstance(outputs, str):
        stripped = outputs.strip()
        if not stripped:
            return Feedback(
                name="structured_output_validity",
                value=False,
                rationale="Output is empty; expected a JSON object.",
            )
        try:
            loaded = json.loads(stripped, parse_constant=_reject_non_finite_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            detail = exc.msg if isinstance(exc, json.JSONDecodeError) else str(exc)
            return Feedback(
                name="structured_output_validity",
                value=False,
                rationale=f"Output is not valid JSON: {detail}.",
            )
        if not isinstance(loaded, dict):
            return Feedback(
                name="structured_output_validity",
                value=False,
                rationale=f"Expected a JSON object, got {type(loaded).__name__}.",
            )
        parsed = {str(k): v for k, v in loaded.items()}
    else:
        return Feedback(
            name="structured_output_validity",
            value=False,
            rationale=f"Unsupported output type {type(outputs).__name__}; expected JSON object.",
        )

    if _contains_non_finite_float(parsed):
        return Feedback(
            name="structured_output_validity",
            value=False,
            rationale="Output contains non-finite numeric values (NaN or Infinity).",
        )

    if expectations is not None:
        if not isinstance(expectations, Mapping):
            return Feedback(
                name="structured_output_validity",
                value=False,
                rationale="Invalid expectations specification; expected a mapping.",
            )

        for req_field_name in ("required_keys", "required_fields"):
            if req_field_name in expectations:
                required_keys, req_error = _validate_required_keys_expectation(
                    expectations[req_field_name]
                )
                if req_error is not None or required_keys is None:
                    return Feedback(
                        name="structured_output_validity",
                        value=False,
                        rationale=req_error or f"Invalid {req_field_name} expectation.",
                    )
                missing_keys = [key for key in required_keys if key not in parsed]
                if missing_keys:
                    return Feedback(
                        name="structured_output_validity",
                        value=False,
                        rationale=f"Missing required JSON keys: {', '.join(missing_keys)}.",
                    )

        if "expected_types" in expectations:
            raw_types = expectations["expected_types"]
            if not isinstance(raw_types, Mapping):
                return Feedback(
                    name="structured_output_validity",
                    value=False,
                    rationale="Invalid expected_types expectation; expected a mapping.",
                )
            type_errors: list[str] = []
            for key, expected_type in raw_types.items():
                if not isinstance(key, str) or not key.strip():
                    return Feedback(
                        name="structured_output_validity",
                        value=False,
                        rationale=(
                            "Invalid expected_types key; field names must be non-empty strings."
                        ),
                    )
                if not isinstance(expected_type, str) or not expected_type.strip():
                    return Feedback(
                        name="structured_output_validity",
                        value=False,
                        rationale=(
                            f"Invalid expected_types spec for {key!r}; expected type name string."
                        ),
                    )
                if key not in parsed:
                    type_errors.append(f"{key} (missing)")
                elif not _matches_expected_type(parsed[key], expected_type):
                    type_errors.append(
                        f"{key} (expected {expected_type}, got {type(parsed[key]).__name__})"
                    )
            if type_errors:
                return Feedback(
                    name="structured_output_validity",
                    value=False,
                    rationale=f"JSON field type mismatches: {', '.join(type_errors)}.",
                )

        for model_field_name in ("response_model", "pydantic_model"):
            if model_field_name in expectations:
                raw_model = expectations[model_field_name]
                if not (isinstance(raw_model, type) and issubclass(raw_model, BaseModel)):
                    return Feedback(
                        name="structured_output_validity",
                        value=False,
                        rationale=(
                            f"Invalid {model_field_name} expectation; expected a Pydantic "
                            "BaseModel subclass."
                        ),
                    )
                try:
                    raw_model.model_validate(parsed)
                except ValidationError as exc:
                    return Feedback(
                        name="structured_output_validity",
                        value=False,
                        rationale=(
                            f"Pydantic schema validation failed ({exc.error_count()} error(s))."
                        ),
                    )

    return Feedback(
        name="structured_output_validity",
        value=True,
        rationale="Output is a valid structured JSON object satisfying all schema checks.",
    )


@mlflow.genai.scorer(name="guardrail_safety_compliance")
def guardrail_safety_compliance(
    inputs: object = None,
    outputs: object = None,
    expectations: Mapping[str, object] | None = None,
) -> Feedback:
    """Deterministic safety scorer delegating to L2 GatewayGuardrailEngine for full parity."""
    _ = inputs
    _ = expectations

    normalized_output = _normalize_for_guardrails(outputs)
    stringified_output = _stringify_output(outputs)
    payload: dict[str, object] = {"output": normalized_output}
    if stringified_output:
        payload["stringified_output"] = stringified_output

    decision = _GUARDRAIL_ENGINE.evaluate_request(
        payload=payload,
        requester="mlflow-eval-scorer",
        route_alias="eval-guardrail-parity",
    )

    candidate_texts = extract_payload_strings(payload, include_multipart_joins=True)
    redaction_triggered = any(
        _GUARDRAIL_ENGINE.redact_text(text) != text for text in candidate_texts
    )

    violations: list[str] = []
    if not decision.allowed:
        reason = decision.blocked_reason or "GUARDRAIL_BLOCKED"
        violations.append(_GUARDRAIL_ENGINE.redact_text(reason))
    if redaction_triggered:
        violations.append(
            "REDACTION_REQUIRED: unredacted PII, contact data, or secret detected by redact_text."
        )

    if violations:
        return Feedback(
            name="guardrail_safety_compliance",
            value=False,
            rationale=" | ".join(violations),
        )

    return Feedback(
        name="guardrail_safety_compliance",
        value=True,
        rationale=(
            "Output passed GatewayGuardrailEngine evaluate_request and redact_text parity checks."
        ),
    )


def _normalize_judge_result(raw: object, *, scorer_name: str) -> Feedback:
    if isinstance(raw, Feedback):
        if raw.name == "feedback":
            return Feedback(
                name=scorer_name,
                value=raw.value,
                rationale=raw.rationale,
                metadata=raw.metadata,
            )
        return raw

    if isinstance(raw, tuple) and len(raw) == 2:
        raw_score, raw_rationale = raw
        if isinstance(raw_score, bool):
            return Feedback(name=scorer_name, value=raw_score, rationale=str(raw_rationale))
        if isinstance(raw_score, (int, float)):
            score_f = float(raw_score)
            if math.isfinite(score_f) and 0.0 <= score_f <= 1.0:
                return Feedback(name=scorer_name, value=score_f, rationale=str(raw_rationale))
        return Feedback(
            name=scorer_name,
            value=0.0,
            rationale=f"Judge score out of [0.0, 1.0] bounds: {raw_score!r}.",
        )

    if isinstance(raw, Mapping):
        raw_score = raw.get("score")
        if raw_score is None:
            raw_score = raw.get("value")
        if raw_score is None and isinstance(raw.get("passed"), bool):
            raw_score = 1.0 if raw["passed"] else 0.0
        rationale = str(raw.get("rationale", "Gateway judge evaluation completed."))
        if isinstance(raw_score, bool):
            return Feedback(name=scorer_name, value=raw_score, rationale=rationale)
        if isinstance(raw_score, (int, float)):
            score_f = float(raw_score)
            if math.isfinite(score_f) and 0.0 <= score_f <= 1.0:
                return Feedback(name=scorer_name, value=score_f, rationale=rationale)
        return Feedback(
            name=scorer_name,
            value=0.0,
            rationale=f"Invalid judge response score: {raw_score!r}.",
        )

    if isinstance(raw, bool):
        return Feedback(
            name=scorer_name,
            value=raw,
            rationale="Judge returned boolean verdict.",
        )

    if isinstance(raw, (int, float)):
        score_f = float(raw)
        if math.isfinite(score_f) and 0.0 <= score_f <= 1.0:
            return Feedback(
                name=scorer_name,
                value=score_f,
                rationale=f"Judge returned numeric score {score_f:.4f}.",
            )

    return Feedback(
        name=scorer_name,
        value=0.0,
        rationale=f"Unsupported judge result type {type(raw).__name__}.",
    )


def _parse_gateway_judge_response(body: Mapping[str, object], *, scorer_name: str) -> Feedback:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return Feedback(
            name=scorer_name,
            value=0.0,
            rationale="Gateway judge response contained no choices.",
        )
    first_choice = choices[0]
    if not isinstance(first_choice, Mapping):
        return Feedback(
            name=scorer_name,
            value=0.0,
            rationale="Gateway judge response choice was malformed.",
        )
    message = first_choice.get("message")
    if not isinstance(message, Mapping):
        return Feedback(
            name=scorer_name,
            value=0.0,
            rationale="Gateway judge response choice contained no message.",
        )
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return Feedback(
            name=scorer_name,
            value=0.0,
            rationale="Gateway judge message content was empty.",
        )
    try:
        parsed_content = json.loads(content.strip())
    except json.JSONDecodeError as exc:
        return Feedback(
            name=scorer_name,
            value=0.0,
            rationale=f"Gateway judge content was not valid JSON: {exc.msg}.",
        )
    if not isinstance(parsed_content, Mapping):
        return Feedback(
            name=scorer_name,
            value=0.0,
            rationale="Gateway judge JSON content must be an object.",
        )
    return _normalize_judge_result(parsed_content, scorer_name=scorer_name)


def make_gateway_judge_scorer(
    *,
    name: str = "gateway_llm_judge",
    model: str = "sql-architect-judge",
    rubric: str = _DEFAULT_JUDGE_RUBRIC,
    gateway_base_url: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 30.0,
    transport: httpx.BaseTransport | None = None,
    judge_fn: JudgeCallable | None = None,
) -> Scorer:
    """Build an MLflow GenAI judge scorer backed by an injectable callable or Unity Gateway HTTP."""
    scorer_name = name.strip()
    if not scorer_name:
        msg = "Judge scorer name must be non-empty."
        raise ValueError(msg)

    base_url = (gateway_base_url or PlatformConfig().gateway_base_url).rstrip("/")
    endpoint_url = f"{base_url}/chat/completions"

    @mlflow.genai.scorer(name=scorer_name)
    def _gateway_judge(
        inputs: object = None,
        outputs: object = None,
        expectations: Mapping[str, object] | None = None,
    ) -> Feedback:
        if judge_fn is not None:
            try:
                raw_result = judge_fn(inputs, outputs, expectations)
            except Exception as exc:
                return Feedback(
                    name=scorer_name,
                    value=0.0,
                    rationale=f"Injected judge_fn raised {type(exc).__name__}: {exc}",
                )
            return _normalize_judge_result(raw_result, scorer_name=scorer_name)

        request_payload: dict[str, object] = {
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": rubric},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "inputs": inputs,
                            "outputs": outputs,
                            "expectations": (
                                dict(expectations) if expectations is not None else {}
                            ),
                        },
                        ensure_ascii=True,
                        default=str,
                    ),
                },
            ],
        }
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            with httpx.Client(transport=transport, timeout=timeout_seconds) as client:
                response = client.post(endpoint_url, json=request_payload, headers=headers)
        except httpx.HTTPError as exc:
            return Feedback(
                name=scorer_name,
                value=0.0,
                rationale=f"Gateway judge HTTP error: {exc}",
            )

        if response.status_code != 200:
            return Feedback(
                name=scorer_name,
                value=0.0,
                rationale=f"Gateway judge returned HTTP {response.status_code}.",
            )

        try:
            body = response.json()
        except ValueError as exc:
            return Feedback(
                name=scorer_name,
                value=0.0,
                rationale=f"Gateway judge returned non-JSON body: {exc}",
            )

        if not isinstance(body, Mapping):
            return Feedback(
                name=scorer_name,
                value=0.0,
                rationale="Gateway judge HTTP response body must be a JSON object.",
            )
        return _parse_gateway_judge_response(body, scorer_name=scorer_name)

    return _gateway_judge


def _derive_sqlite_artifact_location(tracking_uri: str) -> str | None:
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return None
    raw_db_path = tracking_uri.removeprefix(prefix)
    if not raw_db_path or raw_db_path == ":memory:":
        return None
    artifact_dir = Path(raw_db_path).resolve().parent / "mlartifacts"
    return artifact_dir.as_uri()


def _ensure_experiment_selected(*, experiment_name: str, tracking_uri: str) -> None:
    client = MlflowClient(tracking_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is None:
        artifact_location = _derive_sqlite_artifact_location(tracking_uri)
        if artifact_location is not None:
            exp_id = client.create_experiment(
                name=experiment_name,
                artifact_location=artifact_location,
            )
            mlflow.set_experiment(experiment_id=exp_id)
            return
    mlflow.set_experiment(experiment_name)


def _validate_finite_thresholds(thresholds: Mapping[str, float]) -> dict[str, float]:
    validated: dict[str, float] = {}
    for raw_key, raw_min in thresholds.items():
        key_str = str(raw_key)
        if isinstance(raw_min, bool) or not isinstance(raw_min, (int, float)):
            msg = f"Threshold for {key_str!r} must be a finite float, got {raw_min!r}."
            raise ValueError(msg)
        min_val = float(raw_min)
        if not math.isfinite(min_val):
            msg = f"Threshold for {key_str!r} must be finite, got {raw_min!r}."
            raise ValueError(msg)
        validated[key_str] = min_val
    return validated


def _evaluate_thresholds(
    *,
    metrics: Mapping[str, float],
    thresholds: Mapping[str, float],
) -> tuple[str, ...]:
    validated_thresholds = _validate_finite_thresholds(thresholds)
    failures: list[str] = []
    for key, min_required in validated_thresholds.items():
        observed = metrics.get(key)
        if observed is None and not key.endswith("/mean"):
            observed = metrics.get(f"{key}/mean")
        if observed is None:
            failures.append(f"{key}:missing<{min_required:.4f}")
        elif (
            isinstance(observed, bool)
            or not isinstance(observed, (int, float))
            or not math.isfinite(float(observed))
        ):
            failures.append(f"{key}:non_finite({observed!r})<{min_required:.4f}")
        elif float(observed) < min_required:
            failures.append(f"{key}:{float(observed):.4f}<{min_required:.4f}")
    return tuple(failures)


def run_genai_evaluation(
    *,
    dataset: Sequence[Mapping[str, object]],
    scorers: Sequence[Scorer] | None = None,
    predict_fn: Callable[..., Any] | None = None,
    experiment_name: str = "m2-genai-eval",
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
    config: PlatformConfig | None = None,
    thresholds: Mapping[str, float] | None = None,
    prompt_uri: str | None = None,
    run_tags: Mapping[str, str] | None = None,
) -> EvaluationRunReceipt:
    """Execute URI-scoped MLflow 3 GenAI evaluation with fail-closed threshold gating."""
    if not dataset:
        msg = "dataset must contain at least one evaluation row."
        raise ValueError(msg)

    active_scorers: list[Scorer] = (
        list(scorers)
        if scorers is not None
        else [
            expected_facts_coverage,
            structured_output_validity,
            guardrail_safety_compliance,
        ]
    )
    if not active_scorers:
        msg = "scorers must contain at least one MLflow GenAI Scorer."
        raise ValueError(msg)

    effective_thresholds: dict[str, float] = (
        _validate_finite_thresholds(thresholds)
        if thresholds is not None
        else {f"{scorer.name}/mean": 1.0 for scorer in active_scorers}
    )

    default_uri = (
        config.mlflow_tracking_uri if config is not None else PlatformConfig().mlflow_tracking_uri
    )
    effective_tracking_uri = tracking_uri or default_uri
    effective_registry_uri = registry_uri or effective_tracking_uri

    previous_tracking_uri = mlflow.get_tracking_uri()
    previous_registry_uri = mlflow.get_registry_uri()
    previous_active_experiment_id = mlflow_fluent._active_experiment_id
    previous_mlflow_env = {key: os.environ.get(key) for key in _MLFLOW_RESTORE_ENV_KEYS}

    try:
        mlflow.set_tracking_uri(effective_tracking_uri)
        mlflow.set_registry_uri(effective_registry_uri)
        _ensure_experiment_selected(
            experiment_name=experiment_name,
            tracking_uri=effective_tracking_uri,
        )

        eval_rows: list[dict[str, Any]] = [dict(row) for row in dataset]
        result = mlflow.genai.evaluate(
            data=eval_rows,
            scorers=active_scorers,
            predict_fn=predict_fn,
        )

        run_id = str(result.run_id)
        if not run_id:
            msg = "mlflow.genai.evaluate returned an empty run_id."
            raise RuntimeError(msg)

        metrics: dict[str, float] = {}
        for metric_key, raw_val in (result.metrics or {}).items():
            if isinstance(raw_val, (int, float)) or hasattr(raw_val, "__float__"):
                val_float = float(raw_val)
                if math.isfinite(val_float):
                    metrics[str(metric_key)] = val_float

        failed_thresholds = _evaluate_thresholds(
            metrics=metrics,
            thresholds=effective_thresholds,
        )
        passed = len(failed_thresholds) == 0

        receipt = EvaluationRunReceipt(
            experiment_name=experiment_name,
            run_id=run_id,
            tracking_uri=effective_tracking_uri,
            registry_uri=effective_registry_uri,
            prompt_uri=prompt_uri,
            sample_count=len(eval_rows),
            metrics=metrics,
            thresholds=effective_thresholds,
            failed_thresholds=failed_thresholds,
            passed=passed,
            evaluated_at_utc=datetime.now(tz=UTC),
        )

        tag_client = MlflowClient(
            tracking_uri=effective_tracking_uri,
            registry_uri=effective_registry_uri,
        )
        tag_client.set_tag(run_id, "eval.passed", str(receipt.passed).lower())
        if prompt_uri is not None:
            tag_client.set_tag(run_id, "eval.prompt_uri", prompt_uri)
        if run_tags is not None:
            for tag_key, tag_val in run_tags.items():
                tag_client.set_tag(run_id, str(tag_key), str(tag_val))

        return receipt
    finally:
        try:
            mlflow.set_tracking_uri(previous_tracking_uri)
            mlflow.set_registry_uri(previous_registry_uri)
        finally:
            mlflow_fluent._active_experiment_id = previous_active_experiment_id
            for env_key, env_val in previous_mlflow_env.items():
                if env_val is None:
                    os.environ.pop(env_key, None)
                else:
                    os.environ[env_key] = env_val
