"""Deterministic token-bucket QPM + sliding-window TPM rate limiter (RateLimiterProtocol)."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from src.contracts.enums import RateLimitKind
from src.contracts.rate_limit import RateLimitDecision
from src.contracts.routing import ModelRoutePolicy
from src.gateway.route_registry import RouteNotFoundError, RouteRegistry

_MIN_RETRY_AFTER_SEC = 1e-3
_FLOAT_EPSILON = 1e-12


@dataclass
class _TpmEntry:
    """Mutable sliding-window TPM entry supporting concurrency-safe reconciliation."""

    timestamp: float
    tokens: int
    reconciled: bool = False


@dataclass
class _QuotaState:
    """Mutable per-(requester, route_alias) QPM token bucket + TPM sliding window."""

    qpm_tokens: float
    last_refill: float
    tpm_entries: deque[_TpmEntry] = field(default_factory=deque)


class TokenBucketSlidingWindowRateLimiter:
    """Thread-safe atomic QPM token-bucket + TPM sliding-window limiter.

    Conforms to frozen L0 ``RateLimiterProtocol`` with constructor-injected monotonic clock
    for deterministic offline tests.
    """

    def __init__(
        self,
        policies: Mapping[str, ModelRoutePolicy] | RouteRegistry,
        *,
        clock: Callable[[], float] = time.monotonic,
        window_seconds: float = 60.0,
    ) -> None:
        if not math.isfinite(window_seconds) or window_seconds <= 0.0:
            msg = f"window_seconds must be finite and > 0.0; got {window_seconds!r}."
            raise ValueError(msg)

        if isinstance(policies, RouteRegistry):
            self._policies: dict[str, ModelRoutePolicy] = {
                policy.route_alias: policy for policy in policies.list_all_routes()
            }
        else:
            self._policies = dict(policies)

        self._clock = clock
        self._window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._states: dict[tuple[str, str], _QuotaState] = {}

    def _get_policy(self, route_alias: str) -> ModelRoutePolicy:
        policy = self._policies.get(route_alias)
        if policy is None:
            raise RouteNotFoundError(route_alias)
        return policy

    def _get_or_init_state(
        self,
        key: tuple[str, str],
        policy: ModelRoutePolicy,
        now: float,
    ) -> _QuotaState:
        state = self._states.get(key)
        if state is None:
            state = _QuotaState(qpm_tokens=float(policy.qpm_limit), last_refill=now)
            self._states[key] = state
        return state

    def _refill_and_prune(
        self,
        state: _QuotaState,
        policy: ModelRoutePolicy,
        now: float,
    ) -> None:
        elapsed = max(0.0, now - state.last_refill)
        refill_rate = float(policy.qpm_limit) / self._window_seconds
        state.qpm_tokens = min(float(policy.qpm_limit), state.qpm_tokens + elapsed * refill_rate)
        state.last_refill = now

        cutoff = now - self._window_seconds
        while state.tpm_entries and state.tpm_entries[0].timestamp <= cutoff:
            state.tpm_entries.popleft()

    def _compute_tpm_retry_after(
        self,
        state: _QuotaState,
        *,
        used_tpm: int,
        estimated_tokens: int,
        tpm_limit: int,
        now: float,
    ) -> float:
        if estimated_tokens > tpm_limit:
            return self._window_seconds

        freed = 0
        for entry in state.tpm_entries:
            freed += entry.tokens
            if used_tpm - freed + estimated_tokens <= tpm_limit:
                return max((entry.timestamp + self._window_seconds) - now, _MIN_RETRY_AFTER_SEC)

        return self._window_seconds

    def check_and_consume(
        self,
        *,
        requester: str,
        route_alias: str,
        estimated_tokens: int,
    ) -> RateLimitDecision:
        """Atomically evaluate QPM & TPM limits and consume only if both pass."""
        if not requester or not requester.strip():
            msg = "requester must be a non-empty string."
            raise ValueError(msg)
        if estimated_tokens < 0:
            msg = f"estimated_tokens must be >= 0; got {estimated_tokens}."
            raise ValueError(msg)

        policy = self._get_policy(route_alias)
        key = (requester, route_alias)

        with self._lock:
            now = float(self._clock())
            state = self._get_or_init_state(key, policy, now)
            self._refill_and_prune(state, policy, now)

            used_tpm = sum(entry.tokens for entry in state.tpm_entries)
            remaining_qpm_before = max(0, math.floor(state.qpm_tokens + _FLOAT_EPSILON))
            remaining_tpm_before = max(0, policy.tpm_limit - used_tpm)

            qpm_ok = state.qpm_tokens + _FLOAT_EPSILON >= 1.0
            tpm_ok = used_tpm + estimated_tokens <= policy.tpm_limit

            if not qpm_ok:
                refill_rate = float(policy.qpm_limit) / self._window_seconds
                retry_after = max((1.0 - state.qpm_tokens) / refill_rate, _MIN_RETRY_AFTER_SEC)
                return RateLimitDecision(
                    allowed=False,
                    requester=requester,
                    route_alias=route_alias,
                    limit_kind=RateLimitKind.QPM,
                    remaining_qpm=remaining_qpm_before,
                    remaining_tpm=remaining_tpm_before,
                    retry_after_sec=retry_after,
                    blocked_reason=(
                        f"QPM limit ({policy.qpm_limit}/min) exceeded for route '{route_alias}'."
                    ),
                )

            if not tpm_ok:
                retry_after = self._compute_tpm_retry_after(
                    state,
                    used_tpm=used_tpm,
                    estimated_tokens=estimated_tokens,
                    tpm_limit=policy.tpm_limit,
                    now=now,
                )
                return RateLimitDecision(
                    allowed=False,
                    requester=requester,
                    route_alias=route_alias,
                    limit_kind=RateLimitKind.TPM,
                    remaining_qpm=remaining_qpm_before,
                    remaining_tpm=remaining_tpm_before,
                    retry_after_sec=retry_after,
                    blocked_reason=(
                        f"TPM limit ({policy.tpm_limit}/min) exceeded for route '{route_alias}'."
                    ),
                )

            # Both QPM and TPM passed: consume atomically.
            state.qpm_tokens = max(0.0, state.qpm_tokens - 1.0)
            state.tpm_entries.append(_TpmEntry(timestamp=now, tokens=estimated_tokens))
            remaining_qpm_after = max(0, math.floor(state.qpm_tokens + _FLOAT_EPSILON))
            remaining_tpm_after = max(0, policy.tpm_limit - (used_tpm + estimated_tokens))

            return RateLimitDecision(
                allowed=True,
                requester=requester,
                route_alias=route_alias,
                limit_kind=RateLimitKind.NONE,
                remaining_qpm=remaining_qpm_after,
                remaining_tpm=remaining_tpm_after,
                retry_after_sec=0.0,
                blocked_reason=None,
            )

    def reconcile_tokens(
        self,
        *,
        requester: str,
        route_alias: str,
        estimated_tokens: int,
        actual_tokens: int,
        started_at: float | None = None,
    ) -> None:
        """Adjust the oldest unreconciled matching sliding-window entry to actual token usage."""
        policy = self._policies.get(route_alias)
        if policy is None:
            return

        adjusted_actual = max(0, actual_tokens)
        key = (requester, route_alias)

        with self._lock:
            state = self._states.get(key)
            if state is None:
                return
            now = float(self._clock())
            self._refill_and_prune(state, policy, now)
            cutoff = now - self._window_seconds
            if started_at is not None and started_at <= cutoff:
                return
            for entry in state.tpm_entries:
                if entry.reconciled:
                    continue
                if started_at is not None and entry.timestamp < started_at - 1e-6:
                    continue
                if entry.tokens == estimated_tokens:
                    entry.tokens = adjusted_actual
                    entry.reconciled = True
                    return

    def peek_remaining(self, *, requester: str, route_alias: str) -> tuple[int, int]:
        """Return current (remaining_qpm, remaining_tpm) without consuming quota."""
        policy = self._policies.get(route_alias)
        if policy is None:
            return (0, 0)

        key = (requester, route_alias)
        with self._lock:
            now = float(self._clock())
            state = self._states.get(key)
            if state is None:
                return (policy.qpm_limit, policy.tpm_limit)
            self._refill_and_prune(state, policy, now)
            used_tpm = sum(entry.tokens for entry in state.tpm_entries)
            remaining_qpm = max(0, math.floor(state.qpm_tokens + _FLOAT_EPSILON))
            remaining_tpm = max(0, policy.tpm_limit - used_tpm)
            return (remaining_qpm, remaining_tpm)
