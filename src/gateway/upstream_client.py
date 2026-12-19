"""Read-only async HTTP client for upstream OpenAI-compatible rapid-mlx serving."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import httpx


class UpstreamConnectionError(RuntimeError):
    """Raised when the upstream inference endpoint cannot be reached."""


class UpstreamTimeoutError(TimeoutError):
    """Raised when the upstream inference endpoint times out."""


class UpstreamHttpError(RuntimeError):
    """Raised when the upstream inference endpoint returns a non-2xx HTTP status."""

    def __init__(self, status_code: int, body_text: str) -> None:
        self.status_code = status_code
        self.body_text = body_text
        super().__init__(f"Upstream returned HTTP {status_code}: {body_text[:200]}")


@dataclass(frozen=True)
class UpstreamCompletionResult:
    """Typed non-streaming completion response with strict integer latency metrics."""

    payload: dict[str, object]
    status_code: int
    ttfb_ms: int
    latency_ms: int


@dataclass(frozen=True)
class UpstreamStreamEvent:
    """Single parsed Server-Sent Event frame from upstream chat completions streaming."""

    raw_line: str
    parsed_chunk: dict[str, object] | None
    is_done: bool


@runtime_checkable
class UpstreamClientProtocol(Protocol):
    """Read-only upstream inference client contract supporting DI and MockTransport."""

    async def chat_completions(
        self,
        payload: Mapping[str, object],
        *,
        request_id: str,
    ) -> UpstreamCompletionResult: ...

    def stream_chat_completions(
        self,
        payload: Mapping[str, object],
        *,
        request_id: str,
    ) -> AsyncIterator[UpstreamStreamEvent]: ...

    async def probe_reachable(self, *, timeout_sec: float = 0.5) -> bool: ...

    async def aclose(self) -> None: ...


class RapidMlxUpstreamClient:
    """Read-only async client targeting 127.0.0.1:18091/v1 (never manages process lifecycle)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:18091/v1",
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = float(timeout_sec)
        self._clock = clock
        self._client = http_client
        self._owns_client = http_client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout_sec),
            )
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient if owned by this instance."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def probe_reachable(self, *, timeout_sec: float = 0.5) -> bool:
        """Non-blocking short-timeout GET /models probe returning False on connect/timeout."""
        client = self._get_client()
        url = f"{self._base_url}/models"
        try:
            response = await client.get(url, timeout=httpx.Timeout(timeout_sec))
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError, OSError):
            return False
        return response.status_code == 200

    async def chat_completions(
        self,
        payload: Mapping[str, object],
        *,
        request_id: str,
    ) -> UpstreamCompletionResult:
        """Execute a non-streaming POST /chat/completions request with TTFB and latency tracking."""
        client = self._get_client()
        url = f"{self._base_url}/chat/completions"
        headers = {"X-Request-Id": request_id}
        start = float(self._clock())

        try:
            async with client.stream(
                "POST",
                url,
                json=dict(payload),
                headers=headers,
                timeout=httpx.Timeout(self._timeout_sec),
            ) as response:
                first_byte_ts = float(self._clock())
                raw_bytes = await response.aread()
                end_ts = float(self._clock())
        except httpx.TimeoutException as exc:
            msg = f"Upstream chat_completions timed out ({url}): {exc}"
            raise UpstreamTimeoutError(msg) from exc
        except (httpx.ConnectError, httpx.NetworkError, httpx.HTTPError, OSError) as exc:
            msg = f"Upstream chat_completions unreachable ({url}): {exc}"
            raise UpstreamConnectionError(msg) from exc

        if response.status_code < 200 or response.status_code >= 300:
            raise UpstreamHttpError(
                response.status_code,
                raw_bytes.decode("utf-8", errors="replace"),
            )

        ttfb_ms = int(max(0, round((first_byte_ts - start) * 1000.0)))
        latency_ms = int(max(ttfb_ms, round((end_ts - start) * 1000.0)))

        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UpstreamHttpError(502, f"Invalid JSON from upstream: {exc}") from exc

        if not isinstance(decoded, dict):
            raise UpstreamHttpError(502, "Upstream response JSON must be an object.")

        return UpstreamCompletionResult(
            payload=decoded,
            status_code=response.status_code,
            ttfb_ms=ttfb_ms,
            latency_ms=latency_ms,
        )

    async def stream_chat_completions(
        self,
        payload: Mapping[str, object],
        *,
        request_id: str,
    ) -> AsyncIterator[UpstreamStreamEvent]:
        """Stream SSE frames from POST /chat/completions."""
        client = self._get_client()
        url = f"{self._base_url}/chat/completions"
        headers = {"X-Request-Id": request_id, "Accept": "text/event-stream"}

        try:
            async with client.stream(
                "POST",
                url,
                json=dict(payload),
                headers=headers,
                timeout=httpx.Timeout(self._timeout_sec),
            ) as response:
                if response.status_code < 200 or response.status_code >= 300:
                    err_bytes = await response.aread()
                    raise UpstreamHttpError(
                        response.status_code,
                        err_bytes.decode("utf-8", errors="replace"),
                    )

                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith(":"):
                        continue
                    if not stripped.startswith("data:"):
                        continue
                    data_str = stripped[5:].strip()
                    if data_str == "[DONE]":
                        yield UpstreamStreamEvent(
                            raw_line="data: [DONE]\n\n",
                            parsed_chunk=None,
                            is_done=True,
                        )
                        return
                    try:
                        parsed = json.loads(data_str)
                    except json.JSONDecodeError:
                        yield UpstreamStreamEvent(
                            raw_line=f"data: {data_str}\n\n",
                            parsed_chunk=None,
                            is_done=False,
                        )
                        continue
                    chunk_dict = parsed if isinstance(parsed, dict) else None
                    yield UpstreamStreamEvent(
                        raw_line=f"data: {data_str}\n\n",
                        parsed_chunk=chunk_dict,
                        is_done=False,
                    )
        except UpstreamHttpError:
            raise
        except httpx.TimeoutException as exc:
            msg = f"Upstream streaming chat_completions timed out ({url}): {exc}"
            raise UpstreamTimeoutError(msg) from exc
        except (httpx.ConnectError, httpx.NetworkError, httpx.HTTPError, OSError) as exc:
            msg = f"Upstream streaming chat_completions unreachable ({url}): {exc}"
            raise UpstreamConnectionError(msg) from exc
