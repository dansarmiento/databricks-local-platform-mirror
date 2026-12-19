"""Zerobus-compatible ACID Delta Lake inference log sink (L1 storage layer)."""

from __future__ import annotations

import json
import os
import sys
import threading
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import unquote

import pyarrow as pa
import pyarrow.parquet as pq
from deltalake import DeltaTable, write_deltalake

from src.contracts.inference_log import GatewayInferenceRecord

DEFAULT_MAX_BUFFERED_RECORDS: int = 10_000

GATEWAY_INFERENCE_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("request_id", pa.string(), nullable=False),
        pa.field("invocation_id", pa.string(), nullable=False),
        pa.field(
            "request_tags",
            pa.map_(
                pa.field("key", pa.string(), nullable=False),
                pa.field("value", pa.string(), nullable=True),
            ),
            nullable=False,
        ),
        pa.field("event_time", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("status_code", pa.int32(), nullable=False),
        pa.field("sampling_fraction", pa.float64(), nullable=False),
        pa.field("latency_ms", pa.int64(), nullable=False),
        pa.field("time_to_first_byte_ms", pa.int64(), nullable=False),
        pa.field("request", pa.string(), nullable=False),
        pa.field("response", pa.string(), nullable=False),
        pa.field("destination_type", pa.string(), nullable=False),
        pa.field("destination_name", pa.string(), nullable=False),
        pa.field("destination_model", pa.string(), nullable=False),
        pa.field(
            "logging_error_codes",
            pa.list_(pa.field("element", pa.string(), nullable=True)),
            nullable=False,
        ),
        pa.field("requester", pa.string(), nullable=False),
        pa.field("prompt_tokens", pa.int64(), nullable=False),
        pa.field("completion_tokens", pa.int64(), nullable=False),
        pa.field("total_tokens", pa.int64(), nullable=False),
        pa.field("schema_version", pa.string(), nullable=False),
    ]
)


def records_to_arrow_table(records: Sequence[GatewayInferenceRecord]) -> pa.Table:
    """Convert validated C3 GatewayInferenceRecord rows into a schema-enforced PyArrow Table."""
    rows: list[dict[str, object]] = []
    for record in records:
        if not isinstance(record, GatewayInferenceRecord):
            msg = f"Expected GatewayInferenceRecord, got {type(record).__name__}."
            raise TypeError(msg)
        rows.append(
            {
                "request_id": record.request_id,
                "invocation_id": record.invocation_id,
                "request_tags": dict(record.request_tags),
                "event_time": record.event_time,
                "status_code": record.status_code,
                "sampling_fraction": record.sampling_fraction,
                "latency_ms": record.latency_ms,
                "time_to_first_byte_ms": record.time_to_first_byte_ms,
                "request": record.request,
                "response": record.response,
                "destination_type": record.destination_type.value,
                "destination_name": record.destination_name,
                "destination_model": record.destination_model,
                "logging_error_codes": list(record.logging_error_codes),
                "requester": record.requester,
                "prompt_tokens": record.prompt_tokens,
                "completion_tokens": record.completion_tokens,
                "total_tokens": record.total_tokens,
                "schema_version": record.schema_version,
            }
        )
    return pa.Table.from_pylist(rows, schema=GATEWAY_INFERENCE_ARROW_SCHEMA)


def _normalize_arrow_row(raw_row: dict[str, object]) -> dict[str, object]:
    """Normalize Arrow deserialized types (MAP list-of-tuples -> dict) for C3 validation."""
    row = dict(raw_row)
    raw_tags = row.get("request_tags")
    if isinstance(raw_tags, dict):
        row["request_tags"] = {str(k): str(v) for k, v in raw_tags.items() if v is not None}
    elif isinstance(raw_tags, list):
        normalized_tags: dict[str, str] = {}
        for item in raw_tags:
            if isinstance(item, (tuple, list)) and len(item) == 2 and item[1] is not None:
                normalized_tags[str(item[0])] = str(item[1])
        row["request_tags"] = normalized_tags
    else:
        row["request_tags"] = {}

    raw_codes = row.get("logging_error_codes")
    if isinstance(raw_codes, list):
        row["logging_error_codes"] = [str(code) for code in raw_codes if code is not None]
    else:
        row["logging_error_codes"] = []

    return row


class DeltaInferenceSink:
    """Thread-safe buffered ACID Delta Lake sink implementing InferenceLogSinkProtocol."""

    def __init__(
        self,
        table_dir: str | Path,
        *,
        auto_flush: bool = False,
        max_buffered_records: int = DEFAULT_MAX_BUFFERED_RECORDS,
    ) -> None:
        if max_buffered_records < 1:
            msg = f"max_buffered_records must be >= 1; got {max_buffered_records}."
            raise ValueError(msg)
        self._table_dir = Path(table_dir)
        self._auto_flush = auto_flush
        self._max_buffered_records = int(max_buffered_records)
        self._lock = threading.Lock()
        self._buffer: deque[GatewayInferenceRecord] = deque()
        self._last_flush_ok = True
        self._dropped_records = 0

    @property
    def table_dir(self) -> Path:
        """Return the configured Delta table directory path."""
        return self._table_dir

    @property
    def max_buffered_records(self) -> int:
        """Return the maximum number of uncommitted records retained in memory."""
        return self._max_buffered_records

    @property
    def dropped_count(self) -> int:
        """Return cumulative number of oldest buffered records dropped due to overflow."""
        with self._lock:
            return self._dropped_records

    def append(self, records: Sequence[GatewayInferenceRecord]) -> int:
        """Validate and buffer C3 inference records; flush immediately if auto_flush=True."""
        if not records:
            return 0

        validated: list[GatewayInferenceRecord] = []
        for record in records:
            if not isinstance(record, GatewayInferenceRecord):
                msg = f"Expected GatewayInferenceRecord, got {type(record).__name__}."
                raise TypeError(msg)
            validated.append(record)

        dropped_now = 0
        total_dropped = 0
        with self._lock:
            self._buffer.extend(validated)
            overflow = len(self._buffer) - self._max_buffered_records
            if overflow > 0:
                for _ in range(overflow):
                    self._buffer.popleft()
                self._dropped_records += overflow
                dropped_now = overflow
                total_dropped = self._dropped_records
            if dropped_now > 0:
                sys.stderr.write(
                    f"[delta-inference-sink] WARNING: buffer exceeded max_buffered_records="
                    f"{self._max_buffered_records}; dropped {dropped_now} oldest record(s) "
                    f"(total_dropped={total_dropped}).\n"
                )
                sys.stderr.flush()
            if self._auto_flush:
                self._flush_locked()
        return len(validated)

    def flush(self) -> None:
        """Atomically commit buffered C3 records to the local Delta table (no-op when empty)."""
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buffer:
            return

        batch = tuple(self._buffer)
        try:
            self._table_dir.mkdir(parents=True, exist_ok=True)
            arrow_table = records_to_arrow_table(batch)
            write_deltalake(self._table_dir, arrow_table, mode="append")
        except Exception:
            self._last_flush_ok = False
            raise

        self._buffer.clear()
        self._last_flush_ok = True

    def is_healthy(self) -> bool:
        """Non-mutating health check verifying last commit status and target writability."""
        with self._lock:
            if not self._last_flush_ok:
                return False

        if self._table_dir.exists():
            if not self._table_dir.is_dir():
                return False
            if not os.access(self._table_dir, os.W_OK | os.X_OK):
                return False
            has_entries = any(self._table_dir.iterdir())
            return not (has_entries and not DeltaTable.is_deltatable(str(self._table_dir)))

        probe_dir = self._table_dir.resolve(strict=False)
        for ancestor in probe_dir.parents:
            if ancestor.exists():
                return ancestor.is_dir() and os.access(ancestor, os.W_OK | os.X_OK)
        return False

    def pending_count(self) -> int:
        """Return the count of buffered uncommitted records."""
        with self._lock:
            return len(self._buffer)

    def table_version(self) -> int | None:
        """Return the current Delta transaction log version, or None if not yet initialized."""
        if not self._table_dir.exists() or not DeltaTable.is_deltatable(str(self._table_dir)):
            return None
        return int(DeltaTable(str(self._table_dir)).version())

    def _ordered_active_parquet_paths(self, delta_table: DeltaTable) -> list[Path]:
        """Return active Parquet data files in deterministic Delta commit insertion order."""
        current_version = int(delta_table.version())
        commit_order: dict[str, tuple[int, int]] = {}
        log_dir = self._table_dir / "_delta_log"
        if log_dir.is_dir():
            versioned_logs: list[tuple[int, Path]] = []
            for entry in log_dir.iterdir():
                if entry.suffix == ".json" and entry.stem.isdigit():
                    ver = int(entry.stem)
                    if ver <= current_version:
                        versioned_logs.append((ver, entry))
            versioned_logs.sort(key=lambda item: item[0])
            for ver, log_path in versioned_logs:
                for line_idx, raw_line in enumerate(
                    log_path.read_text(encoding="utf-8").splitlines()
                ):
                    if not raw_line.strip():
                        continue
                    try:
                        action = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    add_action = action.get("add") if isinstance(action, dict) else None
                    if isinstance(add_action, dict):
                        raw_rel = add_action.get("path")
                        if isinstance(raw_rel, str):
                            commit_order[unquote(raw_rel)] = (ver, line_idx)

        add_rows = pa.table(delta_table.get_add_actions()).to_pylist()
        ordered_entries: list[tuple[tuple[int, int, int, str], Path]] = []
        for row in add_rows:
            rel_path = unquote(str(row["path"]))
            mod_time = int(row.get("modification_time") or 0)
            ver, line_idx = commit_order.get(rel_path, (-1, mod_time))
            ordered_entries.append(
                ((ver, line_idx, mod_time, rel_path), self._table_dir / rel_path)
            )

        ordered_entries.sort(key=lambda item: item[0])
        return [path for _, path in ordered_entries]

    def read_records(self) -> list[GatewayInferenceRecord]:
        """Read back committed rows in chronological order, preserving insertion order on ties."""
        if not self._table_dir.exists() or not DeltaTable.is_deltatable(str(self._table_dir)):
            return []
        delta_table = DeltaTable(str(self._table_dir))
        parquet_paths = self._ordered_active_parquet_paths(delta_table)
        records: list[GatewayInferenceRecord] = []
        for parquet_path in parquet_paths:
            table = pq.read_table(parquet_path)
            for row in table.to_pylist():
                records.append(GatewayInferenceRecord.model_validate(_normalize_arrow_row(row)))
        records.sort(key=lambda rec: rec.event_time)
        return records
