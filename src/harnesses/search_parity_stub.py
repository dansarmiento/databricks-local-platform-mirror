"""L3 local Databricks Vector Search parity stub (ANN, BM25, Hybrid RRF, pre-filters).

Built exclusively on frozen project scientific dependencies (``numpy``,
``pyarrow``, ``scipy``, ``scikit-learn``) with zero external vector database
services:

- ``QueryType.ANN``: cosine similarity over dense L2-normalized vectors.
- ``QueryType.FULL_TEXT``: Okapi BM25 (default ``k1=1.5``, ``b=0.75``) using a
  ``scipy.sparse.csr_matrix`` term-frequency matrix.
- ``QueryType.HYBRID``: weighted Reciprocal Rank Fusion (default ``k=60``)
  handling zero-lexical hits cleanly without crashing or fabricating lexical
  ranks, with deterministic ``(-score, doc_id)`` tie-breaking across all modes.
- Databricks Vector Search pre-filter dictionary grammar supporting ``=``,
  list-``IN``, ``NOT``/``!=``, ``NOT IN``, ``>``, ``>=``, ``<``, ``<=``.
- Lossless ``pyarrow.Table`` serialization via ``to_arrow_table()`` and
  ``from_arrow_table()``.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

MetadataScalar = str | int | float | bool | None
NormalizedFilterValue = MetadataScalar | tuple[MetadataScalar, ...]
FilterValue = MetadataScalar | Sequence[MetadataScalar]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FILTER_KEY_RE = re.compile(
    r"^(?P<column>[A-Za-z_][A-Za-z0-9_.-]*)"
    r"(?:\s+(?P<op>NOT\s+IN|NOT|IN|!=|>=|<=|=|>|<))?$",
    re.IGNORECASE,
)

_ARROW_METADATA_KEY = b"dbx_local_hybrid_search_config"
_SEARCH_ARROW_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.string(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("metadata_json", pa.string(), nullable=False),
        pa.field("embedding", pa.list_(pa.float64()), nullable=False),
    ]
)


class QueryType(StrEnum):
    """Databricks Vector Search query execution mode."""

    ANN = "ANN"
    FULL_TEXT = "FULL_TEXT"
    HYBRID = "HYBRID"


@runtime_checkable
class EmbeddingFn(Protocol):
    """Callable embedding backend returning a 2D dense numeric matrix."""

    def __call__(self, texts: Sequence[str]) -> np.ndarray | Sequence[Sequence[float]]: ...


class HashingEmbeddingBackend:
    """Deterministic offline dense embedder backed by scikit-learn ``HashingVectorizer``."""

    def __init__(
        self,
        *,
        dim: int = 256,
        ngram_range: tuple[int, int] = (1, 2),
    ) -> None:
        if dim < 1:
            msg = f"Embedding dimension must be >= 1; got {dim}."
            raise ValueError(msg)
        if ngram_range[0] < 1 or ngram_range[1] < ngram_range[0]:
            msg = f"Invalid ngram_range: {ngram_range!r}."
            raise ValueError(msg)

        self._dim = dim
        self._ngram_range = ngram_range
        self._vectorizer = HashingVectorizer(
            n_features=dim,
            alternate_sign=True,
            norm="l2",
            lowercase=True,
            ngram_range=ngram_range,
            token_pattern=r"(?u)\b[a-zA-Z0-9]+\b",
        )

    @property
    def dim(self) -> int:
        """Dense output dimensionality."""
        return self._dim

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a sequence of texts into an L2-normalized float64 matrix ``(N, dim)``."""
        if not texts:
            return np.empty((0, self._dim), dtype=np.float64)
        sparse_matrix = cast(Any, self._vectorizer.transform(list(texts)))
        dense = np.asarray(sparse_matrix.toarray(), dtype=np.float64)
        return dense


def _validate_metadata_dict(
    metadata: Mapping[str, MetadataScalar],
) -> dict[str, MetadataScalar]:
    validated: dict[str, MetadataScalar] = {}
    for key, value in metadata.items():
        if not key or not key.strip():
            msg = "Metadata keys must be non-empty strings."
            raise ValueError(msg)
        if isinstance(value, float) and not math.isfinite(value):
            msg = f"Metadata value for {key!r} must be finite; got {value!r}."
            raise ValueError(msg)
        validated[key] = value
    return validated


def _validate_utc_timestamp(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        msg = f"{field_name} must be timezone-aware UTC."
        raise ValueError(msg)
    return value


class SearchDocument(BaseModel):
    """Immutable indexed document with scalar metadata and optional precomputed vector."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: dict[str, MetadataScalar] = Field(default_factory=dict)
    embedding: tuple[float, ...] | None = None

    @field_validator("metadata")
    @classmethod
    def _validate_metadata(cls, value: dict[str, MetadataScalar]) -> dict[str, MetadataScalar]:
        return _validate_metadata_dict(value)

    @field_validator("embedding")
    @classmethod
    def _validate_embedding(cls, value: tuple[float, ...] | None) -> tuple[float, ...] | None:
        if value is None:
            return None
        if len(value) == 0:
            msg = "Document embedding must be non-empty when provided."
            raise ValueError(msg)
        if any(not math.isfinite(x) for x in value):
            msg = "Document embedding must contain only finite float values (no NaN or Inf)."
            raise ValueError(msg)
        return value


class SearchHit(BaseModel):
    """Immutable ranked search result entry."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    score: float
    rank: int = Field(ge=1)
    metadata: dict[str, MetadataScalar] = Field(default_factory=dict)
    ann_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None

    @field_validator("metadata")
    @classmethod
    def _validate_metadata(cls, value: dict[str, MetadataScalar]) -> dict[str, MetadataScalar]:
        return _validate_metadata_dict(value)


class SearchQueryResult(BaseModel):
    """Immutable query execution envelope returned by ``LocalHybridSearchIndex.query``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    query_text: str
    query_type: QueryType
    hits: tuple[SearchHit, ...] = ()
    total_candidates: int = Field(ge=0)
    filtered_candidates: int = Field(ge=0)
    filters_applied: dict[str, MetadataScalar | tuple[MetadataScalar, ...]] = Field(
        default_factory=dict
    )
    executed_at_utc: datetime

    @field_validator("executed_at_utc")
    @classmethod
    def _validate_executed_at_utc(cls, value: datetime) -> datetime:
        return _validate_utc_timestamp(value, "executed_at_utc")

    @property
    def hit_ids(self) -> tuple[str, ...]:
        """Ordered document IDs returned in this result."""
        return tuple(hit.doc_id for hit in self.hits)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _is_numeric_non_bool(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _values_equal(left: MetadataScalar, right: MetadataScalar) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return left == right


def _normalize_filter_value(raw_value: FilterValue) -> NormalizedFilterValue:
    if isinstance(raw_value, Sequence) and not isinstance(raw_value, str):
        items: list[MetadataScalar] = []
        for item in raw_value:
            if isinstance(item, float) and not math.isfinite(item):
                msg = f"Filter list contains non-finite float: {item!r}."
                raise ValueError(msg)
            items.append(item)
        return tuple(items)
    if isinstance(raw_value, float) and not math.isfinite(raw_value):
        msg = f"Filter value must be finite; got {raw_value!r}."
        raise ValueError(msg)
    return raw_value


def _parse_filter_clause(
    raw_key: str,
    raw_value: FilterValue,
) -> tuple[str, str, NormalizedFilterValue]:
    match = _FILTER_KEY_RE.match(raw_key.strip())
    if match is None:
        msg = (
            f"Unsupported filter clause {raw_key!r}. Supported operators: "
            "'=', 'IN', 'NOT', '!=', 'NOT IN', '>', '>=', '<', '<='."
        )
        raise ValueError(msg)

    column = match.group("column")
    raw_op = match.group("op")
    op = " ".join(raw_op.upper().split()) if raw_op else "="
    is_seq = isinstance(raw_value, Sequence) and not isinstance(raw_value, str)

    if op in {">", ">=", "<", "<="}:
        if is_seq or isinstance(raw_value, bool) or raw_value is None:
            msg = f"Range operator {op!r} on {column!r} requires a non-bool scalar value."
            raise ValueError(msg)
        if isinstance(raw_value, float) and not math.isfinite(raw_value):
            msg = f"Range filter value for {column!r} must be finite."
            raise ValueError(msg)
    elif op in {"IN", "NOT IN"}:
        if not is_seq:
            msg = f"Operator {op!r} on {column!r} requires a list or tuple of values."
            raise ValueError(msg)
    elif op == "=" and is_seq:
        op = "IN"
    elif op in {"NOT", "!="} and is_seq:
        op = "NOT IN"

    normalized_value = _normalize_filter_value(raw_value)
    return column, op, normalized_value


def _matches_clause(
    metadata: Mapping[str, MetadataScalar],
    column: str,
    op: str,
    target: NormalizedFilterValue,
) -> bool:
    if column not in metadata:
        return False
    doc_value = metadata[column]
    if doc_value is None:
        return op == "=" and target is None

    if op == "=":
        return not isinstance(target, tuple) and _values_equal(doc_value, target)

    if op == "IN":
        if not isinstance(target, tuple):
            return False
        return any(_values_equal(doc_value, candidate) for candidate in target)

    if op in {"NOT", "!="}:
        if isinstance(target, tuple):
            return not any(_values_equal(doc_value, candidate) for candidate in target)
        return not _values_equal(doc_value, target)

    if op == "NOT IN":
        if not isinstance(target, tuple):
            return False
        return not any(_values_equal(doc_value, candidate) for candidate in target)

    if op in {">", ">=", "<", "<="}:
        if isinstance(target, tuple) or target is None or isinstance(target, bool):
            return False
        if _is_numeric_non_bool(doc_value) and _is_numeric_non_bool(target):
            lhs = float(doc_value)  # type: ignore[arg-type]
            rhs = float(target)  # type: ignore[arg-type]
        elif isinstance(doc_value, str) and isinstance(target, str):
            lhs_s, rhs_s = doc_value, target
            if op == ">":
                return lhs_s > rhs_s
            if op == ">=":
                return lhs_s >= rhs_s
            if op == "<":
                return lhs_s < rhs_s
            return lhs_s <= rhs_s
        else:
            return False

        if op == ">":
            return lhs > rhs
        if op == ">=":
            return lhs >= rhs
        if op == "<":
            return lhs < rhs
        return lhs <= rhs

    return False


def _validate_vector_1d(
    vector: Sequence[float] | np.ndarray,
    *,
    expected_dim: int | None,
    label: str,
) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1:
        msg = f"{label} must be a 1D vector; got shape {arr.shape}."
        raise ValueError(msg)
    if arr.shape[0] == 0:
        msg = f"{label} must be non-empty."
        raise ValueError(msg)
    if not bool(np.all(np.isfinite(arr))):
        msg = f"{label} contains NaN or Inf values."
        raise ValueError(msg)
    if expected_dim is not None and arr.shape[0] != expected_dim:
        msg = f"{label} dimension mismatch: expected {expected_dim}, got {arr.shape[0]}."
        raise ValueError(msg)
    return arr


def _validate_matrix_2d(
    matrix: np.ndarray | Sequence[Sequence[float]],
    *,
    expected_rows: int,
    expected_dim: int | None,
    label: str,
) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        msg = f"{label} must be a 2D matrix; got shape {arr.shape}."
        raise ValueError(msg)
    if arr.shape[0] != expected_rows:
        msg = f"{label} row count mismatch: expected {expected_rows}, got {arr.shape[0]}."
        raise ValueError(msg)
    if arr.shape[1] == 0:
        msg = f"{label} embedding dimension must be >= 1."
        raise ValueError(msg)
    if not bool(np.all(np.isfinite(arr))):
        msg = f"{label} contains NaN or Inf values."
        raise ValueError(msg)
    if expected_dim is not None and arr.shape[1] != expected_dim:
        msg = f"{label} dimension mismatch: expected {expected_dim}, got {arr.shape[1]}."
        raise ValueError(msg)
    return arr


class LocalHybridSearchIndex:
    """In-memory Databricks Vector Search parity index supporting ANN, BM25, and RRF Hybrid."""

    def __init__(
        self,
        *,
        embedding_fn: EmbeddingFn | None = None,
        embedding_dim: int | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
        ann_weight: float = 0.5,
        bm25_weight: float = 0.5,
    ) -> None:
        if embedding_dim is not None and embedding_dim < 1:
            msg = f"embedding_dim must be >= 1; got {embedding_dim}."
            raise ValueError(msg)
        if not math.isfinite(bm25_k1) or bm25_k1 <= 0.0:
            msg = f"bm25_k1 must be finite and > 0; got {bm25_k1}."
            raise ValueError(msg)
        if not math.isfinite(bm25_b) or not (0.0 <= bm25_b <= 1.0):
            msg = f"bm25_b must be in [0.0, 1.0]; got {bm25_b}."
            raise ValueError(msg)
        if rrf_k < 1:
            msg = f"rrf_k must be >= 1; got {rrf_k}."
            raise ValueError(msg)
        if not math.isfinite(ann_weight) or ann_weight < 0.0:
            msg = f"ann_weight must be finite and >= 0; got {ann_weight}."
            raise ValueError(msg)
        if not math.isfinite(bm25_weight) or bm25_weight < 0.0:
            msg = f"bm25_weight must be finite and >= 0; got {bm25_weight}."
            raise ValueError(msg)
        if (ann_weight + bm25_weight) <= 0.0:
            msg = "At least one of ann_weight or bm25_weight must be > 0."
            raise ValueError(msg)

        if embedding_fn is None:
            resolved_dim = embedding_dim if embedding_dim is not None else 256
            self._embedding_fn: EmbeddingFn = HashingEmbeddingBackend(dim=resolved_dim)
            self._embedding_dim: int | None = resolved_dim
        else:
            self._embedding_fn = embedding_fn
            self._embedding_dim = embedding_dim

        self._bm25_k1 = bm25_k1
        self._bm25_b = bm25_b
        self._rrf_k = rrf_k
        self._ann_weight = ann_weight
        self._bm25_weight = bm25_weight

        self._docs_by_id: dict[str, SearchDocument] = {}
        self._vectors_by_id: dict[str, np.ndarray] = {}

        # Cached compiled search structures (rebuilt lazily when dirty).
        self._dirty = True
        self._ordered_ids: list[str] = []
        self._unit_matrix: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._vocab: dict[str, int] = {}
        self._tf_matrix: sparse.csr_matrix = sparse.csr_matrix((0, 0), dtype=np.float64)
        self._idf_vector: np.ndarray = np.empty((0,), dtype=np.float64)
        self._doc_lengths: np.ndarray = np.empty((0,), dtype=np.float64)
        self._avg_doc_length: float = 0.0

    def __len__(self) -> int:
        return len(self._docs_by_id)

    @property
    def embedding_dim(self) -> int | None:
        """Configured or inferred dense vector dimension."""
        return self._embedding_dim

    @property
    def bm25_k1(self) -> float:
        """Okapi BM25 term-frequency saturation parameter."""
        return self._bm25_k1

    @property
    def bm25_b(self) -> float:
        """Okapi BM25 document-length normalization parameter."""
        return self._bm25_b

    @property
    def rrf_k(self) -> int:
        """Reciprocal Rank Fusion smoothing constant."""
        return self._rrf_k

    @property
    def ann_weight(self) -> float:
        """Weight assigned to ANN rank in Hybrid RRF."""
        return self._ann_weight

    @property
    def bm25_weight(self) -> float:
        """Weight assigned to BM25 rank in Hybrid RRF."""
        return self._bm25_weight

    def get_document(self, doc_id: str) -> SearchDocument | None:
        """Retrieve an indexed document by ID, if present."""
        return self._docs_by_id.get(doc_id)

    def upsert(self, documents: Sequence[SearchDocument]) -> int:
        """Insert or update documents, computing dense vectors where omitted."""
        if not documents:
            return 0

        # Apply deterministic last-write-wins deduplication by doc_id across the batch
        # before splitting into precomputed vs. freshly computed embeddings.
        deduped_by_id: dict[str, SearchDocument] = {}
        for doc in documents:
            deduped_by_id[doc.doc_id] = doc
        effective_docs = list(deduped_by_id.values())

        docs_needing_embed: list[SearchDocument] = []
        precomputed_vectors: dict[str, np.ndarray] = {}
        candidate_dim = self._embedding_dim

        for doc in effective_docs:
            if doc.embedding is not None:
                vec = _validate_vector_1d(
                    doc.embedding,
                    expected_dim=candidate_dim,
                    label=f"document {doc.doc_id!r} embedding",
                )
                candidate_dim = int(vec.shape[0])
                precomputed_vectors[doc.doc_id] = vec
            else:
                docs_needing_embed.append(doc)

        computed_vectors: dict[str, np.ndarray] = {}
        if docs_needing_embed:
            raw_matrix = self._embedding_fn([doc.text for doc in docs_needing_embed])
            matrix = _validate_matrix_2d(
                raw_matrix,
                expected_rows=len(docs_needing_embed),
                expected_dim=candidate_dim,
                label="embedding_fn output",
            )
            candidate_dim = int(matrix.shape[1])
            for idx, doc in enumerate(docs_needing_embed):
                computed_vectors[doc.doc_id] = matrix[idx].copy()

        self._embedding_dim = candidate_dim

        for doc in effective_docs:
            vec = (
                precomputed_vectors[doc.doc_id]
                if doc.doc_id in precomputed_vectors
                else computed_vectors[doc.doc_id]
            )
            stored_doc = SearchDocument(
                doc_id=doc.doc_id,
                text=doc.text,
                metadata=dict(doc.metadata),
                embedding=tuple(float(x) for x in vec.tolist()),
            )
            self._docs_by_id[doc.doc_id] = stored_doc
            self._vectors_by_id[doc.doc_id] = vec

        self._dirty = True
        return len(effective_docs)

    def _rebuild_if_dirty(self) -> None:
        if not self._dirty:
            return

        self._ordered_ids = sorted(self._docs_by_id.keys())
        num_docs = len(self._ordered_ids)
        dim = self._embedding_dim or 0

        if num_docs == 0:
            self._unit_matrix = np.empty((0, dim), dtype=np.float64)
            self._vocab = {}
            self._tf_matrix = sparse.csr_matrix((0, 0), dtype=np.float64)
            self._idf_vector = np.empty((0,), dtype=np.float64)
            self._doc_lengths = np.empty((0,), dtype=np.float64)
            self._avg_doc_length = 0.0
            self._dirty = False
            return

        raw_matrix = np.vstack([self._vectors_by_id[doc_id] for doc_id in self._ordered_ids])
        norms = np.linalg.norm(raw_matrix, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        self._unit_matrix = raw_matrix / safe_norms

        # Build sparse BM25 term-frequency matrix and smoothed IDF vector.
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        doc_lengths = np.zeros(num_docs, dtype=np.float64)

        for row_idx, doc_id in enumerate(self._ordered_ids):
            tokens = _tokenize(self._docs_by_id[doc_id].text)
            doc_lengths[row_idx] = float(len(tokens))
            counts = Counter(tokens)
            for term, freq in counts.items():
                col_idx = vocab.setdefault(term, len(vocab))
                rows.append(row_idx)
                cols.append(col_idx)
                vals.append(float(freq))

        num_terms = len(vocab)
        if num_terms > 0:
            tf_matrix = sparse.csr_matrix(
                (
                    np.asarray(vals, dtype=np.float64),
                    (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
                ),
                shape=(num_docs, num_terms),
                dtype=np.float64,
            )
            df = np.asarray(tf_matrix.getnnz(axis=0), dtype=np.float64)
            idf = np.log(1.0 + ((num_docs - df + 0.5) / (df + 0.5)))
        else:
            tf_matrix = sparse.csr_matrix((num_docs, 0), dtype=np.float64)
            idf = np.empty((0,), dtype=np.float64)

        self._vocab = vocab
        self._tf_matrix = tf_matrix
        self._idf_vector = idf
        self._doc_lengths = doc_lengths
        self._avg_doc_length = float(np.mean(doc_lengths)) if num_docs > 0 else 0.0
        self._dirty = False

    def _compute_ann_scores(
        self,
        candidate_indices: list[int],
        query_text: str,
        query_vector: Sequence[float] | np.ndarray | None,
    ) -> dict[int, float]:
        if query_vector is not None:
            q_vec = _validate_vector_1d(
                query_vector,
                expected_dim=self._embedding_dim,
                label="query_vector",
            )
        else:
            raw_q = self._embedding_fn([query_text])
            q_mat = _validate_matrix_2d(
                raw_q,
                expected_rows=1,
                expected_dim=self._embedding_dim,
                label="query embedding",
            )
            q_vec = q_mat[0]

        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0 or not candidate_indices:
            return {idx: 0.0 for idx in candidate_indices}

        q_unit = q_vec / q_norm
        sub_matrix = self._unit_matrix[candidate_indices]
        raw_sims = np.clip(sub_matrix @ q_unit, -1.0, 1.0)
        return {idx: float(score) for idx, score in zip(candidate_indices, raw_sims, strict=True)}

    def _compute_bm25_scores(
        self,
        candidate_indices: list[int],
        query_text: str,
    ) -> dict[int, float]:
        if not candidate_indices or self._avg_doc_length <= 0.0 or not self._vocab:
            return {idx: 0.0 for idx in candidate_indices}

        query_tokens = _tokenize(query_text)
        term_indices = [self._vocab[token] for token in query_tokens if token in self._vocab]
        if not term_indices:
            return {idx: 0.0 for idx in candidate_indices}

        sub_tf = self._tf_matrix[candidate_indices]
        sub_lengths = self._doc_lengths[candidate_indices]
        length_norm = self._bm25_k1 * (
            1.0 - self._bm25_b + self._bm25_b * (sub_lengths / self._avg_doc_length)
        )

        scores = np.zeros(len(candidate_indices), dtype=np.float64)
        for col_idx in term_indices:
            tf_col = np.asarray(sub_tf[:, col_idx].toarray(), dtype=np.float64).ravel()
            denom = tf_col + length_norm
            contrib = np.where(
                tf_col > 0.0,
                self._idf_vector[col_idx] * (tf_col * (self._bm25_k1 + 1.0)) / denom,
                0.0,
            )
            scores += contrib

        return {idx: float(score) for idx, score in zip(candidate_indices, scores, strict=True)}

    def query(
        self,
        query_text: str = "",
        *,
        query_type: QueryType = QueryType.HYBRID,
        num_results: int = 10,
        filters: Mapping[str, FilterValue] | None = None,
        query_vector: Sequence[float] | np.ndarray | None = None,
        ann_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_k: int | None = None,
    ) -> SearchQueryResult:
        """Execute pre-filtered ANN, FULL_TEXT (BM25), or HYBRID (RRF) search."""
        if num_results < 1:
            msg = f"num_results must be >= 1; got {num_results}."
            raise ValueError(msg)

        w_ann = self._ann_weight if ann_weight is None else ann_weight
        w_bm25 = self._bm25_weight if bm25_weight is None else bm25_weight
        k_rrf = self._rrf_k if rrf_k is None else rrf_k

        if not math.isfinite(w_ann) or w_ann < 0.0:
            msg = f"ann_weight must be finite and >= 0; got {w_ann}."
            raise ValueError(msg)
        if not math.isfinite(w_bm25) or w_bm25 < 0.0:
            msg = f"bm25_weight must be finite and >= 0; got {w_bm25}."
            raise ValueError(msg)
        if (w_ann + w_bm25) <= 0.0:
            msg = "At least one of ann_weight or bm25_weight must be > 0."
            raise ValueError(msg)
        if k_rrf < 1:
            msg = f"rrf_k must be >= 1; got {k_rrf}."
            raise ValueError(msg)

        parsed_filters: list[tuple[str, str, NormalizedFilterValue]] = []
        applied_filters: dict[str, NormalizedFilterValue] = {}
        if filters:
            for raw_key, raw_value in filters.items():
                column, op, norm_val = _parse_filter_clause(raw_key, raw_value)
                parsed_filters.append((column, op, norm_val))
                applied_filters[raw_key] = norm_val

        # Validate explicit query_vector up front even when index or filtered set is empty.
        if query_vector is not None:
            _validate_vector_1d(
                query_vector,
                expected_dim=self._embedding_dim,
                label="query_vector",
            )

        self._rebuild_if_dirty()
        total_candidates = len(self._ordered_ids)

        candidate_indices: list[int] = []
        for idx, doc_id in enumerate(self._ordered_ids):
            doc = self._docs_by_id[doc_id]
            if all(_matches_clause(doc.metadata, col, op, val) for col, op, val in parsed_filters):
                candidate_indices.append(idx)

        filtered_candidates = len(candidate_indices)
        executed_at_utc = datetime.now(tz=UTC)

        if filtered_candidates == 0:
            return SearchQueryResult(
                query_text=query_text,
                query_type=query_type,
                hits=(),
                total_candidates=total_candidates,
                filtered_candidates=0,
                filters_applied=applied_filters,
                executed_at_utc=executed_at_utc,
            )

        hits: list[SearchHit] = []

        if query_type == QueryType.ANN:
            ann_scores = self._compute_ann_scores(candidate_indices, query_text, query_vector)
            ranked = sorted(
                candidate_indices,
                key=lambda idx: (-ann_scores[idx], self._ordered_ids[idx]),
            )[:num_results]
            for rank_pos, idx in enumerate(ranked, start=1):
                doc = self._docs_by_id[self._ordered_ids[idx]]
                score = ann_scores[idx]
                hits.append(
                    SearchHit(
                        doc_id=doc.doc_id,
                        text=doc.text,
                        score=score,
                        rank=rank_pos,
                        metadata=dict(doc.metadata),
                        ann_score=score,
                    )
                )

        elif query_type == QueryType.FULL_TEXT:
            bm25_scores = self._compute_bm25_scores(candidate_indices, query_text)
            lexical_hits = [idx for idx in candidate_indices if bm25_scores[idx] > 0.0]
            ranked = sorted(
                lexical_hits,
                key=lambda idx: (-bm25_scores[idx], self._ordered_ids[idx]),
            )[:num_results]
            for rank_pos, idx in enumerate(ranked, start=1):
                doc = self._docs_by_id[self._ordered_ids[idx]]
                score = bm25_scores[idx]
                hits.append(
                    SearchHit(
                        doc_id=doc.doc_id,
                        text=doc.text,
                        score=score,
                        rank=rank_pos,
                        metadata=dict(doc.metadata),
                        bm25_score=score,
                    )
                )

        else:  # QueryType.HYBRID
            ann_scores = self._compute_ann_scores(candidate_indices, query_text, query_vector)
            bm25_scores = self._compute_bm25_scores(candidate_indices, query_text)

            ann_ordered = sorted(
                candidate_indices,
                key=lambda idx: (-ann_scores[idx], self._ordered_ids[idx]),
            )
            ann_ranks = {idx: rank for rank, idx in enumerate(ann_ordered, start=1)}

            # Only positive-BM25 documents receive a lexical rank; zero-lexical docs
            # cleanly contribute 0.0 to RRF rather than receiving arbitrary ranks.
            lexical_ordered = sorted(
                [idx for idx in candidate_indices if bm25_scores[idx] > 0.0],
                key=lambda idx: (-bm25_scores[idx], self._ordered_ids[idx]),
            )
            bm25_ranks = {idx: rank for rank, idx in enumerate(lexical_ordered, start=1)}

            rrf_scores: dict[int, float] = {}
            for idx in candidate_indices:
                ann_part = w_ann / float(k_rrf + ann_ranks[idx])
                bm25_rank = bm25_ranks.get(idx)
                bm25_part = (w_bm25 / float(k_rrf + bm25_rank)) if bm25_rank is not None else 0.0
                rrf_scores[idx] = ann_part + bm25_part

            ranked = sorted(
                candidate_indices,
                key=lambda idx: (-rrf_scores[idx], self._ordered_ids[idx]),
            )[:num_results]
            for rank_pos, idx in enumerate(ranked, start=1):
                doc = self._docs_by_id[self._ordered_ids[idx]]
                hits.append(
                    SearchHit(
                        doc_id=doc.doc_id,
                        text=doc.text,
                        score=rrf_scores[idx],
                        rank=rank_pos,
                        metadata=dict(doc.metadata),
                        ann_score=ann_scores[idx],
                        bm25_score=bm25_scores[idx],
                        rrf_score=rrf_scores[idx],
                    )
                )

        return SearchQueryResult(
            query_text=query_text,
            query_type=query_type,
            hits=tuple(hits),
            total_candidates=total_candidates,
            filtered_candidates=filtered_candidates,
            filters_applied=applied_filters,
            executed_at_utc=executed_at_utc,
        )

    def to_arrow_table(self) -> pa.Table:
        """Serialize the index losslessly into a ``pyarrow.Table``."""
        self._rebuild_if_dirty()

        doc_ids: list[str] = []
        texts: list[str] = []
        metadata_jsons: list[str] = []
        embeddings: list[list[float]] = []

        for doc_id in self._ordered_ids:
            doc = self._docs_by_id[doc_id]
            vec = self._vectors_by_id[doc_id]
            doc_ids.append(doc.doc_id)
            texts.append(doc.text)
            metadata_jsons.append(json.dumps(doc.metadata, sort_keys=True, allow_nan=False))
            embeddings.append([float(x) for x in vec.tolist()])

        config_payload = json.dumps(
            {
                "embedding_dim": self._embedding_dim,
                "bm25_k1": self._bm25_k1,
                "bm25_b": self._bm25_b,
                "rrf_k": self._rrf_k,
                "ann_weight": self._ann_weight,
                "bm25_weight": self._bm25_weight,
            },
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")

        schema_with_meta = _SEARCH_ARROW_SCHEMA.with_metadata({_ARROW_METADATA_KEY: config_payload})
        return pa.Table.from_pydict(
            {
                "doc_id": doc_ids,
                "text": texts,
                "metadata_json": metadata_jsons,
                "embedding": embeddings,
            },
            schema=schema_with_meta,
        )

    @classmethod
    def from_arrow_table(
        cls,
        table: pa.Table,
        *,
        embedding_fn: EmbeddingFn | None = None,
        embedding_dim: int | None = None,
    ) -> LocalHybridSearchIndex:
        """Reconstruct a ``LocalHybridSearchIndex`` losslessly from a ``pyarrow.Table``."""
        required_cols = {"doc_id", "text", "metadata_json", "embedding"}
        missing_cols = required_cols - set(table.column_names)
        if missing_cols:
            msg = f"PyArrow table missing required columns: {sorted(missing_cols)}."
            raise ValueError(msg)

        config_data: dict[str, object] = {}
        raw_meta = table.schema.metadata or {}
        if _ARROW_METADATA_KEY in raw_meta:
            parsed_meta = json.loads(raw_meta[_ARROW_METADATA_KEY].decode("utf-8"))
            if isinstance(parsed_meta, dict):
                config_data = parsed_meta

        raw_dim = config_data.get("embedding_dim")
        raw_k1 = config_data.get("bm25_k1")
        raw_b = config_data.get("bm25_b")
        raw_rrf_k = config_data.get("rrf_k")
        raw_ann_w = config_data.get("ann_weight")
        raw_bm25_w = config_data.get("bm25_weight")

        meta_dim = (
            int(raw_dim) if isinstance(raw_dim, int) and not isinstance(raw_dim, bool) else None
        )
        bm25_k1 = (
            float(raw_k1)
            if isinstance(raw_k1, (int, float)) and not isinstance(raw_k1, bool)
            else 1.5
        )
        bm25_b = (
            float(raw_b)
            if isinstance(raw_b, (int, float)) and not isinstance(raw_b, bool)
            else 0.75
        )
        rrf_k = (
            int(raw_rrf_k) if isinstance(raw_rrf_k, int) and not isinstance(raw_rrf_k, bool) else 60
        )
        ann_weight = (
            float(raw_ann_w)
            if isinstance(raw_ann_w, (int, float)) and not isinstance(raw_ann_w, bool)
            else 0.5
        )
        bm25_weight = (
            float(raw_bm25_w)
            if isinstance(raw_bm25_w, (int, float)) and not isinstance(raw_bm25_w, bool)
            else 0.5
        )

        rows = table.to_pylist()
        docs: list[SearchDocument] = []
        inferred_dim: int | None = None
        for row in rows:
            raw_metadata = json.loads(row["metadata_json"])
            if not isinstance(raw_metadata, dict):
                msg = f"Invalid metadata_json for doc_id {row['doc_id']!r}: expected JSON object."
                raise ValueError(msg)
            raw_embedding = row["embedding"]
            if not isinstance(raw_embedding, list) or not raw_embedding:
                msg = f"Invalid embedding for doc_id {row['doc_id']!r}: expected non-empty list."
                raise ValueError(msg)
            if inferred_dim is None:
                inferred_dim = len(raw_embedding)
            docs.append(
                SearchDocument(
                    doc_id=str(row["doc_id"]),
                    text=str(row["text"]),
                    metadata=raw_metadata,
                    embedding=tuple(float(x) for x in raw_embedding),
                )
            )

        resolved_embedding_dim = (
            embedding_dim
            if embedding_dim is not None
            else (meta_dim if meta_dim is not None else inferred_dim)
        )

        if resolved_embedding_dim is not None:
            for doc in docs:
                if doc.embedding is None or len(doc.embedding) != resolved_embedding_dim:
                    got_dim = 0 if doc.embedding is None else len(doc.embedding)
                    msg = (
                        f"document {doc.doc_id!r} embedding dimension mismatch: "
                        f"expected {resolved_embedding_dim}, got {got_dim}."
                    )
                    raise ValueError(msg)

        index = cls(
            embedding_fn=embedding_fn,
            embedding_dim=resolved_embedding_dim,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
            rrf_k=rrf_k,
            ann_weight=ann_weight,
            bm25_weight=bm25_weight,
        )

        if docs:
            index.upsert(docs)
        return index


__all__ = [
    "EmbeddingFn",
    "HashingEmbeddingBackend",
    "LocalHybridSearchIndex",
    "QueryType",
    "SearchDocument",
    "SearchHit",
    "SearchQueryResult",
]
