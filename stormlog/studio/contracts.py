"""Types shared by Studio's components.

This module is the contract of Stormlog Studio's server layer: the
types every component (the index, selections, the server, the routes and
the test fixtures) produces or consumes, a Protocol for each component
the application context holds, the error classes and the wire encoder.

Units:

- ``*_ns`` is int nanoseconds since the Unix epoch on the client's clock. On
  the wire it is a decimal string (:func:`to_wire`), because JavaScript
  numbers lose integer precision above 2**53.
- ``*_ms`` is float milliseconds; plot times are ms from ``origin_ns``.
- ``*_s`` and ``*_seconds`` are float seconds.
- ``*_bytes``, offsets, lengths and sizes are int bytes.
- Line numbers are 0-based, blank lines counted, and lines split on ``b"\\n"``
  only (``docs/report_contract.md``).
- SHA-256 digests are 64 lower-case hex characters.
- None means "no value", never zero.

Imports: the standard library, :mod:`stormlog.infer.artifact_lines` (the
line types, re-exported), :mod:`stormlog.infer.populations` and
:mod:`stormlog.infer.slo` only, so every component can import this module
and this module imports no component.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
from abc import abstractmethod
from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO, ClassVar, Literal, Protocol, runtime_checkable

from stormlog.infer.artifact_lines import (
    FileIdentity,
    LineProblem,
    LineRef,
    ProblemCode,
)
from stormlog.infer.populations import MeasuredInterval, Membership
from stormlog.infer.slo import CriterionValue, client_values

__all__ = [
    "FORMAT_PREFIX",
    "SCHEMA_VERSION",
    "MAX_SAFE_INTEGER",
    "CLIENT_COLUMN_PREFIX",
    "LineRef",
    "ProblemCode",
    "LineProblem",
    "FileIdentity",
    "NotResident",
    "RequestRow",
    "DictRow",
    "identity_text",
    "RequestTable",
    "GapPool",
    "ColumnarTable",
    "columnar",
    "DictTable",
    "IndexStatus",
    "IndexFailure",
    "LimitHit",
    "SessionInfo",
    "IndexSnapshot",
    "Phase",
    "SortKey",
    "TimeWindow",
    "LatencyRange",
    "RequestFilter",
    "RateScope",
    "Selection",
    "Page",
    "selection_fingerprint",
    "HttpRequest",
    "HttpResponse",
    "Auth",
    "Route",
    "StudioError",
    "UsageError",
    "ConflictError",
    "NotFoundError",
    "InvalidInputError",
    "UnauthorizedError",
    "ForbiddenError",
    "BusyError",
    "NotReady",
    "to_wire",
    "finite_copy",
    "criterion_record",
    "encode_json",
    "artifact_block",
    "envelope",
    "IndexRegistry",
    "PublishingRegistry",
    "publish_hook",
    "WorkspaceRoot",
    "TokenStore",
    "WorkspaceScanner",
    "AnalysisState",
    "AnalysisCache",
    "DocumentCache",
    "Limits",
    "LaunchOptions",
    "StudioContext",
    "Composer",
]

# Every document's ``format`` is this prefix plus its name.
FORMAT_PREFIX = "stormlog.studio."
# Every document is at version 1; a shape change is a new version.
SCHEMA_VERSION = 1
# The largest integer a JavaScript number holds exactly: 2**53 - 1.
MAX_SAFE_INTEGER = 2**53 - 1
# IndexSnapshot.column("client.ttft") and its siblings read RequestRow.client.
CLIENT_COLUMN_PREFIX = "client."

_DOCUMENT_NAME = re.compile(r"[a-z][a-z0-9_]*")
_ENVELOPE_KEYS = frozenset({"format", "schema_version", "artifact"})


# --- Lines and files (the reader and the index produce) -----------------------
#
# LineRef, ProblemCode, LineProblem and FileIdentity live in
# stormlog.infer.artifact_lines, so the core reader that produces them never
# imports Studio; they are re-exported here under the same names.


# --- Rows (the index implements, selection and summaries read) ----------------


class NotResident(Exception):
    """A field the index does not hold. Not a KeyError, on purpose.

    ``Mapping.get`` turns a KeyError into None, so a summary could count zero
    gaps for a request whose gaps were merely dropped from memory. This
    exception passes through ``get`` instead.
    """


class RequestRow(Mapping[str, Any]):
    """One client request, read-only (abstract).

    Keys are the decoded record's keys. ``chunk_interarrival_ms`` and
    ``error_message`` raise :class:`NotResident` when their pool is not
    resident, on ``row[key]``, ``row.get(key)`` and therefore on iterating
    the items (``dict(row)``, :func:`finite_copy`). Code that needs the whole
    record whatever the pools hold (request detail) builds it from the other
    keys plus :meth:`load_gaps` and :meth:`load_error_message`.

    The identity properties follow one rule, :func:`identity_text`: a
    record that lacks the field, or holds null in it, gives ``"unknown"``;
    any other value gives ``str(value)``. A null means "unknown", never
    ``"None"``. ``index.ColumnRow`` and :class:`DictRow`
    implement it. The analyzer groups a null ``case_id`` as ``"None"``
    today, so a null ``case_id`` is outside the analyzer parity until the
    analyzer adopts the same rule.

    Every attribute is an abstract read-only property, so a subclass may
    read it from a column store on access (the index) or keep it in a field
    (:class:`DictRow`), and mypy accepts both.
    """

    @property
    @abstractmethod
    def index(self) -> int:
        """The row's position in ``IndexSnapshot.requests``.

        Stable for the life of the index (``index_id``): columns are
        append-only, so ``snapshot.column(name)[row.index]`` is this row's
        value in this snapshot and in every later one.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def ref(self) -> LineRef:
        """Where the record's line is."""
        raise NotImplementedError

    @property
    @abstractmethod
    def session_id(self) -> str:
        """``identity_text(record.get("session_id"))``.

        ``"unknown"`` (absent or null) never counts as a second session
        in the index's ``multiple_sessions`` check.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def request_id(self) -> str:
        """``identity_text(record.get("request_id"))``."""
        raise NotImplementedError

    @property
    @abstractmethod
    def record_id(self) -> str | None:
        """``diagnosis_inputs.record_id`` of the record."""
        raise NotImplementedError

    @property
    @abstractmethod
    def case_id(self) -> str:
        """``identity_text(record.get("case_id"))``."""
        raise NotImplementedError

    @property
    @abstractmethod
    def phase(self) -> str:
        """``identity_text(record.get("phase"))``."""
        raise NotImplementedError

    @property
    @abstractmethod
    def client(self) -> Mapping[str, CriterionValue]:
        """``slo.client_values(record)``, computed at index time.

        On the wire each value is :func:`criterion_record` of it.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def gap_count(self) -> int:
        """``len(chunk_interarrival_ms)`` as written; 0 without a list."""
        raise NotImplementedError

    @property
    @abstractmethod
    def numeric_gap_count(self) -> int:
        """The gaps that are finite numbers (``report_stats.is_number``).

        The analyzer's chunk statistics keep only these, so a streamed
        response's content-chunk count is this plus 1, not
        ``gap_count + 1``. Known without reading the line.
        """
        raise NotImplementedError

    @abstractmethod
    def load_gaps(self) -> Sequence[float]:
        """The chunk gaps in written order; one line read if not resident.

        An element that is not a number is NaN, so the length matches the
        record and ``report_stats.is_number`` still drops it.
        """
        raise NotImplementedError

    @abstractmethod
    def load_error_message(self) -> str | None:
        """The error message; one line read if not resident."""
        raise NotImplementedError


class DictRow(RequestRow):
    """A resident row over a plain dict, for selection tests and for fixtures.

    A given ``ref`` is used as is, so a fixture over a real file can carry
    the record's real line reference; ``line`` is then ignored. Without one,
    ``ref`` is synthetic: offset 0, and the length and SHA-256 of the
    record's compact JSON (sorted keys), with ``line`` as given. ``index``
    is the row's position in the snapshot it is put in; the caller gives it.
    """

    def __init__(
        self,
        record: Mapping[str, Any],
        *,
        line: int = 0,
        index: int = 0,
        ref: LineRef | None = None,
    ) -> None:
        self._record: dict[str, Any] = dict(record)
        self._index = index
        self._ref = _synthetic_ref(self._record, line) if ref is None else ref
        self._session_id = identity_text(record.get("session_id"))
        self._request_id = identity_text(record.get("request_id"))
        self._record_id = _request_record_id(record)
        self._case_id = identity_text(record.get("case_id"))
        self._phase = identity_text(record.get("phase"))
        self._client = MappingProxyType(client_values(record))
        gaps = record.get("chunk_interarrival_ms")
        self._gap_count = len(gaps) if isinstance(gaps, list) else 0
        self._numeric_gap_count = (
            sum(map(_is_finite_number, gaps)) if isinstance(gaps, list) else 0
        )

    @property
    def index(self) -> int:
        return self._index

    @property
    def ref(self) -> LineRef:
        return self._ref

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def request_id(self) -> str:
        return self._request_id

    @property
    def record_id(self) -> str | None:
        return self._record_id

    @property
    def case_id(self) -> str:
        return self._case_id

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def client(self) -> Mapping[str, CriterionValue]:
        return self._client

    @property
    def gap_count(self) -> int:
        return self._gap_count

    @property
    def numeric_gap_count(self) -> int:
        return self._numeric_gap_count

    def __getitem__(self, key: str) -> Any:
        return self._record[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._record)

    def __len__(self) -> int:
        return len(self._record)

    def load_gaps(self) -> Sequence[float]:
        gaps = self._record.get("chunk_interarrival_ms")
        if not isinstance(gaps, list):
            return ()
        return tuple(_gap_value(gap) for gap in gaps)

    def load_error_message(self) -> str | None:
        message = self._record.get("error_message")
        return message if isinstance(message, str) else None


def identity_text(value: Any) -> str:
    """A row's identity value (``session_id``, ``request_id``, ``case_id``,
    ``phase``) from the record's value: ``"unknown"`` for None (the field
    is absent or null), else ``str(value)``."""
    return "unknown" if value is None else str(value)


def _synthetic_ref(record: Mapping[str, Any], line: int) -> LineRef:
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return LineRef(
        line=line,
        offset=0,
        length=len(encoded),
        sha256=hashlib.sha256(encoded).hexdigest(),
    )


def _gap_value(gap: Any) -> float:
    """``gap`` as a float, or NaN for what is not a number: a string, a
    bool, None, or an int too large for a float, which would overflow."""
    if isinstance(gap, float):
        return gap
    return float(gap) if _is_finite_number(gap) else math.nan


def _request_record_id(record: Mapping[str, Any]) -> str | None:
    """``diagnosis_inputs.record_id`` for an ``infer.request`` record."""
    event_type = record.get("event_type")
    if not isinstance(event_type, str):
        return None
    if record.get("schema_version", 1) != 1:
        event_id = record.get("event_id")
        return event_id if isinstance(event_id, str) and event_id else None
    request_id = record.get("request_id")
    if event_type != "infer.request" or request_id is None:
        return None
    return f"{event_type}/{request_id}"


# --- Columns (the index implements, selection and summaries read) -------------


class RequestTable(Protocol):
    """Column access to an index snapshot's client requests.

    The path ``selection`` uses to filter, sort and aggregate on arrays, so
    a selection over 500,000 rows builds no row views: ``selection`` builds
    :class:`RequestRow` views only for the rows it returns.

    ``column(name)`` has one element per row of ``IndexSnapshot.requests``,
    in the same order, and its elements equal what the rows give:

    - for a record key, ``column(name)[i] == requests[i].get(name)``: None
      where the record lacks the key, never a KeyError;
    - for ``"client." + metric`` (a ``latency_report.CLIENT_METRICS`` key),
      ``column(name)[i] == requests[i].client[name].value_ms``; an unknown
      metric raises KeyError.

    A column of a non-resident pool (``chunk_interarrival_ms``,
    ``error_message``) raises :class:`NotResident`. A column may be a list,
    tuple or array, built once per snapshot; callers must not mutate it.
    """

    def __len__(self) -> int: ...

    def column(self, name: str) -> Sequence[Any]: ...


@dataclass(frozen=True)
class GapPool:
    """Every row's chunk gaps as one flat float64 sequence.

    Row ``i``'s gaps are ``values[starts[i] : starts[i] + counts[i]]``, in
    written order, in float milliseconds, NaN where the element was not a
    number (as :meth:`RequestRow.load_gaps`; ``report_stats.is_number``
    drops it). ``counts[i]`` is ``RequestRow.gap_count``: 0 for a record
    whose ``chunk_interarrival_ms`` is absent, null or not a list, and
    ``starts[i]`` is then where its gaps would have started. ``values`` is
    an ``array('d')`` (or another float sequence), ``starts`` and
    ``counts`` int sequences, one element per row.
    """

    values: Sequence[float]
    starts: Sequence[int]
    counts: Sequence[int]


@runtime_checkable
class ColumnarTable(RequestTable, Protocol):
    """A :class:`RequestTable` with flat arrays for columnar summaries.

    ``index.ColumnTable`` and :class:`DictTable` implement it; a
    table that does not is still a valid :class:`RequestTable`, so a reader
    asks :func:`columnar` and falls back on rows when it gives None.

    Units and rules:

    - :meth:`client_values` is float64 milliseconds, one per row, NaN where
      ``requests[i].client[metric].value_ms`` is None.
    - :meth:`client_reasons` gives per-row codes into a table of
      ``(reason, not_applicable)`` pairs, ``requests[i].client[metric]``'s
      fields; code 0 is always ``(None, False)``.
    - The status column is ``column("status")`` (None where absent).
    - :meth:`line_refs` is ``requests[i].ref`` for every row, built on
      access without a row view; :meth:`line_lengths` is their
      ``length`` (bytes without the newline).
    - :meth:`gap_counts` is ``requests[i].gap_count``; :meth:`gap_pool` is
      :class:`GapPool`, and raises :class:`NotResident` when the gap pool
      is not resident (``gaps_resident`` false).

    Immutability: each result has one element per row of the snapshot
    (``len(table)``), never changes as later batches land, and is cached
    per table. Every ``array`` in it is a copy, never a view of the
    index's growing arrays, so ``numpy.frombuffer`` on it is safe.
    Callers must not mutate it.
    """

    def client_values(self, metric: str) -> Sequence[float]: ...

    def client_reasons(
        self, metric: str
    ) -> tuple[Sequence[int], tuple[tuple[str | None, bool], ...]]: ...

    def line_refs(self) -> Sequence[LineRef]: ...

    def line_lengths(self) -> Sequence[int]: ...

    def gap_counts(self) -> Sequence[int]: ...

    def gap_pool(self) -> GapPool: ...


def columnar(table: RequestTable) -> ColumnarTable | None:
    """``table`` when it has :class:`ColumnarTable`'s arrays, else None."""
    return table if isinstance(table, ColumnarTable) else None


class DictTable:
    """A :class:`ColumnarTable` over resident rows, for selection tests and fixtures.

    It reads the rows one by one, so it is as slow as row access; the index
    keeps real columns. Its gap pool is the rows' :meth:`RequestRow.load_gaps`,
    so it never raises :class:`NotResident`.
    """

    def __init__(self, rows: Sequence[RequestRow]) -> None:
        self._rows = tuple(rows)
        self._columns: dict[str, tuple[Any, ...]] = {}
        self._pool: GapPool | None = None

    def __len__(self) -> int:
        return len(self._rows)

    def column(self, name: str) -> Sequence[Any]:
        cached = self._columns.get(name)
        if cached is None:
            cached = tuple(_cell(row, name) for row in self._rows)
            self._columns[name] = cached
        return cached

    def client_values(self, metric: str) -> Sequence[float]:
        return array(
            "d", (_nan_if_none(row.client[metric].value_ms) for row in self._rows)
        )

    def client_reasons(
        self, metric: str
    ) -> tuple[Sequence[int], tuple[tuple[str | None, bool], ...]]:
        table: dict[tuple[str | None, bool], int] = {(None, False): 0}
        codes = array("H")
        for row in self._rows:
            value = row.client[metric]
            key = (value.reason, value.not_applicable)
            codes.append(table.setdefault(key, len(table)))
        return codes, tuple(table)

    def line_refs(self) -> Sequence[LineRef]:
        return tuple(row.ref for row in self._rows)

    def line_lengths(self) -> Sequence[int]:
        return array("q", (row.ref.length for row in self._rows))

    def gap_counts(self) -> Sequence[int]:
        return array("q", (row.gap_count for row in self._rows))

    def gap_pool(self) -> GapPool:
        if self._pool is None:
            values, starts, counts = array("d"), array("q"), array("q")
            for row in self._rows:
                starts.append(len(values))
                values.extend(row.load_gaps())
                counts.append(len(values) - starts[-1])
            self._pool = GapPool(values, starts, counts)
        return self._pool


def _cell(row: RequestRow, name: str) -> Any:
    if name.startswith(CLIENT_COLUMN_PREFIX):
        return row.client[name].value_ms
    return row.get(name)


def _nan_if_none(value: float | None) -> float:
    return math.nan if value is None else value


# --- Index snapshots (the index produces) -------------------------------------

IndexStatus = Literal["building", "ready", "partial", "failed"]
# "internal": indexing raised an unexpected error (logged); the index
# stops for good, so it never stays "building".
IndexFailure = Literal[
    "unreadable", "not_an_inference_artifact", "audio", "multiple_sessions", "internal"
]
LimitHit = Literal[
    "rows", "gaps", "error_messages", "samples", "kept_records", "contexts"
]


@dataclass(frozen=True)
class SessionInfo:
    """The run's ``infer.session`` records, digested."""

    session_id: str
    status: str | None  # status of the last infer.session record
    started_at_ns: int | None  # timestamp_ns of the first infer.session record
    ended_at_ns: int | None  # timestamp_ns of the terminal record
    terminal: bool  # a record with a status other than "running" exists
    config: Mapping[str, Any]  # the first record's config, after finite_copy


@dataclass(frozen=True)
class IndexSnapshot:
    """An immutable view of one index after one batch.

    Columns are append-only, so a snapshot shares them with later ones,
    bounded by its own length. ``requests`` gives row views; ``table`` and
    :meth:`column` give the same values by column.

    The index passes every kept record (``kept``, and the session ``config`` it
    digests) through :func:`finite_copy` once, at index time, so a NaN or
    an infinity that ``json.loads`` accepted cannot make
    :func:`encode_json` refuse a document that embeds one.

    ``failure == "multiple_sessions"`` means the file's client requests or
    session records name two or more distinct ``session_id`` values other
    than ``"unknown"``. A ``session_id`` of ``"unknown"`` (a record that
    lacks the field or holds null in it, :class:`RequestRow`'s identity
    rule) never counts as a second session.
    """

    path: str  # root-relative POSIX path
    index_id: str  # 32 hex characters, new per build
    generation: int  # 0 for the first snapshot of an index_id
    status: IndexStatus
    failure: IndexFailure | None
    # at the last read; None when the file was never statted, as for
    # failed: "unreadable" (the open or the first fstat failed)
    identity: FileIdentity | None
    bytes_read: int  # complete lines consumed
    pending_tail_bytes: int
    prefix_sha256: str  # of bytes [0, bytes_read)
    sha256: str | None  # whole file; None unless identity and bytes_read == size
    growing: bool  # size changed within the last 5 s
    origin_ns: int | None
    session: SessionInfo | None
    requests: Sequence[RequestRow]  # client requests, file order, all phases
    table: RequestTable  # the same requests by column
    by_request_id: Mapping[str, tuple[int, ...]]  # request_id -> indexes into requests
    samples: Sequence[Mapping[str, Any]]  # infer.system_sample rows, no metadata
    kept: Mapping[str, tuple[Mapping[str, Any], ...]]  # event_type -> finite records
    request_links: Mapping[
        str, tuple[LineRef | None, LineRef | None]
    ]  # request_id -> (dispatch, first_content)
    refs: Mapping[str, tuple[LineRef, ...]]  # event_type -> first 1,000 lines
    inventory: Mapping[str, Mapping[int, int]]  # event_type -> version -> count
    problems: tuple[LineProblem, ...]  # the first 100
    problem_count: int
    limits_hit: frozenset[LimitHit]
    gaps_resident: bool
    error_messages_resident: bool
    # the first line not indexed when a budget stopped the build
    # ("rows" in limits_hit): bytes_read is cut.offset. None otherwise.
    cut: LineRef | None = None
    # complete lines consumed, blank and problem lines included (the next
    # line's number); None from a producer that does not count lines (a
    # test stand-in). The index always sets it.
    line_count: int | None = None
    # problem_count by LineProblem.code; its values sum to problem_count.
    # "unsupported_version" counts client infer.request lines at another
    # version, which are never rows, apart from server-view
    # requests, which inventory counts. Empty from a stand-in.
    problem_counts: Mapping[str, int] = field(default_factory=dict)

    def column(self, name: str) -> Sequence[Any]:
        """One request field for every row, in file order.

        The path ``selection`` uses to filter and sort on arrays; see
        :class:`RequestTable` for the names and the guarantees.
        """
        return self.table.column(name)


# --- Filters and selections (selection produces, the routes pass on) ----------

Phase = Literal["measured", "warmup", "all"]
SortKey = Literal[
    "artifact",
    "started_at",
    "client.e2e",
    "client.ttft",
    "first_chunk",
    "output_tokens",
    "status",
    "case",
    "request_id",
]


@dataclass(frozen=True)
class TimeWindow:
    """A half-open window on the client clock."""

    start_ns: int  # inclusive
    end_ns: int  # exclusive; end_ns > start_ns
    membership: Membership = "arrival"


@dataclass(frozen=True)
class LatencyRange:
    """A half-open condition on one client latency metric."""

    metric: str  # a latency_report.CLIENT_METRICS key
    min_ms: float  # inclusive, finite
    max_ms: float | None  # exclusive; None is unbounded


@dataclass(frozen=True)
class RequestFilter:
    """Conditions on client requests, in canonical form."""

    phase: Phase = "measured"
    cases: tuple[str, ...] = ()  # sorted, unique; () is every case
    statuses: tuple[str, ...] = ()  # from events.REQUEST_STATUSES, sorted
    stream: bool | None = None
    token_sources: tuple[str, ...] = ()  # output_token_source, tokens.TOKEN_SOURCES
    text: str | None = None  # q, casefolded, at most 256 characters
    window: TimeWindow | None = None
    completed_by_ns: int | None = None  # keeps ended_at_ns <= this
    latency: LatencyRange | None = None


@dataclass(frozen=True)
class RateScope:
    """Whether a selection has a rate, over which interval, or why not."""

    eligible: bool
    rule: Literal["case", "segment"] | None
    interval: MeasuredInterval | None
    reason: str | None  # a no-rate reason or the case's CaseIntervals.rate_reason


@dataclass(frozen=True)
class Selection:
    """The client requests of one snapshot that match one filter."""

    filter: RequestFilter
    params: str  # canonical query string
    fingerprint: str  # selection_fingerprint(path, index_id, generation, params)
    path: str
    index_id: str
    generation: int
    rows: Sequence[int]  # indexes into IndexSnapshot.requests, file order
    cases: tuple[str, ...]  # distinct case_ids, sorted
    whole_case: str | None  # the case, when rows are exactly its measured requests
    rate: RateScope
    searched_fields: tuple[str, ...]


def selection_fingerprint(
    path: str, index_id: str, generation: int, params: str
) -> str:
    """A selection's ``fingerprint``: ``"sha256:"`` and 64 hex characters.

    The SHA-256 of the UTF-8 bytes of ``path``, ``index_id``, the decimal
    ``generation`` and the canonical ``params``, joined by ``"\\n"``. Only
    ``path`` can hold a newline: ``index_id`` is hex, ``generation``
    decimal and ``params`` a percent-encoded query string. So the text
    splits back from the right in one way only, and two selections never
    join to the same text.
    """
    text = "\n".join((path, index_id, str(generation), params))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Page:
    """One keyset page of a selection."""

    rows: tuple[int, ...]  # indexes into IndexSnapshot.requests
    total: int
    next_cursor: str | None
    generation_moved: bool


# --- HTTP (httpd serves; security and api define routes) ----------------------


@dataclass(frozen=True)
class HttpRequest:
    """A parsed request, as httpd hands it to a route's handler."""

    method: str
    path: str  # percent-decoded, no query
    query: Mapping[str, tuple[str, ...]]  # parse_qs, strict, blanks kept
    headers: Mapping[str, str]  # lower-cased names
    body: bytes  # at most 64 KiB


@dataclass(frozen=True)
class HttpResponse:
    """What a handler returns; httpd adds the security headers."""

    status: int
    content_type: str
    body: bytes | Iterable[bytes]  # an iterable is streamed, chunked
    headers: tuple[tuple[str, str], ...] = ()


Auth = Literal["public", "bearer", "bearer_or_ticket", "admin"]


@dataclass(frozen=True)
class Route:
    """One exact method and path, its auth and its deadline."""

    method: Literal["GET", "POST"]
    path: str  # exact; no path parameters
    auth: Auth
    handler: Callable[[HttpRequest], HttpResponse]
    deadline_s: float | None = 30.0  # 600 for export and line; None for streams


# --- Errors (anyone raises, httpd renders) ------------------------------------


class StudioError(Exception):
    """An error with an HTTP status and a ``stormlog.studio.error`` body.

    ``verdict_status`` is the ``stormlog.exit_codes`` verdict the status
    pairs with, None for security rejections. ``message`` is shown to the
    user; httpd passes it through ``scrub_text(..., max_bytes=512)`` before
    rendering.
    """

    http_status: ClassVar[int] = 500
    verdict_status: ClassVar[str | None] = "error"

    def __init__(
        self,
        code: str,
        message: str,
        *,
        field: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field
        self.details: dict[str, Any] = dict(details or {})

    def document(self) -> dict[str, Any]:
        """The ``stormlog.studio.error`` body, before :func:`to_wire`."""
        return envelope(
            "error",
            {
                "error": {
                    "code": self.code,
                    "message": self.message,
                    "http_status": self.http_status,
                    "verdict_status": self.verdict_status,
                    "field": self.field,
                    "details": dict(self.details),
                }
            },
        )


class UsageError(StudioError):
    """400: a bad, unknown or over-limit parameter."""

    http_status = 400
    verdict_status = "usage"


class ConflictError(StudioError):
    """409: a cursor, request ID or line that no longer fits the index."""

    http_status = 409
    verdict_status = "usage"


class NotFoundError(StudioError):
    """404: no such artifact, request or line."""

    http_status = 404
    verdict_status = "invalid_input"


class InvalidInputError(StudioError):
    """422: the artifact or report cannot be served."""

    http_status = 422
    verdict_status = "invalid_input"


class UnauthorizedError(StudioError):
    """401: a missing or bad token, bootstrap or ticket."""

    http_status = 401
    verdict_status = None


class ForbiddenError(StudioError):
    """403: a Host, Origin, Fetch Metadata or path check failed."""

    http_status = 403
    verdict_status = None


class BusyError(StudioError):
    """503: no capacity for this now."""

    http_status = 503
    verdict_status = None


class NotReady(Exception):
    """The analysis is still running: httpd answers 202, not an error.

    Only the analysis routes raise it, while the out-of-process analysis
    of the artifact is ``pending`` or ``running`` (:class:`AnalysisCache`).
    No index raises it: :meth:`IndexRegistry.snapshot` always returns a
    snapshot, a zero-row ``status="building"`` one until the first batch
    lands, so every artifact route answers 200 with
    ``artifact.status: "building"`` instead.

    ``state`` is the complete ``stormlog.studio.analysis`` document, built
    and enveloped by the route (``envelope("analysis", body, snapshot)``). httpd
    serves it verbatim, through :func:`encode_json`, with status 202 and
    ``Retry-After: retry_after_s``, and adds nothing to it. A ``state``
    whose ``format`` is not ``stormlog.studio.analysis``, or that has no
    ``artifact`` block (the analysis document is artifact-scoped), raises
    ValueError; so does a ``retry_after_s`` that is not an int ≥ 0 (httpd
    writes it into a header; a bool is not an int here).
    """

    def __init__(self, state: Mapping[str, Any], retry_after_s: int = 1) -> None:
        if state.get("format") != FORMAT_PREFIX + "analysis":
            raise ValueError("NotReady.state is a stormlog.studio.analysis document")
        if "artifact" not in state:
            raise ValueError("NotReady.state carries the snapshot's artifact block")
        if type(retry_after_s) is not int or retry_after_s < 0:
            raise ValueError("NotReady.retry_after_s is an int of at least 0")
        super().__init__("not ready")
        self.state: dict[str, Any] = dict(state)
        self.retry_after_s = retry_after_s


# --- Wire ---------------------------------------------------------------------


def to_wire(value: Any) -> Any:
    """A JSON-ready copy of ``value`` under Studio's number rules, recursively.

    An integer whose nearest enclosing key ends in ``_ns`` (alone, or in a
    list or nested list under that key) becomes a decimal string, and so
    does any integer beyond +/-(2**53 - 1). Booleans stay booleans. Mappings
    become dicts (an int key becomes its decimal string, as ``json`` would
    write it); lists, tuples and arrays become lists. Floats, NaN included,
    pass unchanged: :func:`encode_json` refuses non-finite numbers, and
    record fields go through :func:`finite_copy` first.

    Numbers of other types, such as numpy's, are converted after the bool
    check: a ``numbers.Integral`` becomes an ``int`` (and then follows the
    integer rules), a ``numbers.Real`` a ``float``. Any other object with a
    callable ``tolist`` (a numpy array or scalar, ``numpy.bool_`` included)
    becomes ``tolist()``, wired in turn. Any other type raises TypeError,
    and so do ``bytes``, ``bytearray`` and a ``memoryview`` of bytes
    (format ``B``, ``b`` or ``c``): bytes have no JSON form. A memoryview of
    numbers (``d``, ``q``, ...) is a list.
    """
    return _wire(value, ns=False)


def _wire(value: Any, *, ns: bool) -> Any:
    if value is None or isinstance(value, (bool, str, float)):
        return value
    if isinstance(value, int):
        return str(value) if ns or abs(value) > MAX_SAFE_INTEGER else value
    if isinstance(value, Mapping):
        return _wire_mapping(value)
    if _is_list_like(value):
        return [_wire(item, ns=ns) for item in value]
    return _wire_foreign(value, ns=ns)


def _wire_foreign(value: Any, *, ns: bool) -> Any:
    """Numbers and arrays of other libraries, by the numbers ABCs or tolist."""
    if _is_bytes(value):
        raise TypeError(f"no wire form for {type(value).__name__} of bytes")
    if isinstance(value, numbers.Integral):
        return _wire(int(value), ns=ns)
    if isinstance(value, numbers.Real):
        return float(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        plain = tolist()
        if plain is not value:
            return _wire(plain, ns=ns)
    raise TypeError(f"no wire form for {type(value).__name__}")


def _wire_mapping(value: Mapping[Any, Any]) -> dict[str, Any]:
    wired: dict[str, Any] = {}
    for key, item in value.items():
        name = _wire_key(key)
        wired[name] = _wire(item, ns=name.endswith("_ns"))
    return wired


def _wire_key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, int) and not isinstance(key, bool):
        return str(key)
    raise TypeError(f"no wire form for a {type(key).__name__} key")


_BYTE_FORMATS = frozenset({"B", "b", "c"})


#: ``report_stats.FLOAT_INT_LIMIT``: the smallest int ``float()`` overflows.
_FLOAT_INT_LIMIT = 2**1024 - 2**970


def _is_finite_number(value: Any) -> bool:
    """``report_stats.is_number``, which the contract does not import."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return -_FLOAT_INT_LIMIT < value < _FLOAT_INT_LIMIT
    return False


def _is_bytes(value: Any) -> bool:
    if isinstance(value, (bytes, bytearray)):
        return True
    return isinstance(value, memoryview) and value.format in _BYTE_FORMATS


def _is_list_like(value: Any) -> bool:
    if isinstance(value, (list, tuple, array)):
        return True
    return (
        isinstance(value, Sequence)
        and not isinstance(value, str)
        and not _is_bytes(value)
    )


def finite_copy(record: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """A deep copy of ``record`` with NaN and infinities replaced by None.

    Returns the copy and the paths it changed, in record order, for the
    document's ``non_finite_fields``. A path is the key, then ``.key`` for a
    nested mapping and ``[i]`` for a list element:
    ``"chunk_interarrival_ms[3]"``, ``"usage.ttft_ms"``. It walks every
    list-like value :func:`to_wire` walks (lists, tuples, ``array``,
    ``memoryview`` and other sequences that are not text or bytes) and
    returns each as a list, so an ``array('d')`` of gaps loses its NaN too.
    """
    changed: list[str] = []
    copy = {
        str(key): _finite(value, str(key), changed) for key, value in record.items()
    }
    return copy, changed


def _finite(value: Any, path: str, changed: list[str]) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        changed.append(path)
        return None
    if isinstance(value, Mapping):
        return {
            str(key): _finite(item, f"{path}.{key}", changed)
            for key, item in value.items()
        }
    if _is_list_like(value):
        return [_finite(item, f"{path}[{i}]", changed) for i, item in enumerate(value)]
    return value


def criterion_record(value: CriterionValue) -> dict[str, Any]:
    """The wire form of one client value: ``{value_ms, reason, not_applicable}``.

    The ``requests`` and ``request`` documents give each row's ``client``
    as ``{metric: criterion_record(row.client[metric])}``; :func:`to_wire`
    alone refuses a CriterionValue, on purpose.
    """
    return {
        "value_ms": value.value_ms,
        "reason": value.reason,
        "not_applicable": value.not_applicable,
    }


def encode_json(document: Mapping[str, Any]) -> bytes:
    """The response body: :func:`to_wire`, then compact UTF-8 JSON.

    Raises ValueError on a NaN or an infinity (``allow_nan=False``).
    """
    text = json.dumps(
        to_wire(document), allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    return text.encode("utf-8")


def artifact_block(snapshot: IndexSnapshot) -> dict[str, Any]:
    """The ``artifact`` block every artifact-scoped document carries.

    ``terminal`` is False for a file with no session record: no terminal
    record exists. ``size`` is None when the file was never statted
    (``identity`` is None). ``limits_hit`` is sorted. ``cut`` is the first
    line not indexed (``line``, ``offset``, ``length``, ``sha256``) when a
    budget stopped the build, so the partial banner can name it; else None.
    """
    session = snapshot.session
    return {
        "path": snapshot.path,
        "index_id": snapshot.index_id,
        "generation": snapshot.generation,
        "status": snapshot.status,
        "size": None if snapshot.identity is None else snapshot.identity.size,
        "bytes_read": snapshot.bytes_read,
        "sha256": snapshot.sha256,
        "growing": snapshot.growing,
        "session_id": None if session is None else session.session_id,
        "session_status": None if session is None else session.status,
        "terminal": False if session is None else session.terminal,
        "origin_ns": snapshot.origin_ns,
        "gaps_resident": snapshot.gaps_resident,
        "error_messages_resident": snapshot.error_messages_resident,
        "limits_hit": sorted(snapshot.limits_hit),
        "cut": None if snapshot.cut is None else _ref_block(snapshot.cut),
    }


def _ref_block(ref: LineRef) -> dict[str, Any]:
    return {
        "line": ref.line,
        "offset": ref.offset,
        "length": ref.length,
        "sha256": ref.sha256,
    }


def envelope(
    name: str, body: Mapping[str, Any], snapshot: IndexSnapshot | None = None
) -> dict[str, Any]:
    """``{"format": "stormlog.studio." + name, "schema_version": 1, ...body}``.

    With a snapshot, ``artifact`` is :func:`artifact_block` of it; without
    one the key is absent. The body must not carry ``format``,
    ``schema_version`` or ``artifact`` itself (ValueError), so a component
    cannot overwrite the envelope by accident.
    """
    if not _DOCUMENT_NAME.fullmatch(name):
        raise ValueError(f"not a document name: {name!r}")
    clash = sorted(_ENVELOPE_KEYS.intersection(body))
    if clash:
        raise ValueError(f"the body sets envelope keys: {', '.join(clash)}")
    document: dict[str, Any] = {
        "format": FORMAT_PREFIX + name,
        "schema_version": SCHEMA_VERSION,
    }
    if snapshot is not None:
        document["artifact"] = artifact_block(snapshot)
    document.update(body)
    return document


# --- Components the app context holds -----------------------------------------


class IndexRegistry(Protocol):
    """``index.ArtifactIndexes``."""

    def snapshot(self, rel: str) -> IndexSnapshot:
        """The current snapshot of ``rel``, without waiting for a build.

        Never raises :class:`NotReady`. Resolves ``rel`` (NotFoundError,
        ForbiddenError). As soon as the index schedules a build of ``rel``, it
        publishes a zero-row snapshot with ``status="building"`` (no
        requests, ``bytes_read`` 0, ``identity`` None until the first
        ``fstat``), so this always has a snapshot to return and every
        artifact route answers 200 with ``artifact.status: "building"``;
        the frontend re-reads it every 2 s. Schedules a refresh on
        the builder pool when the last ``stat`` is more than 1 s old.
        """
        ...

    def wait(self, rel: str, timeout_s: float) -> IndexSnapshot:
        """The newest snapshot of ``rel``, waiting up to ``timeout_s``.

        Returns as soon as the first complete snapshot exists (status
        ``ready``, ``partial`` or ``failed``), or when ``timeout_s``
        elapses, whichever comes first. On a timeout it returns the newest
        snapshot, whose status may still be ``"building"``: it never
        raises on a timeout (no TimeoutError, no :class:`NotReady`). It
        raises only what :meth:`snapshot` raises for ``rel`` itself.
        """
        ...

    def read_line(self, rel: str, ref: LineRef) -> bytes:
        """One line's bytes, without the newline; ConflictError ``stale_line``
        when its SHA-256 no longer matches."""
        ...

    def read_lines(self, rel: str, refs: Iterable[LineRef]) -> Iterator[bytes]:
        """Each line's bytes with its b"\\n", read as the caller iterates."""
        ...

    def close(self) -> None:
        """Cancel builds and drop every index."""
        ...


@runtime_checkable
class PublishingRegistry(IndexRegistry, Protocol):
    """An :class:`IndexRegistry` with a publish hook.

    ``index.ArtifactIndexes`` implements it. It is a protocol of its
    own so that a test stand-in for :class:`IndexRegistry` stays one; ``app``
    asks :func:`publish_hook` for it and warms nothing when it gives None.
    """

    def add_publish_listener(self, fn: Callable[[IndexSnapshot], None]) -> None:
        """Call ``fn(snapshot)`` after each snapshot an index publishes.

        Called on the builder pool, on the thread that built the snapshot,
        after the snapshot is current, for each new generation and for each
        ``dataclasses.replace`` republish (same rows; ``growing``,
        ``identity``, ``status`` or the problems changed). Not called for a
        snapshot whose status is ``building`` (the zero-row one of a new
        index, or a batch of its first build), so a warm-up does not run
        per batch of a large file. Listeners run in
        the order added; one that raises is logged and the others still
        run. ``app`` warms caches with it, such as ``selection.case_facts``.

        A replace shares the earlier snapshot's ``table`` (and its rows),
        so a cache keyed on ``id(snapshot.table)`` survives a replace and
        misses only on new rows or a new index; hold the snapshot (or the
        table) beside the key, so the id is not reused.
        """
        ...


def publish_hook(registry: IndexRegistry) -> PublishingRegistry | None:
    """``registry`` when it takes publish listeners, else None."""
    return registry if isinstance(registry, PublishingRegistry) else None


class WorkspaceRoot(Protocol):
    """``security.RootDirectory``."""

    path: Path  # the root's real path

    def resolve(self, rel: str) -> Path:
        """The real path of a regular file under the root; ForbiddenError or
        NotFoundError otherwise."""
        ...

    def open(self, rel: str) -> BinaryIO:
        """Resolve, open read-only and check the open file is the one resolved."""
        ...

    def relative(self, path: Path) -> str:
        """The root-relative POSIX path of ``path``."""
        ...


class TokenStore(Protocol):
    """``security.SessionTokens``."""

    def issue_admin(self) -> str:
        """The admin token, once, for the state file."""
        ...

    def issue_bootstrap(self, *, ttl_s: float = 600.0) -> str:
        """A single-use bootstrap token."""
        ...

    def exchange(self, bootstrap: str) -> str:
        """A session token for a live bootstrap; UnauthorizedError otherwise."""
        ...

    def issue_code(self, *, ttl_s: float = 600.0) -> str:
        """A single-use sign-in code a person types, ``XXXX-XXXX``."""
        ...

    def exchange_code(self, code: str) -> str:
        """A session token for a live code; UnauthorizedError otherwise."""
        ...

    def check(self, token: str, kind: Literal["session", "admin"]) -> bool:
        """Whether ``token`` is a live token of that kind (constant time)."""
        ...

    def issue_ticket(self, *, route: str, query: str, ttl_s: float = 30.0) -> str:
        """A single-use ticket bound to the route and canonical query."""
        ...

    def redeem_ticket(self, ticket: str, *, route: str, query: str) -> bool:
        """True once for a live ticket issued for this route and query."""
        ...


class WorkspaceScanner(Protocol):
    """``workspace.ArtifactScanner``."""

    def scan(self) -> None:
        """Queue a scan on the builder pool; BusyError while one runs."""
        ...

    def wait(self, timeout_s: float) -> bool:
        """Whether no scan is running, waiting up to ``timeout_s`` for one
        to finish; never raises on a timeout."""
        ...

    def state(self) -> dict[str, Any]:
        """The body of ``stormlog.studio.workspace``."""
        ...

    def items(
        self, *, kind: str | None, q: str | None, cursor: str | None, limit: int
    ) -> dict[str, Any]:
        """The body of ``stormlog.studio.items``."""
        ...


@dataclass(frozen=True)
class AnalysisState:
    """Where the out-of-process analyzer is for one artifact."""

    status: Literal["pending", "running", "ready", "unavailable", "failed"]
    reason: str | None  # over_size_cap, growing, timeout, nonzero_exit, ...
    exit_code: int | None
    report: Mapping[str, Any] | None
    analysed_bytes: int | None  # the complete-line prefix analysed


class AnalysisCache(Protocol):
    """``analysis_cache.AnalyzerRunner``.

    The analysis routes read :meth:`get`. While the state is ``pending``
    or ``running`` they raise :class:`NotReady` with the complete
    ``stormlog.studio.analysis`` document as ``state`` (enveloped by the route,
    with the snapshot's artifact block), and httpd serves it verbatim with
    202 and Retry-After. This is the only 202 in Studio's API; every other
    state of the analysis, and every index state, is answered with 200.
    """

    def get(self, rel: str, snapshot: IndexSnapshot) -> AnalysisState:
        """The analysis of this snapshot's file, starting one if none runs."""
        ...

    def close(self) -> None:
        """Kill the analyzer subprocess, if any."""
        ...


class DocumentCache(Protocol):
    """``cache.Documents``; keys hold path, index ID, generation, params."""

    def selection(
        self, key: tuple[str, ...], make: Callable[[], Selection]
    ) -> Selection:
        """The cached selection for ``key``, made once."""
        ...

    def document(
        self, key: tuple[str, ...], make: Callable[[], dict[str, Any]]
    ) -> dict[str, Any]:
        """The cached document for ``key``, made once."""
        ...


@dataclass(frozen=True)
class Limits:
    """Studio's bounds; sizes in bytes."""

    max_connections: int = 16
    head_bytes: int = 16 * 2**10
    body_bytes: int = 64 * 2**10
    deadline_s: float = 30.0
    long_deadline_s: float = 600.0
    open_indexes: int = 4
    index_memory_bytes: int = 768 * 2**20
    row_bytes: int = 256 * 2**20
    gap_bytes: int = 128 * 2**20
    error_message_bytes: int = 32 * 2**20
    sample_bytes: int = 32 * 2**20
    kept_bytes: int = 16 * 2**20
    kept_record_bytes: int = 64 * 2**10
    context_bytes: int = 16 * 2**20  # infer.context definitions the decoder holds
    line_bytes: int = 64 * 2**20
    scan_depth: int = 8
    scan_entries: int = 50_000
    scan_seconds: float = 10.0
    analysis_bytes: int = 128 * 2**20
    analysis_seconds: float = 300.0
    report_bytes: int = 16 * 2**20
    page_rows: int = 1_000
    points: int = 5_000
    bins: int = 200
    chunk_page: int = 10_000
    text_chars: int = 256
    cached_documents: int = 64
    cached_selections: int = 16
    max_cases: int = 200  # cases /artifact/cases summarises


@dataclass(frozen=True)
class LaunchOptions:
    """What ``cli`` builds from argv."""

    root: Path
    open_path: str | None
    host: str
    port: int
    open_browser: bool
    state_dir: Path
    log_requests: bool
    debug: bool
    limits: Limits = field(default_factory=Limits)


@dataclass(frozen=True)
class StudioContext:
    """Everything a route needs; built only by ``app.build_context``."""

    instance_id: str  # 32 hex characters
    version: str  # stormlog.__version__
    options: LaunchOptions
    root: WorkspaceRoot
    tokens: TokenStore
    indexes: IndexRegistry
    scanner: WorkspaceScanner
    analysis: AnalysisCache
    cache: DocumentCache
    pool: Executor  # the builder pool


# cli.main(argv, *, compose=None) takes one; the default imports app.
Composer = Callable[[LaunchOptions], tuple[StudioContext, list[Route]]]
