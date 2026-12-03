"""Selection-versus-baseline outlier comparison for Stormlog telemetry.

Given two sets of telemetry events, a selection (one rank, one time window,
one session, or the events behind one grouped issue) and a baseline, this
module ranks the event fields whose distributions differ most between them.

Every field gets a score in ``[0, 1]`` so categorical and numeric fields rank
on one scale:

* categorical fields use the total variation distance between the two value
  distributions, ``0.5 * sum(|p_selection(v) - p_baseline(v)|)``;
* numeric fields use the two-sample Kolmogorov-Smirnov statistic over present
  values, raised to the change in missing ratio when a field is present far
  more often on one side.

Scores are effect sizes, not significance tests. Telemetry samples form an
autocorrelated time series, so the independence that p-values assume does not
hold; trust is expressed instead through support counts and a ``confidence``
of ``high`` or ``low`` with reasons.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict, get_args

import numpy as np

from .correlation import DEFAULT_CORRELATION_WINDOW_NS
from .derived_fields import DerivedFields, compute_event_fields
from .formatting import format_bytes
from .issues import normalize_text_dimension, normalized_error_stem
from .telemetry import TelemetryEvent
from .telemetry_classification import event_backend, event_severity, is_alert_event

COMPARISON_FORMAT = "stormlog.outlier_comparison"
COMPARISON_SCHEMA_VERSION = 1
DEFAULT_MAX_VALUES = 50
DEFAULT_MIN_EVENTS = 30
DEFAULT_NEIGHBOR_WINDOW_NS = DEFAULT_CORRELATION_WINDOW_NS
MISSING_VALUE = "(missing)"
TOP_VALUE_COUNT = 5

ComparisonScope = Literal["rank", "window", "session", "fingerprint"]
FieldKind = Literal["categorical", "numeric"]
Confidence = Literal["high", "low"]

_FieldExtractor = Callable[[TelemetryEvent, DerivedFields], object]


def _metadata_value(key: str) -> _FieldExtractor:
    return lambda event, _derived: event.metadata.get(key)


def _attribute(name: str) -> _FieldExtractor:
    return lambda event, _derived: getattr(event, name)


def _derived(name: str) -> _FieldExtractor:
    return lambda _event, derived: derived.get(name)


def _collector_error_stem(event: TelemetryEvent, _derived: DerivedFields) -> object:
    error = event.metadata.get("collector_last_error")
    return None if error is None else normalized_error_stem(error)


def _context_text(event: TelemetryEvent, _derived: DerivedFields) -> object:
    # Alert contexts embed measurements ("High fragmentation: 40.1%"), so
    # raw text gives almost every alert its own value. Numbers and hex are
    # replaced as in issue fingerprints, keeping the rest of the message.
    return None if event.context is None else normalize_text_dimension(event.context)


def _hidden_gap_bytes(event: TelemetryEvent, _derived: DerivedFields) -> object:
    if event.device_used_bytes is None or event.allocator_reserved_bytes is None:
        return None
    return event.device_used_bytes - event.allocator_reserved_bytes


_CATEGORICAL_FIELDS: Mapping[str, _FieldExtractor] = {
    "event_type": _attribute("event_type"),
    "collector": _attribute("collector"),
    "backend": lambda event, _derived: event_backend(event),
    "severity": lambda event, _derived: event_severity(event),
    "is_alert": lambda event, _derived: is_alert_event(event),
    "collector_health_status": _metadata_value("collector_health_status"),
    "collector_last_error_stem": _collector_error_stem,
    "is_degraded_collector": _derived("is_degraded_collector"),
    "context": _context_text,
    "host": _attribute("host"),
    "device_id": _attribute("device_id"),
    "rank": _attribute("rank"),
    "local_rank": _attribute("local_rank"),
    "world_size": _attribute("world_size"),
}

_NUMERIC_FIELDS: Mapping[str, _FieldExtractor] = {
    "allocator_allocated_bytes": _attribute("allocator_allocated_bytes"),
    "allocator_reserved_bytes": _attribute("allocator_reserved_bytes"),
    "allocator_active_bytes": _attribute("allocator_active_bytes"),
    "allocator_inactive_bytes": _attribute("allocator_inactive_bytes"),
    "allocator_change_bytes": _attribute("allocator_change_bytes"),
    "device_used_bytes": _attribute("device_used_bytes"),
    "device_free_bytes": _attribute("device_free_bytes"),
    "hidden_gap_bytes": _hidden_gap_bytes,
    "allocator_gap_bytes": _derived("allocator_gap_bytes"),
    "utilization_ratio": _derived("utilization_ratio"),
    "fragmentation_ratio": _derived("fragmentation_ratio"),
    "allocator_cache_ratio": _derived("allocator_cache_ratio"),
    "collector_consecutive_failures": _metadata_value("collector_consecutive_failures"),
}

CATEGORICAL_FIELDS: tuple[str, ...] = tuple(_CATEGORICAL_FIELDS)
NUMERIC_FIELDS: tuple[str, ...] = tuple(_NUMERIC_FIELDS)
ELIGIBLE_FIELDS: tuple[str, ...] = CATEGORICAL_FIELDS + NUMERIC_FIELDS

# Fields fixed for a process that say where it ran. Rank and session scopes
# compare different processes, so these differ between the sides by
# construction (one rank per host or device, a rerun on another node) and
# would top the ranking without explaining anything. Each side's group
# summary lists their values instead. backend and collector are also fixed
# per process, but they say how memory was measured, not where, so a side
# measured differently stays visible in the ranking.
PLACEMENT_FIELDS: tuple[str, ...] = (
    "host",
    "device_id",
    "rank",
    "local_rank",
    "world_size",
)

# The fields that define each scope cannot explain its own selection.
SCOPE_DEFINING_FIELDS: Mapping[ComparisonScope, tuple[str, ...]] = {
    "rank": PLACEMENT_FIELDS,
    "window": (),
    "session": PLACEMENT_FIELDS,
    "fingerprint": (),
}

# A grouped issue is defined by its kind and fingerprint dimensions, so the
# fields they determine score about 1.0 on the issue's own events without
# explaining anything. Each dimension maps to the eligible fields it fixes;
# a dimension with no eligible counterpart maps to nothing.
_COLLECTOR_FIELDS = ("collector", "is_degraded_collector")
ISSUE_DIMENSION_FIELDS: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    "alert": {
        "event_type": ("event_type",),
        "severity": ("severity",),
        "collector": _COLLECTOR_FIELDS,
        "backend": ("backend",),
        "category": ("context",),
    },
    "collector_degradation": {
        "collector": _COLLECTOR_FIELDS,
        "backend": ("backend",),
        "health_status": ("collector_health_status",),
        "error_stem": ("collector_last_error_stem",),
    },
    "oom": {"backend": ("backend",), "reason": ()},
    "hidden_memory_anomaly": {
        "classification": (),
        "severity": (),
        "phase": (),
        "collector": _COLLECTOR_FIELDS,
        "backend": ("backend",),
    },
}
ISSUE_KIND_FIELDS: Mapping[str, tuple[str, ...]] = {"alert": ("is_alert",)}

# An OOM issue found from OOM error events has those error events as its
# hits, each carrying the out-of-memory message, so the event type, alert
# flag, severity and message are the same on every hit. Hits from a
# flight-recorder bundle are the ordinary samples before the dump, where
# these fields still vary, so they apply only when some hit is an event.
ISSUE_EVENT_HIT_FIELDS: Mapping[str, tuple[str, ...]] = {
    "oom": ("event_type", "is_alert", "severity", "context"),
}

# The raw counters each derived numeric field is computed from, as groups
# of alternatives: a collector that reports every counter of some group as
# partial leaves the derived field missing too. utilization_ratio divides
# the allocated bytes, or the device's used bytes when allocated is not
# available, by the device total, so it is missing only when the total is
# partial or both of the others are.
_DERIVED_FIELD_INPUTS: Mapping[str, tuple[tuple[str, ...], ...]] = {
    "hidden_gap_bytes": (("device_used_bytes",), ("allocator_reserved_bytes",)),
    "allocator_gap_bytes": (
        ("allocator_allocated_bytes",),
        ("allocator_reserved_bytes",),
    ),
    "utilization_ratio": (
        ("allocator_allocated_bytes", "device_used_bytes"),
        ("device_total_bytes",),
    ),
    "fragmentation_ratio": (
        ("allocator_inactive_bytes",),
        ("allocator_reserved_bytes",),
    ),
    "allocator_cache_ratio": (
        ("allocator_allocated_bytes",),
        ("allocator_reserved_bytes",),
    ),
}

_REQUIRED_SCOPE_ARGUMENTS: Mapping[ComparisonScope, tuple[str, ...]] = {
    "rank": ("rank",),
    "window": ("session_id", "time_start_ns", "time_end_ns"),
    "session": ("session_id",),
    "fingerprint": ("fingerprint_id",),
}

# The selection arguments each scope applies. Any other selection argument
# would be ignored by the split, so it is rejected instead of echoed back as
# if it had narrowed the comparison.
SCOPE_ARGUMENTS: Mapping[ComparisonScope, tuple[str, ...]] = {
    "rank": ("rank", "session_id", "job_id"),
    "window": ("session_id", "rank", "time_start_ns", "time_end_ns", "job_id"),
    "session": ("session_id", "baseline_session_ids", "job_id"),
    "fingerprint": ("fingerprint_id", "window_ns", "job_id"),
}
_SELECTION_ARGUMENTS: tuple[str, ...] = (
    "session_id",
    "job_id",
    "rank",
    "time_start_ns",
    "time_end_ns",
    "baseline_session_ids",
    "fingerprint_id",
    "window_ns",
)


@dataclass(frozen=True)
class ComparisonFilter:
    """Selection, baseline and tuning knobs for one outlier comparison.

    ``scope`` picks the selection. ``rank`` selects ``rank`` against the other
    ranks, optionally within ``session_id`` and ``job_id``. ``window`` selects
    ``[time_start_ns, time_end_ns)`` of ``session_id`` (and ``rank``) against
    the rest of it. ``session`` selects ``session_id`` against
    ``baseline_session_ids``, or every other session (within ``job_id``) when
    that is empty. ``fingerprint`` selects the events behind the grouped issue
    ``fingerprint_id`` against the events of the same session within
    ``window_ns`` (default 60 s) of a hit. A selection argument the scope does
    not use (see ``SCOPE_ARGUMENTS``) raises ``ValueError``.

    ``fields`` restricts the comparison to some eligible fields,
    ``max_values`` is the distinct-value count above which a categorical field
    is skipped, ``min_events`` the support below which a result is low
    confidence, and ``limit`` keeps only the highest scoring fields. Invalid
    combinations raise ``ValueError``.
    """

    scope: ComparisonScope
    session_id: str | None = None
    job_id: str | None = None
    rank: int | None = None
    time_start_ns: int | None = None
    time_end_ns: int | None = None
    baseline_session_ids: tuple[str, ...] = ()
    fingerprint_id: str | None = None
    window_ns: int | None = None
    fields: tuple[str, ...] = ()
    max_values: int = DEFAULT_MAX_VALUES
    min_events: int = DEFAULT_MIN_EVENTS
    limit: int | None = None

    def __post_init__(self) -> None:
        if self.scope not in get_args(ComparisonScope):
            raise ValueError(
                f"scope must be one of {', '.join(get_args(ComparisonScope))}"
            )
        missing = [
            name
            for name in _REQUIRED_SCOPE_ARGUMENTS[self.scope]
            if getattr(self, name) is None
        ]
        if missing:
            raise ValueError(f"{self.scope} scope requires {', '.join(missing)}")
        self._validate_scope_arguments()
        _validate_tuning(
            fields=self.fields,
            max_values=self.max_values,
            min_events=self.min_events,
            limit=self.limit,
        )

    @property
    def neighbor_window_ns(self) -> int:
        """Return ``window_ns``, or its default when it was not set."""
        return DEFAULT_NEIGHBOR_WINDOW_NS if self.window_ns is None else self.window_ns

    def applied_criteria(self) -> dict[str, Any]:
        """Return the arguments the comparison applies, to echo in its result.

        Selection arguments the scope uses are listed when set, and the
        neighbor window always in fingerprint scope. ``max_values`` and
        ``min_events`` are always listed, ``fields`` and ``limit`` when set.
        """
        criteria: dict[str, Any] = {"scope": self.scope}
        for name in SCOPE_ARGUMENTS[self.scope]:
            value = getattr(self, name)
            if value is not None and value != ():
                criteria[name] = list(value) if isinstance(value, tuple) else value
        if self.scope == "fingerprint":
            criteria["window_ns"] = self.neighbor_window_ns
        if self.fields:
            criteria["fields"] = list(self.fields)
        criteria["max_values"] = self.max_values
        criteria["min_events"] = self.min_events
        if self.limit is not None:
            criteria["limit"] = self.limit
        return criteria

    def _unused_arguments(self) -> list[str]:
        return [
            name
            for name in _SELECTION_ARGUMENTS
            if name not in SCOPE_ARGUMENTS[self.scope]
            and getattr(self, name) not in (None, ())
        ]

    def _validate_scope_arguments(self) -> None:
        unused = self._unused_arguments()
        if unused:
            raise ValueError(f"{self.scope} scope does not use {', '.join(unused)}")
        if (
            self.time_start_ns is not None
            and self.time_end_ns is not None
            and self.time_start_ns >= self.time_end_ns
        ):
            raise ValueError("time_start_ns must be earlier than time_end_ns")
        if self.session_id is not None and self.session_id in self.baseline_session_ids:
            raise ValueError("the selected session cannot also be a baseline session")
        if self.window_ns is not None and self.window_ns <= 0:
            raise ValueError("window_ns must be > 0")


@dataclass(frozen=True)
class ComparisonGroup:
    """Size, identity and placement of one side of a comparison.

    ``hosts``, ``device_ids``, ``ranks``, ``local_ranks`` and ``world_sizes``
    list the distinct values of the placement fields, which rank and session
    scopes do not rank.
    """

    event_count: int
    session_ids: tuple[str, ...] = ()
    ranks: tuple[int, ...] = ()
    start_ns: int | None = None
    end_ns: int | None = None
    hosts: tuple[str, ...] = ()
    device_ids: tuple[int, ...] = ()
    local_ranks: tuple[int, ...] = ()
    world_sizes: tuple[int, ...] = ()

    def placement(self) -> dict[str, tuple[object, ...]]:
        """Return the distinct values of each placement field."""
        return {
            "host": self.hosts,
            "device_id": self.device_ids,
            "rank": self.ranks,
            "local_rank": self.local_ranks,
            "world_size": self.world_sizes,
        }

    def as_dict(self) -> dict[str, Any]:
        """Serialize the group to a JSON-safe dictionary."""
        return {
            "event_count": self.event_count,
            "session_ids": list(self.session_ids),
            "ranks": list(self.ranks),
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "hosts": list(self.hosts),
            "device_ids": list(self.device_ids),
            "local_ranks": list(self.local_ranks),
            "world_sizes": list(self.world_sizes),
        }


@dataclass(frozen=True)
class ValueShare:
    """How often one categorical value appears on each side."""

    value: str
    selection_count: int
    baseline_count: int
    selection_share: float
    baseline_share: float

    @property
    def delta(self) -> float:
        """Selection share minus baseline share."""
        return self.selection_share - self.baseline_share

    def as_dict(self) -> dict[str, Any]:
        """Serialize the value share to a JSON-safe dictionary."""
        return {
            "value": self.value,
            "selection_count": self.selection_count,
            "baseline_count": self.baseline_count,
            "selection_share": self.selection_share,
            "baseline_share": self.baseline_share,
            "delta": self.delta,
        }


@dataclass(frozen=True)
class FieldComparison:
    """How strongly one field separates the selection from the baseline.

    ``top_values`` is set for categorical fields; the median and p95 pairs
    are set for numeric fields, and ``statistic`` holds their
    Kolmogorov-Smirnov statistic over present values, so a reader can tell
    whether the score came from the values or from the missing ratios.
    """

    field: str
    kind: FieldKind
    score: float
    confidence: Confidence
    reasons: tuple[str, ...]
    selection_present: int
    baseline_present: int
    selection_missing_ratio: float
    baseline_missing_ratio: float
    top_values: tuple[ValueShare, ...] = ()
    selection_median: float | None = None
    baseline_median: float | None = None
    selection_p95: float | None = None
    baseline_p95: float | None = None
    statistic: float | None = None

    @property
    def missing_delta(self) -> float:
        """Absolute difference between the two sides' missing ratios."""
        return abs(self.selection_missing_ratio - self.baseline_missing_ratio)

    def as_dict(self) -> dict[str, Any]:
        """Serialize the field comparison to a JSON-safe dictionary."""
        return {
            "field": self.field,
            "kind": self.kind,
            "score": self.score,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "selection_present": self.selection_present,
            "baseline_present": self.baseline_present,
            "selection_missing_ratio": self.selection_missing_ratio,
            "baseline_missing_ratio": self.baseline_missing_ratio,
            "top_values": [value.as_dict() for value in self.top_values],
            "selection_median": self.selection_median,
            "baseline_median": self.baseline_median,
            "selection_p95": self.selection_p95,
            "baseline_p95": self.baseline_p95,
            "statistic": self.statistic,
        }


@dataclass(frozen=True)
class SkippedField:
    """An eligible field left out of the ranking, and why."""

    field: str
    reason: Literal["high_cardinality", "constant", "no_data"]
    distinct_values: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Serialize the skipped field to a JSON-safe dictionary."""
        return {
            "field": self.field,
            "reason": self.reason,
            "distinct_values": self.distinct_values,
        }


@dataclass(frozen=True)
class ComparisonResult:
    """Ranked fields that separate a selection from its baseline.

    ``excluded_fields`` lists the eligible fields left out because the
    scope or the compared issue defines them.
    """

    scope: ComparisonScope
    selection: ComparisonGroup
    baseline: ComparisonGroup
    fields: Sequence[FieldComparison] = ()
    skipped: Sequence[SkippedField] = ()
    criteria: Mapping[str, Any] = field(default_factory=dict)
    warnings: Sequence[str] = ()
    excluded_fields: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Serialize the result to a JSON-safe dictionary."""
        return {
            "format": COMPARISON_FORMAT,
            "schema_version": COMPARISON_SCHEMA_VERSION,
            "scope": self.scope,
            "criteria": dict(self.criteria),
            "selection": self.selection.as_dict(),
            "baseline": self.baseline.as_dict(),
            "fields": [row.as_dict() for row in self.fields],
            "skipped": [row.as_dict() for row in self.skipped],
            "excluded_fields": list(self.excluded_fields),
            "warnings": list(self.warnings),
        }


def empty_side_reasons(
    filters: ComparisonFilter,
    selection: Sequence[TelemetryEvent],
    baseline: Sequence[TelemetryEvent],
) -> dict[str, str]:
    """Name the filter that left each empty side of a comparison empty.

    Covers the ``rank``, ``window`` and ``session`` scopes; fingerprint scope
    reports unmatched issue hits itself, and an empty baseline through
    :func:`fingerprint_empty_reasons`.

    Returns:
        A reason per empty side, keyed ``selection`` or ``baseline``.
    """
    if filters.scope == "fingerprint" or (selection and baseline):
        return {}
    where = _limits_label(filters)
    if not selection and not baseline and filters.scope != "session":
        # Both sides come from one pool of events, and nothing passed its limits.
        reason = f"no events{where}"
        return {"selection": reason, "baseline": reason}
    reasons = dict(
        zip(("selection", "baseline"), _SIDE_REASONS[filters.scope](filters, where))
    )
    if selection:
        del reasons["selection"]
    if baseline:
        del reasons["baseline"]
    return reasons


def fingerprint_empty_reasons(
    split: FingerprintSplit, window_ns: int
) -> dict[str, str]:
    """Say why a fingerprint comparison found its issue's events but no baseline.

    An empty selection is reported as unmatched issue hits instead.

    Args:
        split: The split of the issue's events and their neighbors.
        window_ns: The neighbor window the split used.

    Returns:
        ``{"baseline": reason}`` when the selection has events and the
        baseline has none, otherwise an empty mapping.
    """
    if not split.selection or split.baseline:
        return {}
    if split.spanned_hits == split.hit_count - split.unmatched_hits:
        # Every matched hit was matched by its span. The same window sets
        # the span before an OOM bundle and the reach around it, so when the
        # session's events all lie in that span they are all selected and
        # nothing is left to compare against. When a hit also selected
        # events exactly, those may have no neighbors for another reason.
        return {
            "baseline": (
                "the span before an OOM bundle took every event near it "
                f"(window_ns={window_ns}); a --window-ns shorter than the "
                "events before the dump leaves the earlier ones as the "
                "baseline"
            )
        }
    return {
        "baseline": (
            "no other event of the issue's sessions lies within "
            f"window_ns={window_ns} of its events"
        )
    }


def _limits_label(filters: ComparisonFilter) -> str:
    parts = []
    if filters.session_id is not None and filters.scope != "session":
        parts.append(f" in session {filters.session_id}")
    if filters.rank is not None and filters.scope == "window":
        parts.append(f" of rank {filters.rank}")
    if filters.job_id is not None:
        parts.append(f" with job_id {filters.job_id}")
    return "".join(parts)


def _rank_reasons(filters: ComparisonFilter, where: str) -> tuple[str, str]:
    return (
        f"no events have rank {filters.rank}{where}",
        f"no events have a rank other than {filters.rank}{where}",
    )


def _window_reasons(filters: ComparisonFilter, where: str) -> tuple[str, str]:
    span = f"[{filters.time_start_ns}, {filters.time_end_ns})"
    return (
        f"no events{where} fall in {span}",
        f"every event{where} falls in {span}",
    )


def _session_reasons(filters: ComparisonFilter, where: str) -> tuple[str, str]:
    if filters.baseline_session_ids:
        baseline = (
            f"no events in baseline sessions "
            f"{', '.join(filters.baseline_session_ids)}{where}"
        )
    else:
        baseline = f"no session other than {filters.session_id} has events{where}"
    return f"no events in session {filters.session_id}{where}", baseline


_SIDE_REASONS: Mapping[
    ComparisonScope, Callable[[ComparisonFilter, str], tuple[str, str]]
] = {
    "rank": _rank_reasons,
    "window": _window_reasons,
    "session": _session_reasons,
}


def split_events(
    filters: ComparisonFilter,
    events: Sequence[TelemetryEvent],
) -> tuple[list[TelemetryEvent], list[TelemetryEvent]]:
    """Split events into the selection and baseline a filter describes.

    Handles the ``rank``, ``window`` and ``session`` scopes. ``fingerprint``
    scope needs issue evidence; use :func:`split_fingerprint_events`.

    Args:
        filters: The comparison to run.
        events: Candidate events, already loaded.

    Returns:
        The selected events and the baseline events, in input order. Events
        outside the filter's session, rank or job limits are in neither.

    Raises:
        ValueError: If called with ``fingerprint`` scope.
    """
    if filters.scope == "fingerprint":
        raise ValueError("fingerprint scope needs issue evidence")
    selection: list[TelemetryEvent] = []
    baseline: list[TelemetryEvent] = []
    for event in events:
        if not _within_limits(filters, event):
            continue
        side = _side(filters, event)
        if side is not None:
            (selection if side else baseline).append(event)
    return selection, baseline


def _within_limits(filters: ComparisonFilter, event: TelemetryEvent) -> bool:
    if filters.job_id is not None and event.job_id != filters.job_id:
        return False
    if filters.scope == "rank":
        return filters.session_id is None or event.session_id == filters.session_id
    if filters.scope == "window":
        return event.session_id == filters.session_id and (
            filters.rank is None or event.rank == filters.rank
        )
    return True


def _side(filters: ComparisonFilter, event: TelemetryEvent) -> bool | None:
    """Return True for the selection, False for the baseline, None for neither."""
    if filters.scope == "rank":
        return event.rank == filters.rank
    if filters.scope == "window":
        start, end = filters.time_start_ns, filters.time_end_ns
        if start is None or end is None:
            return None
        return start <= event.timestamp_ns < end
    if event.session_id == filters.session_id:
        return True
    if filters.baseline_session_ids:
        return False if event.session_id in filters.baseline_session_ids else None
    return False


@dataclass(frozen=True)
class IssueHit:
    """Where one piece of issue evidence lies in the telemetry.

    A hit names the events it stands for in one of two ways. Exact events
    are ``(rank, timestamp_ns)`` pairs within ``session_id``: ``event_keys``
    when the evidence lists the events it covers itself (an OOM
    flight-recorder bundle keeps the events it captured), otherwise the
    hit's own ``rank`` and ``timestamp_ns`` unless ``span`` is set. A
    ``None`` rank matches any rank. When no exact event is in the telemetry
    and ``span`` is set, the hit stands for the session's events (of
    ``rank``, when known) in ``[span[0], span[1])`` instead.
    """

    session_id: str | None
    timestamp_ns: int | None
    rank: int | None = None
    event_keys: frozenset[tuple[int | None, int]] = frozenset()
    span: tuple[int, int] | None = None

    def exact_keys(self) -> frozenset[tuple[int | None, int]]:
        """Return the ``(rank, timestamp_ns)`` of the events the hit names."""
        if self.event_keys:
            return self.event_keys
        if self.timestamp_ns is None or self.span is not None:
            return frozenset()
        return frozenset({(self.rank, self.timestamp_ns)})

    def covers_in_span(self, event: TelemetryEvent) -> bool:
        """Return whether ``event`` falls in the hit's fallback span."""
        if self.span is None or event.session_id != self.session_id:
            return False
        if self.rank is not None and event.rank != self.rank:
            return False
        return self.span[0] <= event.timestamp_ns < self.span[1]


@dataclass(frozen=True)
class FingerprintSplit:
    """One issue's events, their neighbors, and how many hits found none.

    ``spanned_hits`` counts the hits that matched no event exactly and stand
    for the events in their span instead.
    """

    selection: list[TelemetryEvent]
    baseline: list[TelemetryEvent]
    hit_count: int
    unmatched_hits: int
    spanned_hits: int = 0


def split_fingerprint_events(
    events: Sequence[TelemetryEvent],
    hits: Iterable[IssueHit],
    *,
    window_ns: int = DEFAULT_NEIGHBOR_WINDOW_NS,
) -> FingerprintSplit:
    """Split events into one issue's hits and their neighboring events.

    Args:
        events: Candidate events, already loaded.
        hits: Where each piece of issue evidence lies. Hits without a session
            or timestamp cannot be matched to telemetry and count as
            unmatched.
        window_ns: How far before the first and after the last event a hit
            selected a neighbor may be.

    Returns:
        The events the hits stand for, the other events of the same sessions
        within ``window_ns`` of a hit, and the number of hits that matched no
        event.
    """
    all_hits = list(hits)
    located = _located_hits(all_hits)
    sessions = {hit.session_id for hit in located}
    candidates = [event for event in events if event.session_id in sessions]
    matched = _match_exact_hits(candidates, located)
    spanned = _match_span_hits(candidates, located, matched)
    selected = {index for indices in matched.values() for index in indices}
    reach = _hit_reach(candidates, located, matched, window_ns)
    selection: list[TelemetryEvent] = []
    baseline: list[TelemetryEvent] = []
    for index, event in enumerate(candidates):
        if index in selected:
            selection.append(event)
        elif _within_reach(reach, event):
            baseline.append(event)
    return FingerprintSplit(
        selection=selection,
        baseline=baseline,
        hit_count=len(all_hits),
        unmatched_hits=len(all_hits) - len(matched),
        spanned_hits=spanned,
    )


def _located_hits(hits: Sequence[IssueHit]) -> list[IssueHit]:
    """Return the hits that carry both a session and a timestamp."""
    return [
        hit
        for hit in hits
        if hit.session_id is not None and hit.timestamp_ns is not None
    ]


def _match_exact_hits(
    candidates: Sequence[TelemetryEvent], hits: Sequence[IssueHit]
) -> dict[int, list[int]]:
    """Return, per hit that names an event exactly, the indices it selects."""
    hits_by_key: dict[tuple[str | None, int | None, int], list[int]] = defaultdict(list)
    for hit_index, hit in enumerate(hits):
        for rank, timestamp_ns in hit.exact_keys():
            hits_by_key[(hit.session_id, rank, timestamp_ns)].append(hit_index)
    matched: dict[int, list[int]] = defaultdict(list)
    for index, event in enumerate(candidates):
        found = hits_by_key.get(
            (event.session_id, event.rank, event.timestamp_ns), []
        ) + hits_by_key.get((event.session_id, None, event.timestamp_ns), [])
        for hit_index in found:
            matched[hit_index].append(index)
    return dict(matched)


def _match_span_hits(
    candidates: Sequence[TelemetryEvent],
    hits: Sequence[IssueHit],
    matched: dict[int, list[int]],
) -> int:
    """Add the span events of each hit no exact event matched to ``matched``.

    Returns:
        How many hits were matched by their span.
    """
    spanned = 0
    timelines: dict[str | None, _Timeline] | None = None
    for hit_index, hit in enumerate(hits):
        if hit_index in matched or hit.span is None:
            continue
        if timelines is None:
            timelines = _session_timelines(candidates)
        times, indices = timelines.get(hit.session_id, ([], []))
        # Bisect to the span with its end included; covers_in_span decides
        # the bounds and the rank.
        first = bisect_left(times, hit.span[0])
        last = bisect_right(times, hit.span[1])
        covered = [
            index
            for index in indices[first:last]
            if hit.covers_in_span(candidates[index])
        ]
        if covered:
            matched[hit_index] = covered
            spanned += 1
    return spanned


_Timeline = tuple[list[int], list[int]]


def _session_timelines(
    candidates: Sequence[TelemetryEvent],
) -> dict[str | None, _Timeline]:
    """Return, per session, its event timestamps in order and their indices."""
    by_session: dict[str | None, list[tuple[int, int]]] = defaultdict(list)
    for index, event in enumerate(candidates):
        by_session[event.session_id].append((event.timestamp_ns, index))
    timelines: dict[str | None, _Timeline] = {}
    for session_id, entries in by_session.items():
        entries.sort()
        timelines[session_id] = (
            [timestamp for timestamp, _index in entries],
            [index for _timestamp, index in entries],
        )
    return timelines


_Reach = tuple[list[int], list[int]]


def _hit_reach(
    candidates: Sequence[TelemetryEvent],
    hits: Sequence[IssueHit],
    matched: Mapping[int, list[int]],
    window_ns: int,
) -> dict[str | None, _Reach]:
    """Return, per session, the merged time ranges a neighbor may lie in.

    A hit reaches ``window_ns`` before the first and after the last event it
    selected, so evidence that names events missing from the telemetry, or a
    span with no events near its ends, does not widen the baseline. Each
    session maps to the sorted starts and the matching ends of
    non-overlapping, inclusive ranges.
    """
    ranges: dict[str | None, list[tuple[int, int]]] = defaultdict(list)
    for hit_index, indices in matched.items():
        times = [candidates[index].timestamp_ns for index in indices]
        ranges[hits[hit_index].session_id].append(
            (min(times) - window_ns, max(times) + window_ns)
        )
    return {session: _merge_ranges(spans) for session, spans in ranges.items()}


def _merge_ranges(ranges: list[tuple[int, int]]) -> _Reach:
    starts: list[int] = []
    ends: list[int] = []
    for start, end in sorted(ranges):
        if ends and start <= ends[-1]:
            ends[-1] = max(ends[-1], end)
        else:
            starts.append(start)
            ends.append(end)
    return starts, ends


def _within_reach(reach: Mapping[str | None, _Reach], event: TelemetryEvent) -> bool:
    starts, ends = reach.get(event.session_id, ([], []))
    index = bisect_right(starts, event.timestamp_ns) - 1
    return index >= 0 and event.timestamp_ns <= ends[index]


def describe_difference(row: FieldComparison) -> str:
    """Return a one-line, human-readable summary of a field's difference.

    Categorical fields show the value whose share changed most. Numeric
    fields describe what earned their score: the two medians (in bytes for
    byte counters) when the values differ more than the missing ratios do,
    the missing ratios when those differ more or one side has no values, and
    both, medians first, when the two are equal and above zero.
    """
    if row.top_values:
        top = row.top_values[0]
        return f"{top.value}: {top.selection_share:.0%} vs {top.baseline_share:.0%}"
    missing = (
        f"missing {row.selection_missing_ratio:.0%} "
        f"vs {row.baseline_missing_ratio:.0%}"
    )
    if row.selection_median is None or row.baseline_median is None:
        return missing
    medians = (
        f"median {_format_value(row.field, row.selection_median)} "
        f"vs {_format_value(row.field, row.baseline_median)}"
    )
    statistic = row.score if row.statistic is None else row.statistic
    if math.isclose(row.missing_delta, statistic, abs_tol=1e-9):
        return f"{medians}; {missing}" if statistic > 0 else medians
    return missing if row.missing_delta > statistic else medians


def _format_value(name: str, value: float) -> str:
    if name.endswith("_bytes"):
        return format_bytes(round(value))
    return f"{value:.3g}"


def describe_events(events: Sequence[TelemetryEvent]) -> ComparisonGroup:
    """Summarize the sessions, placement and time span a set of events covers."""
    if not events:
        return ComparisonGroup(event_count=0)
    timestamps = [event.timestamp_ns for event in events]
    return ComparisonGroup(
        event_count=len(events),
        session_ids=tuple(sorted({event.session_id for event in events})),
        ranks=tuple(sorted({event.rank for event in events})),
        start_ns=min(timestamps),
        end_ns=max(timestamps),
        hosts=tuple(sorted({event.host for event in events})),
        device_ids=tuple(sorted({event.device_id for event in events})),
        local_ranks=tuple(sorted({event.local_rank for event in events})),
        world_sizes=tuple(sorted({event.world_size for event in events})),
    )


def describe_placement(group: ComparisonGroup, *, max_values: int = 8) -> str:
    """Return a one-line summary of where a side's events ran.

    Each placement field lists its distinct values, up to ``max_values`` of
    them and then how many more there are.
    """
    parts = []
    for name, values in group.placement().items():
        shown = ", ".join(str(value) for value in values[:max_values])
        extra = len(values) - max_values
        parts.append(
            f"{name} {shown or '-'}" + (f" (+{extra} more)" if extra > 0 else "")
        )
    return "; ".join(parts)


def compare_events(
    selection: Sequence[TelemetryEvent],
    baseline: Sequence[TelemetryEvent],
    *,
    scope: ComparisonScope,
    fields: Sequence[str] = (),
    max_values: int = DEFAULT_MAX_VALUES,
    min_events: int = DEFAULT_MIN_EVENTS,
    limit: int | None = None,
    criteria: Mapping[str, Any] | None = None,
    warnings: Sequence[str] = (),
    excluded_fields: Sequence[str] = (),
    empty_reasons: Mapping[str, str] | None = None,
) -> ComparisonResult:
    """Rank the fields whose distributions differ most between two event sets.

    Args:
        selection: The events under suspicion.
        baseline: The events they are compared against.
        scope: The scope that produced the two sets. Fields that define it
            (for example ``rank`` in rank scope) are not compared.
        fields: Restricts the comparison to these eligible fields. Empty
            compares every eligible field.
        max_values: Categorical fields with more distinct values than this
            are skipped as high cardinality.
        min_events: Sides or fields with fewer events than this are marked
            low confidence.
        limit: Keeps only the highest scoring fields.
        criteria: Echoed back in the result so it can be reproduced.
        warnings: Caller warnings to carry into the result.
        excluded_fields: Further fields not to compare, beyond those the
            scope defines; fingerprint scope passes the fields that define
            the compared issue (see :func:`issue_defining_fields`).
        empty_reasons: Why a side is empty, keyed ``selection`` or
            ``baseline``, added to its warning (see
            :func:`empty_side_reasons`).

    Returns:
        The ranked comparison. Either side being empty yields no fields and
        a warning rather than an error.

    Raises:
        ValueError: If a field is not eligible or a tuning value is invalid.
    """
    _validate_tuning(
        fields=fields, max_values=max_values, min_events=min_events, limit=limit
    )
    excluded = _excluded_fields(scope, excluded_fields)
    all_warnings = (
        list(warnings)
        + _size_warnings(len(selection), len(baseline), min_events, empty_reasons)
        + _excluded_request_warnings(fields, excluded)
    )
    ranked: list[FieldComparison] = []
    skipped: list[SkippedField] = []
    if selection and baseline:
        ranked, skipped = _rank_fields(
            _field_table(selection),
            _field_table(baseline),
            names=_compared_fields(fields, excluded),
            max_values=max_values,
            min_events=min_events,
        )
    return ComparisonResult(
        scope=scope,
        selection=describe_events(selection),
        baseline=describe_events(baseline),
        fields=ranked[:limit] if limit is not None else ranked,
        skipped=skipped,
        criteria=dict(criteria or {}),
        warnings=all_warnings,
        excluded_fields=excluded,
    )


def _validate_tuning(
    *,
    fields: Sequence[str],
    max_values: int,
    min_events: int,
    limit: int | None,
) -> None:
    unknown = sorted(set(fields) - set(ELIGIBLE_FIELDS))
    if unknown:
        raise ValueError(
            f"unknown comparison field(s): {', '.join(unknown)}; "
            f"choose from {', '.join(ELIGIBLE_FIELDS)}"
        )
    if max_values < 1:
        raise ValueError("max_values must be >= 1")
    if min_events < 1:
        raise ValueError("min_events must be >= 1")
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")


def _size_warnings(
    selected: int,
    baseline: int,
    min_events: int,
    empty_reasons: Mapping[str, str] | None,
) -> list[str]:
    warnings: list[str] = []
    for side, count in (("selection", selected), ("baseline", baseline)):
        reason = (empty_reasons or {}).get(side)
        if count == 0:
            detail = f" ({reason})" if reason else ""
            warnings.append(f"{side} has no events{detail}; nothing to compare")
        elif count < min_events:
            warnings.append(
                f"{side} has {count} events, fewer than min_events={min_events}; "
                "every field is low confidence"
            )
    return warnings


def issue_defining_fields(
    kind: str, dimensions: Mapping[str, Any], *, event_hits: bool = False
) -> tuple[str, ...]:
    """Return the eligible fields a grouped issue's fingerprint determines.

    Every hit of an issue shares its kind and fingerprint dimensions, so the
    fields they fix separate the issue's events from their neighbors by
    definition. A collector-degradation issue also lists the counters its
    collector reported as partial; those, and the derived fields computed
    from them, are missing on its events by definition.

    Args:
        kind: The issue kind, such as ``alert`` or ``oom``.
        dimensions: The fingerprint dimensions of the issue.
        event_hits: Whether every hit of the issue is a telemetry event
            itself rather than a flight-recorder bundle. An OOM issue found
            only from OOM error events then also fixes the fields in
            :data:`ISSUE_EVENT_HIT_FIELDS`. One bundle hit is enough to keep
            them: the bundle's events are the ordinary samples before its
            dump, where those fields still vary.

    Returns:
        The fields to leave out, in eligible-field order.
    """
    defined = set(ISSUE_KIND_FIELDS.get(kind, ()))
    if event_hits:
        defined.update(ISSUE_EVENT_HIT_FIELDS.get(kind, ()))
    for dimension, names in ISSUE_DIMENSION_FIELDS.get(kind, {}).items():
        if dimension in dimensions:
            defined.update(names)
    if kind == "collector_degradation":
        defined.update(_partial_counter_fields(dimensions.get("partial_fields")))
    return tuple(name for name in ELIGIBLE_FIELDS if name in defined)


def _partial_counter_fields(partial: object) -> set[str]:
    if not isinstance(partial, (list, tuple)):
        return set()
    counters = {str(name) for name in partial}
    derived = {
        name
        for name, groups in _DERIVED_FIELD_INPUTS.items()
        if any(counters.issuperset(group) for group in groups)
    }
    return counters.intersection(ELIGIBLE_FIELDS) | derived


def _excluded_fields(scope: ComparisonScope, extra: Sequence[str]) -> tuple[str, ...]:
    excluded = set(SCOPE_DEFINING_FIELDS[scope]) | set(extra)
    return tuple(name for name in ELIGIBLE_FIELDS if name in excluded)


def _excluded_request_warnings(
    fields: Sequence[str], excluded: Sequence[str]
) -> list[str]:
    left_out = [name for name in ELIGIBLE_FIELDS if name in fields and name in excluded]
    if not left_out:
        return []
    return [
        f"not compared because the selection is defined by it: {', '.join(left_out)}"
    ]


def _compared_fields(fields: Sequence[str], excluded: Sequence[str]) -> list[str]:
    requested = set(fields) if fields else set(ELIGIBLE_FIELDS)
    return [name for name in ELIGIBLE_FIELDS if name in requested - set(excluded)]


def _field_table(events: Sequence[TelemetryEvent]) -> dict[str, list[object]]:
    extractors = {**_CATEGORICAL_FIELDS, **_NUMERIC_FIELDS}
    table: dict[str, list[object]] = {name: [] for name in extractors}
    for event in events:
        derived = compute_event_fields(event)
        for name, extract in extractors.items():
            table[name].append(extract(event, derived))
    return table


def _rank_fields(
    selection: Mapping[str, list[object]],
    baseline: Mapping[str, list[object]],
    *,
    names: Sequence[str],
    max_values: int,
    min_events: int,
) -> tuple[list[FieldComparison], list[SkippedField]]:
    ranked: list[FieldComparison] = []
    skipped: list[SkippedField] = []
    for name in names:
        if name in _CATEGORICAL_FIELDS:
            outcome = _categorical_comparison(
                name, selection[name], baseline[name], max_values, min_events
            )
        else:
            outcome = _numeric_comparison(
                name, selection[name], baseline[name], min_events
            )
        if isinstance(outcome, SkippedField):
            skipped.append(outcome)
        else:
            ranked.append(outcome)
    ranked.sort(key=lambda row: (-row.score, row.field))
    return ranked, skipped


def _category(value: object) -> str:
    if value is None:
        return MISSING_VALUE
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _categorical_comparison(
    name: str,
    selection: Sequence[object],
    baseline: Sequence[object],
    max_values: int,
    min_events: int,
) -> FieldComparison | SkippedField:
    selected = Counter(_category(value) for value in selection)
    reference = Counter(_category(value) for value in baseline)
    values = sorted(selected.keys() | reference.keys())
    if len(values) > max_values:
        return SkippedField(name, "high_cardinality", distinct_values=len(values))
    if len(values) == 1:
        return SkippedField(name, "constant", distinct_values=1)
    shares = [
        ValueShare(
            value=value,
            selection_count=selected[value],
            baseline_count=reference[value],
            selection_share=selected[value] / len(selection),
            baseline_share=reference[value] / len(baseline),
        )
        for value in values
    ]
    shares.sort(
        key=lambda share: (
            -abs(share.delta),
            share.delta < 0,
            share.value == MISSING_VALUE,
            share.value,
        )
    )
    return FieldComparison(
        field=name,
        kind="categorical",
        score=0.5 * sum(abs(share.delta) for share in shares),
        **_support(
            selection_size=len(selection),
            baseline_size=len(baseline),
            selection_present=sum(value is not None for value in selection),
            baseline_present=sum(value is not None for value in baseline),
            min_events=min_events,
            check_sparse=False,
        ),
        top_values=tuple(shares[:TOP_VALUE_COUNT]),
    )


def _numeric_values(values: Sequence[object]) -> np.ndarray:
    present = [
        float(value)
        for value in values
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ]
    return np.asarray(present, dtype=float)


def _numeric_comparison(
    name: str,
    selection: Sequence[object],
    baseline: Sequence[object],
    min_events: int,
) -> FieldComparison | SkippedField:
    selected = _numeric_values(selection)
    reference = _numeric_values(baseline)
    if selected.size == 0 and reference.size == 0:
        return SkippedField(name, "no_data")
    support = _support(
        selection_size=len(selection),
        baseline_size=len(baseline),
        selection_present=int(selected.size),
        baseline_present=int(reference.size),
        min_events=min_events,
        check_sparse=True,
    )
    missing_delta = abs(
        support["selection_missing_ratio"] - support["baseline_missing_ratio"]
    )
    combined = np.concatenate([selected, reference])
    if missing_delta == 0 and np.ptp(combined) == 0:
        return SkippedField(name, "constant", distinct_values=1)
    statistic = (
        ks_statistic(selected, reference) if selected.size and reference.size else 0.0
    )
    return FieldComparison(
        field=name,
        kind="numeric",
        score=max(statistic, missing_delta),
        statistic=statistic,
        **support,
        selection_median=_percentile(selected, 50),
        baseline_median=_percentile(reference, 50),
        selection_p95=_percentile(selected, 95),
        baseline_p95=_percentile(reference, 95),
    )


class _Support(TypedDict):
    confidence: Confidence
    reasons: tuple[str, ...]
    selection_present: int
    baseline_present: int
    selection_missing_ratio: float
    baseline_missing_ratio: float


def _support(
    *,
    selection_size: int,
    baseline_size: int,
    selection_present: int,
    baseline_present: int,
    min_events: int,
    check_sparse: bool,
) -> _Support:
    reasons: list[str] = []
    if selection_size < min_events:
        reasons.append("small_selection")
    if baseline_size < min_events:
        reasons.append("small_baseline")
    if check_sparse and min(selection_present, baseline_present) < min_events:
        reasons.append("sparse_field")
    return {
        "confidence": "low" if reasons else "high",
        "reasons": tuple(reasons),
        "selection_present": selection_present,
        "baseline_present": baseline_present,
        "selection_missing_ratio": 1 - selection_present / selection_size,
        "baseline_missing_ratio": 1 - baseline_present / baseline_size,
    }


def ks_statistic(first: np.ndarray, second: np.ndarray) -> float:
    """Return the two-sample Kolmogorov-Smirnov statistic of two samples.

    This is the largest vertical distance between the two empirical CDFs,
    in ``[0, 1]``. Both samples must be non-empty.
    """
    first = np.sort(first)
    second = np.sort(second)
    grid = np.concatenate([first, second])
    first_cdf = np.searchsorted(first, grid, side="right") / first.size
    second_cdf = np.searchsorted(second, grid, side="right") / second.size
    return float(np.max(np.abs(first_cdf - second_cdf)))


def _percentile(values: np.ndarray, percent: float) -> float | None:
    return float(np.percentile(values, percent)) if values.size else None


__all__ = [
    "CATEGORICAL_FIELDS",
    "COMPARISON_FORMAT",
    "COMPARISON_SCHEMA_VERSION",
    "DEFAULT_MAX_VALUES",
    "DEFAULT_MIN_EVENTS",
    "DEFAULT_NEIGHBOR_WINDOW_NS",
    "ELIGIBLE_FIELDS",
    "ISSUE_DIMENSION_FIELDS",
    "ISSUE_EVENT_HIT_FIELDS",
    "ISSUE_KIND_FIELDS",
    "MISSING_VALUE",
    "NUMERIC_FIELDS",
    "PLACEMENT_FIELDS",
    "SCOPE_ARGUMENTS",
    "SCOPE_DEFINING_FIELDS",
    "TOP_VALUE_COUNT",
    "ComparisonFilter",
    "ComparisonGroup",
    "ComparisonResult",
    "ComparisonScope",
    "Confidence",
    "FieldComparison",
    "FieldKind",
    "FingerprintSplit",
    "IssueHit",
    "SkippedField",
    "ValueShare",
    "compare_events",
    "describe_difference",
    "describe_events",
    "describe_placement",
    "empty_side_reasons",
    "fingerprint_empty_reasons",
    "issue_defining_fields",
    "ks_statistic",
    "split_events",
    "split_fingerprint_events",
]
