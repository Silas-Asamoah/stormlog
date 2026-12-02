"""Tests for selection-versus-baseline outlier comparison."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy import stats

from stormlog.outliers import (
    DEFAULT_NEIGHBOR_WINDOW_NS,
    ELIGIBLE_FIELDS,
    MISSING_VALUE,
    PLACEMENT_FIELDS,
    ComparisonFilter,
    FieldComparison,
    IssueHit,
    compare_events,
    describe_difference,
    describe_events,
    describe_placement,
    empty_side_reasons,
    fingerprint_empty_reasons,
    issue_defining_fields,
    ks_statistic,
    split_events,
    split_fingerprint_events,
)
from stormlog.telemetry import TelemetryEvent, telemetry_event_from_record


def _event(
    *,
    timestamp_ns: int = 1_000,
    session_id: str = "session-a",
    rank: int = 0,
    reserved: int | None = 150,
    metadata: dict[str, Any] | None = None,
    host: str = "host-a",
    event_type: str = "sample",
) -> TelemetryEvent:
    return telemetry_event_from_record(
        {
            "schema_version": 4,
            "session_id": session_id,
            "timestamp_ns": timestamp_ns,
            "event_type": event_type,
            "collector": "stormlog.cuda_tracker",
            "sampling_interval_ms": 100,
            "pid": 123,
            "host": host,
            "job_id": "job-a",
            "rank": rank,
            "local_rank": rank,
            "world_size": 2,
            "device_id": 0,
            "allocator_allocated_bytes": 100,
            "allocator_reserved_bytes": reserved,
            "allocator_active_bytes": None,
            "allocator_inactive_bytes": None,
            "allocator_change_bytes": None,
            "device_used_bytes": 200,
            "device_free_bytes": None,
            "device_total_bytes": 1000,
            "context": None,
            "metadata": {"backend": "cuda", **(metadata or {})},
        }
    )


def _events(count: int, **kwargs: Any) -> list[TelemetryEvent]:
    return [_event(timestamp_ns=1_000 + index, **kwargs) for index in range(count)]


def _field(result: Any, name: str) -> Any:
    return next(row for row in result.fields if row.field == name)


def test_ks_statistic_matches_scipy() -> None:
    rng = np.random.default_rng(12345)
    first = rng.normal(0, 1, 200)
    second = rng.normal(0.5, 2, 150)
    expected = stats.ks_2samp(first, second).statistic
    assert ks_statistic(first, second) == pytest.approx(expected)


def test_ks_statistic_handles_ties_and_identical_samples() -> None:
    same = np.array([1.0, 1.0, 2.0, 3.0])
    assert ks_statistic(same, same.copy()) == 0.0
    assert ks_statistic(np.array([1.0]), np.array([2.0])) == 1.0


def test_identical_distributions_score_zero() -> None:
    sel = _events(40, metadata={"collector_health_status": "healthy"})
    sel += _events(40, metadata={"collector_health_status": "degraded"})
    result = compare_events(sel, list(sel), scope="window")
    assert all(row.score == 0.0 for row in result.fields)
    assert all(row.confidence == "high" for row in result.fields)


def test_shifted_counter_and_degraded_collector_rank_first() -> None:
    selection = _events(
        40, reserved=900, metadata={"collector_health_status": "degraded"}
    )
    baseline = _events(
        80, reserved=150, metadata={"collector_health_status": "healthy"}
    )
    result = compare_events(selection, baseline, scope="rank")
    top = {row.field for row in result.fields[:2]}
    assert top <= {
        "allocator_reserved_bytes",
        "collector_health_status",
        "allocator_gap_bytes",
        "allocator_cache_ratio",
        "hidden_gap_bytes",
        "allocator_change_bytes",
    }
    health = _field(result, "collector_health_status")
    assert health.kind == "categorical"
    assert health.score == pytest.approx(1.0)
    assert health.top_values[0].value in {"degraded", "healthy"}
    assert abs(health.top_values[0].delta) == pytest.approx(1.0)
    reserved = _field(result, "allocator_reserved_bytes")
    assert reserved.score == pytest.approx(1.0)
    assert reserved.selection_median == 900.0
    assert reserved.baseline_median == 150.0


def test_categorical_score_is_total_variation_distance() -> None:
    selection = _events(30, host="a") + _events(10, host="b")
    baseline = _events(10, host="a") + _events(30, host="b")
    host = _field(compare_events(selection, baseline, scope="window"), "host")
    assert host.score == pytest.approx(0.5)
    assert [share.value for share in host.top_values] == ["a", "b"]


def test_missing_values_drive_numeric_score() -> None:
    selection = _events(20, reserved=None) + _events(20, reserved=150)
    baseline = _events(40, reserved=150)
    reserved = _field(
        compare_events(selection, baseline, scope="window"),
        "allocator_reserved_bytes",
    )
    assert reserved.selection_missing_ratio == pytest.approx(0.5)
    assert reserved.baseline_missing_ratio == 0.0
    assert reserved.score == pytest.approx(0.5)
    assert "sparse_field" in reserved.reasons


def test_a_field_that_does_not_differ_shows_only_its_medians() -> None:
    # Neither the values nor the missing ratios differ, so the missing
    # ratios explain nothing and are left out.
    row = FieldComparison(
        field="allocator_reserved_bytes",
        kind="numeric",
        score=0.0,
        confidence="high",
        reasons=(),
        selection_present=40,
        baseline_present=40,
        selection_missing_ratio=0.0,
        baseline_missing_ratio=0.0,
        selection_median=150.0,
        baseline_median=150.0,
        statistic=0.0,
    )
    assert describe_difference(row) == "median 150.00 B vs 150.00 B"


@pytest.mark.parametrize(
    ("statistic", "expected"),
    [
        (0.5 + 1e-12, "median 150.00 B vs 150.00 B; missing 50% vs 0%"),
        (0.5 - 1e-12, "median 150.00 B vs 150.00 B; missing 50% vs 0%"),
        (0.5 + 1e-6, "median 150.00 B vs 150.00 B"),
        (0.5 - 1e-6, "missing 50% vs 0%"),
    ],
)
def test_describe_difference_near_a_tie(statistic: float, expected: str) -> None:
    # Floating-point noise within 1e-9 counts as a tie; beyond it, whichever
    # earned the score is shown alone.
    row = FieldComparison(
        field="allocator_reserved_bytes",
        kind="numeric",
        score=max(statistic, 0.5),
        confidence="high",
        reasons=(),
        selection_present=20,
        baseline_present=40,
        selection_missing_ratio=0.5,
        baseline_missing_ratio=0.0,
        selection_median=150.0,
        baseline_median=150.0,
        statistic=statistic,
    )
    assert describe_difference(row) == expected


def test_score_from_missing_values_is_described_as_missing_ratios() -> None:
    selection = _events(20, reserved=None) + _events(20, reserved=150)
    baseline = _events(40, reserved=150)
    reserved = _field(
        compare_events(selection, baseline, scope="window"),
        "allocator_reserved_bytes",
    )
    assert describe_difference(reserved) == "missing 50% vs 0%"
    assert reserved.statistic == 0.0
    assert reserved.as_dict()["statistic"] == 0.0


def test_larger_value_score_shows_medians_and_a_tie_shows_both() -> None:
    selection = _events(20, reserved=None) + _events(20, reserved=900)
    baseline = _events(40, reserved=150)
    reserved = _field(
        compare_events(selection, baseline, scope="window"),
        "allocator_reserved_bytes",
    )
    assert (reserved.statistic, reserved.missing_delta) == (1.0, 0.5)
    assert describe_difference(reserved) == "median 900.00 B vs 150.00 B"
    tied = _events(20, reserved=None) + _events(10, reserved=900)
    tied += _events(10, reserved=150)
    row = _field(
        compare_events(tied, _events(40, reserved=150), scope="window"),
        "allocator_reserved_bytes",
    )
    assert describe_difference(row) == (
        "median 525.00 B vs 150.00 B; missing 50% vs 0%"
    )
    assert row.statistic == pytest.approx(row.missing_delta) == pytest.approx(0.5)


def test_context_counts_messages_that_differ_only_in_numbers_once() -> None:
    selection = [
        replace(event, context=f"High fragmentation: {40 + index * 0.1:.1f}%")
        for index, event in enumerate(_events(40, event_type="warning"))
    ]
    selection[0] = replace(selection[0], context="ptr 0xdeadbeef freed")
    selection[1] = replace(selection[1], context="ptr 0x1f freed")
    baseline = _events(40)
    result = compare_events(selection, baseline, scope="window", max_values=5)
    context = _field(result, "context")
    counts = {share.value: share.selection_count for share in context.top_values}
    assert counts == {
        "high fragmentation: <num>": 38,
        "ptr <hex> freed": 2,
        MISSING_VALUE: 0,
    }
    assert "context" not in {row.field for row in result.skipped}


def test_missing_categorical_value_is_its_own_category() -> None:
    selection = _events(40)
    baseline = _events(40, metadata={"collector_health_status": "healthy"})
    health = _field(
        compare_events(selection, baseline, scope="window"),
        "collector_health_status",
    )
    assert {share.value for share in health.top_values} == {MISSING_VALUE, "healthy"}


def test_high_cardinality_and_constant_fields_are_skipped() -> None:
    selection = [_event(host=f"host-{index}") for index in range(40)]
    baseline = [_event(host=f"host-{index + 100}") for index in range(40)]
    result = compare_events(selection, baseline, scope="window", max_values=10)
    skipped = {row.field: row for row in result.skipped}
    assert skipped["host"].reason == "high_cardinality"
    assert skipped["host"].distinct_values == 80
    assert skipped["event_type"].reason == "constant"
    assert skipped["allocator_active_bytes"].reason == "no_data"
    assert "host" not in {row.field for row in result.fields}


def test_field_with_exactly_max_values_distinct_values_is_ranked() -> None:
    selection = [_event(host=f"host-{index % 3}") for index in range(30)]
    baseline = [_event(host=f"host-{index % 2 + 3}") for index in range(30)]
    at_limit = compare_events(selection, baseline, scope="window", max_values=5)
    assert _field(at_limit, "host").score == pytest.approx(1.0)
    over_limit = compare_events(selection, baseline, scope="window", max_values=4)
    skipped = {row.field: row for row in over_limit.skipped}
    assert skipped["host"].reason == "high_cardinality"
    assert skipped["host"].distinct_values == 5


def test_split_events_rank_scope_honors_job_id() -> None:
    events = [_event(rank=1), _event(rank=0)]
    events += [
        replace(event, job_id="job-b") for event in (_event(rank=1), _event(rank=0))
    ]
    selection, baseline = split_events(
        ComparisonFilter(scope="rank", rank=1, job_id="job-a"), events
    )
    assert [event.job_id for event in selection] == ["job-a"]
    assert [event.job_id for event in baseline] == ["job-a"]


def test_small_baseline_is_low_confidence_with_warning() -> None:
    result = compare_events(
        _events(40, reserved=900), _events(3), scope="session", min_events=30
    )
    assert any("baseline has 3 events" in warning for warning in result.warnings)
    assert result.fields
    assert all(row.confidence == "low" for row in result.fields)
    assert all("small_baseline" in row.reasons for row in result.fields)


@pytest.mark.parametrize("empty_side", ["selection", "baseline"])
def test_empty_side_returns_no_fields(empty_side: str) -> None:
    events = _events(5)
    selection, baseline = ([], events) if empty_side == "selection" else (events, [])
    result = compare_events(selection, baseline, scope="window")
    assert result.fields == []
    assert result.skipped == []
    assert f"{empty_side} has no events; nothing to compare" in result.warnings


def test_rank_scope_excludes_rank_fields() -> None:
    result = compare_events(_events(5, rank=1), _events(5, rank=0), scope="rank")
    compared = {row.field for row in result.fields} | {
        row.field for row in result.skipped
    }
    assert "rank" not in compared
    assert "local_rank" not in compared
    assert "device_id" not in compared


@pytest.mark.parametrize(
    ("kind", "dimensions", "expected"),
    [
        (
            "alert",
            {
                "event_type": "warning",
                "severity": "warning",
                "collector": "stormlog.cuda_tracker",
                "backend": "cuda",
                "category": "fragmentation",
            },
            (
                "event_type",
                "collector",
                "backend",
                "severity",
                "is_alert",
                "is_degraded_collector",
                "context",
            ),
        ),
        (
            "collector_degradation",
            {
                "collector": "stormlog.cuda_tracker",
                "backend": "cuda",
                "health_status": "degraded",
                "partial_fields": ["device_used_bytes", "not_a_field"],
                "error_stem": "nvml error <n>",
            },
            (
                "collector",
                "backend",
                "collector_health_status",
                "collector_last_error_stem",
                "is_degraded_collector",
                "device_used_bytes",
                "hidden_gap_bytes",
            ),
        ),
        (
            "oom",
            {"backend": "cuda", "reason": "torch.cuda.OutOfMemoryError"},
            ("backend",),
        ),
        (
            "hidden_memory_anomaly",
            {
                "classification": "persistent_gap",
                "severity": "warning",
                "phase": "-",
                "collector": "stormlog.cuda_tracker",
                "backend": "cuda",
            },
            ("collector", "backend", "is_degraded_collector"),
        ),
    ],
)
def test_issue_defining_fields_follow_fingerprint_dimensions(
    kind: str, dimensions: dict[str, Any], expected: tuple[str, ...]
) -> None:
    assert issue_defining_fields(kind, dimensions) == expected
    assert set(expected) <= set(ELIGIBLE_FIELDS)


@pytest.mark.parametrize(
    ("event_hits", "expected"),
    [
        (False, ("backend",)),
        (True, ("event_type", "backend", "severity", "is_alert", "context")),
    ],
)
def test_oom_issue_from_error_events_leaves_out_what_they_share(
    event_hits: bool, expected: tuple[str, ...]
) -> None:
    dimensions = {"backend": "cuda", "reason": "torch.cuda.OutOfMemoryError"}
    assert issue_defining_fields("oom", dimensions, event_hits=event_hits) == expected
    assert issue_defining_fields("alert", {}, event_hits=event_hits) == ("is_alert",)


@pytest.mark.parametrize(
    ("partial", "missing"),
    [
        (["device_used_bytes"], {"hidden_gap_bytes"}),
        (
            ["allocator_allocated_bytes"],
            {"allocator_gap_bytes", "allocator_cache_ratio"},
        ),
        (
            ["allocator_allocated_bytes", "device_used_bytes"],
            {
                "hidden_gap_bytes",
                "allocator_gap_bytes",
                "allocator_cache_ratio",
                "utilization_ratio",
            },
        ),
        (["device_total_bytes"], {"utilization_ratio"}),
    ],
)
def test_partial_counters_leave_out_only_the_derived_fields_they_empty(
    partial: list[str], missing: set[str]
) -> None:
    # utilization_ratio reads allocated bytes, or device used bytes when
    # allocated is missing, so one of the two being partial leaves it intact.
    derived = {
        "hidden_gap_bytes",
        "allocator_gap_bytes",
        "utilization_ratio",
        "fragmentation_ratio",
        "allocator_cache_ratio",
    }
    defined = issue_defining_fields(
        "collector_degradation", {"partial_fields": partial}
    )
    assert derived.intersection(defined) == missing


def test_excluded_fields_are_listed_and_requested_ones_warn() -> None:
    selection = _events(40, event_type="warning", reserved=900)
    baseline = _events(40, reserved=150)
    result = compare_events(
        selection,
        baseline,
        scope="fingerprint",
        excluded_fields=("event_type", "is_alert"),
        fields=("event_type", "allocator_reserved_bytes"),
    )
    assert [row.field for row in result.fields] == ["allocator_reserved_bytes"]
    assert result.excluded_fields == ("event_type", "is_alert")
    assert result.as_dict()["excluded_fields"] == ["event_type", "is_alert"]
    assert (
        "not compared because the selection is defined by it: event_type"
        in result.warnings
    )
    rank = compare_events(selection, baseline, scope="rank")
    assert rank.excluded_fields == PLACEMENT_FIELDS


def _placed_events(
    count: int, *, rank: int, host: str, health: str, session_id: str = "session-a"
) -> list[TelemetryEvent]:
    events = _events(
        count,
        rank=rank,
        host=host,
        session_id=session_id,
        metadata={"collector_health_status": health},
    )
    return [replace(event, device_id=rank, world_size=4 + rank % 2) for event in events]


@pytest.mark.parametrize("scope", ["rank", "session"])
def test_placement_fields_are_listed_not_ranked(scope: str) -> None:
    selection = _placed_events(
        40, rank=1, host="node-1", health="degraded", session_id="session-b"
    )
    baseline = _placed_events(40, rank=0, host="node-0", health="healthy")
    result = compare_events(selection, baseline, scope=scope)  # type: ignore[arg-type]

    compared = {row.field for row in result.fields} | {
        row.field for row in result.skipped
    }
    assert not compared & set(PLACEMENT_FIELDS)
    assert set(PLACEMENT_FIELDS) <= set(result.excluded_fields)
    health = _field(result, "collector_health_status")
    assert health.score == pytest.approx(1.0)
    assert result.selection.placement() == {
        "host": ("node-1",),
        "device_id": (1,),
        "rank": (1,),
        "local_rank": (1,),
        "world_size": (5,),
    }
    assert result.baseline.as_dict()["hosts"] == ["node-0"]
    assert describe_placement(result.baseline) == (
        "host node-0; device_id 0; rank 0; local_rank 0; world_size 4"
    )


def test_describe_placement_caps_long_lists() -> None:
    events = [_event(rank=index % 2, host=f"node-{index:02d}") for index in range(12)]
    line = describe_placement(describe_events(events), max_values=3)
    assert line.startswith("host node-00, node-01, node-02 (+9 more); ")
    assert "; rank 0, 1; " in line


def test_field_restriction_and_limit() -> None:
    selection = _events(40, reserved=900, host="b")
    baseline = _events(40, reserved=150, host="a")
    result = compare_events(
        selection,
        baseline,
        scope="window",
        fields=("host", "allocator_reserved_bytes", "event_type"),
        limit=1,
    )
    assert [row.field for row in result.fields] == ["allocator_reserved_bytes"]
    assert [row.field for row in result.skipped] == ["event_type"]


def test_ordering_is_deterministic_on_ties() -> None:
    selection = _events(40, reserved=900, host="b")
    baseline = _events(40, reserved=150, host="a")
    first = compare_events(selection, baseline, scope="window").as_dict()
    second = compare_events(selection, baseline, scope="window").as_dict()
    assert first == second
    tied = [row["field"] for row in first["fields"] if row["score"] == 1.0]
    assert tied == sorted(tied)


def test_result_serializes_with_format_and_groups() -> None:
    result = compare_events(
        _events(2, session_id="s1", rank=1),
        _events(3, session_id="s2"),
        scope="session",
        criteria={"session_id": "s1"},
    ).as_dict()
    assert result["format"] == "stormlog.outlier_comparison"
    assert result["schema_version"] == 1
    assert result["criteria"] == {"session_id": "s1"}
    assert result["selection"] == {
        "event_count": 2,
        "session_ids": ["s1"],
        "ranks": [1],
        "start_ns": 1_000,
        "end_ns": 1_001,
        "hosts": ["host-a"],
        "device_ids": [0],
        "local_ranks": [1],
        "world_sizes": [2],
    }
    assert describe_events([]).event_count == 0


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown comparison field"):
        compare_events(_events(1), _events(1), scope="window", fields=("pid",))
    assert "pid" not in ELIGIBLE_FIELDS
    assert "session_id" not in ELIGIBLE_FIELDS


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"scope": "rank"}, "rank scope requires rank"),
        ({"scope": "window", "session_id": "s"}, "requires time_start_ns"),
        ({"scope": "session"}, "session scope requires session_id"),
        ({"scope": "fingerprint"}, "requires fingerprint_id"),
        ({"scope": "nope"}, "scope must be one of"),
        (
            {
                "scope": "window",
                "session_id": "s",
                "time_start_ns": 5,
                "time_end_ns": 5,
            },
            "earlier than",
        ),
        (
            {"scope": "session", "session_id": "s", "baseline_session_ids": ("s",)},
            "cannot also be a baseline",
        ),
        ({"scope": "rank", "rank": 0, "min_events": 0}, "min_events"),
        ({"scope": "rank", "rank": 0, "max_values": 0}, "max_values"),
        ({"scope": "rank", "rank": 0, "limit": -1}, "limit"),
        ({"scope": "fingerprint", "fingerprint_id": "x", "window_ns": 0}, "window"),
    ],
)
def test_comparison_filter_validation(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ComparisonFilter(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "unused"),
    [
        ({"scope": "rank", "rank": 0, "time_start_ns": 1}, "time_start_ns"),
        ({"scope": "rank", "rank": 0, "time_end_ns": 2}, "time_end_ns"),
        (
            {"scope": "rank", "rank": 0, "baseline_session_ids": ("s",)},
            "baseline_session_ids",
        ),
        ({"scope": "rank", "rank": 0, "fingerprint_id": "x"}, "fingerprint_id"),
        ({"scope": "rank", "rank": 0, "window_ns": 5}, "window_ns"),
        (
            {
                "scope": "window",
                "session_id": "s",
                "time_start_ns": 1,
                "time_end_ns": 2,
                "baseline_session_ids": ("b",),
            },
            "baseline_session_ids",
        ),
        (
            {
                "scope": "window",
                "session_id": "s",
                "time_start_ns": 1,
                "time_end_ns": 2,
                "window_ns": 5,
            },
            "window_ns",
        ),
        ({"scope": "session", "session_id": "s", "rank": 1}, "rank"),
        (
            {
                "scope": "session",
                "session_id": "s",
                "time_start_ns": 10,
                "time_end_ns": 20,
            },
            "time_start_ns, time_end_ns",
        ),
        (
            {"scope": "session", "session_id": "s", "fingerprint_id": "x"},
            "fingerprint_id",
        ),
        (
            {"scope": "fingerprint", "fingerprint_id": "x", "session_id": "s"},
            "session_id",
        ),
        ({"scope": "fingerprint", "fingerprint_id": "x", "rank": 1}, "rank"),
        (
            {"scope": "fingerprint", "fingerprint_id": "x", "time_end_ns": 2},
            "time_end_ns",
        ),
    ],
)
def test_comparison_filter_rejects_arguments_its_scope_ignores(
    kwargs: dict[str, Any], unused: str
) -> None:
    with pytest.raises(
        ValueError, match=f"{kwargs['scope']} scope does not use {unused}$"
    ):
        ComparisonFilter(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"scope": "rank", "rank": 2, "job_id": "j", "limit": 3},
            {"scope": "rank", "rank": 2, "job_id": "j", "limit": 3},
        ),
        (
            {
                "scope": "window",
                "session_id": "s",
                "rank": 0,
                "time_start_ns": 1,
                "time_end_ns": 2,
                "fields": ("host",),
            },
            {
                "scope": "window",
                "session_id": "s",
                "rank": 0,
                "time_start_ns": 1,
                "time_end_ns": 2,
                "fields": ["host"],
            },
        ),
        (
            {"scope": "session", "session_id": "s", "baseline_session_ids": ("b",)},
            {"scope": "session", "session_id": "s", "baseline_session_ids": ["b"]},
        ),
        (
            {"scope": "fingerprint", "fingerprint_id": "x"},
            {
                "scope": "fingerprint",
                "fingerprint_id": "x",
                "window_ns": DEFAULT_NEIGHBOR_WINDOW_NS,
            },
        ),
        (
            {"scope": "fingerprint", "fingerprint_id": "x", "window_ns": 7},
            {"scope": "fingerprint", "fingerprint_id": "x", "window_ns": 7},
        ),
    ],
)
def test_applied_criteria_echo_only_what_the_scope_uses(
    kwargs: dict[str, Any], expected: dict[str, Any]
) -> None:
    tuning = {"max_values": 50, "min_events": 30}
    assert ComparisonFilter(**kwargs).applied_criteria() == {**expected, **tuning}


@pytest.mark.parametrize(
    ("kwargs", "selection", "baseline", "expected"),
    [
        (
            {"scope": "rank", "rank": 7},
            0,
            3,
            {"selection": "no events have rank 7"},
        ),
        (
            {"scope": "rank", "rank": 0, "session_id": "s"},
            3,
            0,
            {"baseline": "no events have a rank other than 0 in session s"},
        ),
        (
            {"scope": "rank", "rank": 0, "session_id": "s", "job_id": "j"},
            0,
            0,
            {
                "selection": "no events in session s with job_id j",
                "baseline": "no events in session s with job_id j",
            },
        ),
        (
            {
                "scope": "window",
                "session_id": "s",
                "rank": 1,
                "time_start_ns": 5,
                "time_end_ns": 9,
            },
            0,
            3,
            {"selection": "no events in session s of rank 1 fall in [5, 9)"},
        ),
        (
            {"scope": "session", "session_id": "s"},
            0,
            0,
            {
                "selection": "no events in session s",
                "baseline": "no session other than s has events",
            },
        ),
        (
            {"scope": "session", "session_id": "s", "baseline_session_ids": ("b",)},
            3,
            0,
            {"baseline": "no events in baseline sessions b"},
        ),
        ({"scope": "rank", "rank": 0}, 3, 3, {}),
    ],
)
def test_empty_side_reasons_name_the_filter(
    kwargs: dict[str, Any], selection: int, baseline: int, expected: dict[str, str]
) -> None:
    reasons = empty_side_reasons(
        ComparisonFilter(**kwargs), _events(selection), _events(baseline)
    )
    assert reasons == expected
    result = compare_events(
        _events(selection), _events(baseline), scope="window", empty_reasons=reasons
    )
    for side, reason in expected.items():
        assert f"{side} has no events ({reason}); nothing to compare" in result.warnings


def test_split_events_session_scope_ignores_unlisted_sessions() -> None:
    events = [
        _event(session_id="pick"),
        _event(session_id="base"),
        _event(session_id="other"),
    ]
    selection, baseline = split_events(
        ComparisonFilter(
            scope="session", session_id="pick", baseline_session_ids=("base",)
        ),
        events,
    )
    assert [event.session_id for event in selection] == ["pick"]
    assert [event.session_id for event in baseline] == ["base"]


def test_split_events_window_limits_to_session_and_rank() -> None:
    events = [
        _event(timestamp_ns=5, rank=0),
        _event(timestamp_ns=15, rank=0),
        _event(timestamp_ns=20, rank=0),
        _event(timestamp_ns=15, rank=1),
        _event(timestamp_ns=15, session_id="session-b"),
    ]
    selection, baseline = split_events(
        ComparisonFilter(
            scope="window",
            session_id="session-a",
            rank=0,
            time_start_ns=10,
            time_end_ns=20,
        ),
        events,
    )
    assert [event.timestamp_ns for event in selection] == [15]
    assert [event.timestamp_ns for event in baseline] == [5, 20]


def test_split_events_rejects_fingerprint_scope() -> None:
    with pytest.raises(ValueError, match="issue evidence"):
        split_events(ComparisonFilter(scope="fingerprint", fingerprint_id="x"), [])


def test_split_fingerprint_events_matches_hits_and_neighbors() -> None:
    events = [_event(timestamp_ns=ts, rank=ts % 2) for ts in (0, 9, 10, 11, 21, 30)]
    events.append(_event(timestamp_ns=10, session_id="session-b"))
    split = split_fingerprint_events(
        events,
        [
            IssueHit("session-a", 10),
            IssueHit("session-a", 21, rank=1),
            IssueHit(None, 10, rank=0),
            IssueHit("x", None, rank=0),
        ],
        window_ns=1,
    )
    assert [event.timestamp_ns for event in split.selection] == [10, 21]
    assert [event.timestamp_ns for event in split.baseline] == [9, 11]
    assert (split.hit_count, split.unmatched_hits) == (4, 2)


def test_split_fingerprint_events_prefers_listed_events_over_span() -> None:
    events = [_event(timestamp_ns=ts) for ts in range(0, 100, 10)]
    listed = IssueHit(
        "session-a", 95, event_keys=frozenset({(0, 70), (0, 80)}), span=(50, 96)
    )
    split = split_fingerprint_events(events, [listed], window_ns=10)
    assert [event.timestamp_ns for event in split.selection] == [70, 80]
    assert [event.timestamp_ns for event in split.baseline] == [60, 90]
    assert split.unmatched_hits == 0


def test_split_fingerprint_events_falls_back_to_span() -> None:
    events = [_event(timestamp_ns=ts, rank=ts % 20 // 10) for ts in range(0, 100, 10)]
    spans = [
        IssueHit("session-a", 95, event_keys=frozenset({(0, 999)}), span=(50, 96)),
        IssueHit("session-a", 35, rank=1, span=(30, 36)),
        IssueHit("session-a", 500, span=(400, 501)),
    ]
    split = split_fingerprint_events(events, spans, window_ns=10)
    assert [event.timestamp_ns for event in split.selection] == [30, 50, 60, 70, 80, 90]
    assert [event.timestamp_ns for event in split.baseline] == [20, 40]
    assert (split.hit_count, split.unmatched_hits) == (3, 1)


def test_split_fingerprint_events_finds_span_events_in_the_hit_session() -> None:
    # The events of session-b come first, so a span searched in whichever
    # session is listed first would find none of session-a's events.
    events = [_event(timestamp_ns=ts, session_id="session-b") for ts in (5, 15)]
    events += [_event(timestamp_ns=ts) for ts in range(0, 100, 10)]
    hits = [
        IssueHit("session-b", 5),
        IssueHit("session-a", 80, span=(50, 80)),
    ]
    split = split_fingerprint_events(events, hits, window_ns=10)
    assert [(event.session_id, event.timestamp_ns) for event in split.selection] == [
        ("session-b", 5),
        ("session-a", 50),
        ("session-a", 60),
        ("session-a", 70),
    ]
    assert [(event.session_id, event.timestamp_ns) for event in split.baseline] == [
        ("session-b", 15),
        ("session-a", 40),
        ("session-a", 80),
    ]
    assert (split.unmatched_hits, split.spanned_hits) == (0, 1)


def test_split_fingerprint_events_reach_runs_from_the_selected_events() -> None:
    # The baseline reaches window_ns around the events a hit selected, not
    # around listed events the telemetry lacks or the ends of an empty span.
    events = [_event(timestamp_ns=ts) for ts in range(0, 110, 10)]
    events.append(_event(timestamp_ns=255))
    listed = IssueHit(
        "session-a", 60, event_keys=frozenset({(0, 50), (0, 60), (0, 250)})
    )
    split = split_fingerprint_events(events, [listed], window_ns=10)
    assert [event.timestamp_ns for event in split.selection] == [50, 60]
    assert [event.timestamp_ns for event in split.baseline] == [40, 70]
    spanned = IssueHit("session-a", 250, span=(75, 250))
    split = split_fingerprint_events(events, [spanned], window_ns=10)
    assert [event.timestamp_ns for event in split.selection] == [80, 90, 100]
    assert [event.timestamp_ns for event in split.baseline] == [70]


def test_split_fingerprint_events_span_keeps_to_the_hit_rank() -> None:
    events = [_event(timestamp_ns=ts, rank=rank) for ts in (40, 50) for rank in (0, 1)]
    split = split_fingerprint_events(
        events, [IssueHit("session-a", 55, rank=1, span=(40, 51))], window_ns=1
    )
    assert [(event.rank, event.timestamp_ns) for event in split.selection] == [
        (1, 40),
        (1, 50),
    ]
    assert [(event.rank, event.timestamp_ns) for event in split.baseline] == [
        (0, 40),
        (0, 50),
    ]


def test_split_fingerprint_events_span_end_is_exclusive() -> None:
    events = [_event(timestamp_ns=ts) for ts in (39, 40, 49, 50)]
    split = split_fingerprint_events(
        events, [IssueHit("session-a", 49, span=(40, 50))], window_ns=1
    )
    assert [event.timestamp_ns for event in split.selection] == [40, 49]
    assert [event.timestamp_ns for event in split.baseline] == [39, 50]


def test_issue_hit_span_covers_its_session_rank_and_half_open_range() -> None:
    hit = IssueHit("session-a", 49, rank=1, span=(40, 50))
    assert hit.covers_in_span(_event(timestamp_ns=40, rank=1))
    assert hit.covers_in_span(_event(timestamp_ns=49, rank=1))
    assert not hit.covers_in_span(_event(timestamp_ns=50, rank=1))
    assert not hit.covers_in_span(_event(timestamp_ns=45, rank=0))
    assert not hit.covers_in_span(
        _event(timestamp_ns=45, rank=1, session_id="session-b")
    )
    assert not IssueHit("session-a", 49).covers_in_span(_event(timestamp_ns=45))


def test_split_fingerprint_events_span_ignores_event_order() -> None:
    # Span matching searches each session's events by time, so events loaded
    # out of order, or interleaved with another session, must not matter.
    times = [90, 10, 60, 30, 80, 0, 50, 20, 70, 40]
    events = [_event(timestamp_ns=ts) for ts in times]
    events += [_event(timestamp_ns=ts, session_id="session-b") for ts in times]
    split = split_fingerprint_events(
        events, [IssueHit("session-a", 95, span=(30, 70))], window_ns=10
    )
    assert sorted(event.timestamp_ns for event in split.selection) == [30, 40, 50, 60]
    assert {event.session_id for event in split.selection} == {"session-a"}
    assert sorted(event.timestamp_ns for event in split.baseline) == [20, 70]


def test_fingerprint_empty_reasons_say_nothing_when_no_hit_matched() -> None:
    # With no event selected, the unmatched-hit warning explains the empty
    # comparison; a reason for the empty baseline would blame the wrong side.
    events = [_event(timestamp_ns=ts) for ts in range(0, 100, 10)]
    hits = [
        IssueHit("session-a", 500, span=(400, 501)),
        IssueHit("session-a", 5),
    ]
    split = split_fingerprint_events(events, hits, window_ns=10)
    assert (split.selection, split.baseline, split.unmatched_hits) == ([], [], 2)
    assert fingerprint_empty_reasons(split, 10) == {}


def test_describe_difference_formats_each_kind() -> None:
    selection = _events(40, reserved=3 * 1024**3, host="b")
    baseline = _events(40, reserved=1024**3, host="a")
    result = compare_events(selection, baseline, scope="window")
    assert describe_difference(_field(result, "host")) == "b: 100% vs 0%"
    assert (
        describe_difference(_field(result, "allocator_reserved_bytes"))
        == "median 3.00 GB vs 1.00 GB"
    )
    ratio = FieldComparison(
        field="utilization_ratio",
        kind="numeric",
        score=0.5,
        confidence="high",
        reasons=(),
        selection_present=2,
        baseline_present=2,
        selection_missing_ratio=0.0,
        baseline_missing_ratio=0.0,
        selection_median=0.91234,
        baseline_median=0.5,
    )
    assert describe_difference(ratio) == "median 0.912 vs 0.5"
    no_values = FieldComparison(
        field="device_free_bytes",
        kind="numeric",
        score=0.5,
        confidence="low",
        reasons=(),
        selection_present=0,
        baseline_present=2,
        selection_missing_ratio=1.0,
        baseline_missing_ratio=0.5,
    )
    assert describe_difference(no_values) == "missing 100% vs 50%"


def test_non_finite_metadata_counts_as_missing() -> None:
    selection = _events(40, metadata={"collector_consecutive_failures": float("nan")})
    baseline = _events(40, metadata={"collector_consecutive_failures": 2})
    failures = _field(
        compare_events(selection, baseline, scope="window"),
        "collector_consecutive_failures",
    )
    assert failures.selection_present == 0
    assert failures.score == pytest.approx(1.0)
    assert failures.selection_median is None
