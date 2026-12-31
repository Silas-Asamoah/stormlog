"""Reconcile the harness's labels with a small two-process Nsight export."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from examples.qualification.catalog import episode_type
from examples.qualification.run_dir import RunDirectory, new_label, verify
from examples.qualification.tp_evidence import assess, main, reconcile
from stormlog.infer.qualify.ground_truth import (
    Injection,
    Interval,
    RunRecord,
    Times,
    Validity,
    load_injections,
    write_injections,
    write_run,
)
from stormlog.infer.qualify.recovery import Check
from stormlog.infer.trace_nsys import load_nsys_sqlite


def _run(root: Path, kind: str, *, rank: int = 1) -> Path:
    directory = RunDirectory(root, new_label()).create()
    run = RunRecord(
        directory.label, "clock", Interval(1000, 3000), baseline=Interval(1000, 1500)
    )
    write_run(directory.truth / "run.json", run)
    expects = episode_type(kind).expects
    if kind == "F5":
        expects = (replace(expects[0], rank=rank),)
    episode = Injection(
        episode_id="ep",
        run_id=directory.label,
        episode_type=kind,
        cause_class="fault",
        injected={
            "workers": [101, 102],
            "recovered": True,
            "pulses": [{"stopped_ns": 2000, "continue_sent_ns": 2100}],
            "traffic": {"start_ns": 2000, "end_ns": 2100},
        },
        expects=expects,
        status="not_realized",
        times=Times(
            action_onset_ns=2000,
            action_end_ns=2100,
            effect_onset_ns=2000,
            effect_end_ns=2200,
            recovery_held_at_ns=2300,
        ),
        clock_domain="clock",
        validity=Validity(
            realization="not_realized",
            observation="not_assessed",
            checks=(Check("stopped_state_confirmed", True).to_record(),),
        ),
    )
    write_injections(directory.truth / "injections.jsonl", [episode])
    return directory.publish()


def _trace(
    root: Path,
    first: int,
    second: int,
    epoch: int = 1000,
    *,
    starts: tuple[int, int] = (1010, 1010),
) -> Path:
    path = root / "trace.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE StringIds (id INTEGER, value TEXT);
        INSERT INTO StringIds VALUES (1, 'ncclAllReduce');
        CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
        (start INTEGER, end INTEGER, deviceId INTEGER, streamId INTEGER,
         correlationId INTEGER, globalPid INTEGER, shortName INTEGER);
        """)
        db.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)", (epoch,))
        for pid, duration, onset in ((101, first, starts[0]), (102, second, starts[1])):
            for start, size in ((20, 10), (onset, duration)):
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,1,?,1)",
                    (start, start + size, pid << 24),
                )
        db.commit()
    return path


@pytest.mark.parametrize(
    ("kind", "first", "second", "expected"),
    [
        ("F5", 30, 10, "valid"),
        ("F5", 30, 30, "not_realized"),
        ("F5", 10, 30, "not_realized"),
        ("F6", 30, 10, "not_realized"),
        ("F6", 30, 30, "valid"),
    ],
)
def test_matched_peer_or_both_workers(
    tmp_path: Path, kind: str, first: int, second: int, expected: str
) -> None:
    run = _run(tmp_path, kind)
    # For F5 the peer enters during the stop and rank 1 joins after resume.
    starts = (1080, 1100) if kind == "F5" else (1010, 1010)
    (episode,) = assess(run, _trace(tmp_path, first, second, starts=starts), 2)
    assert episode.status == expected
    assert episode.problems() == []
    assert verify(run) == []
    (original,) = load_injections(run / "truth" / "injections.jsonl")
    assert original.status == "not_realized"
    assert len(episode.injected["nsys_sha256"]) == 64


@pytest.mark.parametrize("kind", ["F5", "F6"])
@pytest.mark.parametrize("second_start", [1040, 1065])
def test_adjacent_or_disjoint_kernels_are_not_a_pair(
    tmp_path: Path, kind: str, second_start: int
) -> None:
    run = _run(tmp_path, kind)
    trace = _trace(
        tmp_path, 30, 10 if kind == "F5" else 30, starts=(1010, second_start)
    )
    (episode,) = assess(run, trace, 2)
    assert episode.status == "not_realized"
    assert episode.validity.observation == "incomplete"


def test_peer_alone_cannot_confirm_rank_delay(tmp_path: Path) -> None:
    run = _run(tmp_path, "F5")
    trace = _trace(tmp_path, 30, 10)
    with closing(sqlite3.connect(trace)) as db:
        db.execute(
            "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE globalPid=?", (102 << 24,)
        )
        db.commit()
    (episode,) = assess(run, trace, 2)
    assert episode.status == "not_realized"
    assert episode.validity.observation == "incomplete"


def test_rank_delay_needs_a_late_origin(tmp_path: Path) -> None:
    run = _run(tmp_path, "F5")
    (episode,) = assess(run, _trace(tmp_path, 30, 10), 2)
    assert episode.status == "not_realized"


def test_rank_zero_can_be_the_late_worker(tmp_path: Path) -> None:
    run = _run(tmp_path, "F5", rank=0)
    trace = _trace(tmp_path, 10, 30, starts=(1100, 1080))
    (episode,) = assess(run, trace, 2)
    assert episode.status == "valid"
    ratios = episode.validity.checks[-1]["value"]["ncclAllReduce"]["median_ratios"]
    assert ratios == [1, 3]


def test_ambiguous_overlap_cannot_reuse_a_worker_kernel(tmp_path: Path) -> None:
    run = _run(tmp_path, "F6")
    trace = _trace(tmp_path, 30, 30)
    with closing(sqlite3.connect(trace)) as db:
        db.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1020,1050,0,2,2,?,1)",
            (101 << 24,),
        )
        db.commit()
    (episode,) = assess(run, trace, 2)
    assert episode.status == "not_realized"
    assert episode.validity.observation == "incomplete"


@pytest.mark.parametrize(("extra", "expected"), [(0, "not_realized"), (1, "valid")])
def test_transfer_requires_a_majority_of_matched_pairs(
    tmp_path: Path, extra: int, expected: str
) -> None:
    run = _run(tmp_path, "F6")
    trace = _trace(tmp_path, 30, 30)
    with closing(sqlite3.connect(trace)) as db:
        for start, duration in [(1040, 10), (1060, 30)][: 1 + extra]:
            for pid in (101, 102):
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,1,?,1)",
                    (start, start + duration, pid << 24),
                )
        db.commit()
    (episode,) = assess(run, trace, 2)
    assert episode.status == expected


def test_alternating_slow_ranks_do_not_confirm_transfer_pressure(
    tmp_path: Path,
) -> None:
    run = _run(tmp_path, "F6")
    trace = _trace(tmp_path, 30, 10)
    with closing(sqlite3.connect(trace)) as db:
        for pid, duration in ((101, 10), (102, 30)):
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1050,?,0,1,1,?,1)",
                (1050 + duration, pid << 24),
            )
        db.commit()
    (episode,) = assess(run, trace, 2)
    assert episode.status == "not_realized"


def test_unrelated_or_tampered_evidence_never_passes(tmp_path: Path) -> None:
    run = _run(tmp_path, "F5")
    trace = _trace(tmp_path, 30, 30, epoch=9000)
    (episode,) = assess(run, trace, 2)
    assert episode.status == "not_realized"
    assert episode.validity.observation == "incomplete"
    with pytest.raises(ValueError, match="factor"):
        assess(run, trace, float("nan"))
    (run / "truth" / "run.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        assess(run, trace, 2)


def test_unconfirmed_fault_exits_four(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _run(tmp_path, "F6")
    trace = _trace(tmp_path, 30, 10)
    monkeypatch.setattr(
        sys,
        "argv",
        ["tp_evidence", "--run", str(run), "--nsys", str(trace), "--factor", "2"],
    )
    assert main() == 4
    evidence = json.loads(capsys.readouterr().out)
    assert evidence["status"] == "not_realized"


def test_pulse_reports_queued_pairs_and_waits_without_changing_the_gate(
    tmp_path: Path,
) -> None:
    run = _run(tmp_path, "F5")
    trace = _trace(tmp_path, 30, 10, starts=(1080, 1100))
    with closing(sqlite3.connect(trace)) as db:
        # Two ordinary collectives still ran on both GPUs during the stop.
        for start in (1010, 1040):
            for pid in (101, 102):
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,1,?,1)",
                    (start, start + 10, pid << 24),
                )
        db.commit()
    (episode,) = assess(run, trace, 2)
    assert episode.status == "not_realized"
    evidence = episode.validity.checks[-1]["value"]["ncclAllReduce"]
    assert evidence["baseline_median_ns"] == [10, 10]
    assert evidence["pulses"] == [
        {
            "stop_ns": 100,
            "pairs": 3,
            "matching_pairs": 1,
            "matching_across_resume": 1,
            "max_wait_overlap_ns": 20,
        }
    ]


def test_short_gap_during_stop_does_not_span_resume(tmp_path: Path) -> None:
    run = _run(tmp_path, "F5")
    trace = _trace(tmp_path, 30, 10, starts=(1010, 1030))
    (episode,) = assess(run, trace, 2)
    evidence = episode.validity.checks[-1]["value"]["ncclAllReduce"]
    (pulse,) = evidence["pulses"]
    assert pulse["matching_pairs"] == 1
    assert pulse["matching_across_resume"] == 0
    assert pulse["max_wait_overlap_ns"] == 20


def test_one_pair_spanning_two_pulses_counts_once(tmp_path: Path) -> None:
    run = _run(tmp_path, "F5")
    (episode,) = load_injections(run / "truth" / "injections.jsonl")
    episode.injected["pulses"].append({"stopped_ns": 2130, "continue_sent_ns": 2160})
    events = load_nsys_sqlite(_trace(tmp_path, 200, 10, starts=(990, 1185))).gpu_events
    result = reconcile(episode, Interval(1000, 1500), events, 2, "a" * 64)
    evidence = result.validity.checks[-1]["value"]["ncclAllReduce"]
    assert evidence["pairs"] == evidence["matching_pairs"] == 1
    assert [row["max_wait_overlap_ns"] for row in evidence["pulses"]] == [100, 30]


@pytest.mark.parametrize("rank", [0, 1])
def test_control_has_no_fault_expectation_or_status_change(
    tmp_path: Path, rank: int
) -> None:
    run = _run(tmp_path, "F5")
    (episode,) = load_injections(run / "truth" / "injections.jsonl")
    control = replace(
        episode,
        episode_type="R0",
        expects=(),
        cause_class="placebo",
        status="valid",
        validity=Validity(),
        injected={**episode.injected, "dose": {"rank": rank}},
    )
    trace = (
        _trace(tmp_path, 10, 30, starts=(1100, 1080))
        if rank == 0
        else _trace(tmp_path, 30, 10, starts=(1080, 1100))
    )
    result = reconcile(
        control, Interval(1000, 1500), load_nsys_sqlite(trace).gpu_events, 2, "a" * 64
    )
    assert result.validity == control.validity
    assert result.status == "valid" and result.expects == ()
    assert result.problems() == []
    assert result.injected["nccl_control"]["ncclAllReduce"]["matching_pairs"] == 1
    legacy = replace(control, injected={})
    assert reconcile(legacy, Interval(1000, 1500), [], 2, "a" * 64) == legacy


def test_transfer_compares_joint_slowdowns_to_background(tmp_path: Path) -> None:
    run = _run(tmp_path, "F6")
    trace = _trace(tmp_path, 30, 10)
    with closing(sqlite3.connect(trace)) as db:
        for start, duration in [(70, 10), (120, 30), (1060, 30)]:
            for pid in (101, 102):
                db.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,1,?,1)",
                    (start, start + duration, pid << 24),
                )
        db.commit()
    (episode,) = assess(run, trace, 2)
    info = episode.validity.checks[-1]["value"]["ncclAllReduce"]
    assert info["baseline_matching_pairs"] == 1
    assert info["baseline_pairs"] == 3
    assert info["only_rank_slowed_pairs"] == [1, 0]
    assert info["matching_pairs"] == 1
    assert episode.status == "not_realized"
