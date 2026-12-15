"""Reconcile the harness's labels with a small two-process Nsight export."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from examples.qualification.catalog import episode_type
from examples.qualification.run_dir import RunDirectory, new_label, verify
from examples.qualification.tp_evidence import assess, main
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


def _run(root: Path, kind: str) -> Path:
    directory = RunDirectory(root, new_label()).create()
    run = RunRecord(
        directory.label, "clock", Interval(1000, 3000), baseline=Interval(1000, 1500)
    )
    write_run(directory.truth / "run.json", run)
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
        expects=episode_type(kind).expects,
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


def _trace(root: Path, first: int, second: int, epoch: int = 1000) -> Path:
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
        for pid, duration in ((101, first), (102, second)):
            for start, size in ((20, 10), (1010, duration)):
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
        ("F5", 10, 30, "not_realized"),
        ("F6", 30, 10, "not_realized"),
        ("F6", 30, 30, "valid"),
    ],
)
def test_matched_peer_or_both_workers(
    tmp_path: Path, kind: str, first: int, second: int, expected: str
) -> None:
    run = _run(tmp_path, kind)
    (episode,) = assess(run, _trace(tmp_path, first, second), 2)
    assert episode.status == expected
    assert episode.problems() == []
    assert verify(run) == []
    (original,) = load_injections(run / "truth" / "injections.jsonl")
    assert original.status == "not_realized"
    assert len(episode.injected["nsys_sha256"]) == 64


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
