"""TP=2 actuation and trace requirements on a CPU-only host."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from examples.qualification import inject
from examples.qualification.inject import InjectionRun, Server
from examples.qualification.plan import FORMAT, Plan, PlanError, parse_plan
from examples.qualification.pulser import Target
from examples.qualification.run_dir import RunDirectory
from examples.qualification.transfer import worker_pids
from stormlog.infer.qualify.recovery import (
    SECOND,
    Baseline,
    Context,
    Signals,
    effect_timing,
    realization,
)


def _plan(kind: str, **dose: Any) -> Plan:
    return parse_plan(
        {"format": FORMAT, "profile": "tp2", "episodes": [{"type": kind, "dose": dose}]}
    )


@pytest.mark.parametrize("rank", [True, -1, 2, "0", None])
def test_bad_rank_is_not_a_signal_target(rank: object) -> None:
    with pytest.raises(PlanError, match="rank must"):
        _plan("F5", rank=rank)


@pytest.mark.parametrize("devices", [None, [0], [1, 1], [True, 1], [-1, 2], "01"])
def test_devices_must_be_explicit_and_distinct(devices: object) -> None:
    with pytest.raises(PlanError, match="two distinct"):
        _plan("F6", devices=devices)


def test_pulse_and_expectation_name_the_same_worker() -> None:
    for rank in (0, 1):
        row = _plan("F5", rank=rank).episodes[0].row
        assert row.pulse_role == f"worker_tp{rank}"
        assert row.expects[0].rank == rank
        control = _plan("R0", rank=rank).episodes[0].row
        assert control.pulse_role == row.pulse_role
        assert not control.expects


def test_two_roles_cannot_point_to_the_same_process() -> None:
    worker = Target.of(os.getpid())
    with pytest.raises(ValueError, match="worker_tp1"):
        worker_pids({"worker_tp0": worker})
    with pytest.raises(ValueError, match="distinct"):
        worker_pids({"worker_tp0": worker, "worker_tp1": worker})


def test_copy_success_alone_does_not_confirm_a_transfer_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan("F6", devices=[2, 3])
    run = InjectionRun(
        plan, RunDirectory(tmp_path, "q221-test"), Server("", "m", tmp_path)
    )
    monkeypatch.setattr(inject, "worker_pids", lambda _: [101, 102])

    def traffic(devices: list[int], seconds: float) -> dict[str, int]:
        assert devices == [2, 3] and seconds == 45
        return {"start_ns": 10 * SECOND, "end_ns": 55 * SECOND, "bytes": 4096}

    monkeypatch.setattr(inject, "peer_traffic", traffic)
    actions, ok, info = run._actuate(0, plan.episodes[0])
    assert ok and info["workers"] == [101, 102]
    signals = Signals(in_flight=None)
    baseline = Baseline.measure(signals, 0, SECOND)
    ctx = Context(signals, baseline, actions, 10 * SECOND, 60 * SECOND)
    timing = effect_timing("F6", ctx)
    assert timing.onset_ns == 10 * SECOND
    realized, checks = realization("F6", ctx, timing)
    assert not realized and checks[0].incomplete
