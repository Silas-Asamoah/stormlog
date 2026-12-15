"""Reconcile TP faults with an independent, wall-clock-aligned Nsight export."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from stormlog.infer.qualify.ground_truth import (
    NOT_REALIZED,
    Injection,
    Interval,
    decide_status,
    load_injections,
    load_run,
)
from stormlog.infer.qualify.recovery import Check
from stormlog.infer.server_model import sha256_file
from stormlog.infer.trace_kineto import GpuEvent
from stormlog.infer.trace_nsys import load_nsys_sqlite

from .run_dir import verify


def _overlap(event: GpuEvent, windows: Sequence[tuple[int, int]]) -> bool:
    return any(event.start_ns < end and start < event.end_ns for start, end in windows)


def _ratios(
    events: Sequence[GpuEvent],
    pid: int,
    baseline: Interval,
    windows: Sequence[tuple[int, int]],
) -> dict[str, float]:
    """Compare only like-named collective kernels on the same worker."""
    before: dict[str, list[int]] = defaultdict(list)
    during: dict[str, list[int]] = defaultdict(list)
    for event in events:
        if (
            event.pid != pid
            or event.kind != "gpu_kernel"
            or "nccl" not in event.name.lower()
        ):
            continue
        duration = event.end_ns - event.start_ns
        if duration <= 0:
            continue
        if baseline.start_ns <= event.start_ns and event.end_ns <= baseline.end_ns:
            before[event.name].append(duration)
        elif _overlap(event, windows):
            during[event.name].append(duration)
    return {
        name: statistics.median(values) / statistics.median(before[name])
        for name, values in during.items()
        if before[name]
    }


def _evidence(
    episode: Injection, baseline: Interval, events: Sequence[GpuEvent], factor: float
) -> Check:
    info = episode.injected
    if episode.episode_type == "F5":
        rank = episode.expects[0].rank
        if rank not in (0, 1):
            raise ValueError("the pulse needs an origin rank")
        windows = [(p["stopped_ns"], p["continue_sent_ns"]) for p in info["pulses"]]
        ratios = _ratios(events, info["workers"][1 - rank], baseline, windows)
        return Check(
            "nccl_wait_asymmetry",
            any(r >= factor for r in ratios.values()),
            ratios,
            incomplete=not ratios,
        )
    traffic = info["traffic"]
    windows = [(traffic["start_ns"], traffic["end_ns"])]
    left, right = [_ratios(events, pid, baseline, windows) for pid in info["workers"]]
    common = left.keys() & right.keys()
    slowed = any(min(left[k], right[k]) >= factor for k in common)
    return Check("both_ranks_slowed", slowed, [left, right], incomplete=not common)


def reconcile(
    episode: Injection,
    baseline: Interval,
    events: Sequence[GpuEvent],
    factor: float,
    digest: str,
) -> Injection:
    """Only independent trace evidence can resolve the deferred check."""
    if episode.episode_type not in ("F5", "F6") or episode.status != NOT_REALIZED:
        return episode
    if (
        episode.validity.actuation != "ok"
        or episode.injected.get("recovered") is not True
    ):
        return episode
    check = _evidence(episode, baseline, events, factor)
    checks = tuple(c for c in episode.validity.checks if c["name"] != check.name)
    checks += (check.to_record(),)
    realized = all(c["passed"] for c in checks if c["gating"])
    label = episode.expects[0]
    validity = replace(
        episode.validity,
        checks=checks,
        realization="realized" if realized else "not_realized",
        realized_mechanisms=(f"{label.kind}@{label.component}",) if realized else (),
        observation="incomplete" if check.incomplete else "not_assessed",
    )
    status = decide_status(realized=realized)
    return replace(
        episode,
        validity=validity,
        status=status,
        injected={**episode.injected, "nsys_sha256": digest, "slowdown_factor": factor},
    )


def assess(directory: Path, sqlite: Path, factor: float) -> list[Injection]:
    if not math.isfinite(factor) or factor <= 1:
        raise ValueError("the slowdown factor must be finite and greater than 1")
    problems = verify(directory)
    if problems:
        raise ValueError(", ".join(problems))
    truth = directory / "truth"
    run = load_run(truth / "run.json")
    if run.protocol_failure or run.baseline is None:
        raise ValueError("a successful run with a baseline is required")
    episodes = load_injections(truth / "injections.jsonl")
    if any(
        ep.run_id != run.run_id or ep.clock_domain != run.clock_domain
        for ep in episodes
    ):
        raise ValueError("episode does not belong to this run and clock")
    trace = load_nsys_sqlite(sqlite)
    if trace.base_ns <= 0:
        raise ValueError("Nsight export lacks a session UTC epoch")
    digest = sha256_file(sqlite)
    return [
        reconcile(ep, run.baseline, trace.gpu_events, factor, digest) for ep in episodes
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--nsys", type=Path, required=True)
    parser.add_argument("--factor", type=float, required=True)
    args = parser.parse_args()
    try:
        episodes = assess(args.run, args.nsys, args.factor)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for episode in episodes:
        print(json.dumps(episode.to_record(), sort_keys=True))
    faults = [ep for ep in episodes if ep.episode_type in ("F5", "F6")]
    return 0 if faults and all(ep.status == "valid" for ep in faults) else 4


if __name__ == "__main__":
    sys.exit(main())
