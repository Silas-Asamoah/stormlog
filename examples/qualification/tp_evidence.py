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
from typing import Iterator, Sequence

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
from stormlog.infer.trace_nsys import load_nsys_kernels

from .run_dir import verify

Pair = tuple[GpuEvent, GpuEvent]


def _pairs(events: list[GpuEvent], rank_zero_pid: int) -> Iterator[Pair]:
    """Pair only unambiguous overlaps of the same kernel, in rank order.

    More than two connected intervals can mean concurrent collectives on
    different streams. Without a cross-process ID we cannot pair them.
    """
    ordered = sorted(events, key=lambda e: e.start_ns)
    index = 0
    while index < len(ordered):
        first = index
        end = ordered[first].end_ns
        index += 1
        while index < len(ordered) and ordered[index].start_ns < end:
            end = max(end, ordered[index].end_ns)
            index += 1
        if index - first == 2:
            a, b = ordered[first:index]
            if a.pid != b.pid:
                yield (a, b) if a.pid == rank_zero_pid else (b, a)


def _during(pair: Pair, episode: Injection) -> bool:
    info = episode.injected
    if episode.episode_type == "F6":
        # Both workers must be in the collective during the copy window.
        traffic = info["traffic"]
        return max(e.start_ns for e in pair) < int(traffic["end_ns"]) and min(
            e.end_ns for e in pair
        ) > int(traffic["start_ns"])
    rank = episode.expects[0].rank
    if rank not in (0, 1):
        raise ValueError("the pulse needs an origin rank")
    # The origin can join the waiting peer just after SIGCONT.
    peer = pair[1 - rank]
    return any(
        peer.start_ns < p["continue_sent_ns"] and p["stopped_ns"] < peer.end_ns
        for p in info["pulses"]
    )


def _matches(
    pair: Pair, ratios: tuple[float, float], episode: Injection, factor: float
) -> bool:
    if episode.episode_type == "F6":
        return min(ratios) >= factor
    rank = episode.expects[0].rank
    assert rank in (0, 1)
    peer, origin = pair[1 - rank], pair[rank]
    # The peer waited during the pulse and only the peer slowed down.
    return (
        ratios[rank] < factor <= ratios[1 - rank]
        and peer.start_ns < origin.start_ns
        and any(
            peer.start_ns < p["continue_sent_ns"] and p["stopped_ns"] < origin.start_ns
            for p in episode.injected["pulses"]
        )
    )


def _duration(event: GpuEvent) -> int:
    return event.end_ns - event.start_ns


def _evidence(
    episode: Injection, baseline: Interval, events: Sequence[GpuEvent], factor: float
) -> Check:
    workers = episode.injected["workers"]
    kernels: dict[str, list[GpuEvent]] = defaultdict(list)
    for event in events:
        if (
            event.pid in workers
            and event.kind == "gpu_kernel"
            and "nccl" in event.name.lower()
            and _duration(event) > 0
        ):
            kernels[event.name].append(event)

    evidence = {}
    passed = False
    for name, group in kernels.items():
        before, during = [], []
        for pair in _pairs(group, workers[0]):
            if all(
                baseline.start_ns <= e.start_ns and e.end_ns <= baseline.end_ns
                for e in pair
            ):
                before.append(pair)
            elif _during(pair, episode):
                during.append(pair)
        if not before or not during:
            continue
        left = statistics.median(_duration(p[0]) for p in before)
        right = statistics.median(_duration(p[1]) for p in before)
        ratios = [(_duration(a) / left, _duration(b) / right) for a, b in during]
        matches = sum(
            _matches(pair, ratio, episode, factor)
            for pair, ratio in zip(during, ratios)
        )
        # A tie is inconclusive. Separate per-rank medians can hide
        # alternating slowdowns where no single pair meets the criterion.
        if 2 * matches > len(during):
            passed = True
        evidence[name] = {
            "baseline_pairs": len(before),
            "pairs": len(during),
            "matching_pairs": matches,
            "median_ratios": [statistics.median(r[i] for r in ratios) for i in (0, 1)],
        }

    check = (
        "nccl_wait_asymmetry" if episode.episode_type == "F5" else "both_ranks_slowed"
    )
    return Check(check, passed, evidence, incomplete=not evidence)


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
    epoch, events = load_nsys_kernels(sqlite, name_contains="nccl")
    if epoch <= 0:
        raise ValueError("Nsight export lacks a session UTC epoch")
    digest = sha256_file(sqlite)
    return [reconcile(ep, run.baseline, events, factor, digest) for ep in episodes]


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
