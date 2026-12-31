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
    VALID,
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


def _origin(episode: Injection) -> int:
    rank = (
        episode.injected["dose"]["rank"]
        if episode.episode_type == "R0"
        else episode.expects[0].rank
    )
    if type(rank) is not int or rank not in (0, 1):
        raise ValueError("the pulse needs an origin rank")
    return rank


def _during(pair: Pair, episode: Injection) -> bool:
    info = episode.injected
    if episode.episode_type == "F6":
        # Both workers must be in the collective during the copy window.
        traffic = info["traffic"]
        return max(e.start_ns for e in pair) < int(traffic["end_ns"]) and min(
            e.end_ns for e in pair
        ) > int(traffic["start_ns"])
    rank = _origin(episode)
    # The origin can join the waiting peer just after SIGCONT.
    peer = pair[1 - rank]
    return any(
        peer.start_ns < p["continue_sent_ns"] and p["stopped_ns"] < peer.end_ns
        for p in info["pulses"]
    )


def _pulse_evidence(
    episode: Injection,
    pairs: Sequence[Pair],
    ratios: Sequence[tuple[float, float]],
    factor: float,
) -> tuple[int, list[dict[str, int]]]:
    """Measure the part of each stop spanned by a qualifying start gap.

    The GPU may still execute queued work after its host worker stops.
    Only count time before the late rank enters the same collective.
    """
    rank = _origin(episode)
    matched: set[int] = set()
    rows = []
    for pulse in episode.injected["pulses"]:
        start, end = pulse["stopped_ns"], pulse["continue_sent_ns"]
        overlaps = hits = across_resume = longest = 0
        for index, (pair, ratio) in enumerate(zip(pairs, ratios)):
            peer, origin = pair[1 - rank], pair[rank]
            if peer.start_ns >= end or peer.end_ns <= start:
                continue
            overlaps += 1
            gap = min(end, origin.start_ns) - max(start, peer.start_ns)
            if gap > 0 and ratio[rank] < factor <= ratio[1 - rank]:
                matched.add(index)  # A long wait can span more than one stop.
                hits += 1
                if origin.start_ns >= end:
                    across_resume += 1
                longest = max(longest, gap)
        rows.append(
            {
                "stop_ns": end - start,
                "pairs": overlaps,
                "matching_pairs": hits,
                "matching_across_resume": across_resume,
                "max_wait_overlap_ns": longest,
            }
        )
    return len(matched), rows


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
        details: dict[str, object] = {}
        if episode.episode_type == "F6":
            matches = sum(min(r) >= factor for r in ratios)
            details["baseline_matching_pairs"] = sum(
                _duration(a) / left >= factor and _duration(b) / right >= factor
                for a, b in before
            )
            details["only_rank_slowed_pairs"] = [
                sum(r[i] >= factor for r in ratios) - matches for i in (0, 1)
            ]
        else:
            matches, pulses = _pulse_evidence(episode, during, ratios, factor)
            details["pulses"] = pulses
        # A tie is inconclusive. Separate per-rank medians can hide
        # alternating slowdowns where no single pair meets the criterion.
        if 2 * matches > len(during):
            passed = True
        evidence[name] = {
            **details,
            "baseline_pairs": len(before),
            "baseline_median_ns": [left, right],
            "pairs": len(during),
            "matching_pairs": matches,
            "median_ratios": [statistics.median(r[i] for r in ratios) for i in (0, 1)],
        }

    check = (
        "both_ranks_slowed" if episode.episode_type == "F6" else "nccl_wait_asymmetry"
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
    if episode.episode_type == "R0" and episode.status == VALID:
        # The control has no expected fault. Its observations never gate it.
        if not {"workers", "dose", "pulses"} <= episode.injected.keys():
            return episode
        control = _evidence(episode, baseline, events, factor)
        return replace(
            episode,
            injected={
                **episode.injected,
                "nsys_sha256": digest,
                "slowdown_factor": factor,
                "nccl_control": control.value,
            },
        )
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
