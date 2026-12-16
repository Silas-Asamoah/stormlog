"""An injection plan: ``stormlog.qualify.plan/1``.

A plan names the victim's workload, the run's timeline (#221 design A.4:
priming, baseline, episodes each after the previous one recovered, final
recovery), its episodes in order with their doses, and a seed. ``load_plan``
checks it before anything is sent, and lists every problem: every episode
type is in the catalog and run by this harness, every dose has what its
method needs, pulses keep the pulser's caps, the timeline's and the
victim's values are numbers in range, every threshold override is a
known one in its range, and a plan with queue episodes has a baseline and
a hold long enough for the samples queue recovery needs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable, Mapping

from stormlog.infer.qualify.recovery import SECOND, Thresholds, base_type

from .catalog import CAPTURE, NEIGHBOR, PULSE, TRANSFER, EpisodeType, episode_type
from .neighbor import NeighborShape
from .pulser import PulseRefused, check_schedule

FORMAT = "stormlog.qualify.plan/1"
# inject scrapes the engine's gauges once a poll, and polls once a second.
POLL_SECONDS = 1.0


class PlanError(ValueError):
    """A plan that cannot be run; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Timeline:
    """A.4's run timeline, in seconds."""

    priming: float = 30.0
    baseline: float = 45.0
    episode: float = 45.0
    min_recovery: float = 60.0
    recovery_timeout: float = 150.0
    final_recovery: float = 60.0
    # The clean time an episode needs before its action (alignment).
    min_clean: float = 30.0


@dataclass(frozen=True)
class Victim:
    """The victim's workload, identical in every episode of a profile: shared
    prompt prefixes in a few groups, at a steady open-loop rate, streamed,
    with its SLO."""

    rate_per_second: float = 3.0
    input_tokens: int = 512
    output_tokens: int = 64
    prefix_groups: int = 4
    shared_prefix_ratio: float = 0.75
    slo_ttft_ms: float | None = None
    slo_e2e_ms: float | None = None

    @property
    def shared_prefix_tokens(self) -> int:
        return int(self.input_tokens * self.shared_prefix_ratio)


@dataclass(frozen=True)
class EpisodePlan:
    type: str
    dose: Mapping[str, Any] = field(default_factory=dict)

    @property
    def row(self) -> EpisodeType:
        row = episode_type(self.type)
        if self.type in ("F5", "R0"):
            rank = self.dose.get("rank", 1)
            return replace(
                row,
                pulse_role=f"worker_tp{rank}",
                expects=tuple(replace(e, rank=rank) for e in row.expects),
            )
        return row

    def duration(self, timeline: Timeline) -> float:
        if self.type.startswith("S-"):
            return float(self.dose["seconds"])
        return timeline.episode

    def neighbor_shape(self) -> NeighborShape:
        dose = dict(self.dose)
        if self.type.startswith("S-"):
            dose.pop("seconds")
        return NeighborShape(
            input_tokens=int(dose.pop("input_tokens")),
            output_tokens=int(dose.pop("output_tokens")),
            **dose,
        )


@dataclass(frozen=True)
class Plan:
    profile: str
    seed: int
    victim: Victim
    timeline: Timeline
    episodes: tuple[EpisodePlan, ...]
    binding: str = "vllm-0.30"
    # Overrides of recovery's frozen thresholds, in seconds (window, hold,
    # cadence_hold, priming_window), sample counts (min_wait_samples,
    # min_gauge_samples) or fractions and a factor (the rest), each in the
    # range recovery can use.
    thresholds: Mapping[str, float] = field(default_factory=dict)

    def recovery_thresholds(self) -> Thresholds:
        """Recovery's thresholds: the design's, the plan's overrides, and the
        timeline's recovery minimum and timeout."""
        values: dict[str, Any] = {
            "min_recovery_ns": int(self.timeline.min_recovery * SECOND),
            "recovery_timeout_ns": int(self.timeline.recovery_timeout * SECOND),
        }
        for name, value in self.thresholds.items():
            if name in _SECONDS:
                values[f"{name}_ns"] = int(value * SECOND)
            elif name in _COUNTS:
                values[name] = int(value)
            else:
                values[name] = float(value)
        return Thresholds(**values)

    def victim_duration_seconds(self) -> float:
        """Long enough for every episode to time out its recovery."""
        t = self.timeline
        per_episode = t.episode + max(t.recovery_timeout, t.min_recovery)
        return (
            t.priming + t.baseline + len(self.episodes) * per_episode + t.final_recovery
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "profile": self.profile,
            "seed": self.seed,
            "binding": self.binding,
            "victim": self.victim.__dict__,
            "timeline": self.timeline.__dict__,
            "thresholds": dict(self.thresholds),
            "episodes": [
                {"type": episode.type, "dose": dict(episode.dose)}
                for episode in self.episodes
            ],
        }


def parse_plan(record: Mapping[str, Any]) -> Plan:
    """A plan record checked and read.

    Raises:
        PlanError: listing every problem with it.
    """
    if record.get("format") != FORMAT:
        raise PlanError([f"format is not {FORMAT}"])
    entries = record.get("episodes")
    if not isinstance(entries, list):
        raise PlanError(["episodes must be a list"])
    episodes, problems = _episodes(entries)
    sections = [
        *_section_problems("timeline", record.get("timeline", {}), _TIMELINE),
        *_section_problems("victim", record.get("victim", {}), _VICTIM),
        *_threshold_problems(record.get("thresholds") or {}),
    ]
    problems += sections
    problems += _order_problems(record.get("timeline", {}))
    if record.get("binding", "vllm-0.30") != "vllm-0.30":
        problems.append(f"no binding {record.get('binding')!r}")
    if not sections:
        # With the windows and rates readable, their samples are checked in
        # the same round: every problem is listed at once. A plan that can't
        # be built even so is one more problem, never a bare TypeError.
        try:
            plan = _plan_of(record, episodes, "", 0)
            problems += _sample_problems(plan)
            for index, episode in enumerate(episodes):
                if episode.type.startswith("S-") and _fits(
                    episode.dose.get("seconds"), _POSITIVE
                ):
                    if episode.duration(plan.timeline) >= plan.timeline.episode:
                        problems.append(
                            f"episodes[{index}]: short dose must be shorter than timeline.episode"
                        )
        except (KeyError, TypeError, ValueError) as error:
            problems.append(f"malformed plan: {error}")
    if problems:
        raise PlanError(problems)
    try:
        return _plan_of(
            record, episodes, str(record["profile"]), int(record.get("seed", 0))
        )
    except (KeyError, TypeError, ValueError) as error:
        raise PlanError([f"malformed plan: {error}"]) from error


def _plan_of(
    record: Mapping[str, Any], episodes: list[EpisodePlan], profile: str, seed: int
) -> Plan:
    return Plan(
        profile=profile,
        seed=seed,
        victim=Victim(**record.get("victim", {})),
        timeline=Timeline(**record.get("timeline", {})),
        episodes=tuple(episodes),
        thresholds=dict(record.get("thresholds") or {}),
    )


def _episodes(entries: list[Any]) -> tuple[list[EpisodePlan], list[str]]:
    episodes: list[EpisodePlan] = []
    problems = [] if entries else ["a plan has at least one episode"]
    for index, entry in enumerate(entries):
        try:
            episode = _episode(entry)
        except (KeyError, TypeError, ValueError) as error:
            problems.append(f"episodes[{index}]: {error}")
            continue
        episodes.append(episode)
        problems += _dose_problems(index, episode)
    return episodes, problems


# Each section's fields: their kind, and whether 0 is allowed.
_POSITIVE, _NON_NEGATIVE, _COUNT, _RATIO, _OPTIONAL = (
    "positive", "non_negative", "count", "ratio", "optional",
)  # fmt: skip
# The thresholds' fractions also take these, with each end open or closed.
_UNIT, _BELOW_ONE, _OPEN_UNIT, _AT_LEAST_ONE = (
    "unit", "below_one", "open_unit", "at_least_one",
)  # fmt: skip
_TIMELINE = {
    "priming": _POSITIVE,
    "baseline": _POSITIVE,
    "episode": _POSITIVE,
    "min_recovery": _NON_NEGATIVE,
    "recovery_timeout": _POSITIVE,
    "final_recovery": _NON_NEGATIVE,
    "min_clean": _NON_NEGATIVE,
}
_VICTIM = {
    "rate_per_second": _POSITIVE,
    "input_tokens": _COUNT,
    "output_tokens": _COUNT,
    "prefix_groups": _COUNT,
    "shared_prefix_ratio": _RATIO,
    "slo_ttft_ms": _OPTIONAL,
    "slo_e2e_ms": _OPTIONAL,
}


def _section_problems(name: str, values: Any, kinds: Mapping[str, str]) -> list[str]:
    if not isinstance(values, Mapping):
        return [f"{name} must be an object"]
    problems = [f"{name}.{key} is not a field" for key in values if key not in kinds]
    for key, value in values.items():
        kind = kinds.get(key)
        if kind is not None and not _fits(value, kind):
            problems.append(f"{name}.{key} must be {_DESCRIBED[kind]}")
    return problems


_DESCRIBED = {
    _POSITIVE: "a positive number",
    _NON_NEGATIVE: "a number, 0 or more",
    _COUNT: "a positive integer",
    _RATIO: "a number in (0, 1]",
    _OPTIONAL: "null or a positive number",
    _UNIT: "a number in [0, 1]",
    _BELOW_ONE: "a number in [0, 1)",
    _OPEN_UNIT: "a number in (0, 1)",
    _AT_LEAST_ONE: "a number, 1 or more",
}
_IN_RANGE: dict[str, Callable[[float], bool]] = {
    _POSITIVE: lambda value: value > 0,
    _NON_NEGATIVE: lambda value: value >= 0,
    _RATIO: lambda value: 0 < value <= 1,
    _OPTIONAL: lambda value: value > 0,
    _UNIT: lambda value: 0 <= value <= 1,
    _BELOW_ONE: lambda value: 0 <= value < 1,
    _OPEN_UNIT: lambda value: 0 < value < 1,
    _AT_LEAST_ONE: lambda value: value >= 1,
}


def _fits(value: Any, kind: str) -> bool:
    if kind == _OPTIONAL and value is None:
        return True
    if kind == _COUNT:
        return isinstance(value, int) and not isinstance(value, bool) and value > 0
    return _is_number(value) and _IN_RANGE[kind](value)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _order_problems(timeline: Any) -> list[str]:
    if not isinstance(timeline, Mapping):
        return []
    defaults = {f.name: f.default for f in fields(Timeline)}
    least = timeline.get("min_recovery", defaults["min_recovery"])
    most = timeline.get("recovery_timeout", defaults["recovery_timeout"])
    if _is_number(least) and _is_number(most) and least > most:
        return ["timeline.min_recovery is longer than timeline.recovery_timeout"]
    return []


def _threshold_problems(thresholds: Any) -> list[str]:
    if not isinstance(thresholds, Mapping):
        return ["thresholds must be an object"]
    problems = []
    for name, value in thresholds.items():
        kind = _THRESHOLDS.get(name)
        if kind is None:
            problems.append(f"thresholds.{name} is not a threshold")
        elif kind != _COUNT and not _is_number(value):
            problems.append(f"thresholds.{name} must be a number")
        elif not _fits(value, kind):
            problems.append(f"thresholds.{name} must be {_DESCRIBED[kind]}")
    return problems


# The types whose recovery is judged on the victim's waits and the waiting
# gauge (recovery's queue criteria), and their short twins.
_QUEUE_TYPES = frozenset({"F1", "T1", "W1"})


def _sample_problems(plan: Plan, poll_seconds: float = POLL_SECONDS) -> list[str]:
    """A baseline or hold too short for the samples queue recovery needs.

    A queue criterion holds over a hold with at least ``min_gauge_samples``
    waiting counts and ``min_wait_samples`` waits, and never holds at all
    when the baseline has fewer: such a plan's F1, T1 and W1 would always
    time out. Each window needs one scrape more than the minimum, since a
    poll takes a little longer than its period, and the victim's expected
    requests in it.
    """
    if not any(base_type(e.type) in _QUEUE_TYPES for e in plan.episodes):
        return []
    thresholds = plan.recovery_thresholds()
    windows = {
        "timeline.baseline": plan.timeline.baseline,
        "thresholds.hold": thresholds.hold_ns / SECOND,
    }
    scrapes = (thresholds.min_gauge_samples + 1) * poll_seconds
    rate = plan.victim.rate_per_second
    problems = []
    for name, seconds in windows.items():
        if seconds < scrapes:
            problems.append(
                f"{name} is {seconds:g} s: queue recovery needs "
                f"{thresholds.min_gauge_samples} waiting counts, at least "
                f"{scrapes:g} s at one scrape per {poll_seconds:g} s"
            )
        if seconds * rate < thresholds.min_wait_samples:
            problems.append(
                f"{name} is {seconds:g} s: queue recovery needs "
                f"{thresholds.min_wait_samples} victim waits, at least "
                f"{thresholds.min_wait_samples / rate:g} s at {rate:g} requests/s"
            )
    return problems


_SECONDS = frozenset({"window", "hold", "cadence_hold", "priming_window"})
_COUNTS = frozenset({"min_wait_samples", "min_gauge_samples"})
# Each threshold a plan may override, and its range: recovery divides by
# 1 - rate_tolerance, takes the exceedance_quantile of a binomial with
# exceedance_share, and calls a gap long past long_gap_factor times a p99.
_THRESHOLDS = {
    **dict.fromkeys(_SECONDS, _POSITIVE),
    **dict.fromkeys(_COUNTS, _COUNT),
    "cached_loss_below": _RATIO,
    "cached_recovered_at": _RATIO,
    "kv_margin": _BELOW_ONE,
    "priming_cached_at_least": _UNIT,
    "rate_tolerance": _BELOW_ONE,
    "long_gap_factor": _AT_LEAST_ONE,
    "exceedance_share": _OPEN_UNIT,
    "exceedance_quantile": _OPEN_UNIT,
    "hit_ratio_drop": _RATIO,
}


def load_plan(path: Path) -> Plan:
    return parse_plan(json.loads(path.read_text(encoding="utf-8")))


def _episode(entry: Mapping[str, Any]) -> EpisodePlan:
    row = episode_type(str(entry["type"]))
    dose = {**(row.default_dose or {}), **dict(entry.get("dose") or {})}
    return EpisodePlan(row.id, dose)


def _dose_problems(index: int, episode: EpisodePlan) -> list[str]:
    where = f"episodes[{index}] ({episode.type})"
    method = episode.row.method
    if episode.type in ("F5", "R0"):
        rank = episode.dose.get("rank")
        if type(rank) is not int or rank not in (0, 1):
            return [f"{where}: rank must be 0 or 1"]
    if method == TRANSFER:
        devices = episode.dose.get("devices")
        if (
            not isinstance(devices, list)
            or len(devices) != 2
            or not all(type(d) is int and d >= 0 for d in devices)
            or devices[0] == devices[1]
        ):
            return [
                f"{where}: specify two distinct CUDA device indices in dose.devices"
            ]
    short = episode.type.startswith("S-")
    if short and not _fits(episode.dose.get("seconds"), _POSITIVE):
        return [f"{where}: short dose needs positive seconds"]
    try:
        if method == NEIGHBOR:
            episode.neighbor_shape()
        elif method == PULSE:
            check_schedule(
                episode.dose["pulse_ms"] / 1000, episode.dose["period_ms"] / 1000
            )
            if short and episode.dose["pulse_ms"] > 1000 * episode.dose["seconds"]:
                return [f"{where}: pulse exceeds short dose"]
        elif method == CAPTURE and not 0 < float(episode.dose["seconds"]) <= 60:
            return [f"{where}: a capture lasts more than 0 and at most 60 s"]
    except (KeyError, TypeError, ValueError, PulseRefused) as error:
        return [f"{where}: bad dose: {error}"]
    return []


__all__ = [
    "FORMAT",
    "POLL_SECONDS",
    "EpisodePlan",
    "Plan",
    "PlanError",
    "Timeline",
    "Victim",
    "load_plan",
    "parse_plan",
]
