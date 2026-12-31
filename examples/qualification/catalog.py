"""#221's episode catalog (design A.4): each type's label and how it is injected.

A type's label is what a correct diagnosis claims (``expects``), which other
findings are neutral (``secondary`` through one of #218's edges, and
``allows``), and its cause class. Its method is how the harness injects it:
neighbor traffic, a process pulse, a capture, a collector outage, peer
copies, or an idle control.

Short twins inherit the fault label and use a shorter actuation window.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

from stormlog.infer.qualify.ground_truth import Expectation, Neutral
from stormlog.infer.qualify.vocabulary import (
    CAPTURE_PAUSE,
    HOST_STALL,
    KV_PREEMPTION_PRESSURE,
    LOAD_INCREASE,
    LONGER_INPUTS,
    LONGER_OUTPUTS,
    MIXED_PREFILL_INTERFERENCE,
    PREFIX_CACHE_LOSS,
    QUEUE_SATURATION,
    RANK_DELAY,
    TRANSFER_DEGRADATION,
)

from .outages import OUTAGES

OUTAGE = "collector_outage"
NEIGHBOR = "neighbor"
PULSE = "pulse"
CAPTURE = "capture"
NOTHING = "none"

TRANSFER = "peer_copy"
TP_TYPES = ("F5", "R0", "F6")


@dataclass(frozen=True)
class EpisodeType:
    """One row of A.4's catalog."""

    id: str
    cause_class: str
    method: str
    expects: tuple[Expectation, ...] = ()
    secondary: tuple[Neutral, ...] = ()
    allows: tuple[Neutral, ...] = ()
    pulse_role: str | None = None
    default_dose: Mapping[str, Any] | None = None


def _fault(kind: str, component: str) -> tuple[Expectation, ...]:
    return (Expectation(kind, component),)


def _workload(kind: str) -> tuple[Expectation, ...]:
    return (
        Expectation(kind, "workload", cause="workload_change", min_severity="info"),
    )


def _via(upstream: str, kind: str, component: str) -> Neutral:
    return Neutral(kind, component, edge=f"{upstream}->{kind}")


def _allowed(*kinds: str) -> tuple[Neutral, ...]:
    return tuple(Neutral(kind, "workload") for kind in kinds)


_LONG = {"input_tokens": 2048, "output_tokens": 1024}
_PULSE = {"pulse_ms": 100, "period_ms": 2000}

CATALOG: dict[str, EpisodeType] = {
    episode.id: episode
    for episode in (
        EpisodeType(
            "F1",
            "fault",
            NEIGHBOR,
            _fault(QUEUE_SATURATION, "scheduler"),
            (_via(QUEUE_SATURATION, MIXED_PREFILL_INTERFERENCE, "scheduler"),),
            _allowed(LOAD_INCREASE),
        ),
        EpisodeType("T1", "workload_change", NEIGHBOR, _workload(LOAD_INCREASE)),
        EpisodeType(
            "F2",
            "fault",
            NEIGHBOR,
            _fault(KV_PREEMPTION_PRESSURE, "kv_cache"),
            (
                _via(KV_PREEMPTION_PRESSURE, QUEUE_SATURATION, "scheduler"),
                _via(KV_PREEMPTION_PRESSURE, MIXED_PREFILL_INTERFERENCE, "scheduler"),
            ),
            _allowed(LOAD_INCREASE, LONGER_INPUTS, LONGER_OUTPUTS),
            default_dose={"concurrency": 8, **_LONG},
        ),
        # Mixed prefill is neither secondary nor allowed (the lead's ruling,
        # 2026-10-04): no #218 edge leads to it from a workload change, and
        # an info workload_change finding is never a false claim anyway, so
        # allowing it would only mask a real mixed-prefill fault.
        EpisodeType(
            "T2",
            "workload_change",
            NEIGHBOR,
            _workload(LONGER_INPUTS),
            allows=_allowed(LOAD_INCREASE),
            default_dose={"concurrency": 2, **_LONG},
        ),
        EpisodeType(
            "F3",
            "fault",
            NEIGHBOR,
            _fault(PREFIX_CACHE_LOSS, "prefix_cache"),
            (_via(PREFIX_CACHE_LOSS, MIXED_PREFILL_INTERFERENCE, "scheduler"),),
            _allowed(LOAD_INCREASE),
        ),
        EpisodeType("T3", "workload_change", NEIGHBOR, _workload(LOAD_INCREASE)),
        EpisodeType("T3b", "workload_change", NEIGHBOR, _workload(LOAD_INCREASE)),
        EpisodeType(
            "F4a",
            "fault",
            PULSE,
            _fault(HOST_STALL, "engine_core"),
            (_via(HOST_STALL, QUEUE_SATURATION, "scheduler"),),
            pulse_role="engine_core",
            default_dose=_PULSE,
        ),
        EpisodeType(
            "F4b",
            "fault",
            PULSE,
            _fault(HOST_STALL, "api_server"),
            pulse_role="api_server",
            default_dose=_PULSE,
        ),
        EpisodeType(
            "H0",
            "workload_change",
            PULSE,
            pulse_role="engine_core",
            default_dose={"pulse_ms": 5, "period_ms": 2000},
        ),
        EpisodeType(
            "W1",
            "workload_change",
            NEIGHBOR,
            _workload(LONGER_OUTPUTS),
            allows=_allowed(LOAD_INCREASE),
        ),
        EpisodeType(
            "I1",
            "instrumentation",
            CAPTURE,
            allows=(
                Neutral(CAPTURE_PAUSE, "profiler"),
                _via(CAPTURE_PAUSE, HOST_STALL, "engine_core"),
            ),
            default_dose={"seconds": 10},
        ),
        EpisodeType(
            "F5",
            "fault",
            PULSE,
            (Expectation(RANK_DELAY, "worker", rank=1),),
            pulse_role="worker_tp1",
            default_dose={**_PULSE, "rank": 1},
        ),
        EpisodeType(
            "R0",
            "placebo",
            PULSE,
            pulse_role="worker_tp1",
            default_dose={"pulse_ms": 5, "period_ms": 2000, "rank": 1},
        ),
        EpisodeType(
            "F6", "fault", TRANSFER, _fault(TRANSFER_DEGRADATION, "interconnect")
        ),
        EpisodeType("P", "placebo", PULSE, pulse_role="sidecar", default_dose=_PULSE),
        EpisodeType("N", "none", NOTHING),
        *(EpisodeType(name, "instrumentation", OUTAGE) for name in OUTAGES),
    )
}


for _fault_id in ("F1", "F2", "F3", "F4a", "F4b"):
    CATALOG[f"S-{_fault_id}"] = replace(CATALOG[_fault_id], id=f"S-{_fault_id}")


def episode_type(name: str) -> EpisodeType:
    """A catalog row.

    Raises:
        ValueError: for an unknown episode type.
    """
    if name in CATALOG:
        return CATALOG[name]
    raise ValueError(f"unknown episode type {name!r}")


__all__ = [
    "CAPTURE",
    "CATALOG",
    "NEIGHBOR",
    "NOTHING",
    "OUTAGE",
    "PULSE",
    "TP_TYPES",
    "TRANSFER",
    "EpisodeType",
    "episode_type",
]
