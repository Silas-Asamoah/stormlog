"""The victim's SLO outcomes, for the impact layer (#221 design A.6, layer 4).

Each victim request is counted in the interval it arrived in (arrival
membership: its intended arrival, else its send). The shared client SLO
evaluator calls a violation a missed request.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Iterable

from stormlog.infer.qualify.ground_truth import OutcomeCounts
from stormlog.infer.slo import Criterion, SloSpec, evaluate_request

MET = "met"
VIOLATION = "violation"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class Slo:
    """The client-boundary criteria (#221's ``SLO_DX``): TTFT and e2e."""

    ttft_ms: float | None = None
    e2e_ms: float | None = None

    @property
    def defined(self) -> bool:
        return self.ttft_ms is not None or self.e2e_ms is not None

    @cached_property
    def spec(self) -> SloSpec:
        limits = (("ttft", self.ttft_ms), ("e2e", self.e2e_ms))
        return SloSpec(
            name="SLO_DX",
            criteria=tuple(
                Criterion(metric, "client", limit)
                for metric, limit in limits
                if limit is not None
            ),
        )


def outcome(record: dict[str, Any], slo: Slo) -> str:
    verdict = evaluate_request(record, slo.spec).outcome
    return VIOLATION if verdict == "missed" else verdict


def arrived_at(record: dict[str, Any]) -> int:
    intended = record.get("intended_at_ns")
    return int(record["started_at_ns"] if intended is None else intended)


def count_outcomes(
    records: Iterable[dict[str, Any]], start_ns: int, end_ns: int, slo: Slo
) -> OutcomeCounts:
    """The victim's outcomes for requests that arrived in [start_ns, end_ns]."""
    tally = {MET: 0, VIOLATION: 0, UNKNOWN: 0}
    for record in records:
        if record.get("event_type") != "infer.request":
            continue
        if start_ns <= arrived_at(record) <= end_ns:
            tally[outcome(record, slo)] += 1
    return OutcomeCounts(
        violations=tally[VIOLATION], met=tally[MET], unknown=tally[UNKNOWN]
    )


__all__ = [
    "MET",
    "UNKNOWN",
    "VIOLATION",
    "Slo",
    "arrived_at",
    "count_outcomes",
    "outcome",
]
