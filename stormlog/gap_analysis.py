"""Shared hidden-memory gap analysis utilities."""

import logging
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Sequence, TypeVar, cast

import numpy as np
from scipy import stats

from .derived_fields import compute_event_fields

try:
    from .phases import PhaseAttribution, PhaseReplayIndex
except ImportError:  # pragma: no cover - phase package may land in another slice
    PhaseAttribution = Any  # type: ignore[assignment,misc]
    PhaseReplayIndex = Any  # type: ignore[assignment,misc]
from .telemetry import TelemetryEventLike

_LOGGER = logging.getLogger(__name__)

EventT = TypeVar("EventT", bound=TelemetryEventLike)


def hidden_gap_bytes(event: TelemetryEventLike) -> int | None:
    """Device memory outside the allocator: device used minus allocator reserved."""
    if event.device_used_bytes is None or event.allocator_reserved_bytes is None:
        return None
    return event.device_used_bytes - event.allocator_reserved_bytes


def hidden_gap_baseline_bytes(event: TelemetryEventLike) -> int:
    """Non-negative baseline hidden gap for a baseline event.

    Clamped at zero so a transient negative reading from non-atomic
    allocator vs. device counter reads cannot inflate subsequent growth.
    """
    gap = hidden_gap_bytes(event)
    return max(0, gap) if gap is not None else 0


def from_hidden_gap_baseline(events: Sequence[EventT]) -> list[EventT]:
    """Return the events with a hidden gap, from the baseline on.

    The baseline is the first event in which the process holds allocator
    memory. The rules that judge the hidden gap by its size measure its growth
    above the baseline's gap, not the gap itself. On CUDA and ROCm the
    device's used memory covers the whole GPU, so the gap holds the CUDA
    context, library workspaces outside the allocator and any other process on
    the GPU from the start: overhead, not an anomaly. Events before the
    process holds allocator memory are left out, as the context arrives with
    the first allocation.
    """
    with_gap = [event for event in events if hidden_gap_bytes(event) is not None]
    for index, event in enumerate(with_gap):
        if (event.allocator_reserved_bytes or 0) > 0:
            return with_gap[index:]
    return []


@dataclass
class GapFinding:
    """A classified finding from hidden-memory gap analysis."""

    classification: str  # 'transient_spike' | 'persistent_drift' | 'fragmentation_like'
    severity: str  # 'info', 'warning', 'critical'
    confidence: float  # 0.0 to 1.0
    evidence: dict[str, Any]
    description: str
    remediation: List[str]
    evidence_timestamp_ns: int | None = None
    phase_attribution: PhaseAttribution | None = None


def _sample_events(events: Sequence[TelemetryEventLike]) -> list[TelemetryEventLike]:
    return [
        event for event in events if str(event.event_type).strip().lower() == "sample"
    ]


def _gap_usable_events(
    sample_events: Sequence[TelemetryEventLike],
) -> list[TelemetryEventLike]:
    return from_hidden_gap_baseline(
        [
            event
            for event in sample_events
            if event.device_total_bytes is not None and event.device_total_bytes > 0
        ]
    )


def _allocator_fragmentation_events(
    sample_events: Sequence[TelemetryEventLike],
) -> list[TelemetryEventLike]:
    return [
        event for event in sample_events if (event.allocator_reserved_bytes or 0) > 0
    ]


def analyze_hidden_memory_gaps(
    events: Sequence[TelemetryEventLike],
    thresholds: Mapping[str, float],
    format_memory: Callable[[int], str],
    remediation_by_classification: Mapping[str, List[str]],
    phase_resolver: PhaseReplayIndex | None = None,
) -> List[GapFinding]:
    """Classify allocator-vs-device hidden memory gaps over time.

    The spike and drift classifiers run only once the hidden gap has grown
    above its baseline (see ``from_hidden_gap_baseline``) by
    ``gap_ratio_threshold`` of the device. The fragmentation classifier reads
    the allocator's split blocks, inside reserved memory and not in the gap,
    so it runs either way.
    """
    sample_events = _sample_events(events)
    usable_events = _gap_usable_events(sample_events)
    gaps = [float(cast(int, hidden_gap_bytes(event))) for event in usable_events]
    frag_candidates = _allocator_fragmentation_events(sample_events)

    if len(usable_events) < 3 and len(frag_candidates) < 3:
        return []

    _LOGGER.debug(
        "Running hidden-memory gap classifiers on %d gap samples (%d allocator samples)",
        len(usable_events),
        len(frag_candidates),
    )

    findings: List[GapFinding] = []
    if (
        len(usable_events) >= 3
        and _gap_growth_ratio(usable_events, gaps) >= thresholds["gap_ratio_threshold"]
    ):
        findings.extend(
            _detect_gap_transient_spikes(
                events=usable_events,
                gaps=gaps,
                z_threshold=thresholds["gap_spike_zscore"],
                remediation=remediation_by_classification.get("transient_spike", []),
                phase_resolver=phase_resolver,
            )
        )
        findings.extend(
            _detect_gap_persistent_drift(
                events=usable_events,
                gaps=gaps,
                timestamps_ns=[event.timestamp_ns for event in usable_events],
                drift_r_squared_threshold=thresholds["gap_drift_r_squared"],
                format_memory=format_memory,
                remediation=remediation_by_classification.get("persistent_drift", []),
                phase_resolver=phase_resolver,
            )
        )
    if len(frag_candidates) >= 3:
        findings.extend(
            _detect_gap_fragmentation_pattern(
                events=frag_candidates,
                gaps=gaps,
                fragmentation_threshold=thresholds["gap_fragmentation_ratio"],
                remediation=remediation_by_classification.get("fragmentation_like", []),
                phase_resolver=phase_resolver,
            )
        )

    severity_order = {"critical": 0, "warning": 1, "info": 2}
    findings.sort(
        key=lambda finding: (
            severity_order.get(finding.severity, 9),
            -finding.confidence,
        )
    )

    _LOGGER.debug("Hidden-memory gap analysis produced %d finding(s)", len(findings))
    return findings


def _gap_growth_ratio(
    events: Sequence[TelemetryEventLike], gaps: Sequence[float]
) -> float:
    """The gap's largest growth above its baseline, as a share of the device."""
    baseline = max(0.0, gaps[0])
    return max(
        (gap - baseline) / cast(int, event.device_total_bytes)
        for event, gap in zip(events, gaps)
    )


def _detect_gap_transient_spikes(
    events: Sequence[TelemetryEventLike],
    gaps: List[float],
    z_threshold: float,
    remediation: List[str],
    phase_resolver: PhaseReplayIndex | None,
) -> List[GapFinding]:
    """Detect transient spikes in the gap series using z-score."""
    arr = np.asarray(gaps, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std == 0 or np.isnan(std):
        return []

    spike_indices = [
        index
        for index, gap_value in enumerate(arr)
        if (gap_value - mean) / std > z_threshold
    ]
    if not spike_indices:
        return []

    max_idx = int(np.argmax(arr))
    max_gap = float(arr[max_idx])
    max_z = (max_gap - mean) / std
    phase_event = events[max_idx]

    severity = "critical" if max_z > 2 * z_threshold else "warning"
    confidence = min(1.0, max_z / (3 * z_threshold))

    return [
        GapFinding(
            classification="transient_spike",
            severity=severity,
            confidence=round(confidence, 3),
            evidence={
                "spike_count": len(spike_indices),
                "max_gap_bytes": max_gap,
                "max_zscore": round(max_z, 3),
                "mean_gap_bytes": round(mean, 1),
                "std_gap_bytes": round(std, 1),
            },
            description=(
                f"Detected {len(spike_indices)} transient spike(s) in the "
                f"device-vs-allocator gap (max z-score {max_z:.1f})."
            ),
            remediation=list(remediation),
            evidence_timestamp_ns=phase_event.timestamp_ns,
            phase_attribution=_resolve_phase_attribution(phase_resolver, phase_event),
        )
    ]


def _detect_gap_persistent_drift(
    events: Sequence[TelemetryEventLike],
    gaps: List[float],
    timestamps_ns: List[int],
    drift_r_squared_threshold: float,
    format_memory: Callable[[int], str],
    remediation: List[str],
    phase_resolver: PhaseReplayIndex | None,
) -> List[GapFinding]:
    """Detect persistent upward drift in the gap via linear regression."""
    if len(gaps) < 5:
        return []

    x = np.asarray(timestamps_ns, dtype=float)
    x = x - x[0]  # relative time
    y = np.asarray(gaps, dtype=float)

    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value**2

    if slope <= 0 or r_squared < drift_r_squared_threshold:
        return []

    severity = "critical" if r_squared > 0.85 else "warning"
    confidence = round(min(1.0, r_squared), 3)
    slope_bytes_per_sec = slope * 1e9
    phase_event = events[-1]

    return [
        GapFinding(
            classification="persistent_drift",
            severity=severity,
            confidence=confidence,
            evidence={
                "slope_bytes_per_sec": round(slope_bytes_per_sec, 1),
                "r_squared": round(r_squared, 4),
                "p_value": round(p_value, 6),
                "gap_start_bytes": round(float(y[0]), 1),
                "gap_end_bytes": round(float(y[-1]), 1),
            },
            description=(
                f"Device-vs-allocator gap is drifting upward at "
                f"{format_memory(int(abs(slope_bytes_per_sec)))}/s "
                f"(R²={r_squared:.2f})."
            ),
            remediation=list(remediation),
            evidence_timestamp_ns=phase_event.timestamp_ns,
            phase_attribution=_resolve_phase_attribution(phase_resolver, phase_event),
        )
    ]


def _detect_gap_fragmentation_pattern(
    events: Sequence[TelemetryEventLike],
    gaps: List[float],
    fragmentation_threshold: float,
    remediation: List[str],
    phase_resolver: PhaseReplayIndex | None,
) -> List[GapFinding]:
    """Detect fragmentation: reserved memory held in inactive split blocks.

    Uses the derived ``fragmentation_ratio``, which needs the allocator's
    inactive-split counter; reserved memory that is merely cached for reuse is
    not fragmentation, so collectors without that counter never classify it.
    """
    frag_ratios: List[float] = []
    frag_events: List[TelemetryEventLike] = []
    for event in events:
        derived = compute_event_fields(event)
        frag = derived.get("fragmentation_ratio")
        if frag is not None:
            frag_ratios.append(frag)
            frag_events.append(event)

    if not frag_ratios:
        return []

    avg_frag = float(np.mean(frag_ratios))
    max_frag = float(np.max(frag_ratios))
    if avg_frag < fragmentation_threshold:
        return []

    severity = "critical" if avg_frag > 0.5 else "warning"
    confidence = round(min(1.0, avg_frag / 0.6), 3)
    phase_event = frag_events[int(np.argmax(frag_ratios))]

    return [
        GapFinding(
            classification="fragmentation_like",
            severity=severity,
            confidence=confidence,
            evidence={
                "avg_fragmentation_ratio": round(avg_frag, 4),
                "max_fragmentation_ratio": round(max_frag, 4),
                "avg_gap_bytes": round(float(np.mean(gaps)), 1) if gaps else None,
                "sample_count": len(frag_ratios),
            },
            description=(
                f"Inactive split blocks average {avg_frag:.0%} of reserved memory: "
                "freed space inside segments still in use, which can neither "
                "return to the device nor serve a larger request."
            ),
            remediation=list(remediation),
            evidence_timestamp_ns=phase_event.timestamp_ns,
            phase_attribution=_resolve_phase_attribution(phase_resolver, phase_event),
        )
    ]


def _resolve_phase_attribution(
    phase_resolver: PhaseReplayIndex | None,
    event: TelemetryEventLike,
) -> PhaseAttribution | None:
    if phase_resolver is None:
        return None
    if not hasattr(phase_resolver, "resolve_for_event"):
        return None
    return cast("PhaseAttribution | None", phase_resolver.resolve_for_event(event))
