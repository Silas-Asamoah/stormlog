"""Measure consecutive violating watcher samples independently of the dose."""

from __future__ import annotations

from collections import deque
from typing import Any

from stormlog.infer.diagnosis_signals import SignalConfig
from stormlog.infer.qualify.recovery import Baseline
from stormlog.infer.vllm_telemetry import VllmScrapeRecord
from stormlog.infer.watch.history import Stamped
from stormlog.infer.watch.predicates import Entry, SignalExceeds, select_window
from stormlog.infer.watch.triggers import DATA_GAP, VIOLATING


class ShortPredicate:
    """Longest observed violation, bounded below by consecutive scrape times.

    Gaps break a streak. No usable window means unknown, even when the
    injector successfully applied the fault.
    """

    def __init__(self, kind: str, baseline: Baseline, window_ns: int, tick_ns: int):
        reference = baseline.hit_ratio_median if baseline.hit_ratio_count else None
        self.signal = SignalExceeds(kind, SignalConfig(reference=reference))
        self.window_ns = window_ns
        self.tick_ns = tick_ns
        self.history: deque[Entry] = deque()
        self.samples: list[dict[str, Any]] = []
        self.longest: int | None = None
        self.start: int | None = None

    def observe(self, record: VllmScrapeRecord, *, warmup: bool = False) -> None:
        at = record.completed_at_ns or record.observed_at_ns
        first = record.observed_at_ns
        if self.history:
            gap = at - self.history[-1][0].done_mono_ns
            if gap <= 0 or gap > 2 * self.tick_ns:
                self.history.clear()
                self.start = None
        self.history.append((Stamped(first, at, first), record))
        while self.history[0][0].done_mono_ns < at - self.window_ns - self.tick_ns:
            self.history.popleft()
        if warmup:
            return
        window = select_window(
            list(self.history),
            at_ns=at,
            window_ns=self.window_ns,
            tick_ns=self.tick_ns,
            require_interval=True,
        )
        reasons: tuple[str, ...]
        if window.reason:
            state, reasons = DATA_GAP, (window.reason,)
        else:
            result = self.signal.evaluate(window.scrapes)
            state, reasons = result.classification, result.reasons
        self.samples.append({"at_ns": at, "state": state, "reasons": list(reasons)})
        if state != VIOLATING:
            self.start = None
        if state != DATA_GAP and self.longest is None:
            self.longest = 0
        if state == VIOLATING:
            if self.start is None:
                self.start = at
            self.longest = max(self.longest or 0, at - self.start)

    def record(self) -> dict[str, Any]:
        return {
            "kind": self.signal.kind,
            "window_ns": self.window_ns,
            "duration_ns": self.longest,
            "samples": self.samples,
        }
