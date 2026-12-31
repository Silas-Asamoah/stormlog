"""Loopback collector faults for the victim's OTLP exporter."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from stormlog.infer.qualify.recovery import Timing

from ..observability.fake_collector import FakeCollector

OUTAGES = {"X1": "disconnect", "X2": "http_503", "X3": "slow_ack"}
ACK_DELAY_SECONDS = 8.0


class OutageCollector(FakeCollector):
    """Apply one fault to incoming exports, then require a fresh healthy batch."""

    def __init__(self, store: Path):
        super().__init__("127.0.0.1:0", store)
        self._state = threading.Lock()
        self._active: str | None = None
        self._affected = 0
        self._delayed = 0
        self._drained_ns: int | None = None
        self._recovered: int | None = None
        self._first: int | None = None

    def begin(self, fault: str) -> None:
        with self._state:
            self._active = fault
            self._first = self._recovered = None
            self._drained_ns = None
            self._affected = 0

    def restore(self) -> None:
        with self._state:
            self._active = None

    def receive(self, body: bytes, media: str) -> tuple[int, int]:
        with self._state:
            fault = self._active
            if fault is None:
                result = super().receive(body, media)
                if self._recovered is None and not self._delayed:
                    self._recovered = time.time_ns()
                return result
            if fault == "X3":
                result = super().receive(body, media)
                self._delayed += 1
            self._first = self._first or time.time_ns()
            self._affected += 1
            if fault != "X3":
                with self._lock:
                    self._requests += 1
        if fault == "X1":
            raise ConnectionAbortedError("qualification collector disconnected")
        if fault == "X2":
            return 503, 0
        # The store is durable before the delay. Never hold the state lock
        # while waiting or restoration would block behind a slow response.
        try:
            self._stop.wait(ACK_DELAY_SECONDS)
            return result
        finally:
            with self._state:
                self._delayed -= 1
                if not self._delayed:
                    self._drained_ns = time.time_ns()

    def timing(self, start: int, end: int) -> Timing:
        with self._state:
            # Restoring the endpoint only affects new batches. An X3 reply
            # can still keep the exporter waiting past the action's end.
            effect_end = None if self._delayed else max(end, self._drained_ns or end)
            return Timing(
                self._first or start, "collector_outage", effect_end, self._recovered
            )

    def evidence(self) -> dict[str, Any]:
        with self._state:
            return {
                "affected_exports": self._affected,
                "first_export_ns": self._first,
                "last_delay_end_ns": self._drained_ns,
                "healthy_export_ns": self._recovered,
                **self.counts(),
            }
