"""Short fault plans, dosing, and independent watcher evidence."""

from __future__ import annotations

import pytest

from examples.qualification.plan import FORMAT, Plan, PlanError, parse_plan
from examples.qualification.short import ShortPredicate
from stormlog.infer.qualify.recovery import SECOND, Baseline, Signals
from stormlog.infer.watch.triggers import DATA_GAP, VIOLATING
from tests.vllm_scrape_helpers import exposition, scrape


def _short(seconds: object, kind: str = "S-F2") -> Plan:
    return parse_plan(
        {
            "format": FORMAT,
            "profile": "smoke",
            "episodes": [{"type": kind, "dose": {"seconds": seconds}}],
        }
    )


def test_short_dose_survives_round_trip() -> None:
    plan = _short(2)
    episode = plan.episodes[0]
    assert episode.duration(plan.timeline) == 2
    assert episode.neighbor_shape().concurrency == 8
    assert parse_plan(plan.to_record()) == plan
    assert _short(1, "S-F4a").episodes[0].row.pulse_role == "engine_core"
    with pytest.raises(PlanError, match="pulse exceeds"):
        _short(0.01, "S-F4a")


@pytest.mark.parametrize("seconds", [None, False, 0, -1, 45, 50, float("inf")])
def test_short_dose_is_strictly_shorter(seconds: object) -> None:
    with pytest.raises(PlanError, match="short dose"):
        _short(seconds)


def test_one_tick_windows_use_the_previous_scrape() -> None:
    baseline = Baseline.measure(Signals(in_flight=None), 0, SECOND)
    pred = ShortPredicate("queue_saturation", baseline, SECOND, SECOND)
    busy = exposition(gauges={"vllm:num_requests_waiting": 100})
    pred.observe(scrape(busy, 0))
    assert pred.samples[-1]["state"] == DATA_GAP
    assert pred.longest is None
    for i in range(1, 10):
        pred.observe(scrape(busy, i))
        assert pred.samples[-1]["state"] == VIOLATING
    assert pred.longest == 8 * SECOND


def test_one_tick_windows_do_not_bridge_a_missing_scrape() -> None:
    baseline = Baseline.measure(Signals(in_flight=None), 0, SECOND)
    pred = ShortPredicate("queue_saturation", baseline, SECOND, SECOND)
    busy = exposition(gauges={"vllm:num_requests_waiting": 100})
    pred.observe(scrape(busy, 0), warmup=True)
    pred.observe(scrape(busy, 1))
    assert pred.samples[-1]["state"] == VIOLATING
    pred.observe(scrape(None, 2))
    assert pred.samples[-1]["state"] == DATA_GAP
    pred.observe(scrape(busy, 3))
    assert pred.longest == 0


def test_watch_duration_breaks_on_missing_samples() -> None:
    baseline = Baseline.measure(Signals(in_flight=None), 0, SECOND)
    pred = ShortPredicate("queue_saturation", baseline, 2 * SECOND, SECOND)
    busy = exposition(gauges={"vllm:num_requests_waiting": 100})
    for i in range(6):
        pred.observe(scrape(busy, i))
    duration = pred.record()["duration_ns"]
    assert duration is not None and 0 < duration < 6 * SECOND
    pred.observe(scrape(None, 6))
    pred.observe(scrape(busy, 7))
    pred.observe(scrape(busy, 22))
    assert pred.record()["duration_ns"] == duration


def test_host_stalls_are_not_visible_in_metrics() -> None:
    baseline = Baseline.measure(Signals(in_flight=None), 0, SECOND)
    pred = ShortPredicate("host_stall", baseline, 2 * SECOND, SECOND)
    for i in range(5):
        pred.observe(scrape(exposition(), i))
    assert pred.record()["duration_ns"] is None
