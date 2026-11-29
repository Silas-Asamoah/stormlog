"""Targeted regression tests for STORM-01..05 audit fixes."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import psutil
import pytest

import stormlog.device_collectors as collectors
import stormlog.profiler as profiler_module
from stormlog.cpu_profiler import CPUMemoryTracker
from stormlog.infer.config import ProfileConfig
from stormlog.infer.profile import InferenceProfiler
from stormlog.profiler import GPUMemoryProfiler


def test_storm01_stale_cpu_worker_cannot_append_into_new_session() -> None:
    """STORM-01: A timed-out session-1 sampler thread must not bleed into session 2."""
    probe_entered = threading.Event()
    release_slow_probe = threading.Event()
    calls = {"n": 0}

    class _SlowThenFastProcess:
        def oneshot(self) -> object:
            return contextlib.nullcontext()

        def memory_info(self) -> object:
            calls["n"] += 1
            # First two calls are start_tracking initial rss + start event.
            # Third call is the background loop's first sample inside session 1: stall it.
            if calls["n"] == 3:
                probe_entered.set()
                release_slow_probe.wait(timeout=3.0)
                return SimpleNamespace(rss=999_999_999, vms=999_999_999)
            return SimpleNamespace(rss=1_000_000, vms=2_000_000)

    with patch(
        "stormlog.cpu_profiler.psutil.Process", return_value=_SlowThenFastProcess()
    ):
        tracker = CPUMemoryTracker(sampling_interval=0.01)
        tracker.start_tracking()
        assert probe_entered.wait(
            timeout=1.0
        ), "Session 1 worker did not enter slow probe"

        # Stop session 1 while its worker is blocked inside the slow probe.
        with patch.object(threading.Thread, "join", lambda self, timeout=None: None):
            tracker.stop_tracking()

        # Immediately start session 2 with its own fresh stop_event and generation token.
        tracker.start_tracking()
        session2_id = tracker.get_session_summary().session_id  # type: ignore[union-attr]

        # Now release session 1's blocked worker.
        release_slow_probe.set()
        time.sleep(0.05)

        tracker.stop_tracking()

        events = tracker.get_events()
        assert all(ev.memory_allocated != 999_999_999 for ev in events)
        assert all(ev.session_id == session2_id for ev in events)
        assert tracker.stats["peak_memory"] != 999_999_999


def test_storm02_cuda_collector_uses_mem_get_info_for_device_wide_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STORM-02: CudaDeviceCollector reports true device-wide (total - free) usage via mem_get_info."""
    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="cuda", index=1),
    )
    monkeypatch.setattr(
        collectors.torch.cuda, "memory_allocated", lambda _device: 1_000
    )
    monkeypatch.setattr(collectors.torch.cuda, "memory_reserved", lambda _device: 2_000)
    monkeypatch.setattr(
        collectors.torch.cuda,
        "mem_get_info",
        lambda device_idx: (2_500, 10_000),
    )
    monkeypatch.setattr(
        collectors.torch.cuda,
        "memory_stats",
        lambda _device: {
            "active_bytes.all.current": 800,
            "inactive_split_bytes.all.current": 100,
        },
    )

    monkeypatch.setattr(
        collectors.torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(total_memory=10_000),
    )
    collector = collectors.CudaDeviceCollector("cuda:1")
    result = collector.sample_with_diagnostics()

    assert result.sample is not None
    assert result.sample.allocated_bytes == 1_000
    assert result.sample.reserved_bytes == 2_000
    # Another tenant uses 5_500 bytes on the same GPU -> true device used is 7_500, not 2_000.
    assert result.sample.total_bytes == 10_000
    assert result.sample.free_bytes == 2_500
    assert result.sample.used_bytes == 7_500
    collectors.validate_device_memory_sample(
        result.sample, collector.capabilities(), partial_fields=result.partial_fields
    )


def test_storm03_mps_collector_accepts_allocations_above_recommended_max_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STORM-03: MPS validates against physical unified memory, not soft recommended_max_memory."""
    gib = 1024**3
    physical_48g = 48 * gib
    soft_rec_32g = 32 * gib
    used_38g = 38 * gib

    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="mps"),
    )
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=physical_48g),
    )

    import torch.mps as torch_mps

    monkeypatch.setattr(
        torch_mps, "current_allocated_memory", lambda: used_38g, raising=False
    )
    monkeypatch.setattr(
        torch_mps, "driver_allocated_memory", lambda: used_38g, raising=False
    )
    monkeypatch.setattr(
        torch_mps, "recommended_max_memory", lambda: soft_rec_32g, raising=False
    )

    collector = collectors.MPSDeviceCollector("mps")
    result = collector.sample_with_diagnostics()

    assert result.sample is not None
    assert result.sample.used_bytes == used_38g
    assert result.sample.total_bytes == physical_48g
    assert result.sample.free_bytes == physical_48g - used_38g
    collectors.validate_device_memory_sample(
        result.sample, collector.capabilities(), partial_fields=result.partial_fields
    )


def test_storm03_mps_collector_handles_missing_recommended_max_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STORM-03: MPS collector falls back to physical memory on PyTorch < 2.3 without recommended_max_memory."""
    gib = 1024**3
    physical_48g = 48 * gib
    used_38g = 38 * gib

    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="mps"),
    )
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=physical_48g),
    )

    import torch.mps as torch_mps

    monkeypatch.delattr(torch_mps, "recommended_max_memory", raising=False)
    monkeypatch.setattr(
        torch_mps, "current_allocated_memory", lambda: used_38g, raising=False
    )
    monkeypatch.setattr(
        torch_mps, "driver_allocated_memory", lambda: used_38g, raising=False
    )

    collector = collectors.MPSDeviceCollector("mps")
    capabilities = collector.capabilities()
    result = collector.sample_with_diagnostics()

    assert capabilities.supports_device_total is True
    assert capabilities.supports_device_free is True
    assert result.sample is not None
    assert result.sample.used_bytes == used_38g
    assert result.sample.total_bytes == physical_48g
    assert result.sample.free_bytes == physical_48g - used_38g
    collectors.validate_device_memory_sample(
        result.sample, capabilities, partial_fields=result.partial_fields
    )


def test_storm04_monitoring_tick_avoids_cuda_sync_and_reads_memory_stats_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STORM-04: Monitoring snapshots skip torch.cuda.synchronize() by default and read memory_stats once."""
    profiler = object.__new__(GPUMemoryProfiler)
    profiler.device = SimpleNamespace(index=0)
    profiler.track_cpu_memory = False
    profiler.collect_stack_traces = False
    profiler._monitor_synchronize = False
    profiler.snapshots = deque(maxlen=10)

    sync_calls = 0
    stats_calls = 0

    def _fake_sync(_device: object) -> None:
        nonlocal sync_calls
        sync_calls += 1

    def _fake_stats(_device: object) -> dict[str, int]:
        nonlocal stats_calls
        stats_calls += 1
        return {
            "allocated_bytes.all.current": 100,
            "reserved_bytes.all.current": 200,
            "allocated_bytes.all.peak": 300,
            "reserved_bytes.all.peak": 400,
            "active_bytes.all.current": 90,
            "inactive_split_bytes.all.current": 10,
        }

    def _fail_redundant(_device: object) -> int:
        raise AssertionError(
            "Should read from single memory_stats() call, not separate helpers"
        )

    monkeypatch.setattr(profiler_module.torch.cuda, "synchronize", _fake_sync)
    monkeypatch.setattr(profiler_module.torch.cuda, "memory_stats", _fake_stats)
    monkeypatch.setattr(profiler_module.torch.cuda, "memory_allocated", _fail_redundant)
    monkeypatch.setattr(profiler_module.torch.cuda, "memory_reserved", _fail_redundant)
    monkeypatch.setattr(
        profiler_module.torch.cuda, "max_memory_allocated", _fail_redundant
    )
    monkeypatch.setattr(
        profiler_module.torch.cuda, "max_memory_reserved", _fail_redundant
    )

    snap = profiler._take_snapshot("monitor")
    assert sync_calls == 0
    assert stats_calls == 1
    assert snap.allocated_memory == 100
    assert snap.reserved_memory == 200
    assert snap.max_memory_allocated == 300
    assert snap.max_memory_reserved == 400
    assert snap.active_memory == 90
    assert snap.inactive_memory == 10

    # Opt-in synchronize=True still synchronizes when requested.
    _ = profiler._take_snapshot("monitor", synchronize=True)
    assert sync_calls == 1
    assert stats_calls == 2


def test_storm05_sample_task_oserror_still_stops_otlp_span_receiver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STORM-05: OSError from sample_task must not bypass _stop_span_receiver cleanup."""
    stopped = {"receiver_stopped": False, "export_closed": False}

    class _FakeReceiver:
        listen = "127.0.0.1:4318"
        protobuf_available = True

        def config_record(self) -> dict[str, Any]:
            return {"listen": self.listen}

        def start(self) -> None:
            return None

        def stop(self) -> None:
            stopped["receiver_stopped"] = True

        def drain(self) -> list[Any]:
            return []

        def capability_record(self) -> dict[str, Any]:
            return {"received": 0}

    out_path = tmp_path / "capture.jsonl"
    config = ProfileConfig(
        endpoint="http://127.0.0.1:8000",
        model="test-model",
        output_path=out_path,
        concurrency=(1,),
        input_tokens=(8,),
        output_tokens=(4,),
        request_count=1,
        vllm_spans_listen="127.0.0.1:0",
        vllm_spans_drain_seconds=0.0,
    )
    profiler = InferenceProfiler(config)
    fake_receiver = _FakeReceiver()

    monkeypatch.setattr(
        profiler,
        "_start_span_receiver",
        lambda: setattr(profiler, "span_receiver", fake_receiver),
    )
    monkeypatch.setattr(profiler, "_start_export", lambda: None)
    monkeypatch.setattr(profiler, "_write_run_records", lambda writer: None)
    monkeypatch.setattr(profiler, "_write_capabilities", lambda writer: None)
    monkeypatch.setattr(
        profiler,
        "_close_export",
        lambda completed: stopped.__setitem__("export_closed", True),
    )

    async def _fast_case(**_kwargs: Any) -> None:
        await asyncio.sleep(0.01)

    async def _failing_sample_loop(**_kwargs: Any) -> None:
        raise OSError("simulated disk full during system sample write")

    monkeypatch.setattr(profiler, "_run_case", _fast_case)
    monkeypatch.setattr(profiler, "_probe_after", lambda writer: asyncio.sleep(0))
    monkeypatch.setattr(profiler, "_sample_system_loop", _failing_sample_loop)

    with pytest.raises(OSError, match="simulated disk full"):
        asyncio.run(profiler._capture(out_path))

    assert stopped["receiver_stopped"] is True
    assert stopped["export_closed"] is True
