from types import SimpleNamespace

import psutil
import pytest

import stormlog.device_collectors as collectors
from stormlog.nvml_memory import NvmlMemoryError


def test_detect_torch_runtime_backend_reports_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(collectors.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(collectors.torch, "version", SimpleNamespace(hip="6.3.0"))

    backend = collectors.detect_torch_runtime_backend()

    assert backend == "rocm"


def test_detect_torch_runtime_backend_reports_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(collectors.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(collectors.torch, "version", SimpleNamespace(hip=None))

    backend = collectors.detect_torch_runtime_backend()

    assert backend == "cuda"


def test_detect_torch_runtime_backend_reports_mps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(collectors.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(collectors, "_is_mps_available", lambda: True)

    backend = collectors.detect_torch_runtime_backend()

    assert backend == "mps"


def test_detect_torch_runtime_backend_reports_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(collectors.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(collectors, "_is_mps_available", lambda: False)

    backend = collectors.detect_torch_runtime_backend()

    assert backend == "cpu"


def test_build_device_memory_collector_rejects_cpu_device() -> None:
    with pytest.raises(ValueError, match="Only CUDA/ROCm and MPS"):
        collectors.build_device_memory_collector("cpu")


def test_resolve_device_rejects_int_when_cuda_backends_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(collectors, "detect_torch_runtime_backend", lambda: "mps")

    with pytest.raises(
        ValueError, match="Integer device IDs are only supported for CUDA/ROCm"
    ):
        collectors._resolve_device(0)


def test_build_device_memory_collector_allows_mps_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="mps"),
    )

    collector = collectors.build_device_memory_collector("mps")

    assert collector.name() == "mps"


def _without_nvml(monkeypatch: pytest.MonkeyPatch, *, has_context: bool) -> None:
    monkeypatch.setattr(collectors, "_open_nvml_device_memory", lambda _index: None)
    monkeypatch.setattr(collectors, "_has_cuda_context", lambda _index: has_context)


class _FakeNvmlMemory:
    def __init__(self, total: int, free: int) -> None:
        self.reading = (total, free)
        self.reads = 0

    def read(self) -> tuple[int, int]:
        self.reads += 1
        return self.reading


def _no_cuda_memory_query(_device_index: int) -> tuple[int, int]:
    raise AssertionError("cudaMemGetInfo would create a CUDA context")


def test_cuda_collector_reports_full_sample_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="cuda", index=2),
    )
    _without_nvml(monkeypatch, has_context=True)
    monkeypatch.setattr(collectors.torch.cuda, "memory_allocated", lambda _device: 1024)
    monkeypatch.setattr(collectors.torch.cuda, "memory_reserved", lambda _device: 2048)
    monkeypatch.setattr(
        collectors.torch.cuda, "mem_get_info", lambda _index: (2048, 4096)
    )
    monkeypatch.setattr(
        collectors.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=4096),
    )
    monkeypatch.setattr(
        collectors.torch.cuda,
        "memory_stats",
        lambda _device: {
            "active_bytes.all.current": 512,
            "inactive_split_bytes.all.current": 256,
        },
    )

    collector = collectors.CudaDeviceCollector("cuda:2")
    result = collector.sample_with_diagnostics()

    assert result.core_error is None
    assert result.partial_fields == ()
    assert result.errors == {}
    assert result.sample == collectors.DeviceMemorySample(
        allocated_bytes=1024,
        reserved_bytes=2048,
        used_bytes=2048,
        free_bytes=2048,
        total_bytes=4096,
        active_bytes=512,
        inactive_bytes=256,
        device_id=2,
    )
    capabilities = collector.capabilities()
    assert isinstance(capabilities, collectors.DeviceMemoryCapabilities)
    assert capabilities.supports_allocator_allocated is True
    assert capabilities.supports_device_used is True
    assert capabilities.supports_native_allocator_history is True


def test_validate_device_only_sample_accepts_absent_allocator_metrics() -> None:
    capabilities = collectors.DeviceMemoryCapabilities(
        backend="future",
        telemetry_collector="stormlog.future_tracker",
        sampling_source="future.device_memory",
        supports_device_used=True,
        supports_device_free=True,
        supports_device_total=True,
    )
    sample = collectors.DeviceMemorySample(
        allocated_bytes=None,
        reserved_bytes=None,
        used_bytes=3072,
        free_bytes=1024,
        total_bytes=4096,
        active_bytes=None,
        inactive_bytes=None,
        device_id=0,
    )

    collectors.validate_device_memory_sample(sample, capabilities)


def test_validate_sample_rejects_counter_declared_unsupported() -> None:
    capabilities = collectors.DeviceMemoryCapabilities(
        backend="future",
        telemetry_collector="stormlog.future_tracker",
        sampling_source="future.device_memory",
        supports_device_used=True,
    )
    sample = collectors.DeviceMemorySample(
        allocated_bytes=1,
        reserved_bytes=None,
        used_bytes=2,
        free_bytes=None,
        total_bytes=None,
        active_bytes=None,
        inactive_bytes=None,
        device_id=0,
    )

    with pytest.raises(ValueError, match="declares it unsupported"):
        collectors.validate_device_memory_sample(sample, capabilities)


def test_validate_sample_requires_partial_diagnostic_for_missing_counter() -> None:
    capabilities = collectors.DeviceMemoryCapabilities(
        backend="future",
        telemetry_collector="stormlog.future_tracker",
        sampling_source="future.device_memory",
        supports_device_used=True,
        supports_device_total=True,
    )
    sample = collectors.DeviceMemorySample(
        allocated_bytes=None,
        reserved_bytes=None,
        used_bytes=2,
        free_bytes=None,
        total_bytes=None,
        active_bytes=None,
        inactive_bytes=None,
        device_id=0,
    )

    with pytest.raises(ValueError, match="missing without a partial-field"):
        collectors.validate_device_memory_sample(sample, capabilities)
    collectors.validate_device_memory_sample(
        sample,
        capabilities,
        partial_fields=("device_total_bytes",),
    )


def test_capabilities_reject_allocator_feature_without_core_counters() -> None:
    with pytest.raises(ValueError, match="allocator features require"):
        collectors.DeviceMemoryCapabilities(
            backend="future",
            telemetry_collector="stormlog.future_tracker",
            sampling_source="future.device_memory",
            supports_device_used=True,
            supports_fragmentation_analysis=True,
        )


def test_validate_sample_rejects_populated_partial_field() -> None:
    capabilities = collectors.DeviceMemoryCapabilities(
        backend="future",
        telemetry_collector="stormlog.future_tracker",
        sampling_source="future.device_memory",
        supports_device_used=True,
        supports_device_total=True,
    )
    sample = collectors.DeviceMemorySample(
        allocated_bytes=None,
        reserved_bytes=None,
        used_bytes=2,
        free_bytes=None,
        total_bytes=4,
        active_bytes=None,
        inactive_bytes=None,
        device_id=0,
    )

    with pytest.raises(ValueError, match="populated but marked partial"):
        collectors.validate_device_memory_sample(
            sample,
            capabilities,
            partial_fields=("device_total_bytes",),
        )


def test_cuda_collector_reports_partial_probe_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="cuda", index=0),
    )
    _without_nvml(monkeypatch, has_context=False)
    monkeypatch.setattr(collectors.torch.cuda, "memory_allocated", lambda _device: 100)
    monkeypatch.setattr(collectors.torch.cuda, "memory_reserved", lambda _device: 200)

    def _fail_total(_device: object) -> object:
        raise RuntimeError("total unavailable")

    def _fail_stats(_device: object) -> dict[str, int]:
        raise RuntimeError("stats unavailable")

    monkeypatch.setattr(collectors.torch.cuda, "get_device_properties", _fail_total)
    monkeypatch.setattr(collectors.torch.cuda, "memory_stats", _fail_stats)

    collector = collectors.CudaDeviceCollector("cuda:0")
    result = collector.sample_with_diagnostics()

    assert result.sample is not None
    assert result.is_partial is True
    assert result.sample.used_bytes is None
    assert result.sample.total_bytes is None
    assert result.sample.free_bytes is None
    assert result.sample.active_bytes is None
    assert result.sample.inactive_bytes is None
    assert result.partial_fields == (
        "device_used_bytes",
        "device_free_bytes",
        "device_total_bytes",
        "allocator_active_bytes",
        "allocator_inactive_bytes",
    )
    assert "no CUDA context" in result.errors["device_used_bytes"]
    assert result.errors["device_total_bytes"] == "total unavailable"
    assert result.errors["allocator_active_bytes"] == "stats unavailable"
    collectors.validate_device_memory_sample(
        result.sample, collector.capabilities(), partial_fields=result.partial_fields
    )


def test_cuda_collector_reports_core_failures_without_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="cuda", index=0),
    )

    def _fail_allocated(_device: object) -> int:
        raise RuntimeError("allocated unavailable")

    monkeypatch.setattr(collectors.torch.cuda, "memory_allocated", _fail_allocated)
    monkeypatch.setattr(collectors.torch.cuda, "memory_reserved", lambda _device: 200)

    collector = collectors.CudaDeviceCollector("cuda:0")
    result = collector.sample_with_diagnostics()

    assert result.sample is None
    assert result.is_core_failure is True
    assert result.core_error == "allocated unavailable"
    assert result.errors == {"core_metrics": "allocated unavailable"}

    with pytest.raises(RuntimeError, match="allocated unavailable"):
        collector.sample()


def test_cuda_device_used_is_the_whole_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Device used is total minus free on the whole device, not this allocator's."""
    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="cuda", index=1),
    )
    _without_nvml(monkeypatch, has_context=True)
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
    # Another process holds 5_500 bytes of the GPU: the device's used memory
    # is 7_500, not this allocator's 2_000.
    assert result.sample.total_bytes == 10_000
    assert result.sample.free_bytes == 2_500
    assert result.sample.used_bytes == 7_500
    collectors.validate_device_memory_sample(
        result.sample, collector.capabilities(), partial_fields=result.partial_fields
    )


def _cuda_collector_on(
    monkeypatch: pytest.MonkeyPatch, index: int
) -> collectors.CudaDeviceCollector:
    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="cuda", index=index),
    )
    monkeypatch.setattr(collectors.torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(collectors.torch.cuda, "memory_reserved", lambda _device: 0)
    monkeypatch.setattr(collectors.torch.cuda, "memory_stats", lambda _device: {})
    monkeypatch.setattr(collectors.torch.cuda, "mem_get_info", _no_cuda_memory_query)
    monkeypatch.setattr(
        collectors.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=10_000),
    )
    return collectors.CudaDeviceCollector(f"cuda:{index}")


def test_cuda_collector_creates_no_context_to_sample_a_device_it_never_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without NVML, an unused device's used and free stay unread, not invented."""
    collector = _cuda_collector_on(monkeypatch, 1)
    _without_nvml(monkeypatch, has_context=False)

    result = collector.sample_with_diagnostics()

    assert result.sample is not None
    assert result.sample.used_bytes is None
    assert result.sample.free_bytes is None
    assert result.sample.total_bytes == 10_000
    assert result.partial_fields == ("device_used_bytes", "device_free_bytes")
    assert "cuda:1 has no CUDA context" in result.errors["device_used_bytes"]
    collectors.validate_device_memory_sample(
        result.sample, collector.capabilities(), partial_fields=result.partial_fields
    )


def test_cuda_collector_reads_the_whole_device_from_nvml_without_a_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NVML gives an unused device's memory; CUDA is never asked."""
    collector = _cuda_collector_on(monkeypatch, 1)
    nvml_memory = _FakeNvmlMemory(total=10_000, free=2_500)
    opened: list[int] = []

    def _open(index: int) -> _FakeNvmlMemory:
        opened.append(index)
        return nvml_memory

    monkeypatch.setattr(collectors, "_open_nvml_device_memory", _open)
    monkeypatch.setattr(collectors, "_has_cuda_context", lambda _index: False)

    first = collector.sample_with_diagnostics()
    second = collector.sample_with_diagnostics()

    assert opened == [1]
    assert nvml_memory.reads == 2
    for result in (first, second):
        assert result.partial_fields == ()
        assert result.sample is not None
        assert result.sample.used_bytes == 7_500
        assert result.sample.free_bytes == 2_500
        assert result.sample.total_bytes == 10_000


def test_cuda_collector_finds_nvml_by_the_drivers_uuid_on_older_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """torch whose device properties carry no UUID still finds the GPU in NVML."""
    monkeypatch.setattr(
        collectors.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=10_000),
    )
    asked: list[int] = []
    looked_up: list[str] = []

    def _driver_uuid(ordinal: int) -> str:
        asked.append(ordinal)
        return "5f2c"

    def _open(uuid: str) -> _FakeNvmlMemory:
        looked_up.append(uuid)
        return _FakeNvmlMemory(total=10_000, free=2_500)

    monkeypatch.setattr(collectors, "cuda_device_uuid", _driver_uuid)
    monkeypatch.setattr(collectors, "open_device_memory", _open)

    reader = collectors._open_nvml_device_memory(1)

    assert reader is not None
    assert reader.read() == (10_000, 2_500)
    assert asked == [1]
    assert looked_up == ["5f2c"]


def test_cuda_collector_takes_the_uuid_from_torch_when_it_gives_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        collectors.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=10_000, uuid="5f2c"),
    )

    def _no_driver(_ordinal: int) -> str:
        raise AssertionError("the driver is asked only when torch has no UUID")

    looked_up: list[str] = []

    def _open(uuid: str) -> _FakeNvmlMemory:
        looked_up.append(uuid)
        return _FakeNvmlMemory(total=10_000, free=2_500)

    monkeypatch.setattr(collectors, "cuda_device_uuid", _no_driver)
    monkeypatch.setattr(collectors, "open_device_memory", _open)

    assert collectors._open_nvml_device_memory(0) is not None
    assert looked_up == ["5f2c"]


def test_cuda_collector_reports_an_nvml_failure_as_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed NVML read leaves used and free unread rather than switching source."""
    collector = _cuda_collector_on(monkeypatch, 0)

    class _FailingNvmlMemory:
        def read(self) -> tuple[int, int]:
            raise NvmlMemoryError("nvmlDeviceGetMemoryInfo_v2 returned 15")

    monkeypatch.setattr(
        collectors, "_open_nvml_device_memory", lambda _index: _FailingNvmlMemory()
    )
    monkeypatch.setattr(collectors, "_has_cuda_context", lambda _index: True)

    result = collector.sample_with_diagnostics()

    assert result.sample is not None
    assert result.sample.used_bytes is None
    assert result.sample.total_bytes == 10_000
    assert result.errors["device_free_bytes"] == (
        "nvmlDeviceGetMemoryInfo_v2 returned 15"
    )


def test_rocm_collector_reads_hip_once_the_device_has_a_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NVML knows no AMD device, so ROCm asks HIP, where a context already exists."""
    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="cuda", index=0),
    )

    def _no_nvml(_index: int) -> None:
        raise AssertionError("a ROCm collector must not look for NVML")

    monkeypatch.setattr(collectors, "_open_nvml_device_memory", _no_nvml)
    monkeypatch.setattr(collectors, "_has_cuda_context", lambda _index: True)
    monkeypatch.setattr(collectors.torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(collectors.torch.cuda, "memory_reserved", lambda _device: 0)
    monkeypatch.setattr(collectors.torch.cuda, "memory_stats", lambda _device: {})
    monkeypatch.setattr(
        collectors.torch.cuda, "mem_get_info", lambda _index: (6_000, 8_000)
    )

    result = collectors.ROCmDeviceCollector("cuda:0").sample_with_diagnostics()

    assert result.sample is not None
    assert result.sample.used_bytes == 2_000
    assert result.sample.free_bytes == 6_000
    assert result.sample.total_bytes == 8_000


def test_cuda_collector_uses_allocator_presence_when_primary_context_probe_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When _cuda_hasPrimaryContext is unavailable, active allocations prove a context."""
    collector = _cuda_collector_on(monkeypatch, 0)
    monkeypatch.setattr(collectors, "_open_nvml_device_memory", lambda _index: None)
    monkeypatch.setattr(collectors, "_has_cuda_context", lambda _index: None)

    # Without allocations, mem_get_info is still skipped to avoid creating a context.
    before = collector.sample_with_diagnostics()
    assert before.sample is not None
    assert before.sample.used_bytes is None
    assert before.partial_fields == ("device_used_bytes", "device_free_bytes")

    # Once the process holds allocator memory, mem_get_info is safe to read.
    monkeypatch.setattr(collectors.torch.cuda, "memory_reserved", lambda _device: 1_024)
    monkeypatch.setattr(
        collectors.torch.cuda, "mem_get_info", lambda _index: (7_000, 10_000)
    )
    after = collector.sample_with_diagnostics()
    assert after.sample is not None
    assert after.partial_fields == ()
    assert after.sample.used_bytes == 3_000
    assert after.sample.free_bytes == 7_000
    assert after.sample.total_bytes == 10_000


def test_rocm_collector_reports_hip_context_message_when_unused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unused ROCm device reports a HIP diagnostic without mentioning CUDA or NVML."""
    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="cuda", index=0),
    )
    monkeypatch.setattr(collectors, "_has_cuda_context", lambda _index: False)
    monkeypatch.setattr(collectors.torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(collectors.torch.cuda, "memory_reserved", lambda _device: 0)
    monkeypatch.setattr(collectors.torch.cuda, "memory_stats", lambda _device: {})
    monkeypatch.setattr(collectors.torch.cuda, "mem_get_info", _no_cuda_memory_query)
    monkeypatch.setattr(
        collectors.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=8_000),
    )

    result = collectors.ROCmDeviceCollector("cuda:0").sample_with_diagnostics()

    assert result.sample is not None
    assert result.sample.used_bytes is None
    assert result.sample.total_bytes == 8_000
    assert "HIP context" in result.errors["device_used_bytes"]
    assert "NVML" not in result.errors["device_used_bytes"]


def test_mps_total_is_physical_memory_when_use_exceeds_the_recommendation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MPS use above recommended_max_memory, a soft limit, is still a valid sample."""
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


def test_mps_total_falls_back_to_physical_memory_without_a_recommendation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PyTorch before 2.3 has no recommended_max_memory; total is physical memory."""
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


def test_mps_without_physical_or_recommended_total_omits_partial_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When capacity is unsupported, total/free are None and not marked partial."""
    gib = 1024**3
    used_4g = 4 * gib

    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="mps"),
    )
    monkeypatch.setattr(
        collectors, "_detect_physical_unified_memory_bytes", lambda: None
    )

    import torch.mps as torch_mps

    monkeypatch.delattr(torch_mps, "recommended_max_memory", raising=False)
    monkeypatch.setattr(
        torch_mps, "current_allocated_memory", lambda: used_4g, raising=False
    )
    monkeypatch.setattr(
        torch_mps, "driver_allocated_memory", lambda: used_4g, raising=False
    )

    collector = collectors.MPSDeviceCollector("mps")
    capabilities = collector.capabilities()
    result = collector.sample_with_diagnostics()

    assert capabilities.supports_device_total is False
    assert capabilities.supports_device_free is False
    assert result.sample is not None
    assert result.sample.total_bytes is None
    assert result.sample.free_bytes is None
    assert result.partial_fields == ()
    assert result.errors == {}
    collectors.validate_device_memory_sample(
        result.sample, capabilities, partial_fields=result.partial_fields
    )


def test_mps_reports_diagnostic_when_recommendation_is_below_usage_without_physical_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported physical RAM + soft recommendation below usage marks partial with errors."""
    gib = 1024**3
    soft_rec_32g = 32 * gib
    used_38g = 38 * gib

    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="mps"),
    )
    monkeypatch.setattr(
        collectors, "_detect_physical_unified_memory_bytes", lambda: None
    )

    import torch.mps as torch_mps

    monkeypatch.setattr(
        torch_mps, "recommended_max_memory", lambda: soft_rec_32g, raising=False
    )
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
    assert result.sample.total_bytes is None
    assert result.sample.free_bytes is None
    assert result.partial_fields == ("device_total_bytes", "device_free_bytes")
    assert "recommended_max_memory" in result.errors["device_total_bytes"]
    assert "recommended_max_memory" in result.errors["device_free_bytes"]
    collectors.validate_device_memory_sample(
        result.sample, capabilities, partial_fields=result.partial_fields
    )


def test_mps_caches_physical_unified_memory_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Physical unified memory is detected once per MPS collector instance."""
    gib = 1024**3
    detect_calls = 0

    def _detect() -> int:
        nonlocal detect_calls
        detect_calls += 1
        return 48 * gib

    monkeypatch.setattr(
        collectors,
        "_resolve_device",
        lambda _device: SimpleNamespace(type="mps"),
    )
    monkeypatch.setattr(collectors, "_detect_physical_unified_memory_bytes", _detect)

    import torch.mps as torch_mps

    monkeypatch.setattr(
        torch_mps, "recommended_max_memory", lambda: 32 * gib, raising=False
    )
    monkeypatch.setattr(
        torch_mps, "current_allocated_memory", lambda: 2 * gib, raising=False
    )
    monkeypatch.setattr(
        torch_mps, "driver_allocated_memory", lambda: 3 * gib, raising=False
    )

    collector = collectors.MPSDeviceCollector("mps")
    _ = collector.capabilities()
    _ = collector.sample_with_diagnostics()
    _ = collector.sample_with_diagnostics()

    assert detect_calls == 1
