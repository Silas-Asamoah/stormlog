"""Backend-aware device memory collector abstractions."""

from __future__ import annotations

import os
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Union

import psutil
import torch

from .nvml_memory import NvmlDeviceMemory, cuda_device_uuid, open_device_memory


def _detect_physical_unified_memory_bytes() -> Optional[int]:
    """Return physical system/unified memory size in bytes when detectable."""
    try:
        total = int(psutil.virtual_memory().total)
        if total > 0:
            return total
    except Exception:
        pass
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        total = int(page_size) * int(phys_pages)
        if total > 0:
            return total
    except (AttributeError, OSError, ValueError):
        pass
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                check=True,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            total = int(proc.stdout.strip())
            if total > 0:
                return total
        except Exception:
            pass
    return None


@dataclass(frozen=True)
class DeviceMemoryCapabilities:
    """Immutable description of memory signals exposed by a collector."""

    backend: str
    telemetry_collector: str
    sampling_source: str
    supports_allocator_allocated: bool = False
    supports_allocator_reserved: bool = False
    supports_allocator_active: bool = False
    supports_allocator_inactive: bool = False
    supports_device_used: bool = False
    supports_device_free: bool = False
    supports_device_total: bool = False
    supports_native_allocator_history: bool = False
    supports_fragmentation_analysis: bool = False
    supports_allocator_attribution: bool = False
    supports_bounded_profiling: bool = False

    def __post_init__(self) -> None:
        for field_name in ("backend", "telemetry_collector", "sampling_source"):
            value = getattr(self, field_name)
            if not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        has_allocator_core = (
            self.supports_allocator_allocated and self.supports_allocator_reserved
        )
        allocator_features = {
            "supports_native_allocator_history": (
                self.supports_native_allocator_history
            ),
            "supports_fragmentation_analysis": self.supports_fragmentation_analysis,
            "supports_allocator_attribution": self.supports_allocator_attribution,
            "supports_bounded_profiling": self.supports_bounded_profiling,
        }
        invalid_features = [
            name for name, enabled in allocator_features.items() if enabled
        ]
        if invalid_features and not has_allocator_core:
            raise ValueError(
                "allocator features require allocated and reserved counters: "
                + ", ".join(invalid_features)
            )
        if not (self.supports_allocator_allocated or self.supports_device_used):
            raise ValueError(
                "collector must support allocator allocated or device used memory"
            )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DeviceMemoryCapabilities":
        """Convert legacy capability mappings into the typed contract."""
        return cls(
            backend=str(value.get("backend", "unknown")),
            telemetry_collector=str(value.get("telemetry_collector", "legacy.unknown")),
            sampling_source=str(value.get("sampling_source", "unknown")),
            supports_allocator_allocated=bool(
                value.get("supports_allocator_allocated", True)
            ),
            supports_allocator_reserved=bool(
                value.get("supports_allocator_reserved", True)
            ),
            supports_allocator_active=bool(
                value.get("supports_allocator_active", True)
            ),
            supports_allocator_inactive=bool(
                value.get("supports_allocator_inactive", True)
            ),
            supports_device_used=bool(value.get("supports_device_used", True)),
            supports_device_free=bool(value.get("supports_device_free", False)),
            supports_device_total=bool(value.get("supports_device_total", False)),
            supports_native_allocator_history=bool(
                value.get("supports_native_allocator_history", False)
            ),
            supports_fragmentation_analysis=bool(
                value.get("supports_fragmentation_analysis", True)
            ),
            supports_allocator_attribution=bool(
                value.get("supports_allocator_attribution", True)
            ),
            supports_bounded_profiling=bool(
                value.get("supports_bounded_profiling", False)
            ),
        )

    def to_metadata(self) -> Dict[str, Any]:
        """Return a JSON-safe capability mapping for telemetry metadata."""
        return {
            "backend": self.backend,
            "telemetry_collector": self.telemetry_collector,
            "sampling_source": self.sampling_source,
            "supports_allocator_allocated": self.supports_allocator_allocated,
            "supports_allocator_reserved": self.supports_allocator_reserved,
            "supports_allocator_active": self.supports_allocator_active,
            "supports_allocator_inactive": self.supports_allocator_inactive,
            "supports_device_used": self.supports_device_used,
            "supports_device_free": self.supports_device_free,
            "supports_device_total": self.supports_device_total,
            "supports_native_allocator_history": (
                self.supports_native_allocator_history
            ),
            "supports_fragmentation_analysis": self.supports_fragmentation_analysis,
            "supports_allocator_attribution": self.supports_allocator_attribution,
            "supports_bounded_profiling": self.supports_bounded_profiling,
        }


@dataclass(frozen=True)
class DeviceMemorySample:
    """Normalized device-memory sample produced by a backend collector."""

    allocated_bytes: Optional[int]
    reserved_bytes: Optional[int]
    used_bytes: Optional[int]
    free_bytes: Optional[int]
    total_bytes: Optional[int]
    active_bytes: Optional[int]
    inactive_bytes: Optional[int]
    device_id: int


@dataclass(frozen=True)
class DeviceMemorySampleResult:
    """Device-memory sample plus diagnostics about partial/core collection failures."""

    sample: Optional[DeviceMemorySample]
    partial_fields: tuple[str, ...] = ()
    errors: dict[str, str] = field(default_factory=dict)
    core_error: Optional[str] = None

    @property
    def is_partial(self) -> bool:
        return self.sample is not None and bool(self.partial_fields)

    @property
    def is_core_failure(self) -> bool:
        return self.sample is None


class DeviceMemoryCollector(ABC):
    """Backend-specific collector contract for device memory signals."""

    @abstractmethod
    def name(self) -> str:
        """Return runtime backend name (cuda, rocm, mps)."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return whether this collector can sample in the current runtime."""

    @abstractmethod
    def sample(self) -> DeviceMemorySample:
        """Collect a single normalized memory sample."""

    def sample_with_diagnostics(self) -> DeviceMemorySampleResult:
        """Collect a sample while preserving core-failure diagnostics."""
        try:
            return DeviceMemorySampleResult(sample=self.sample())
        except Exception as exc:
            return DeviceMemorySampleResult(
                sample=None,
                errors={"core_metrics": str(exc)},
                core_error=str(exc),
            )

    @abstractmethod
    def capabilities(self) -> DeviceMemoryCapabilities:
        """Describe backend capability signals for telemetry metadata."""


_SAMPLE_CAPABILITY_FIELDS = {
    "allocated_bytes": "supports_allocator_allocated",
    "reserved_bytes": "supports_allocator_reserved",
    "active_bytes": "supports_allocator_active",
    "inactive_bytes": "supports_allocator_inactive",
    "used_bytes": "supports_device_used",
    "free_bytes": "supports_device_free",
    "total_bytes": "supports_device_total",
}


_SAMPLE_TELEMETRY_FIELDS = {
    "allocated_bytes": "allocator_allocated_bytes",
    "reserved_bytes": "allocator_reserved_bytes",
    "active_bytes": "allocator_active_bytes",
    "inactive_bytes": "allocator_inactive_bytes",
    "used_bytes": "device_used_bytes",
    "free_bytes": "device_free_bytes",
    "total_bytes": "device_total_bytes",
}


def _validate_sample_value(
    value: int | None, supported: bool, telemetry_field: str, partial: set[str]
) -> bool:
    if value is not None:
        if value < 0:
            raise ValueError(f"{telemetry_field} must be >= 0 when provided")
        if not supported:
            raise ValueError(
                f"{telemetry_field} was provided by a collector that declares "
                "it unsupported"
            )
        if telemetry_field in partial:
            raise ValueError(f"{telemetry_field} is populated but marked partial")
        return True
    if supported and telemetry_field not in partial:
        raise ValueError(
            f"{telemetry_field} is missing without a partial-field diagnostic"
        )
    if not supported and telemetry_field in partial:
        raise ValueError(
            f"{telemetry_field} is unsupported and must not be marked partial"
        )
    return False


def validate_device_memory_sample(
    sample: DeviceMemorySample,
    capabilities: DeviceMemoryCapabilities,
    *,
    partial_fields: tuple[str, ...] = (),
) -> None:
    """Validate a sample against its collector's declared capabilities."""
    partial = set(partial_fields)
    known_telemetry_fields = set(_SAMPLE_TELEMETRY_FIELDS.values())
    unknown_partial_fields = sorted(partial - known_telemetry_fields)
    if unknown_partial_fields:
        raise ValueError(
            "unknown partial sample fields: " + ", ".join(unknown_partial_fields)
        )
    available_values = 0
    for sample_field, capability_field in _SAMPLE_CAPABILITY_FIELDS.items():
        value = getattr(sample, sample_field)
        supported = bool(getattr(capabilities, capability_field))
        telemetry_field = _SAMPLE_TELEMETRY_FIELDS[sample_field]
        if _validate_sample_value(value, supported, telemetry_field, partial):
            available_values += 1

    if available_values == 0:
        raise ValueError("device memory sample contains no supported measurements")
    if sample.total_bytes is not None:
        if sample.used_bytes is not None and sample.used_bytes > sample.total_bytes:
            raise ValueError("device_used_bytes cannot exceed device_total_bytes")
        if sample.free_bytes is not None and sample.free_bytes > sample.total_bytes:
            raise ValueError("device_free_bytes cannot exceed device_total_bytes")


def _is_mps_available() -> bool:
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is None:
        return False
    try:
        return bool(mps_backend.is_available())
    except Exception:
        return False


def _is_rocm_runtime() -> bool:
    hip_version = getattr(torch.version, "hip", None)
    return bool(torch.cuda.is_available() and hip_version)


def detect_torch_runtime_backend() -> str:
    """Return the active torch runtime backend in this environment."""
    if torch.cuda.is_available():
        return "rocm" if _is_rocm_runtime() else "cuda"
    if _is_mps_available():
        return "mps"
    return "cpu"


def _resolve_device(device: Union[str, int, torch.device, None]) -> torch.device:
    if device is None:
        backend = detect_torch_runtime_backend()
        if backend in {"cuda", "rocm"}:
            return torch.device(f"cuda:{torch.cuda.current_device()}")
        if backend == "mps":
            return torch.device("mps")
        raise RuntimeError("No supported GPU backend is available")
    if isinstance(device, int):
        backend = detect_torch_runtime_backend()
        if backend not in {"cuda", "rocm"}:
            raise ValueError(
                "Integer device IDs are only supported for CUDA/ROCm backends"
            )
        return torch.device(f"cuda:{device}")
    if isinstance(device, str):
        return torch.device(device)
    return device


def _has_cuda_context(device_index: int) -> Optional[bool]:
    """Whether this process already holds a CUDA context, or None if unknown."""
    has_primary_context = getattr(torch._C, "_cuda_hasPrimaryContext", None)
    if has_primary_context is None:
        return None
    try:
        return bool(has_primary_context(device_index))
    except Exception:
        return None


def _open_nvml_device_memory(device_index: int) -> Optional[NvmlDeviceMemory]:
    """NVML's reader for a CUDA device, found by the UUID CUDA gives it.

    The UUID, not the index, names the device: CUDA_VISIBLE_DEVICES renumbers
    devices for CUDA but not for NVML. torch's device properties give the
    UUID; where an older torch's do not, the CUDA driver does.
    """
    try:
        uuid = getattr(torch.cuda.get_device_properties(device_index), "uuid", None)
    except Exception:
        return None
    name = cuda_device_uuid(device_index) if uuid is None else str(uuid)
    if name is None:
        return None
    return open_device_memory(name)


def _mark_partial(
    partial_fields: list[str],
    errors: dict[str, str],
    fields: tuple[str, ...],
    message: str,
) -> None:
    partial_fields.extend(fields)
    for name in fields:
        errors[name] = message


class CudaDeviceCollector(DeviceMemoryCollector):
    """Collector for NVIDIA CUDA runtime memory counters.

    Device used, free and total describe the whole device, every process on
    it included. They come from NVML, which needs no CUDA context, or else
    from CUDA on a device where this process already holds a context.
    Sampling never creates a context.
    """

    telemetry_collector = "stormlog.cuda_tracker"

    def __init__(self, device: Union[str, int, torch.device, None] = None) -> None:
        self.device = _resolve_device(device)
        if self.device.type != "cuda":
            raise ValueError("CUDA collector requires a CUDA device")
        self._nvml_opened = False
        self._nvml_memory: Optional[NvmlDeviceMemory] = None

    def name(self) -> str:
        return "cuda"

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available() and not _is_rocm_runtime())

    def sample(self) -> DeviceMemorySample:
        result = self.sample_with_diagnostics()
        if result.sample is None:
            raise RuntimeError(result.core_error or "CUDA sample collection failed")
        return result.sample

    def sample_with_diagnostics(self) -> DeviceMemorySampleResult:
        device_index = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        try:
            allocated = int(torch.cuda.memory_allocated(self.device))
            reserved = int(torch.cuda.memory_reserved(self.device))
        except Exception as exc:
            return DeviceMemorySampleResult(
                sample=None,
                errors={"core_metrics": str(exc)},
                core_error=str(exc),
            )

        partial_fields: list[str] = []
        errors: dict[str, str] = {}
        used, free, total = self._device_memory(
            device_index,
            partial_fields,
            errors,
            has_allocation=(allocated > 0 or reserved > 0),
        )
        active: Optional[int] = None
        inactive: Optional[int] = None
        try:
            stats = torch.cuda.memory_stats(self.device)
            active = int(stats.get("active_bytes.all.current", 0))
            inactive = int(stats.get("inactive_split_bytes.all.current", 0))
        except Exception as exc:
            _mark_partial(
                partial_fields,
                errors,
                ("allocator_active_bytes", "allocator_inactive_bytes"),
                str(exc),
            )

        return DeviceMemorySampleResult(
            sample=DeviceMemorySample(
                allocated_bytes=allocated,
                reserved_bytes=reserved,
                used_bytes=used,
                free_bytes=free,
                total_bytes=total,
                active_bytes=active,
                inactive_bytes=inactive,
                device_id=device_index,
            ),
            partial_fields=tuple(dict.fromkeys(partial_fields)),
            errors=errors,
        )

    def _device_memory(
        self,
        device_index: int,
        partial_fields: list[str],
        errors: dict[str, str],
        *,
        has_allocation: bool = False,
    ) -> tuple[Optional[int], Optional[int], Optional[int]]:
        """Return the device's used, free and total bytes, None where unread."""
        try:
            total, free = self._read_device_memory(
                device_index, has_allocation=has_allocation
            )
        except Exception as exc:
            _mark_partial(
                partial_fields,
                errors,
                ("device_used_bytes", "device_free_bytes"),
                str(exc),
            )
        else:
            return max(total - free, 0), free, total
        try:
            total = int(torch.cuda.get_device_properties(self.device).total_memory)
        except Exception as exc:
            _mark_partial(partial_fields, errors, ("device_total_bytes",), str(exc))
            return None, None, None
        return None, None, total

    def _no_context_error(self, device_index: int) -> str:
        return (
            f"cuda:{device_index} has no CUDA context in this process yet, "
            "and reading its memory without NVML would create one"
        )

    def _read_device_memory(
        self, device_index: int, *, has_allocation: bool = False
    ) -> tuple[int, int]:
        """Return the device's total and free bytes, or raise.

        CUDA reads them only through a context on the device, and creates one
        on a device that has none: a few hundred MB of the device's memory,
        held until the process exits. So without NVML, a device this process
        has not used yet stays unread.
        """
        nvml_memory = self._nvml_device_memory(device_index)
        if nvml_memory is not None:
            return nvml_memory.read()
        has_context = _has_cuda_context(device_index)
        if has_context is None:
            has_context = has_allocation
        if not has_context:
            raise RuntimeError(self._no_context_error(device_index))
        raw_free, raw_total = torch.cuda.mem_get_info(device_index)
        total = int(raw_total)
        return total, min(max(int(raw_free), 0), total)

    def _nvml_device_memory(self, device_index: int) -> Optional[NvmlDeviceMemory]:
        if not self._nvml_opened:
            self._nvml_opened = True
            self._nvml_memory = _open_nvml_device_memory(device_index)
        return self._nvml_memory

    def capabilities(self) -> DeviceMemoryCapabilities:
        return DeviceMemoryCapabilities(
            backend=self.name(),
            telemetry_collector=self.telemetry_collector,
            sampling_source="torch.cuda.memory_allocated/reserved",
            supports_allocator_allocated=True,
            supports_allocator_reserved=True,
            supports_allocator_active=True,
            supports_allocator_inactive=True,
            supports_device_used=True,
            supports_device_free=True,
            supports_device_total=True,
            supports_native_allocator_history=True,
            supports_fragmentation_analysis=True,
            supports_allocator_attribution=True,
            supports_bounded_profiling=True,
        )


class ROCmDeviceCollector(CudaDeviceCollector):
    """Collector for ROCm runtimes surfaced through torch.cuda APIs."""

    telemetry_collector = "stormlog.rocm_tracker"

    def name(self) -> str:
        return "rocm"

    def is_available(self) -> bool:
        return _is_rocm_runtime()

    def _nvml_device_memory(self, device_index: int) -> Optional[NvmlDeviceMemory]:
        # NVML knows only NVIDIA devices; HIP reads an AMD device's memory.
        return None

    def _no_context_error(self, device_index: int) -> str:
        return (
            f"cuda:{device_index} has no HIP context in this process yet, "
            "and reading its memory would create one"
        )

    def capabilities(self) -> DeviceMemoryCapabilities:
        return DeviceMemoryCapabilities(
            **{
                **super().capabilities().to_metadata(),
                "backend": self.name(),
                "sampling_source": "torch.cuda.memory_* (HIP runtime)",
                "telemetry_collector": self.telemetry_collector,
            }
        )


class MPSDeviceCollector(DeviceMemoryCollector):
    """Collector for Apple Metal (MPS) runtime counters."""

    telemetry_collector = "stormlog.mps_tracker"

    def __init__(self, device: Union[str, int, torch.device, None] = None) -> None:
        resolved = _resolve_device(device)
        if resolved.type != "mps":
            raise ValueError("MPS collector requires an MPS device")
        self.device = resolved
        self._physical_total_checked = False
        self._physical_total: Optional[int] = None

    def _physical_unified_memory_bytes(self) -> Optional[int]:
        if not self._physical_total_checked:
            self._physical_total_checked = True
            self._physical_total = _detect_physical_unified_memory_bytes()
        return self._physical_total

    def name(self) -> str:
        return "mps"

    def is_available(self) -> bool:
        return _is_mps_available()

    def sample(self) -> DeviceMemorySample:
        result = self.sample_with_diagnostics()
        if result.sample is None:
            raise RuntimeError(result.core_error or "MPS sample collection failed")
        return result.sample

    @staticmethod
    def _read_recommended_max_memory(
        torch_mps: Any,
    ) -> tuple[bool, int, Optional[str]]:
        recommendation = getattr(torch_mps, "recommended_max_memory", None)
        if recommendation is None:
            return False, 0, None
        try:
            return True, int(recommendation()), None
        except Exception as exc:
            return True, 0, str(exc)

    def _resolve_capacity(
        self, torch_mps: Any, used: int
    ) -> tuple[Optional[int], Optional[int], tuple[str, ...], dict[str, str]]:
        capacity_fields = ("device_total_bytes", "device_free_bytes")
        physical_total = self._physical_unified_memory_bytes()
        has_recommendation, recommended_total, rec_error = (
            self._read_recommended_max_memory(torch_mps)
        )
        # The MPS recommendation is a soft working-set limit and usage can exceed it.
        total: Optional[int] = None
        error_message: Optional[str] = None
        if physical_total is not None:
            total = max(physical_total, recommended_total)
            if total < used:
                total = None
                error_message = (
                    "detected MPS device capacity is less than current driver "
                    "memory usage"
                )
        elif has_recommendation:
            if rec_error is not None:
                error_message = rec_error
            elif recommended_total >= used and recommended_total > 0:
                total = recommended_total
            elif recommended_total > 0:
                error_message = (
                    "torch.mps.recommended_max_memory() is below current driver "
                    "memory usage and physical memory is unavailable"
                )
            else:
                error_message = (
                    "torch.mps.recommended_max_memory() returned no usable capacity"
                )

        if total is not None:
            return total, max(total - used, 0), (), {}
        if error_message is not None:
            return (
                None,
                None,
                capacity_fields,
                dict.fromkeys(capacity_fields, error_message),
            )
        return None, None, (), {}

    def sample_with_diagnostics(self) -> DeviceMemorySampleResult:
        import torch.mps as torch_mps

        try:
            allocated = int(torch_mps.current_allocated_memory())
            reserved = int(torch_mps.driver_allocated_memory())
        except Exception as exc:
            return DeviceMemorySampleResult(
                sample=None,
                errors={"core_metrics": str(exc)},
                core_error=str(exc),
            )

        used = max(allocated, reserved)
        total, free, partial_fields, errors = self._resolve_capacity(torch_mps, used)

        return DeviceMemorySampleResult(
            sample=DeviceMemorySample(
                allocated_bytes=allocated,
                reserved_bytes=reserved,
                used_bytes=used,
                free_bytes=free,
                total_bytes=total,
                active_bytes=None,
                inactive_bytes=None,
                device_id=0,
            ),
            partial_fields=partial_fields,
            errors=errors,
        )

    def capabilities(self) -> DeviceMemoryCapabilities:
        import torch.mps as torch_mps

        supports_total = self._physical_unified_memory_bytes() is not None or hasattr(
            torch_mps, "recommended_max_memory"
        )
        return DeviceMemoryCapabilities(
            backend=self.name(),
            telemetry_collector=self.telemetry_collector,
            sampling_source=(
                "torch.mps.current_allocated_memory/driver_allocated_memory"
            ),
            supports_allocator_allocated=True,
            supports_allocator_reserved=True,
            supports_device_used=True,
            supports_device_free=supports_total,
            supports_device_total=supports_total,
            # MPS reports no inactive split blocks, and driver-allocated minus
            # current-allocated is the MPS allocator's cache, not fragmentation.
            supports_fragmentation_analysis=False,
        )


def build_device_memory_collector(
    device: Union[str, int, torch.device, None] = None,
) -> DeviceMemoryCollector:
    """Build a backend collector for CUDA/ROCm/MPS runtime environments."""
    resolved = _resolve_device(device)
    if resolved.type == "cuda":
        if _is_rocm_runtime():
            return ROCmDeviceCollector(resolved)
        return CudaDeviceCollector(resolved)
    if resolved.type == "mps":
        return MPSDeviceCollector(resolved)
    raise ValueError("Only CUDA/ROCm and MPS devices are supported for tracking")


__all__ = [
    "DeviceMemoryCollector",
    "DeviceMemoryCapabilities",
    "DeviceMemorySample",
    "DeviceMemorySampleResult",
    "CudaDeviceCollector",
    "ROCmDeviceCollector",
    "MPSDeviceCollector",
    "build_device_memory_collector",
    "detect_torch_runtime_backend",
    "validate_device_memory_sample",
]
