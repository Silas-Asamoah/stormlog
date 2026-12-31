"""Generate bounded CUDA peer-copy traffic outside the serving processes."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import Mapping, Sequence

from .fake_engine.process import _environment
from .pulser import Target


def worker_pids(targets: Mapping[str, Target]) -> list[int]:
    roles = ("worker_tp0", "worker_tp1")
    if {r for r in targets if r.startswith("worker_tp")} != set(roles):
        raise ValueError("TP=2 requires worker_tp0 and worker_tp1 only")
    workers = [targets[r] for r in roles]
    if workers[0].pid == workers[1].pid or not all(w.is_alive() for w in workers):
        raise ValueError("TP=2 requires two distinct live worker processes")
    return [w.pid for w in workers]


def peer_traffic(devices: Sequence[int], seconds: float) -> dict[str, int]:
    """Keep the harness CUDA-free and bound a stalled copy or driver startup."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.qualification.transfer",
            str(devices[0]),
            str(devices[1]),
            str(seconds),
        ],
        capture_output=True,
        text=True,
        timeout=seconds + 30,
        env=_environment(),
    )
    if result.returncode:
        raise RuntimeError(f"peer copy failed: {result.stderr[-512:]}")
    stats: dict[str, int] = json.loads(result.stdout)
    if stats["bytes"] <= 0 or stats["end_ns"] <= stats["start_ns"]:
        raise RuntimeError("no completed peer copy")
    return stats


def _copy(first: int, second: int, seconds: float) -> dict[str, int]:
    import torch

    if not all(
        torch.cuda.can_device_access_peer(a, b)
        for a, b in ((first, second), (second, first))
    ):
        raise RuntimeError("bidirectional CUDA peer access required")
    size = 8 * 1024 * 1024
    src, dst = [
        torch.zeros(size, device=f"cuda:{d}", dtype=torch.uint8)
        for d in (first, second)
    ]
    torch.cuda.synchronize(first)
    torch.cuda.synchronize(second)
    start = time.time_ns()
    deadline = time.monotonic() + seconds
    pairs = 0
    while time.monotonic() < deadline:
        dst.copy_(src, non_blocking=True)
        src.copy_(dst, non_blocking=True)
        torch.cuda.synchronize(first)
        torch.cuda.synchronize(second)
        pairs += 1
    return {"start_ns": start, "end_ns": time.time_ns(), "bytes": pairs * size * 2}


if __name__ == "__main__":
    print(json.dumps(_copy(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))))
