"""Symlink-safe file write and open helpers for reused artifact directories."""

from __future__ import annotations

import os
import secrets
import stat
from contextlib import suppress
from pathlib import Path

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_MAX_TEMP_ATTEMPTS = 16


def open_nofollow(path: Path, flags: int, mode: int = 0o600) -> int:
    """Open ``path`` without following a symlink and require a regular file."""
    if path.is_symlink():
        raise OSError(f"refusing to open symlink: {path}")
    fd = os.open(path, flags | _O_NOFOLLOW, mode)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"refusing to open non-regular file: {path}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def stage_bytes(
    target: Path,
    data: bytes,
    *,
    mode: int = 0o644,
    fsync: bool = False,
) -> Path:
    """Write ``data`` into a fresh unpredictable ``*.tmp`` file beside ``target``."""
    parent = target.parent
    if target.is_symlink():
        raise OSError(f"refusing to overwrite symlink: {target}")
    tmp_path, fd = _create_temp_file(parent, target.name, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink()
        raise
    return tmp_path


def atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    mode: int = 0o644,
    fsync: bool = False,
) -> Path:
    """Atomically write ``data`` to ``target`` without following symlinks."""
    tmp_path = stage_bytes(target, data, mode=mode, fsync=fsync)
    try:
        if target.is_symlink():
            raise OSError(f"refusing to overwrite symlink: {target}")
        os.replace(tmp_path, target)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink()
        raise
    return target


def atomic_write_text(
    target: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    mode: int = 0o644,
    fsync: bool = False,
) -> Path:
    """Atomically write ``text`` to ``target`` without following symlinks."""
    return atomic_write_bytes(
        target,
        text.encode(encoding),
        mode=mode,
        fsync=fsync,
    )


def _create_temp_file(parent: Path, stem: str, mode: int) -> tuple[Path, int]:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW
    for _ in range(_MAX_TEMP_ATTEMPTS):
        name = f"{stem}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        candidate = parent / name
        try:
            fd = os.open(candidate, flags, mode)
        except FileExistsError:
            continue
        return candidate, fd
    raise OSError(f"could not allocate unique temporary file in {parent}")


__all__ = [
    "atomic_write_bytes",
    "atomic_write_text",
    "open_nofollow",
    "stage_bytes",
]
