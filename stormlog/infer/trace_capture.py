"""Bounded vLLM profiler windows during ``stormlog infer profile``.

vLLM's torch profiler is configured when the server starts
(``--profiler-config.profiler=torch`` and ``torch_profiler_dir``). A client can
then start and stop it over HTTP (``/start_profile`` and ``/stop_profile``).
This module opens one window per profiled phase, closes it at the phase's end,
at a time bound, or on cancellation, and finds the worker traces vLLM wrote.
A start the server may have received, whether it answered 2xx or not at all,
is always followed by one stop: the engine runs ``/start_profile`` before the
HTTP reply goes out, so a lost or failed reply can leave it profiling. A stop
that fails is not retried; the window's record says the profiler may still be
running. Only a 401, 403, 404, 405 or 407, which come before vLLM's handler
runs, is not stopped. vLLM 0.30.0 answers 200 to a second ``/start_profile``
and to ``/stop_profile`` with nothing running, so a client cannot tell from
HTTP whether another profile was already active; do not run two profilers
against one server. The traces are imported after the run.

``--trace cupti`` drives Stormlog's experimental CUPTI helper instead
(``native/cupti``, loaded into the server with ``CUDA_INJECTION64_PATH``). It
is controlled over a Unix socket per server process, so Stormlog must run on
the server's host, and each process gives one window: its stop writes the
trace and ends the helper.

The profiler adds no synchronization per request; the server writes the trace
while handling ``/stop_profile``, so that call can take tens of seconds.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

from ..scrub import redact_url
from ..session import SessionSummary
from .correlation_capture import (
    CaptureCapabilities,
    TraceCapture,
    append_inference_capture,
)
from .trace_cupti import STATUS_FILENAME
from .trace_import import DeviceUuids, TraceFileCollector
from .trace_kineto import SUPPORTED, Detail
from .vllm_execution_devices import WorkerIndex

VLLM_TORCH = "vllm-torch"
CUPTI = "cupti"
TRACE_MODES = (VLLM_TORCH, CUPTI)
TRACE_PHASES = ("measured", "warmup")
# vLLM names worker traces rank<N>.*, or dp<D>_pp<P>_tp<T>_dcp<C>_ep<E>_rank<N>.*
# when every parallel group exists (MoE models); the API server's own trace is
# named *.async_llm.* and is not GPU work.
TRACE_GLOB = "*.pt.trace.json*"
# The CUPTI helper makes one private directory per process under its output dir.
CUPTI_SOCKET_GLOB = "pid-*/stop.sock"
CUPTI_TRACE_GLOB = "pid-*/activity.sclz"
# The longest socket path below the trace dir: pid_max is at most 2**22.
CUPTI_SOCKET_SUFFIX = "/pid-4194304-XXXXXX/stop.sock"
# sun_path holds 108 bytes on Linux and 104 on macOS and the BSDs; keep one
# for the terminating NUL.
UNIX_SOCKET_PATH_BYTES = (108 if sys.platform.startswith("linux") else 104) - 1
# What a /start_profile call established about the server's profiler.
START_ACKNOWLEDGED = "acknowledged"
START_REJECTED = "rejected"
START_UNKNOWN = "unknown"
# Answers that come before vLLM 0.30.0's /start_profile handler runs: 404 and
# 405 from routing (the profile routes exist only with --profiler-config),
# and 401, 403 and 407 from something in front of vLLM, whose own API-key
# check does not cover these routes.
REJECTING_STATUSES = frozenset({401, 403, 404, 405, 407})
_T = TypeVar("_T")


@dataclass(frozen=True)
class TraceCaptureConfig:
    """What to capture, where vLLM writes it, and the bounds on the capture."""

    control_url: str
    trace_dir: Path | None = None
    mode: str = VLLM_TORCH
    phase: str = "measured"
    max_seconds: float | None = None
    max_bytes: int | None = None
    device_uuids: DeviceUuids = field(default_factory=DeviceUuids)
    detail: Detail = "launch"
    control_timeout_seconds: float = 600.0
    flush_timeout_seconds: float = 60.0
    # vLLM writes the trace inside /stop_profile, so a file that has not
    # appeared shortly after the stop is not coming (allow for shared storage).
    missing_grace_seconds: float = 5.0
    settle_seconds: float = 2.0

    def __post_init__(self) -> None:
        """Refuse a setting the capture cannot run with, before anything is sent.

        Raises ``ValueError``, worded for the CLI flags, for an unknown mode or
        phase, a time or byte bound that is not positive, or a CUPTI setup
        ``_check_cupti`` refuses.
        """
        if self.mode not in TRACE_MODES:
            raise ValueError(f"--trace must be one of {', '.join(TRACE_MODES)}")
        if self.phase not in TRACE_PHASES:
            raise ValueError(f"--trace-phase must be one of {', '.join(TRACE_PHASES)}")
        if self.mode == CUPTI:
            self._check_cupti()
        for name in ("max_seconds", "max_bytes"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"trace {name} must be > 0")

    def _check_cupti(self) -> None:
        """Refuse ``--trace cupti`` where Stormlog could not reach the helpers.

        That is without a trace dir (the helper's
        ``STORMLOG_CUPTI_OUTPUT_DIR``), on a platform without Unix sockets, or
        with a trace dir so long that a helper's socket below it might not fit
        in ``sun_path``. The check takes the longest directory name a process
        can get, so it holds for every process the server starts.
        """
        if self.trace_dir is None:
            raise ValueError(
                "--trace cupti needs --trace-dir: the helper's "
                "STORMLOG_CUPTI_OUTPUT_DIR on this host"
            )
        if not hasattr(socket, "AF_UNIX"):
            raise ValueError("--trace cupti needs Unix domain sockets")
        # Stormlog connects by path, so the sockets must fit in sun_path.
        longest = len(os.fsencode(self.trace_dir)) + len(CUPTI_SOCKET_SUFFIX)
        if longest > UNIX_SOCKET_PATH_BYTES:
            limit = UNIX_SOCKET_PATH_BYTES - len(CUPTI_SOCKET_SUFFIX)
            raise ValueError(
                f"--trace-dir is too long for --trace cupti: the helpers' "
                f"sockets below it can need {longest} bytes, and a Unix socket "
                f"path holds {UNIX_SOCKET_PATH_BYTES}; use a directory path of "
                f"at most {limit} bytes"
            )


def server_root(endpoint: str) -> str:
    """The scheme and host of an endpoint URL, where vLLM serves its controls."""
    parts = urllib.parse.urlsplit(endpoint)
    return f"{parts.scheme}://{parts.netloc}"


@dataclass(frozen=True)
class ControlResult:
    """What a profiler control call returned; it never raises."""

    status: int | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300


def start_outcome(result: ControlResult) -> str:
    """``acknowledged`` (2xx), ``rejected`` (``REJECTING_STATUSES``), else
    ``unknown``.

    Any other answer can follow a start that reached the engine. vLLM 0.30.0's
    handler awaits the engine's start, and its own profiler's, before it
    replies, and maps an exception raised meanwhile to 400 (ValueError,
    TypeError, OverflowError), 422, 501 or 500
    (``vllm/entrypoints/serve/profile/api_router.py`` and
    ``serve/exception_handling/error_response.py``). An intermediary can
    answer 408 or 499 after forwarding the call, and a timeout, a reset or a
    malformed reply says nothing either.
    """
    if result.ok:
        return START_ACKNOWLEDGED
    if result.status in REJECTING_STATUSES:
        return START_REJECTED
    return START_UNKNOWN


class ProfilerControl(Protocol):
    def post(self, route: str) -> ControlResult: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect, so the 3xx is the call's answer.

    urllib would follow it as a GET to wherever it points, with the API key,
    and that page's 200 would read as an acknowledged start.
    """

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirect(),
)


class HttpProfilerControl:
    """POST to vLLM's profiler routes with the profile's API key."""

    def __init__(self, root: str, *, api_key: str | None, timeout: float) -> None:
        self.root = root.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def post(self, route: str) -> ControlResult:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        request = urllib.request.Request(
            f"{self.root}{route}", data=b"", headers=headers, method="POST"
        )
        try:
            with _OPENER.open(request, timeout=self.timeout) as response:
                return ControlResult(int(response.status))
        except urllib.error.HTTPError as exc:
            return ControlResult(exc.code, f"HTTP {exc.code}")
        except (OSError, http.client.HTTPException, ValueError) as exc:
            # HTTPException covers a malformed reply (BadStatusLine and the
            # like); ValueError an API key a header cannot carry (not latin-1).
            return ControlResult(None, f"{type(exc).__name__}: {exc}")


class CuptiControl:
    """Start and stop the CUPTI helper in every traced process under ``directory``.

    ``STRT`` enables activity collection; ``STOP`` flushes, writes
    ``activity.sclz`` and ends the helper. Answers carry HTTP statuses so
    ``TraceWindows`` classifies them as it does vLLM's: 200 when every helper
    answered ``OK``, 404 when none started, and no status when some may have.

    A socket nobody listens on was left by a process that ended without its
    helper's stop (SIGKILL, a crash): the command never reached a helper, so
    it is skipped rather than read as a start that may have taken effect.
    """

    def __init__(self, directory: Path, *, timeout: float) -> None:
        self.directory = directory
        self.timeout = timeout
        self._sockets: list[Path] = []

    def post(self, route: str) -> ControlResult:
        """Send ``STRT`` to the helpers for a start, ``STOP`` for any other route.

        A start goes to every helper socket found now; a stop goes to the
        helpers that answered that start. A stop answers 200 only when each of
        them answered ``OK``, and no status otherwise, as also when there was
        no helper to stop.
        """
        if route == "/start_profile":
            return self._start()
        answers = self._send_all(b"STOP", self._sockets)
        if answers and all(answer == "OK" for answer in answers.values()):
            return ControlResult(200)
        return ControlResult(None, _failures(answers) or "no CUPTI helper to stop")

    def _start(self) -> ControlResult:
        """Send ``STRT`` to every helper socket under the directory.

        The helpers that answered are kept for the stop, or every socket
        found if the dispatch raises. 200 when all answered ``OK``; 404 when
        no socket had a listener, or every helper answered ``ERR``, so none
        started; no status otherwise, since some may have started. The error
        names each helper that did not answer ``OK``, with the reason its
        status file gives.
        """
        found = sorted(self.directory.glob(CUPTI_SOCKET_GLOB))
        # Kept before the dispatch: a pool thread that cannot start raises
        # out of _send_all after some helpers took STRT, and the window's stop
        # must still reach them. A helper that never got STRT may then get
        # the STOP, which ends it untraced; a server process has one window.
        self._sockets = found
        answers = {
            path: answer
            for path, answer in self._send_all(b"STRT", found).items()
            if answer != _NO_HELPER
        }
        self._sockets = list(answers)
        if not answers:
            return ControlResult(404, self._no_helper(len(found)))
        if all(answer == "OK" for answer in answers.values()):
            return ControlResult(200)
        # ERR means that helper did not start; anything else may have.
        started = 404 if all(a == "ERR" for a in answers.values()) else None
        return ControlResult(
            started, _failures(answers) + _helper_errors(self.directory, answers)
        )

    def _no_helper(self, stale: int) -> str:
        """Why no helper answered a start, for a 404's error.

        ``stale`` is the number of sockets found with no listener. The message
        adds any helper errors from the status files under the directory, or,
        without one, where a helper that failed before writing a status says
        why.
        """
        message = f"no CUPTI helper socket under {self.directory}"
        if stale:
            message = (
                f"no live CUPTI helper under {self.directory}: {stale} "
                "socket(s) had no listener, left by processes that ended "
                "without a stop"
            )
        errors = _helper_errors(self.directory)
        if not errors:
            # A helper that fails before making its directory writes no status.
            errors = (
                "; a helper that could not start prints why on the server's "
                "stderr, as a 'stormlog-cupti:' line"
            )
        return message + errors

    def _send_all(self, command: bytes, paths: list[Path]) -> dict[Path, str]:
        """Send ``command`` to every helper at once, so their windows line up.

        Each stop waits for its helper to write its trace; sent one by one,
        the last process would keep tracing for the sum of the others' writes.
        One thread per helper: with fewer, the rest would wait their turn.
        """
        if len(paths) < 2:
            return {path: self._send(path, command) for path in paths}
        with ThreadPoolExecutor(max_workers=len(paths)) as pool:
            replies = pool.map(lambda path: self._send(path, command), paths)
            return dict(zip(paths, replies))

    def _send(self, path: Path, command: bytes) -> str:
        """One helper's reply to ``command``: ``OK``, ``ERR`` or other text.

        Never raises for a socket error. A socket that refuses the connection
        or has gone answers ``_NO_HELPER``; another ``OSError``, a timeout
        included, answers its type and message; an empty reply answers ``no
        reply``. The connection waits up to ``timeout`` seconds, as a stop
        returns only once the helper has written its trace.
        """
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            # A stop waits for the helper to flush and write its trace.
            connection.settimeout(self.timeout)
            try:
                connection.connect(str(path))
            except (ConnectionRefusedError, FileNotFoundError):
                return _NO_HELPER
            except OSError as exc:
                return f"{type(exc).__name__}: {exc}"
            try:
                connection.sendall(command)
                reply = connection.makefile("rb").readline(16)
            except OSError as exc:
                return f"{type(exc).__name__}: {exc}"
        return reply.decode("ascii", "replace").strip() or "no reply"


# What _send answers for a socket file with no helper listening on it.
_NO_HELPER = "no helper listening"


def _failures(answers: dict[Path, str]) -> str:
    """``pid-dir: answer`` for each helper not answering ``OK``; empty if all did."""
    return "; ".join(
        f"{path.parent.name}: {answer}"
        for path, answer in answers.items()
        if answer != "OK"
    )


def _helper_errors(directory: Path, answered: dict[Path, str] | None = None) -> str:
    """Why helpers under ``directory`` failed, from their status files.

    With ``answered``, only the helpers that answered are read, so status files
    left by earlier servers in the same directory do not join the message.
    """
    paths = (
        sorted(directory.glob(f"pid-*/{STATUS_FILENAME}"))
        if answered is None
        else [socket_path.with_name(STATUS_FILENAME) for socket_path in answered]
    )
    errors = []
    for path in paths:
        error = _status_error(path)
        if error:
            errors.append(f"{path.parent.name}: {error}")
    return f" ({'; '.join(errors)})" if errors else ""


def _status_error(path: Path) -> str | None:
    """Why the helper whose status is at ``path`` refuses to start, or None.

    That is its ``initialization_error``, or, for a helper not started with
    ``STORMLOG_CUPTI_DEFER_START=1``, that it is still capturing (activities
    enabled, trace not finalized), as it has been since its process started. A
    status that cannot be read or parsed gives None.
    """
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
        error = status.get("initialization_error")
        undeferred = status.get("defer_start") is False
        # Still capturing: an undeferred run that ended leaves the same flags.
        capturing = (
            status.get("activities_enabled") is True
            and status.get("finalized") is not True
        )
    except (OSError, ValueError, AttributeError):
        return None
    if error:
        return str(error)
    if undeferred and capturing:
        # Such a helper refuses STRT: it has captured since the process
        # started, and records until it exits or is stopped.
        return (
            "capturing since the process started; start the server with "
            "STORMLOG_CUPTI_DEFER_START=1"
        )
    return None


@dataclass
class TraceWindow:
    """One profiler window, recorded as an ``infer.trace_window`` event."""

    case_id: str
    phase: str
    control_url: str
    requested_at_ns: int
    started: bool = False
    started_at_ns: int | None = None
    start: ControlResult | None = None
    start_outcome: str | None = None
    # Wall times taken immediately around the /start_profile request itself.
    start_requested_at_ns: int | None = None
    start_returned_at_ns: int | None = None
    stop: ControlResult | None = None
    stop_reason: str | None = None
    stopped_at_ns: int | None = None
    files: list[Path] = field(default_factory=list)
    note: str | None = None
    # Worker traces present before the start; None when they could not be read.
    before: dict[str, int] | None = field(default=None, repr=False)
    # The stop in flight, shared by the time bound and the window's close.
    stopping: asyncio.Future[None] | None = field(
        default=None, repr=False, compare=False
    )

    def to_record(
        self, *, session_id: str, trace_dir: Path | None = None
    ) -> dict[str, Any]:
        """The window as a schema-1 ``infer.trace_window`` record.

        Trace files are named relative to ``trace_dir``, or by file name
        without one, and listed again as real paths in ``trace_paths``. The
        control URL is redacted. Times are wall-clock nanoseconds; a call's
        status and error are None when it was not made.
        """
        return {
            "schema_version": 1,
            "event_type": "infer.trace_window",
            "session_id": session_id,
            "case_id": self.case_id,
            "phase": self.phase,
            "control_url": redact_url(self.control_url),
            "requested_at_ns": self.requested_at_ns,
            "started": self.started,
            "started_at_ns": self.started_at_ns,
            "start_outcome": self.start_outcome,
            "start_requested_at_ns": self.start_requested_at_ns,
            "start_returned_at_ns": self.start_returned_at_ns,
            "start_status": self.start.status if self.start else None,
            "start_error": self.start.error if self.start else None,
            "stop_status": self.stop.status if self.stop else None,
            "stop_error": self.stop.error if self.stop else None,
            "stop_reason": self.stop_reason,
            "stopped_at_ns": self.stopped_at_ns,
            "trace_files": [
                str(path.relative_to(trace_dir)) if trace_dir else path.name
                for path in self.files
            ],
            # Resolved as an import's summary records its trace's path, so
            # trace health can tell this window's files from same-named ones.
            # Path.resolve() there is os.path.realpath plus a symlink-loop
            # check, so the two agree for every file a window finds.
            "trace_paths": [os.path.realpath(path) for path in self.files],
            "note": self.note,
        }


class TraceWindows:
    """Open, bound, and close profiler windows; import their traces afterwards."""

    def __init__(
        self,
        config: TraceCaptureConfig,
        *,
        api_key: str | None = None,
        control: ProfilerControl | None = None,
        on_warning: Callable[[str], None] | None = None,
    ) -> None:
        """Drive windows through ``control``, or else the mode's own control.

        Without ``control``, ``--trace cupti`` talks to the helpers' sockets
        under the trace dir, and vLLM's profiler is called over HTTP at
        ``config.control_url`` with ``api_key``. ``on_warning`` receives one
        line per problem a window meets; without it, warnings are dropped.
        """
        self.config = config
        if control is not None:
            self.control = control
        elif config.mode == CUPTI and config.trace_dir is not None:
            self.control = CuptiControl(
                config.trace_dir, timeout=config.control_timeout_seconds
            )
        else:
            self.control = HttpProfilerControl(
                config.control_url,
                api_key=api_key,
                timeout=config.control_timeout_seconds,
            )
        self.on_warning = on_warning
        self.windows: list[TraceWindow] = []
        self._unwritten: list[TraceWindow] = []

    @asynccontextmanager
    async def window(
        self, case_id: str, phase: str
    ) -> AsyncIterator[TraceWindow | None]:
        """Profile the body if ``phase`` is the configured one."""
        if phase != self.config.phase:
            yield None
            return
        window = TraceWindow(
            case_id, phase, self.config.control_url, requested_at_ns=time.time_ns()
        )
        before = window.before = await asyncio.to_thread(self._snapshot, window)
        # A bare executor future, not a task: on Ctrl+C, asyncio.run cancels
        # every remaining task (Python 3.10 included), and the start's answer
        # is needed to know whether to stop the profiler.
        start = asyncio.get_running_loop().run_in_executor(
            None, self._send_start, window
        )
        try:
            window.start = await asyncio.shield(start)
        except asyncio.CancelledError:
            # The server may still start profiling: wait for its answer, then
            # stop and record the window before letting the cancellation through.
            await self._abandon(window, start, before)
            raise
        _mark_started(window)
        timer: asyncio.Task[None] | None = None
        reason = "phase_end"
        try:
            # Inside the cleanup: a warning that fails (a closed stderr, a
            # Ctrl+C while it prints) must not skip the stop or the record.
            self._warn_start(window)
            timer = self._bound(window)
            if window.start_outcome == START_UNKNOWN:
                # The server may be profiling with nobody to stop it: stop it
                # now, and let the phase run unprofiled.
                await self._stop(window, "start_unknown")
            yield window
        except BaseException:
            reason = "cancelled"
            raise
        finally:
            try:
                await _finish_timer(timer, window)
            finally:
                await self._close(window, reason, before)

    def _send_start(self, window: TraceWindow) -> ControlResult:
        window.start_requested_at_ns = time.time_ns()
        try:
            return self._post("/start_profile")
        finally:
            window.start_returned_at_ns = time.time_ns()

    def _post(self, route: str) -> ControlResult:
        """The control's answer; one that raises gave no answer (unknown)."""
        try:
            return self.control.post(route)
        except Exception as exc:
            return ControlResult(None, f"{type(exc).__name__}: {exc}")

    def _warn_start(self, window: TraceWindow) -> None:
        if window.start_outcome == START_REJECTED:
            self._warn(window, "could not start the profiler")
        elif window.start_outcome == START_UNKNOWN:
            self._warn(window, "the profiler may have started; stopping it")

    async def _abandon(
        self,
        window: TraceWindow,
        start: asyncio.Future[ControlResult],
        before: dict[str, int] | None,
    ) -> None:
        # Bounded by the control timeout of the start request itself.
        result, _ = await _wait_out(start)
        window.start = result
        _mark_started(window)
        try:
            self._warn_start(window)
        finally:
            await self._close(window, "cancelled", before)

    def take_records(self, *, session_id: str) -> list[dict[str, Any]]:
        """``infer.trace_window`` records for windows closed since the last call."""
        records = [
            window.to_record(session_id=session_id, trace_dir=self.config.trace_dir)
            for window in self._unwritten
        ]
        self._unwritten.clear()
        return records

    def _bound(self, window: TraceWindow) -> asyncio.Task[None] | None:
        if not window.started or self.config.max_seconds is None:
            return None
        return asyncio.create_task(self._stop_after(window, self.config.max_seconds))

    async def _stop_after(self, window: TraceWindow, seconds: float) -> None:
        await asyncio.sleep(seconds)
        await self._stop(window, "time_bound")

    async def _stop(self, window: TraceWindow, reason: str) -> None:
        """Send the stop once; a cancellation waits for it before going through.

        Every start the server may have received is stopped: acknowledged or
        unknown. Only a rejected start, which never reached the engine, is not.
        """
        if not _may_be_profiling(window):
            return
        first = window.stopping is None
        if window.stopping is None:
            window.stop_reason = reason
            window.stopping = asyncio.get_running_loop().run_in_executor(
                None, self._send_stop, window
            )
        # The server keeps profiling until it is told to stop: wait for the
        # stop (bounded by the control timeout), then let Ctrl+C through.
        _, interrupted = await _wait_out(window.stopping)
        if interrupted:
            raise asyncio.CancelledError
        if first and window.stop is not None and not window.stop.ok:
            self._warn(window, "the profiler did not confirm the stop")

    def _send_stop(self, window: TraceWindow) -> None:
        try:
            if self._wrote_before_stop(window.before):
                # A profile with max_iterations stops itself and writes its trace.
                window.stop_reason = "stopped_by_server"
        except OSError as exc:
            window.note = (
                f"could not read {self.config.trace_dir}: {exc.strerror or exc}"
            )
        window.stop = self._post("/stop_profile")
        window.stopped_at_ns = time.time_ns()

    async def _close(
        self, window: TraceWindow, reason: str, before: dict[str, int] | None
    ) -> None:
        """Stop, look for the traces, and record the window whatever happens."""
        try:
            await self._stop(window, reason)
            if _may_be_profiling(window) and before is not None:
                window.files = await asyncio.to_thread(self._find_files, window, before)
        finally:
            # Written from what the stop returned, never ahead of it.
            window.note = _joined(
                window.note or self._result_note(window), _stop_note(window)
            )
            self.windows.append(window)
            self._unwritten.append(window)

    def _find_files(self, window: TraceWindow, before: dict[str, int]) -> list[Path]:
        try:
            return self._new_files(before)
        except OSError as exc:
            window.note = (
                f"could not read {self.config.trace_dir}: {exc.strerror or exc}"
            )
            return []

    def _snapshot(self, window: TraceWindow) -> dict[str, int] | None:
        """Sizes in bytes of the worker traces already present, keyed by path.

        Empty when there is no trace dir or it does not exist yet. None, with a
        note on the window, when the directory cannot be read: new traces then
        cannot be told from old ones, so none is looked for.
        """
        directory = self.config.trace_dir
        if directory is None or not directory.is_dir():
            return {}
        try:
            return {
                name: path.stat().st_size
                for name, path in _worker_traces(directory, self.config.mode)
            }
        except OSError as exc:
            # Without the files already there, new ones cannot be told apart.
            window.note = (
                f"could not read {directory} before the start: {exc.strerror or exc}"
            )
            return None

    def _wrote_before_stop(self, before: dict[str, int] | None) -> bool:
        """Whether a worker trace not in ``before`` has appeared before the stop.

        A profile with ``max_iterations`` stops itself and writes its trace.
        False when ``before`` is unknown or there is no trace dir; an
        ``OSError`` reading the directory propagates.
        """
        directory = self.config.trace_dir
        if before is None or directory is None or not directory.is_dir():
            return False
        return any(
            name not in before
            for name, _ in _worker_traces(directory, self.config.mode)
        )

    def _new_files(self, before: dict[str, int]) -> list[Path]:
        """Worker traces written since ``before``, once their sizes settle."""
        directory = self.config.trace_dir
        if directory is None or not directory.is_dir():
            return []
        started = time.monotonic()
        previous: dict[str, int] | None = None
        while not _flush_over(started, previous, self.config):
            current = {
                name: path.stat().st_size
                for name, path in _worker_traces(directory, self.config.mode)
                if name not in before
            }
            if current and current == previous:
                break
            previous = current
            time.sleep(self.config.settle_seconds)
        return sorted(directory / name for name in previous or {})

    def _result_note(self, window: TraceWindow) -> str | None:
        if window.start_outcome != START_UNKNOWN:
            return self._files_note(window) if window.started else None
        unknown = "the start's answer does not say whether the profiler started"
        if window.stop is None or not window.stop.ok:
            return unknown  # the stop's own note says what is left
        if window.stop_reason == "start_unknown":
            return f"{unknown}; it was stopped before the phase, which ran unprofiled"
        return f"{unknown}; it was stopped"

    def _files_note(self, window: TraceWindow) -> str | None:
        if self.config.trace_dir is None:
            return "trace left on the server; no --trace-dir to read it from"
        if not window.files:
            return f"no new worker trace appeared in {self.config.trace_dir}"
        return None

    def import_into(
        self,
        artifact: Path,
        *,
        run_id: str,
        session: SessionSummary,
        worker_index: WorkerIndex | None = None,
    ) -> None:
        """Append every window's traces to the artifact; warn instead of failing.

        With no trace to import, the trace collector is still recorded, with
        nothing collected and each window's reason in its summary. The
        ``worker_index`` is the vLLM execution hook's, which names each traced
        process's GPU where ``--trace-device-uuid`` does not.
        """
        files = [path for window in self.windows for path in window.files]
        try:
            # Inside the guard: the collector checks the files exist, and one
            # removed since its window closed must not fail the finished run.
            collector: Any = (
                TraceFileCollector(
                    files,
                    device_uuids=self.config.device_uuids,
                    detail=self.config.detail,
                    max_bytes=self.config.max_bytes,
                    worker_index=worker_index,
                )
                if files
                else _NothingCollected(self.windows)
            )
            append_inference_capture(
                artifact, run_id=run_id, session=session, trace_collector=collector
            )
        except Exception as exc:  # a finished run must not fail on its import
            if self.on_warning is not None:
                self.on_warning(
                    f"traces were captured but not imported ({exc}); run "
                    "`stormlog infer import-trace` on them"
                )

    def _warn(self, window: TraceWindow, message: str) -> None:
        if self.on_warning is None:
            return
        result = window.stop if window.stop_reason else window.start
        detail = result.error if result and result.error else "no response"
        self.on_warning(f"{window.case_id} {window.phase}: {message} ({detail})")


class _NothingCollected:
    """The trace collector of a run whose windows produced no trace to import."""

    def __init__(self, windows: list[TraceWindow]) -> None:
        self.windows = windows

    def collect(self, *, run_id: str, session_id: str) -> TraceCapture:
        return TraceCapture(
            capabilities=CaptureCapabilities(SUPPORTED, SUPPORTED, ()),
            summary={
                "traces": [],
                "windows": [
                    {
                        "case_id": window.case_id,
                        "started": window.started,
                        "note": window.note,
                    }
                    for window in self.windows
                ],
            },
        )


def _mark_started(window: TraceWindow) -> None:
    """Classify the start's answer; no callback runs here."""
    assert window.start is not None
    window.start_outcome = start_outcome(window.start)
    window.started = window.start_outcome == START_ACKNOWLEDGED
    window.started_at_ns = window.start_returned_at_ns if window.started else None
    if window.start_outcome == START_REJECTED:
        window.note = "the profiler did not start; see start_status and start_error"


def _stop_note(window: TraceWindow) -> str | None:
    """Said when a profile may have started and no stop was confirmed."""
    if not _may_be_profiling(window) or (window.stop is not None and window.stop.ok):
        return None
    if window.stop is None:
        return "no stop could be sent; the profiler may still be running"
    return (
        "the stop was sent once and not confirmed (see stop_status and "
        "stop_error); the profiler may still be running"
    )


def _joined(*notes: str | None) -> str | None:
    return "; ".join(note for note in notes if note) or None


def _may_be_profiling(window: TraceWindow) -> bool:
    """The server may have started profiling for this window."""
    return window.start_outcome in (START_ACKNOWLEDGED, START_UNKNOWN)


async def _wait_out(future: asyncio.Future[_T]) -> tuple[_T, bool]:
    """The result of a control call already running on a thread, however many
    cancellations arrive meanwhile, and whether one did.

    Every wait is shielded: cancelling the call's future would not stop its
    thread, and the cleanup needs what it returns. A second cancellation, or
    ``asyncio.run`` cancelling every task on its way out of a Ctrl+C, would
    otherwise skip the stop and the record.
    """
    interrupted = False
    while True:
        try:
            return await asyncio.shield(future), interrupted
        except asyncio.CancelledError:
            if future.cancelled():
                raise
            interrupted = True


def _flush_over(
    started: float, seen: dict[str, int] | None, config: TraceCaptureConfig
) -> bool:
    """Stop waiting at the flush timeout, or at the grace with nothing seen."""
    waited = time.monotonic() - started
    if waited >= config.flush_timeout_seconds:
        return True
    return seen == {} and waited >= config.missing_grace_seconds


async def _finish_timer(timer: asyncio.Task[None] | None, window: TraceWindow) -> None:
    """Cancel a time bound that has not fired; let one that is stopping finish.

    ``asyncio.wait`` does not raise the timer's own cancellation, while a
    cancellation of the caller still goes through. What the timer raised, a
    warning that failed say, is raised here, as it would be from the phase;
    the window is still closed and recorded.
    """
    if timer is None:
        return
    if window.stop_reason is None:
        timer.cancel()
    await asyncio.wait({timer})
    error = None if timer.cancelled() else timer.exception()
    if error is not None:
        raise error


def _worker_traces(directory: Path, mode: str) -> list[tuple[str, Path]]:
    """Each GPU worker's trace, keyed by its path below ``directory``."""
    if mode == CUPTI:
        paths = [path for path in directory.glob(CUPTI_TRACE_GLOB) if path.is_file()]
    else:
        paths = [
            path
            for path in directory.glob(TRACE_GLOB)
            if path.is_file() and _is_worker_trace(path.name)
        ]
    return [(str(path.relative_to(directory)), path) for path in paths]


def _is_worker_trace(name: str) -> bool:
    return ".async_llm." not in name and (
        name.startswith("rank") or "_rank" in name.split(".", 1)[0]
    )


__all__ = [
    "CUPTI",
    "START_ACKNOWLEDGED",
    "START_REJECTED",
    "START_UNKNOWN",
    "TRACE_MODES",
    "TRACE_PHASES",
    "VLLM_TORCH",
    "ControlResult",
    "CuptiControl",
    "HttpProfilerControl",
    "ProfilerControl",
    "TraceCaptureConfig",
    "TraceWindow",
    "TraceWindows",
    "server_root",
    "start_outcome",
]
