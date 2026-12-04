"""``stormlog infer profile --vllm-metrics``: scrapes around every phase."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import socket
import ssl
import subprocess
import threading
import time
import urllib.request
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

import pytest
from jsonschema import Draft202012Validator

from stormlog.exit_codes import ExitCode
from stormlog.infer import vllm_scraper
from stormlog.infer.cli import build_parser
from stormlog.infer.cli import main as infer_main
from stormlog.infer.config import ProfileConfig
from stormlog.infer.profile import InferenceProfiler
from stormlog.infer.trace_capture import TraceCaptureConfig
from stormlog.infer.vllm_scraper import (
    INTERRUPT_SCRAPE_TIMEOUT_SECONDS,
    MAX_SCRAPE_BYTES,
    MAX_SCRAPE_SERIES,
    FetchResult,
    VllmMetricsScraper,
    fetch_metrics,
    metrics_api_key,
    resolve_metrics_url,
)
from stormlog.infer.vllm_telemetry import (
    MARKER_INTERVAL,
    MARKER_PHASE_END,
    MARKER_PHASE_START,
)
from stormlog.scrub import UNPARSABLE_URL

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "vllm"
VALIDATOR = Draft202012Validator(
    json.loads((ROOT / "docs/schemas/inference_vllm_v1.schema.json").read_text())
)
METRICS_TEXT = (FIXTURES / "q05_c08_metrics_post.txt").read_text(encoding="utf-8")


class _FakeVllmHandler(BaseHTTPRequestHandler):
    """A chat endpoint plus a /metrics page; records the request-id headers."""

    protocol_version = "HTTP/1.1"
    seen_request_ids: list[str | None] = []
    seen_metrics_auth: list[str | None] = []
    metrics_status = 200
    metrics_body = METRICS_TEXT
    # GETs of /metrics past this many hang until the fixture releases them.
    metrics_hang_after: int | None = None
    # GETs of /metrics past this many dribble the body 64 bytes every 50 ms.
    metrics_drip_after: int | None = None
    metrics_release = threading.Event()
    metrics_gets = 0
    # vLLM's profiler controls, answered 200 and remembered in order.
    profile_calls: list[str] = []

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/metrics":
            self.send_error(404)
            return
        cls = type(self)
        cls.seen_metrics_auth.append(self.headers.get("Authorization"))
        cls.metrics_gets += 1
        if (
            cls.metrics_hang_after is not None
            and cls.metrics_gets > cls.metrics_hang_after
        ):
            cls.metrics_release.wait(timeout=30)
        body = cls.metrics_body.encode("utf-8")
        self.send_response(type(self).metrics_status)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if (
            cls.metrics_drip_after is not None
            and cls.metrics_gets > cls.metrics_drip_after
        ):
            for start in range(0, len(body), 64):
                self.wfile.write(body[start : start + 64])
                self.wfile.flush()
                time.sleep(0.05)
            return
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path in ("/start_profile", "/stop_profile"):
            type(self).profile_calls.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        type(self).seen_request_ids.append(self.headers.get("X-Request-Id"))
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "hello"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: object) -> None:
        return None


class _TestHTTPServer(ThreadingHTTPServer):
    request_queue_size = 64


def _send_sigint_to_main(main_ident: int | None) -> None:
    """Deliver SIGINT to the main thread, as a terminal's Ctrl+C does."""
    if hasattr(signal, "pthread_kill") and main_ident is not None:
        signal.pthread_kill(main_ident, signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)


@contextlib.contextmanager
def _fake_vllm(
    *,
    metrics_status: int = 200,
    metrics_body: str = METRICS_TEXT,
    metrics_hang_after: int | None = None,
    metrics_drip_after: int | None = None,
) -> Iterator[str]:
    _FakeVllmHandler.seen_request_ids = []
    _FakeVllmHandler.seen_metrics_auth = []
    _FakeVllmHandler.metrics_status = metrics_status
    _FakeVllmHandler.metrics_body = metrics_body
    _FakeVllmHandler.metrics_hang_after = metrics_hang_after
    _FakeVllmHandler.metrics_drip_after = metrics_drip_after
    _FakeVllmHandler.metrics_release = threading.Event()
    _FakeVllmHandler.metrics_gets = 0
    _FakeVllmHandler.profile_calls = []
    server = _TestHTTPServer(("127.0.0.1", 0), _FakeVllmHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        _FakeVllmHandler.metrics_release.set()
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _answering(answer: bytes) -> Iterator[str]:
    """A loopback server that reads one request, sends ``answer`` as it is,
    whether or not it is HTTP, and closes; yields its origin."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        with contextlib.suppress(OSError):
            connection, _address = listener.accept()
            with connection:
                connection.settimeout(5)
                request = b""
                while b"\r\n\r\n" not in request:
                    chunk = connection.recv(65536)
                    if not chunk:
                        break
                    request += chunk
                connection.sendall(answer)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        listener.close()
        thread.join(timeout=5)


@contextlib.contextmanager
def _serving(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    """One handler class on a loopback port; yields its origin."""
    server = _TestHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


# What a trickling server sends at once, then the byte it repeats: the line
# it is in the middle of never ends, so each read returns well within any
# socket timeout and only a bound on the whole response can end the fetch.
_TRICKLES = {
    "status line": (b"HTTP/1.1 200 O", b"K"),
    "headers": (b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nX-Pad: ", b"a"),
    "chunk-size line": (
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n",
        b"0",
    ),
}
_TRICKLE_PAUSE = 0.02
# A trickling server gives up after this long, so an unbounded fetch ends.
_TRICKLE_SECONDS = 4.0


@pytest.fixture(scope="module")
def tls_files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A throwaway certificate and key for 127.0.0.1, made with ``openssl``."""
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("needs the openssl command to make a certificate")
    directory = tmp_path_factory.mktemp("tls")
    cert, key = directory / "cert.pem", directory / "key.pem"
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return cert, key


def _read_head(sock: socket.socket) -> None:
    """Read a request up to the blank line ending its headers."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(65536)
        if not chunk:
            return
        data += chunk


@contextlib.contextmanager
def _trickling(
    part: str, tls: tuple[Path, Path] | None = None
) -> Iterator[tuple[str, threading.Event]]:
    """A real socket that answers one GET with ``part`` trickling in.

    Yields the origin (https with ``tls``) and an event set once the client
    hung up. After ``_TRICKLE_SECONDS`` the server closes the connection.
    """
    prefix, byte = _TRICKLES[part]
    context = None
    if tls is not None:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(*tls)
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    server.settimeout(5.0)
    stop = threading.Event()
    hung_up = threading.Event()

    def serve() -> None:
        with contextlib.suppress(OSError):
            conn, _ = server.accept()
            with contextlib.closing(conn):
                sock = conn
                if context is not None:
                    sock = context.wrap_socket(conn, server_side=True)
                _read_head(sock)
                sock.sendall(prefix)
                ends = time.monotonic() + _TRICKLE_SECONDS
                try:
                    while time.monotonic() < ends:
                        if stop.wait(_TRICKLE_PAUSE):
                            return
                        sock.sendall(byte)
                except OSError:
                    hung_up.set()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    scheme = "http" if tls is None else "https"
    try:
        yield f"{scheme}://127.0.0.1:{server.getsockname()[1]}", hung_up
    finally:
        stop.set()
        thread.join(5)
        server.close()


class _RedirectingHandler(BaseHTTPRequestHandler):
    """Answers /metrics with a 302 to another origin's /metrics."""

    protocol_version = "HTTP/1.1"
    target = ""

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(302)
        self.send_header("Location", f"{type(self).target}/metrics")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, _format: str, *_args: object) -> None:
        return None


class _RecordingHandler(BaseHTTPRequestHandler):
    """Serves one metrics line and records every Authorization header it saw."""

    protocol_version = "HTTP/1.1"
    seen: list[str | None] = []

    def do_GET(self) -> None:  # noqa: N802
        type(self).seen.append(self.headers.get("Authorization"))
        body = b"vllm:num_requests_running 0\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: object) -> None:
        return None


class _TruncatingHandler(BaseHTTPRequestHandler):
    """Promises 1,000 bytes of metrics, sends 28, and closes the connection."""

    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", "1000")
        self.end_headers()
        self.wfile.write(b"vllm:num_requests_running 0\n")
        self.close_connection = True

    def log_message(self, _format: str, *_args: object) -> None:
        return None


class _EndlessHandler(BaseHTTPRequestHandler):
    """Streams metrics with no Content-Length until the client hangs up.

    It gives up after ``limit`` bytes, a thousand times the scrape's cap in
    the test, so a client that reads to the end fails the test instead of
    holding the machine; ``sent`` counts what it wrote.
    """

    protocol_version = "HTTP/1.1"
    limit = 64 * 1024 * 1024
    sent = 0
    hung_up = threading.Event()

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Connection", "close")
        self.end_headers()
        line = b"# TYPE vllm:x gauge\n" + b"vllm:x 1\n" * 1000
        try:
            while type(self).sent < self.limit:
                self.wfile.write(line)
                type(self).sent += len(line)
        except OSError:
            type(self).hung_up.set()  # the client stopped reading
        self.close_connection = True


class _TricklingBody:
    """A body that sends a byte every ``pause`` seconds and never ends: each
    socket read returns well within any socket timeout."""

    status = 200
    length = None

    def __init__(self, pause: float) -> None:
        self.pause = pause
        self.taken = 0

    def read1(self, amount: int = -1) -> bytes:
        time.sleep(self.pause)
        self.taken += 1
        return b"x"

    def __enter__(self) -> _TricklingBody:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class _EndlessBody:
    """A response body that never ends, counting what the client takes."""

    status = 200
    length = None

    def __init__(self, give_up_after: int) -> None:
        self.taken = 0
        self.give_up_after = give_up_after

    def read(self, amount: int | None = -1) -> bytes:
        if amount is None or amount < 0:
            # An unbounded read would never return; fail instead of hanging.
            raise AssertionError("the whole body was asked for")
        if self.taken > self.give_up_after:
            raise AssertionError(f"{self.taken} bytes read and still reading")
        self.taken += amount
        return b"x" * amount

    def __enter__(self) -> _EndlessBody:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def log_message(self, _format: str, *_args: object) -> None:
        return None


class _ManySeriesHandler(BaseHTTPRequestHandler):
    """A small response that names more series than the scraper's cap."""

    protocol_version = "HTTP/1.1"
    series = 50

    def do_GET(self) -> None:  # noqa: N802
        body = "# TYPE vllm:x gauge\n" + "".join(
            f'vllm:x{{i="{i}"}} 1\n' for i in range(self.series)
        )
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, _format: str, *_args: object) -> None:
        return None


def _run(
    tmp_path: Path,
    origin: str,
    *,
    raises: type[BaseException] | None = None,
    **changes: Any,
) -> list[dict[str, Any]]:
    """Run a profile against the fake server and return its records plus warnings.

    ``raises`` is the exception the run is expected to end with, for a run
    that is interrupted.
    """
    output = tmp_path / "infer.jsonl"
    values: dict[str, Any] = {
        "endpoint": f"{origin}/v1/chat/completions",
        "model": "fake-model",
        "concurrency": (1,),
        "input_tokens": (8,),
        "output_tokens": (4,),
        "output_path": str(output),
        "stream": False,
        "request_count": 3,
        "warmup_requests": 1,
        "tokenizer": "none",
        "system_sampler": "none",
        "run_id": "run-1",
        "vllm_metrics_url": f"{origin}/metrics",
        "vllm_metrics_interval_seconds": 0.1,
    }
    values.update(changes)
    warnings: list[str] = []
    profiler = InferenceProfiler(ProfileConfig(**values), on_warning=warnings.append)
    if raises is None:
        profiler.run()
    else:
        with pytest.raises(raises):
            profiler.run()
    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records.append({"event_type": "_warnings", "warnings": warnings})
    return records


def _of_type(records: list[dict[str, Any]], event_type: str) -> list[dict[str, Any]]:
    return [record for record in records if record.get("event_type") == event_type]


def _records(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _hung_scrape_config(origin: str, output: Path) -> ProfileConfig:
    """A 5 s closed-loop phase scraped every 0.1 s with a 10 s request timeout."""
    return ProfileConfig(
        endpoint=f"{origin}/v1/chat/completions",
        model="fake-model",
        concurrency=(1,),
        input_tokens=(8,),
        output_tokens=(4,),
        output_path=str(output),
        stream=False,
        request_count=None,
        duration_seconds=5.0,
        warmup_requests=0,
        tokenizer="none",
        system_sampler="none",
        run_id="run-1",
        timeout_seconds=10.0,
        vllm_metrics_url=f"{origin}/metrics",
        vllm_metrics_interval_seconds=0.1,
    )


def _assert_interrupted_artifact(records: list[dict[str, Any]]) -> None:
    """The artifact of a run stopped while an interval scrape hung."""
    scrapes = _of_type(records, "infer.vllm_scrape")
    # The given-up interval scrape leaves no record at all; the end scrape
    # failed on its own short clock, by the socket timeout or the overall
    # deadline, whichever the hung server tripped first.
    assert [s["marker"] for s in scrapes] == [MARKER_PHASE_START, MARKER_PHASE_END]
    assert scrapes[0]["status"] == "ok"
    assert scrapes[1]["status"] == "error"
    assert "timed out" in scrapes[1]["error"] or "deadline" in scrapes[1]["error"]
    assert [r["event_type"] for r in records[-2:]] == [
        "infer.capabilities",
        "infer.session",
    ]
    assert records[-1]["status"] == "interrupted"


class TestProfileScrapes:
    def test_scrapes_bracket_every_phase_and_requests_carry_the_header(
        self, tmp_path: Path
    ) -> None:
        with _fake_vllm() as origin:
            records = _run(tmp_path, origin)
        scrapes = _of_type(records, "infer.vllm_scrape")
        for scrape in scrapes:
            VALIDATOR.validate(scrape)
        case_id = "c1_in8_out4"
        by_phase = {
            phase: [s["marker"] for s in scrapes if s["phase"] == phase]
            for phase in ("warmup", "measured")
        }
        assert by_phase["warmup"][0] == MARKER_PHASE_START
        assert by_phase["warmup"][-1] == MARKER_PHASE_END
        assert by_phase["measured"][0] == MARKER_PHASE_START
        assert by_phase["measured"][-1] == MARKER_PHASE_END
        assert all(s["case_id"] == case_id for s in scrapes)
        assert all(s["status"] == "ok" for s in scrapes)
        assert all(s["observation_scope"] == "engine_aggregate" for s in scrapes)
        assert all(s["interval_ms"] == 100 for s in scrapes)
        # The server was sampled between the stamp and the response's return.
        assert all(s["observed_at_ns"] <= s["completed_at_ns"] for s in scrapes)
        # Scrapes sit on the client's clock, like the phase windows.
        windows = _of_type(records, "infer.phase_window")
        measured = [s for s in scrapes if s["phase"] == "measured"]
        assert measured[0]["observed_at_ns"] <= windows[-1]["started_at_ns"]
        assert measured[-1]["observed_at_ns"] >= windows[-1]["window_ended_at_ns"]
        assert "vllm:kv_cache_usage_perc" in measured[0]["discovery"]["present"]
        assert "vllm:prompt_tokens_total" in measured[0]["scrape"]["values"]
        requests = _of_type(records, "infer.request")
        expected = {f"stormlog-run-1-{r['request_id']}" for r in requests}
        assert {r["x_request_id"] for r in requests} == expected
        assert set(_FakeVllmHandler.seen_request_ids) == expected
        session = _of_type(records, "infer.session")[0]
        assert session["config"]["vllm_metrics"] == {
            "url": f"{origin}/metrics",
            "interval_seconds": 0.1,
            "timeout_seconds": 60.0,
            "authorization": None,
            "max_scrape_bytes": MAX_SCRAPE_BYTES,
            "max_scrape_series": MAX_SCRAPE_SERIES,
        }
        capability = _of_type(records, "infer.capabilities")[0]
        assert capability["component"] == "vllm.metrics"
        assert capability["available"] is True
        assert "queue_depth" in capability["enabled"]
        assert "kv_cache_usage" in capability["collected"]
        assert set(capability["collected"]) <= set(capability["supported"])
        assert capability["metadata"]["per_request_attribution"] == "none"
        assert records[-1]["warnings"] == []

    def test_interval_scrapes_appear_in_a_longer_phase(self, tmp_path: Path) -> None:
        with _fake_vllm() as origin:
            records = _run(
                tmp_path,
                origin,
                request_count=None,
                duration_seconds=0.5,
                warmup_requests=0,
                drain_timeout_seconds=0.2,
            )
        markers = [s["marker"] for s in _of_type(records, "infer.vllm_scrape")]
        assert markers[0] == MARKER_PHASE_START
        assert markers[-1] == MARKER_PHASE_END
        assert markers.count(MARKER_INTERVAL) >= 2

    def test_failed_scrapes_are_recorded_and_the_run_still_completes(
        self, tmp_path: Path
    ) -> None:
        with _fake_vllm(metrics_status=503) as origin:
            records = _run(tmp_path, origin, warmup_requests=0)
        scrapes = _of_type(records, "infer.vllm_scrape")
        assert scrapes and all(s["status"] == "error" for s in scrapes)
        assert all(s["error"] == "HTTP 503" for s in scrapes)
        assert all(s["scrape"] is None for s in scrapes)
        assert all(s["observed_at_ns"] <= s["completed_at_ns"] for s in scrapes)
        for scrape in scrapes:
            VALIDATOR.validate(scrape)
        capability = _of_type(records, "infer.capabilities")[0]
        assert capability["available"] is False
        assert capability["enabled"] == []
        assert capability["metadata"]["failed_scrapes"] == len(scrapes)
        assert len(_of_type(records, "infer.request")) == 3
        warnings = records[-1]["warnings"]
        assert len(warnings) == 1 and "HTTP 503" in warnings[0]

    def test_unparseable_metrics_are_a_recorded_failure(self, tmp_path: Path) -> None:
        with _fake_vllm(metrics_body="<html>login</html>") as origin:
            records = _run(tmp_path, origin, warmup_requests=0)
        scrapes = _of_type(records, "infer.vllm_scrape")
        assert all(s["status"] == "error" for s in scrapes)
        assert all(s["error"].startswith("unparseable response") for s in scrapes)
        assert all(s["http_status"] == 200 for s in scrapes)

    def test_bearer_token_goes_only_to_the_endpoints_origin(
        self, tmp_path: Path
    ) -> None:
        with _fake_vllm() as origin:
            records = _run(tmp_path, origin, api_key="secret", warmup_requests=0)
            assert set(_FakeVllmHandler.seen_metrics_auth) == {"Bearer secret"}
        session = _of_type(records, "infer.session")[0]
        assert session["config"]["vllm_metrics"]["authorization"] == "bearer"
        assert records[-1]["warnings"] == []
        # A metrics page on another port is another origin: no token.
        with _fake_vllm() as origin, _fake_vllm() as other:
            records = _run(
                tmp_path,
                origin,
                api_key="secret",
                warmup_requests=0,
                vllm_metrics_url=f"{other}/metrics",
            )
            assert set(_FakeVllmHandler.seen_metrics_auth) == {None}
        session = _of_type(records, "infer.session")[0]
        assert session["config"]["vllm_metrics"]["authorization"] is None
        assert all(s["status"] == "ok" for s in _of_type(records, "infer.vllm_scrape"))
        warnings = records[-1]["warnings"]
        assert len(warnings) == 1 and "not sent" in warnings[0]

    def test_an_interrupted_run_still_scrapes_and_writes_capabilities(
        self, tmp_path: Path
    ) -> None:
        timeouts: list[float] = []

        def spy(url: str, **kwargs: Any) -> Any:
            timeouts.append(kwargs["timeout_seconds"])
            return fetch_metrics(url, **kwargs)

        with (
            _fake_vllm() as origin,
            mock.patch("stormlog.infer.vllm_scraper.fetch_metrics", spy),
            mock.patch.object(
                InferenceProfiler,
                "_run_phase_requests",
                side_effect=asyncio.CancelledError,
            ),
        ):
            records = _run(
                tmp_path, origin, warmup_requests=0, raises=asyncio.CancelledError
            )
        scrapes = _of_type(records, "infer.vllm_scrape")
        assert [s["marker"] for s in scrapes] == [MARKER_PHASE_START, MARKER_PHASE_END]
        assert all(s["status"] == "ok" for s in scrapes)
        # The end scrape of a cancelled phase runs on the short clock.
        assert timeouts == [60.0, INTERRUPT_SCRAPE_TIMEOUT_SECONDS]
        capabilities = _of_type(records, "infer.capabilities")
        assert [c["component"] for c in capabilities] == ["vllm.metrics"]
        assert capabilities[0]["available"] is True
        # Capabilities land before the session's last word, which says why.
        tail = [r["event_type"] for r in records[-3:-1]]
        assert tail == ["infer.capabilities", "infer.session"]
        assert records[-2]["status"] == "interrupted"

    def test_cancelling_during_a_hung_interval_scrape_unwinds_promptly(
        self, tmp_path: Path
    ) -> None:
        # The first GET of /metrics is answered (the phase-start scrape) and
        # every later one hangs, so the 0.1 s interval scrape is blocked when
        # the run's task is cancelled 0.6 s in. The phase waits 2 s for that
        # scrape, gives it up, and takes the end scrape on its own 2 s clock.
        output = tmp_path / "infer.jsonl"
        with _fake_vllm(metrics_hang_after=1) as origin:
            profiler = InferenceProfiler(_hung_scrape_config(origin, output))

            async def interrupt() -> float:
                run = asyncio.create_task(profiler._run_async())
                await asyncio.sleep(0.6)
                started = time.perf_counter()
                run.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await run
                return time.perf_counter() - started

            try:
                unwound = asyncio.run(interrupt())
            finally:
                profiler.request_executor.shutdown(wait=True)
        # Two bounded waits, well short of the 10 s request timeout the hung
        # fetch would otherwise be waited for.
        assert unwound < 6.0
        _assert_interrupted_artifact(_records(output))

    def test_the_interrupted_end_scrape_has_an_overall_deadline(
        self, tmp_path: Path
    ) -> None:
        # The end scrape's short timeout is a socket inactivity timeout: a
        # response that keeps dribbling bytes inside it would hold the stop
        # open for as long as it liked. With the bound scaled to 0.3 s and
        # 64-byte chunks every 50 ms, the end scrape must be given up at the
        # bound and recorded as such, not read to its end and marked ok.
        output = tmp_path / "infer.jsonl"
        body = "vllm:num_requests_running 0\n" * 64  # 29 chunks, about 1.4 s
        with _fake_vllm(metrics_body=body, metrics_drip_after=1) as origin:
            profiler = InferenceProfiler(_hung_scrape_config(origin, output))

            async def interrupt() -> float:
                run = asyncio.create_task(profiler._run_async())
                await asyncio.sleep(0.6)
                started = time.perf_counter()
                run.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await run
                return time.perf_counter() - started

            try:
                with mock.patch(
                    "stormlog.infer.profile.INTERRUPT_SCRAPE_TIMEOUT_SECONDS", 0.3
                ):
                    unwound = asyncio.run(interrupt())
            finally:
                profiler.request_executor.shutdown(wait=True)
        # Two 0.3 s bounds (the interval scrape in flight, then the end
        # scrape), not the 1.4 s the dribbling response takes.
        assert unwound < 1.2
        scrapes = _of_type(_records(output), "infer.vllm_scrape")
        assert scrapes[-1]["marker"] == MARKER_PHASE_END
        assert scrapes[-1]["status"] == "error"
        assert "deadline" in scrapes[-1]["error"]
        assert scrapes[-1]["completed_at_ns"] >= scrapes[-1]["observed_at_ns"]

    def test_a_real_sigint_during_a_hung_scrape_still_ends_the_artifact(
        self, tmp_path: Path
    ) -> None:
        # Python 3.10's asyncio.run answers Ctrl+C by cancelling every task,
        # helpers included: a bare await of a helper inside a finally would
        # raise there and skip the end scrape, the span drain and the
        # capability records. The signal is a real one, from a timer thread.
        output = tmp_path / "infer.jsonl"
        with _fake_vllm(metrics_hang_after=1) as origin:
            profiler = InferenceProfiler(_hung_scrape_config(origin, output))
            timer = threading.Timer(
                0.6, _send_sigint_to_main, (threading.main_thread().ident,)
            )
            started = time.perf_counter()
            timer.start()
            try:
                with pytest.raises(KeyboardInterrupt):
                    profiler.run()
            finally:
                timer.cancel()
            elapsed = time.perf_counter() - started
        # The end scrape's 2 s, plus the 0.6 s before the signal; nothing
        # waits for the hung fetch, not even interpreter shutdown.
        assert elapsed < 6.0
        _assert_interrupted_artifact(_records(output))

    def test_a_real_sigint_with_trace_metrics_and_spans_ends_the_artifact(
        self, tmp_path: Path
    ) -> None:
        # The three shutdown paths together: #258's trace window must still
        # send /stop_profile and write its record, the hung interval scrape
        # must be given up and the end scrape taken on its deadline, the
        # span drain must be skipped but the receiver stopped, and the
        # capability records and the session's last word must follow.
        output = tmp_path / "infer.jsonl"
        port = _free_port()
        with _fake_vllm(metrics_hang_after=1) as origin:
            config = _hung_scrape_config(origin, output)
            config = replace(
                config,
                vllm_spans_listen=f"127.0.0.1:{port}",
                vllm_spans_drain_seconds=6.0,
                trace=TraceCaptureConfig(
                    control_url=origin,
                    control_timeout_seconds=5.0,
                    flush_timeout_seconds=1.0,
                    missing_grace_seconds=0.2,
                    settle_seconds=0.1,
                ),
            )
            profiler = InferenceProfiler(config)
            timer = threading.Timer(
                0.8, _send_sigint_to_main, (threading.main_thread().ident,)
            )
            started = time.perf_counter()
            timer.start()
            try:
                with pytest.raises(KeyboardInterrupt):
                    profiler.run()
            finally:
                timer.cancel()
            elapsed = time.perf_counter() - started
            assert _FakeVllmHandler.profile_calls == ["/start_profile", "/stop_profile"]
            assert profiler.span_receiver is not None and profiler.span_receiver.stopped
        assert elapsed < 8.0
        records = _records(output)
        kinds = [r["event_type"] for r in records]
        scrapes = _of_type(records, "infer.vllm_scrape")
        assert [s["marker"] for s in scrapes] == [MARKER_PHASE_START, MARKER_PHASE_END]
        assert scrapes[1]["status"] == "error"
        window = _of_type(records, "infer.trace_window")
        assert len(window) == 1
        assert (window[0]["start_status"], window[0]["stop_status"]) == (200, 200)
        assert window[0]["stop_reason"] is not None
        components = [c["component"] for c in _of_type(records, "infer.capabilities")]
        assert {"vllm.metrics", "vllm.spans"} <= set(components)
        # The end scrape lands inside the window, then the window's record,
        # then what the engine exposed, then why the run stopped.
        last_scrape = max(i for i, k in enumerate(kinds) if k == "infer.vllm_scrape")
        assert last_scrape < kinds.index("infer.trace_window")
        assert kinds.index("infer.trace_window") < kinds.index("infer.capabilities")
        assert kinds[-1] == "infer.session" and records[-1]["status"] == "interrupted"

    def test_without_the_flag_nothing_is_scraped_or_sent_differently(
        self, tmp_path: Path
    ) -> None:
        with _fake_vllm() as origin:
            records = _run(tmp_path, origin, vllm_metrics_url=None)
        assert _of_type(records, "infer.vllm_scrape") == []
        assert _of_type(records, "infer.capabilities") == []
        assert _of_type(records, "infer.session")[0]["config"]["vllm_metrics"] is None
        # The header is sent whether or not metrics are scraped.
        assert all(h is not None for h in _FakeVllmHandler.seen_request_ids)


class TestScraperUnits:
    def test_fetch_reports_connection_failures_as_results(self) -> None:
        result = fetch_metrics(
            f"http://127.0.0.1:{_free_port()}/metrics", timeout_seconds=0.5
        )
        assert result.text is None
        assert result.http_status is None
        assert result.error is not None
        assert result.duration_ms >= 0

    def test_a_redirect_is_refused_so_the_token_stays_on_its_origin(self) -> None:
        # urllib follows a redirect and forwards Authorization to wherever it
        # points, so a /metrics on the endpoint's origin that redirects would
        # hand the endpoint's token to another origin. A scrape is of one
        # URL: the redirect is recorded, named, and not followed.
        _RecordingHandler.seen = []
        with (
            _serving(_RecordingHandler) as other,
            _serving(_RedirectingHandler) as origin,
        ):
            _RedirectingHandler.target = other
            result = fetch_metrics(
                f"{origin}/metrics", timeout_seconds=5, api_key="secret"
            )
        assert _RecordingHandler.seen == []
        assert result.text is None
        assert result.http_status == 302
        assert result.error is not None
        assert "redirect" in result.error and f"{other}/metrics" in result.error

    def test_a_truncated_metrics_response_is_a_failed_scrape(self) -> None:
        # The body ends 972 bytes early, so the read raises
        # http.client.IncompleteRead, which is neither a URLError nor an
        # OSError. Optional telemetry must record that, not end the run.
        with _serving(_TruncatingHandler) as origin:
            result = fetch_metrics(f"{origin}/metrics", timeout_seconds=5)
        assert result.text is None
        assert result.http_status == 200
        assert result.error is not None and "IncompleteRead" in result.error
        assert "972 more expected" in result.error

    def test_an_answer_that_is_not_http_is_a_failed_scrape(self) -> None:
        # http.client raises BadStatusLine from urllib's open, and urllib
        # passes it on: neither a URLError nor an OSError. It ended the run.
        with _answering(b"GARBAGE\r\n\r\n") as origin:
            result = fetch_metrics(f"{origin}/metrics", timeout_seconds=5)
        assert result.text is None
        assert result.http_status is None
        assert result.error == "BadStatusLine: GARBAGE"

    def test_a_header_line_past_http_client_s_limit_is_a_failed_scrape(
        self,
    ) -> None:
        answer = b"HTTP/1.1 200 OK\r\nX-Long: " + b"a" * 70_000 + b"\r\n\r\n"
        with _answering(answer) as origin:
            result = fetch_metrics(f"{origin}/metrics", timeout_seconds=5)
        assert result.text is None
        assert result.http_status is None
        assert result.error is not None and result.error.startswith("LineTooLong:")

    def test_a_failed_scrape_quotes_little_of_a_bad_status_line(self) -> None:
        # The error is BadStatusLine's message, which is the whole line the
        # server sent: up to 64 KiB in every record of a failed scrape.
        with _answering(b"x" * 60_000 + b"\r\n\r\n") as origin:
            result = fetch_metrics(f"{origin}/metrics", timeout_seconds=5)
        assert result.error is not None
        assert result.error.startswith("BadStatusLine: xxx")
        assert len(result.error) <= len("BadStatusLine: ") + 200 + len("...")

    def test_a_refused_redirect_quotes_little_of_its_location(self) -> None:
        location = b"http://127.0.0.1:1/" + b"a" * 60_000
        answer = (
            b"HTTP/1.1 301 Moved Permanently\r\nLocation: "
            + location
            + b"\r\nContent-Length: 0\r\n\r\n"
        )
        with _answering(answer) as origin:
            result = fetch_metrics(f"{origin}/metrics", timeout_seconds=5)
        assert result.http_status == 301
        assert result.error is not None
        assert result.error.startswith("HTTP 301: redirect to http://127.0.0.1:1/aaa")
        assert result.error.endswith("... not followed")
        assert len(result.error) < 300

    @pytest.mark.parametrize(
        "location", [b"http://127.0.0.1:99999/x", b"http://127.0.0.1:eighty/x"]
    )
    def test_a_redirect_to_a_port_urllib_cannot_read_is_a_failed_scrape(
        self, location: bytes
    ) -> None:
        # urllib's redirect handler parses the Location without reading its
        # port, so the 302 reached the HTTPError handler, which redacted the
        # Location: .port raised there, and what a handler raises is not
        # caught by its siblings, so the ValueError left fetch_metrics and
        # ended the profile run.
        answer = (
            b"HTTP/1.1 302 Found\r\nLocation: " + location + b"\r\n"
            b"Content-Length: 0\r\n\r\n"
        )
        with _answering(answer) as origin:
            result = fetch_metrics(f"{origin}/metrics", timeout_seconds=5)
        assert result.text is None
        assert result.http_status == 302
        assert result.error == f"HTTP 302: redirect to {UNPARSABLE_URL} not followed"

    def test_a_redirect_to_an_unclosed_bracket_is_a_failed_scrape(self) -> None:
        # urllib's redirect handler parses this Location itself and raises
        # before any 3xx is answered; that ValueError was already a result.
        answer = (
            b"HTTP/1.1 302 Found\r\nLocation: http://[::1:80/x\r\n"
            b"Content-Length: 0\r\n\r\n"
        )
        with _answering(answer) as origin:
            result = fetch_metrics(f"{origin}/metrics", timeout_seconds=5)
        assert result.text is None
        assert result.error is not None and result.error.startswith("ValueError:")

    def test_a_trickling_response_ends_the_fetch_at_its_timeout(self) -> None:
        # The timeout bounded each socket read only: a body arriving a byte
        # every 20 ms was read for as long as it kept coming, so a scrape the
        # watcher had given up on held its thread, and every later scrape.
        body = _TricklingBody(pause=0.02)
        started = time.perf_counter()
        with mock.patch.object(vllm_scraper._OPENER, "open", return_value=body):
            result = fetch_metrics("http://server/metrics", timeout_seconds=0.3)
        took = time.perf_counter() - started
        assert 0.3 <= took < 2.0
        assert result.text is None
        assert result.http_status == 200
        assert result.error is not None
        assert result.error.startswith("deadline: the body was still arriving")
        assert 0 < body.taken < 100

    @pytest.mark.parametrize("part", sorted(_TRICKLES))
    def test_a_response_trickling_in_ends_at_the_fetchs_timeout(
        self, part: str
    ) -> None:
        # http.client reads the status line, the headers and every chunk-size
        # line with readline, which only the per-read timeout bounded: one
        # trickling a byte every 20 ms held the fetch for as long as it went on.
        with _trickling(part) as (origin, _):
            before = set(threading.enumerate())
            started = time.perf_counter()
            result = fetch_metrics(f"{origin}/metrics", timeout_seconds=0.5)
            took = time.perf_counter() - started
            # The deadline costs the scrape no thread of its own.
            assert set(threading.enumerate()) <= before
        assert took < 0.5 + 0.5, f"{part}: the fetch took {took:.2f} s"
        assert result.text is None
        assert result.error is not None and result.error.startswith(
            "deadline"
        ), result.error

    @pytest.mark.parametrize("part", ["status line", "chunk-size line"])
    def test_a_tls_response_trickling_in_ends_at_the_fetchs_timeout(
        self,
        part: str,
        tls_files: tuple[Path, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The opener trusts the throwaway certificate; nothing else about the
        # https fetch changes. It is rebuilt rather than given SSL_CERT_FILE:
        # since Python 3.12 urllib's https handler loads the trusted
        # certificates when the opener is built, at import.
        trusting = ssl.create_default_context(cafile=str(tls_files[0]))
        opener = urllib.request.build_opener(
            vllm_scraper._NoRedirect(),
            vllm_scraper._DeadlineHTTPHandler(),
            vllm_scraper._DeadlineHTTPSHandler(context=trusting),
        )
        monkeypatch.setattr(vllm_scraper, "_OPENER", opener)
        with _trickling(part, tls=tls_files) as (origin, _):
            started = time.perf_counter()
            result = fetch_metrics(f"{origin}/metrics", timeout_seconds=0.5)
            took = time.perf_counter() - started
        assert took < 0.5 + 0.5, f"{part}: the fetch took {took:.2f} s"
        assert result.text is None
        assert result.error is not None and result.error.startswith(
            "deadline"
        ), result.error

    def test_a_response_over_the_byte_cap_is_read_no_further(self) -> None:
        body = _EndlessBody(give_up_after=10 * 64 * 1024)
        with mock.patch.object(vllm_scraper._OPENER, "open", return_value=body):
            result = fetch_metrics(
                "http://server/metrics", timeout_seconds=5, max_bytes=64 * 1024
            )
        assert body.taken == 64 * 1024 + 1
        assert result.text is None
        assert result.http_status == 200
        assert result.error == "oversized: the response is over 65536 bytes"

    def test_an_endless_response_ends_the_scrape_and_the_connection(self) -> None:
        _EndlessHandler.sent = 0
        _EndlessHandler.hung_up.clear()
        outcome: list[Any] = []
        with _serving(_EndlessHandler) as origin:
            fetching = threading.Thread(
                target=lambda: outcome.append(
                    fetch_metrics(
                        f"{origin}/metrics", timeout_seconds=5, max_bytes=64 * 1024
                    )
                ),
                daemon=True,
            )
            fetching.start()
            fetching.join(timeout=30)
            assert not fetching.is_alive(), "the scrape kept reading"
            assert _EndlessHandler.hung_up.wait(5), "the server reached its end"
        (result,) = outcome
        assert result.error == "oversized: the response is over 65536 bytes"
        # What the socket buffers took, far below what an unbounded read takes.
        assert _EndlessHandler.sent < _EndlessHandler.limit // 4

    def test_a_response_over_the_series_cap_is_a_failed_scrape(self) -> None:
        with _serving(_ManySeriesHandler) as origin:
            scraper = VllmMetricsScraper(
                url=f"{origin}/metrics",
                interval_seconds=1.0,
                timeout_seconds=5,
                session_id="s",
                run_id="r",
                clock_domain="host/boot/unix_epoch_ns",
                max_scrape_series=49,
            )
            capped = scraper.scrape(marker=MARKER_PHASE_START)
            scraper.max_scrape_series = 50
            within = scraper.scrape(marker=MARKER_PHASE_END)
        assert capped.status == "error"
        assert capped.error == "oversized: over the 49-series cap"
        assert within.status == "ok"
        assert (scraper.ok_scrapes, scraper.failed_scrapes) == (1, 1)
        VALIDATOR.validate(capped.to_record())
        assert scraper.config_record()["max_scrape_series"] == 50

    def test_scraper_warns_once_and_counts(self) -> None:
        warnings: list[str] = []
        scraper = VllmMetricsScraper(
            url=f"http://127.0.0.1:{_free_port()}/metrics",
            interval_seconds=1.0,
            timeout_seconds=0.5,
            session_id="s",
            run_id="r",
            clock_domain="host/boot/unix_epoch_ns",
            on_warning=warnings.append,
        )
        first = scraper.scrape(marker=MARKER_PHASE_START)
        second = scraper.scrape(marker=MARKER_PHASE_END)
        assert first.status == second.status == "error"
        assert (scraper.ok_scrapes, scraper.failed_scrapes) == (0, 2)
        assert len(warnings) == 1
        VALIDATOR.validate(first.to_record())

    def test_a_scrape_is_timed_on_the_monotonic_clock(self) -> None:
        refused = (FetchResult(None, None, "refused", 1.0), None)
        scraper = VllmMetricsScraper(
            url="http://127.0.0.1:1/metrics",
            interval_seconds=1.0,
            timeout_seconds=0.5,
            session_id="s",
            run_id="r",
            clock_domain="host/boot/unix_epoch_ns",
        )
        for scrape in (
            lambda: scraper.scrape(marker=MARKER_PHASE_START),
            lambda: asyncio.run(scraper.scrape_async(marker=MARKER_PHASE_START)),
        ):
            # An NTP step back of 1 s during the fetch, which took 3 ms.
            walls = iter([2_000_000_000_000_000_000, 1_999_999_999_000_000_000])
            monos = iter([5_000_000, 8_000_000])
            with (
                mock.patch.multiple(
                    "stormlog.infer.vllm_scraper.time",
                    time_ns=lambda: next(walls),
                    monotonic_ns=lambda: next(monos),
                ),
                mock.patch(
                    "stormlog.infer.vllm_scraper._fetch_and_parse",
                    return_value=refused,
                ),
            ):
                record = scrape()
            assert record.observed_at_ns == 2_000_000_000_000_000_000
            assert record.completed_at_ns == 2_000_000_000_003_000_000

    def test_metrics_api_key_stays_on_the_endpoints_origin(self) -> None:
        endpoint = "http://host:8000/v1/chat/completions"
        warnings: list[str] = []
        same = "http://host:8000/metrics"
        assert metrics_api_key(endpoint, same, "k", warnings.append) == "k"
        assert (
            metrics_api_key(endpoint, "HTTP://HOST:8000/m", "k", warnings.append) == "k"
        )
        assert metrics_api_key(endpoint, "http://other:8000/m", None) is None
        # A default port written out, or left out, is the same origin.
        for same_origin in (
            ("https://host/v1", "https://host:443/metrics"),
            ("https://host:443/v1", "https://host/metrics"),
            ("http://host/v1", "http://host:80/metrics"),
            ("http://host:80/v1", "HTTP://Host/metrics"),
        ):
            assert metrics_api_key(*same_origin, "k", warnings.append) == "k"
        assert warnings == []
        for other in (
            "http://host:9000/metrics",
            "https://host:8000/metrics",
            "http://other:8000/metrics",
        ):
            assert metrics_api_key(endpoint, other, "k", warnings.append) is None
        # Scheme and port each count: http on 80 is not https on 443.
        assert metrics_api_key("https://host/v1", "http://host/metrics", "k") is None
        assert metrics_api_key("https://host/v1", "https://host:80/m", "k") is None
        assert len(warnings) == 3 and all("not sent" in w for w in warnings)

    def test_resolve_metrics_url(self) -> None:
        endpoint = "http://host:8000/v1/chat/completions"
        assert resolve_metrics_url(endpoint, None) is None
        assert resolve_metrics_url(endpoint, "auto") == "http://host:8000/metrics"
        assert resolve_metrics_url(endpoint, "http://other/m") == "http://other/m"
        with pytest.raises(ValueError):
            resolve_metrics_url("not a url", "auto")


class TestCli:
    def test_flag_without_url_derives_the_metrics_url(self) -> None:
        args = build_parser().parse_args(
            [
                "profile",
                "--base-url",
                "http://h:8000/v1",
                "--model",
                "m",
                "--output",
                "out.jsonl",
                "--vllm-metrics",
            ]
        )
        assert args.vllm_metrics == "auto"
        assert args.vllm_metrics_interval is None
        args = build_parser().parse_args(
            [
                "profile",
                "--base-url",
                "http://h:8000/v1",
                "--model",
                "m",
                "--vllm-metrics",
                "http://h:9000/metrics",
                "--vllm-metrics-interval",
                "0.5",
                "--output",
                "out.jsonl",
            ]
        )
        assert args.vllm_metrics == "http://h:9000/metrics"
        assert args.vllm_metrics_interval == 0.5

    @pytest.mark.parametrize(
        "extra",
        [
            ["--vllm-metrics", "ftp://h/metrics"],
            ["--vllm-metrics", "--vllm-metrics-interval", "0.01"],
            ["--vllm-metrics", "--vllm-metrics-interval", "nan"],
            ["--vllm-metrics-interval", "2"],
        ],
    )
    def test_bad_flags_are_usage_errors(self, extra: list[str], tmp_path: Path) -> None:
        argv = [
            "profile",
            "--base-url",
            "http://127.0.0.1:1/v1",
            "--model",
            "m",
            "--output",
            str(tmp_path / "out.jsonl"),
            "--tokenizer",
            "none",
            *extra,
        ]
        with mock.patch("sys.stderr"):
            assert infer_main(argv) == int(ExitCode.USAGE)
        assert not (tmp_path / "out.jsonl").exists()
