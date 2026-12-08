import asyncio
import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
import urllib.error
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from stormlog.exit_codes import ExitCode
from stormlog.infer.analysis import analyze_inference_events
from stormlog.infer.cli import main as infer_main
from stormlog.infer.config import ProfileConfig
from stormlog.infer.correlation_codec import expand_inference_records
from stormlog.infer.correlation_events import (
    ArtifactIdentityEvent,
    load_inference_artifact,
)
from stormlog.infer.host_clock import wall_clock_domain
from stormlog.infer.openai_client import (
    ChatCompletionResult,
    ConnectError,
    EndpointHTTPError,
    OpenAIChatCompletionsClient,
)
from stormlog.infer.profile import InferenceProfiler, classify_failure
from stormlog.infer.samplers import NvidiaSmiSampler


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "fake-model"}]}).encode("utf-8")
            self._send_json(body)
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if "always-fail" in str(payload.get("model")):
            body = json.dumps({"error": {"message": "forced failure"}}).encode("utf-8")
            self._send_json(body, status=500)
            return
        if "rate-limited" in str(payload.get("model")):
            body = json.dumps({"error": {"message": "slow down"}}).encode("utf-8")
            self._send_json(body, status=429)
            return
        if "slow" in str(payload.get("model")):
            time.sleep(0.3)
        if "no-usage" in str(payload.get("model")):
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "hello fallback",
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            ).encode("utf-8")
            self._send_json(body)
            return
        if payload.get("stream"):
            self._send_stream(
                include_usage=payload.get("stream_options") == {"include_usage": True}
            )
            return
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "hello world"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                    "total_tokens": 7,
                },
            }
        ).encode("utf-8")
        self._send_json(body)

    def log_message(self, _format: str, *_args: object) -> None:
        return None

    def _send_json(self, body: bytes, *, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self, *, include_usage: bool) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        final_chunk: dict[str, Any] = {
            "choices": [
                {
                    "delta": {"content": " world"},
                    "finish_reason": "stop",
                }
            ],
        }
        if include_usage:
            final_chunk["usage"] = {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7,
            }
        chunks = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "hello"}}]},
            final_chunk,
        ]
        for chunk in chunks:
            time.sleep(0.01)
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _TestHTTPServer(ThreadingHTTPServer):
    request_queue_size = 64


@contextlib.contextmanager
def _fake_server() -> Iterator[str]:
    server = _TestHTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


class InferenceProfileTests(unittest.TestCase):
    def test_stream_parser_preserves_content_timing_and_done_boundary(self) -> None:
        client = OpenAIChatCompletionsClient(
            endpoint="http://localhost/v1/chat/completions",
            model="test",
            timeout_seconds=1,
        )
        response = iter(
            [
                b": heartbeat\n",
                b"\n",
                b'data: {"choices": [{"delta": {"role": "assistant"}}]}\n',
                b'data: {"choices": [{"delta": {"content": "hello"}}]}\n',
                b'data: {"choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}], "usage": {"total_tokens": 7}}\n',
                b"data: [DONE]\n",
                b"data: invalid trailing record\n",
            ]
        )
        with (
            mock.patch(
                "stormlog.infer.openai_client.time.perf_counter",
                side_effect=[1.0, 2.0, 3.0, 4.0],
            ),
            mock.patch("stormlog.infer.openai_client.time.time_ns", return_value=500),
        ):
            result = client._read_streaming_response(
                response=response, started_at_ns=100, started_perf=0.0
            )
        self.assertEqual(
            result,
            ChatCompletionResult(
                text="hello world",
                started_at_ns=100,
                ended_at_ns=500,
                e2e_latency_ms=4000.0,
                ttft_ms=2000.0,
                first_chunk_latency_ms=1000.0,
                chunk_interarrival_ms=[1000.0],
                usage={"total_tokens": 7},
                finish_reason="stop",
            ),
        )
        self.assertEqual(next(response), b"data: invalid trailing record\n")

    def test_profile_streaming_endpoint_writes_request_events(self) -> None:
        with _fake_server() as endpoint:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "infer.jsonl"
                with contextlib.redirect_stdout(io.StringIO()):
                    exit_code = infer_main(
                        [
                            "profile",
                            "--endpoint",
                            str(endpoint),
                            "--model",
                            "fake-model",
                            "--concurrency",
                            "2",
                            "--input-tokens",
                            "8",
                            "--output-tokens",
                            "4",
                            "--requests",
                            "2",
                            "--warmup-requests",
                            "1",
                            "--system-sampler",
                            "none",
                            "--tokenizer",
                            "none",
                            "--output",
                            str(output),
                        ]
                    )

                self.assertEqual(exit_code, 0)
                records = [
                    json.loads(line)
                    for line in output.read_text(encoding="utf-8").splitlines()
                ]
                self.assertTrue(
                    any(r.get("event_type") == "infer.context" for r in records)
                )
                records = expand_inference_records(records)
                measured = [
                    record
                    for record in records
                    if record.get("event_type") == "infer.request"
                    and record.get("phase") == "measured"
                ]
                warmup = [
                    record
                    for record in records
                    if record.get("event_type") == "infer.request"
                    and record.get("phase") == "warmup"
                ]
                self.assertEqual(len(measured), 2)
                self.assertEqual(len(warmup), 1)
                artifact_identity = [
                    record
                    for record in records
                    if record.get("event_type") == "infer.artifact"
                ]
                session_id = measured[0]["session_id"]
                self.assertEqual(len(artifact_identity), 1)
                self.assertEqual(artifact_identity[0]["schema_version"], 2)
                self.assertIn("boot_id", artifact_identity[0]["metadata"])
                context = artifact_identity[0]["context"]
                self.assertEqual(
                    context["clock_domain"],
                    wall_clock_domain(
                        context["host"], artifact_identity[0]["metadata"]["boot_id"]
                    ),
                )
                self.assertEqual(
                    artifact_identity[0]["context"]["session_id"], session_id
                )
                self.assertTrue(artifact_identity[0]["context"]["run_id"])
                self.assertTrue(
                    any(
                        isinstance(record, ArtifactIdentityEvent)
                        and record.context.session_id == session_id
                        for record in load_inference_artifact(output)
                    )
                )
                first = measured[0]
                self.assertEqual(first["status"], "ok")
                self.assertEqual(first["timestamp_ns"], first["started_at_ns"])
                self.assertGreater(first["ttft_ms"], 0)
                self.assertGreater(first["e2e_latency_ms"], first["ttft_ms"])
                self.assertEqual(first["output_tokens"], 2)
                self.assertEqual(first["output_token_source"], "server_usage")
                self.assertTrue(first["output_token_exact"])
                self.assertTrue(
                    any(
                        record.get("event_type") == "infer.summary"
                        for record in records
                    )
                )
                self.assertTrue(
                    any(
                        record.get("event_type") == "infer.session"
                        and record.get("status") == "completed"
                        for record in records
                    )
                )

    def test_profile_records_phase_starts_sends_and_first_content(self) -> None:
        progress = ("infer.phase_start", "infer.dispatch", "infer.first_content")
        with _fake_server() as endpoint:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "infer.jsonl"
                with contextlib.redirect_stdout(io.StringIO()):
                    exit_code = infer_main(
                        [
                            "profile",
                            "--endpoint",
                            str(endpoint),
                            "--model",
                            "fake-model",
                            "--concurrency",
                            "2",
                            "--input-tokens",
                            "8",
                            "--output-tokens",
                            "4",
                            "--requests",
                            "2",
                            "--warmup-requests",
                            "1",
                            "--system-sampler",
                            "none",
                            "--tokenizer",
                            "none",
                            "--output",
                            str(output),
                        ]
                    )
                self.assertEqual(exit_code, 0)
                lines = output.read_text(encoding="utf-8").splitlines()
                records = [json.loads(line) for line in lines]
                kinds = [record["event_type"] for record in records]

                starts = [i for i, kind in enumerate(kinds) if kind == progress[0]]
                windows = [
                    i for i, kind in enumerate(kinds) if kind.endswith("_window")
                ]
                self.assertEqual(
                    [records[i]["phase"] for i in starts], ["warmup", "measured"]
                )
                self.assertEqual(
                    [records[i]["arrival_mode"] for i in starts], ["closed", "closed"]
                )
                # Each phase begins after the one before it has been measured.
                self.assertLess(starts[0], windows[0])
                self.assertLess(windows[0], starts[1])
                ended = {
                    record["request_id"]: (i, record)
                    for i, record in enumerate(records)
                    if record["event_type"] == "infer.request"
                }
                self.assertEqual(len(ended), 3)
                for request_id, (end, request) in ended.items():
                    [(sent, dispatch)] = self._progress(
                        records, progress[1], request_id
                    )
                    [(first, content)] = self._progress(
                        records, progress[2], request_id
                    )
                    self.assertLess(starts[0], sent)
                    self.assertLess(sent, first)
                    self.assertLess(first, end)
                    self.assertEqual(
                        dispatch["started_at_ns"], request["started_at_ns"]
                    )
                    self.assertEqual(
                        dispatch["intended_at_ns"], request["intended_at_ns"]
                    )
                    self.assertEqual(dispatch["x_request_id"], request["x_request_id"])
                    self.assertEqual(
                        (dispatch["case_id"], dispatch["phase"]),
                        (request["case_id"], request["phase"]),
                    )
                    ttft_ns = content["first_content_at_ns"] - request["started_at_ns"]
                    self.assertLessEqual(abs(ttft_ns - request["ttft_ms"] * 1e6), 1)

                # The analysis reads none of them.
                bare = Path(directory) / "bare.jsonl"
                bare.write_text(
                    "".join(
                        line + "\n"
                        for line, kind in zip(lines, kinds)
                        if kind not in progress
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(
                    analyze_inference_events(output), analyze_inference_events(bare)
                )

    @staticmethod
    def _progress(
        records: list[dict[str, Any]], kind: str, request_id: str
    ) -> list[tuple[int, dict[str, Any]]]:
        return [
            (i, record)
            for i, record in enumerate(records)
            if record["event_type"] == kind and record.get("request_id") == request_id
        ]

    def test_stream_usage_can_be_disabled_for_compatibility(self) -> None:
        with _fake_server() as endpoint:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "infer.jsonl"
                with contextlib.redirect_stdout(io.StringIO()):
                    exit_code = infer_main(
                        [
                            "profile",
                            "--endpoint",
                            str(endpoint),
                            "--model",
                            "fake-model",
                            "--input-tokens",
                            "8",
                            "--output-tokens",
                            "4",
                            "--requests",
                            "1",
                            "--no-stream-usage",
                            "--system-sampler",
                            "none",
                            "--tokenizer",
                            "none",
                            "--output",
                            str(output),
                        ]
                    )

                self.assertEqual(exit_code, 0)
                request = next(
                    record
                    for record in (
                        json.loads(line)
                        for line in output.read_text(encoding="utf-8").splitlines()
                    )
                    if record.get("event_type") == "infer.request"
                    and record.get("phase") == "measured"
                )
                self.assertEqual(request["output_token_source"], "estimated")

    def test_analyze_reports_latency_and_throughput(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "infer.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "schema_version": 1,
                                "event_type": "infer.request",
                                "session_id": "s1",
                                "request_id": "r1",
                                "case_id": "c1_in8_out4",
                                "phase": "measured",
                                "started_at_ns": 1_000_000_000,
                                "ended_at_ns": 2_000_000_000,
                                "status": "ok",
                                "e2e_latency_ms": 1000.0,
                                "ttft_ms": 100.0,
                                "first_chunk_latency_ms": 80.0,
                                "output_tokens": 4,
                                "total_tokens": 12,
                                "output_token_source": "server_usage",
                            }
                        ),
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            report = analyze_inference_events(path)

            self.assertEqual(report["summary"]["total_requests"], 1)
            case = report["cases"]["c1_in8_out4"]
            self.assertEqual(case["latency_ms"]["e2e_p50"], 1000.0)
            self.assertEqual(case["throughput"]["output_tokens_per_second"], 4.0)

    def test_analyze_filters_system_samples_to_case_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "infer.jsonl"
            records = [
                {
                    "schema_version": 1,
                    "event_type": "infer.system_sample",
                    "session_id": "s1",
                    "timestamp_ns": 500_000_000,
                    "device_used_bytes": 700,
                },
                {
                    "schema_version": 1,
                    "event_type": "infer.request",
                    "session_id": "s1",
                    "request_id": "low",
                    "case_id": "c1_in8_out4",
                    "phase": "measured",
                    "started_at_ns": 1_000_000_000,
                    "ended_at_ns": 2_000_000_000,
                    "status": "ok",
                    "e2e_latency_ms": 1000.0,
                    "output_tokens": 4,
                    "total_tokens": 12,
                    "output_token_source": "server_usage",
                },
                {
                    "schema_version": 1,
                    "event_type": "infer.system_sample",
                    "session_id": "s1",
                    "timestamp_ns": 1_500_000_000,
                    "device_used_bytes": 100,
                },
                {
                    "schema_version": 1,
                    "event_type": "infer.request",
                    "session_id": "s1",
                    "request_id": "high",
                    "case_id": "c2_in8_out4",
                    "phase": "measured",
                    "started_at_ns": 4_000_000_000,
                    "ended_at_ns": 5_000_000_000,
                    "status": "ok",
                    "e2e_latency_ms": 1000.0,
                    "output_tokens": 4,
                    "total_tokens": 12,
                    "output_token_source": "server_usage",
                },
                {
                    "schema_version": 1,
                    "event_type": "infer.system_sample",
                    "session_id": "s1",
                    "timestamp_ns": 4_500_000_000,
                    "device_used_bytes": 900,
                },
            ]
            path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )

            report = analyze_inference_events(path)

            self.assertEqual(
                report["cases"]["c1_in8_out4"]["memory"]["peak_device_used_bytes"],
                100,
            )
            self.assertEqual(
                report["cases"]["c2_in8_out4"]["memory"]["peak_device_used_bytes"],
                900,
            )

    def test_analyze_reports_process_rss_and_ignores_incomplete_time_bounds(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "infer.jsonl"
            records = [
                {
                    "schema_version": 1,
                    "event_type": "infer.request",
                    "session_id": "s1",
                    "request_id": "valid",
                    "case_id": "c1_in8_out4",
                    "phase": "measured",
                    "started_at_ns": 1_000_000_000,
                    "ended_at_ns": 2_000_000_000,
                    "status": "ok",
                    "e2e_latency_ms": 1000.0,
                    "output_tokens": 4,
                    "total_tokens": 12,
                    "output_token_source": "server_usage",
                },
                {
                    "schema_version": 1,
                    "event_type": "infer.request",
                    "session_id": "s1",
                    "request_id": "missing-start",
                    "case_id": "c1_in8_out4",
                    "phase": "measured",
                    "ended_at_ns": 10_000_000_000,
                    "status": "ok",
                    "e2e_latency_ms": 1000.0,
                    "output_tokens": 4,
                    "total_tokens": 12,
                    "output_token_source": "server_usage",
                },
                {
                    "schema_version": 1,
                    "event_type": "infer.system_sample",
                    "session_id": "s1",
                    "timestamp_ns": 1_200_000_000,
                    "process_rss_bytes": 200,
                },
                {
                    "schema_version": 1,
                    "event_type": "infer.system_sample",
                    "session_id": "s1",
                    "timestamp_ns": 1_500_000_000,
                    "process_rss_bytes": 500,
                },
                {
                    "schema_version": 1,
                    "event_type": "infer.system_sample",
                    "session_id": "s1",
                    "timestamp_ns": 5_000_000_000,
                    "process_rss_bytes": 900,
                },
            ]
            path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )

            report = analyze_inference_events(path)

            case = report["cases"]["c1_in8_out4"]
            # No phase window: the span of the requests with both bounds.
            self.assertEqual(case["throughput"]["interval_seconds"], 1.0)
            self.assertEqual(case["throughput"]["interval_kind"], "request_span")
            self.assertIsNone(case["memory"]["peak_device_used_bytes"])
            self.assertEqual(case["memory"]["peak_process_rss_bytes"], 500)

    def test_profile_non_streaming_without_usage_records_estimated_tokens(
        self,
    ) -> None:
        with _fake_server() as endpoint:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "infer.jsonl"
                with contextlib.redirect_stdout(io.StringIO()):
                    exit_code = infer_main(
                        [
                            "profile",
                            "--endpoint",
                            str(endpoint),
                            "--model",
                            "no-usage-model",
                            "--input-tokens",
                            "8",
                            "--output-tokens",
                            "4",
                            "--requests",
                            "1",
                            "--no-stream",
                            "--system-sampler",
                            "none",
                            "--tokenizer",
                            "none",
                            "--output",
                            str(output),
                        ]
                    )

                self.assertEqual(exit_code, 0)
                request = next(
                    record
                    for record in (
                        json.loads(line)
                        for line in output.read_text(encoding="utf-8").splitlines()
                    )
                    if record.get("event_type") == "infer.request"
                )
                self.assertIsNone(request["ttft_ms"])
                self.assertEqual(request["output_token_source"], "estimated")
                self.assertFalse(request["output_token_exact"])

    def test_profile_reports_findings_when_all_measured_requests_fail(self) -> None:
        with _fake_server() as endpoint:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "infer.jsonl"
                stderr = io.StringIO()
                with contextlib.redirect_stdout(io.StringIO()):
                    with contextlib.redirect_stderr(stderr):
                        exit_code = infer_main(
                            [
                                "profile",
                                "--endpoint",
                                str(endpoint),
                                "--model",
                                "always-fail-model",
                                "--input-tokens",
                                "8",
                                "--output-tokens",
                                "4",
                                "--requests",
                                "2",
                                "--system-sampler",
                                "none",
                                "--tokenizer",
                                "none",
                                "--output",
                                str(output),
                            ]
                        )

                self.assertEqual(exit_code, ExitCode.FINDINGS)
                self.assertIn(
                    "no measured inference requests succeeded",
                    stderr.getvalue(),
                )
                records = [
                    json.loads(line)
                    for line in output.read_text(encoding="utf-8").splitlines()
                ]
                measured = [
                    record
                    for record in records
                    if record.get("event_type") == "infer.request"
                    and record.get("phase") == "measured"
                ]
                self.assertEqual(len(measured), 2)
                self.assertTrue(all(record["status"] == "error" for record in measured))

    def test_completed_requests_record_their_http_status(self) -> None:
        with _fake_server() as endpoint:
            for stream in (False, True):
                with self.subTest(stream=stream), tempfile.TemporaryDirectory() as d:
                    output = Path(d) / "infer.jsonl"
                    InferenceProfiler(
                        ProfileConfig(
                            endpoint=endpoint,
                            model="fake-model",
                            concurrency=(1,),
                            input_tokens=(8,),
                            output_tokens=(4,),
                            request_count=2,
                            output_path=str(output),
                            stream=stream,
                            system_sampler="none",
                            tokenizer="none",
                        )
                    ).run()
                    statuses = {
                        (r["status"], r["http_status"])
                        for r in _records(output)
                        if r.get("event_type") == "infer.request"
                    }
                    self.assertEqual(statuses, {("ok", 200)})

    def test_failures_are_classified_as_rejected_timeout_or_error(self) -> None:
        cases = {
            "rate-limited-model": ("rejected", 429),
            "slow-model": ("timeout", None),
            "always-fail-model": ("error", 500),
        }
        with _fake_server() as endpoint:
            for model, (status, http_status) in cases.items():
                with self.subTest(model=model), tempfile.TemporaryDirectory() as d:
                    output = Path(d) / "infer.jsonl"
                    InferenceProfiler(
                        ProfileConfig(
                            endpoint=endpoint,
                            model=model,
                            concurrency=(1,),
                            input_tokens=(8,),
                            output_tokens=(4,),
                            request_count=2,
                            output_path=str(output),
                            stream=False,
                            timeout_seconds=0.05,
                            system_sampler="none",
                            tokenizer="none",
                        )
                    ).run()
                    measured = [
                        record
                        for record in _records(output)
                        if record.get("event_type") == "infer.request"
                    ]
                    self.assertEqual(
                        {(r["status"], r["http_status"]) for r in measured},
                        {(status, http_status)},
                    )
                    report = analyze_inference_events(output)
                    self.assertEqual(
                        report["summary"]["failures_by_status"], {status: 2}
                    )

    def test_failure_classification_reads_http_status_and_timeouts(self) -> None:
        self.assertEqual(
            classify_failure(EndpointHTTPError(503, "busy")), ("rejected", 503)
        )
        self.assertEqual(
            classify_failure(EndpointHTTPError(500, "bug")), ("error", 500)
        )
        self.assertEqual(classify_failure(TimeoutError("read")), ("timeout", None))
        # Before the connection completed, the server never saw the request.
        connect_timeout = urllib.error.URLError(ConnectError(TimeoutError("connect")))
        self.assertEqual(classify_failure(connect_timeout), ("unreachable", None))
        refused = urllib.error.URLError(ConnectError(ConnectionRefusedError()))
        self.assertEqual(classify_failure(refused), ("unreachable", None))
        # A send-stage failure may have reached the server.
        reset = urllib.error.URLError(ConnectionResetError())
        self.assertEqual(classify_failure(reset), ("delivery_unknown", None))
        send_timeout = urllib.error.URLError(TimeoutError("send"))
        self.assertEqual(classify_failure(send_timeout), ("delivery_unknown", None))
        self.assertEqual(
            classify_failure(EndpointHTTPError(302, "moved")), ("error", 302)
        )
        self.assertEqual(classify_failure(ValueError("bad")), ("error", None))

    def test_profile_marks_session_incomplete_when_analysis_fails(self) -> None:
        with _fake_server() as endpoint:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "infer.jsonl"
                profiler = InferenceProfiler(
                    ProfileConfig(
                        endpoint=endpoint,
                        model="fake-model",
                        concurrency=(1,),
                        input_tokens=(8,),
                        output_tokens=(4,),
                        request_count=1,
                        output_path=str(output),
                        system_sampler="none",
                        tokenizer="none",
                    )
                )

                with mock.patch(
                    "stormlog.infer.profile.analyze_inference_events",
                    side_effect=ValueError("analysis failed"),
                ):
                    with self.assertRaisesRegex(ValueError, "analysis failed"):
                        profiler.run()

                records = [
                    json.loads(line)
                    for line in output.read_text(encoding="utf-8").splitlines()
                ]
                sessions = [
                    record
                    for record in records
                    if record.get("event_type") == "infer.session"
                ]
                self.assertEqual(sessions[0]["status"], "running")
                self.assertEqual(sessions[-1]["status"], "incomplete")
                self.assertFalse(
                    any(
                        record.get("event_type") == "infer.summary"
                        for record in records
                    )
                )

    def test_requested_concurrency_sets_request_executor_capacity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "infer.jsonl"
            profiler = InferenceProfiler(
                ProfileConfig(
                    endpoint="http://127.0.0.1:1/v1/chat/completions",
                    model="fake-model",
                    concurrency=(34,),
                    input_tokens=(8,),
                    output_tokens=(4,),
                    request_count=34,
                    output_path=str(output),
                    stream=False,
                    system_sampler="none",
                    tokenizer="none",
                )
            )
            client = _BlockingClient(target_active=34)
            profiler.client = client  # type: ignore[assignment]

            profiler.run()

            self.assertEqual(client.max_active, 34)

    def test_analyze_writes_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "infer.jsonl"
            report_path = Path(directory) / "report.json"
            artifact.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "event_type": "infer.request",
                        "session_id": "s1",
                        "request_id": "r1",
                        "case_id": "c1_in8_out4",
                        "phase": "measured",
                        "started_at_ns": 1_000_000_000,
                        "ended_at_ns": 2_000_000_000,
                        "status": "ok",
                        "e2e_latency_ms": 1000.0,
                        "ttft_ms": 100.0,
                        "first_chunk_latency_ms": 80.0,
                        "output_tokens": 4,
                        "total_tokens": 12,
                        "output_token_source": "server_usage",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = infer_main(
                    [
                        "analyze",
                        str(artifact),
                        "--format",
                        "json",
                        "--output",
                        str(report_path),
                    ]
                )

            self.assertEqual(exit_code, 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["total_requests"], 1)

    def test_infer_cli_suppresses_broken_pipe_errors(self) -> None:
        stderr = io.StringIO()
        with mock.patch(
            "stormlog.infer.cli.cmd_analyze",
            side_effect=BrokenPipeError,
        ):
            with contextlib.redirect_stderr(stderr):
                exit_code = infer_main(["analyze", "artifact.jsonl"])

        self.assertEqual(exit_code, 1)
        self.assertEqual(stderr.getvalue(), "")

    def test_openai_client_rejects_non_http_endpoints(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "endpoint must use http:// or https://"
        ):
            OpenAIChatCompletionsClient(
                endpoint="file:///tmp/secret",
                model="fake-model",
                timeout_seconds=1.0,
                api_key="secret",
            )

    def test_nvidia_sampler_returns_none_when_command_raises(self) -> None:
        sampler = NvidiaSmiSampler()
        with mock.patch(
            "stormlog.infer.samplers.subprocess.run",
            side_effect=FileNotFoundError,
        ):
            self.assertIsNone(sampler.sample(session_id="s1"))

    def test_nvidia_sampler_selects_matching_device_id(self) -> None:
        sampler = NvidiaSmiSampler(device_id=1)
        result = SimpleNamespace(
            returncode=0,
            stdout=(
                "3, GPU-3, 40000, 1000, 39000, 7\n" "1, GPU-1, 20000, 3000, 17000, 42\n"
            ),
        )
        with mock.patch(
            "stormlog.infer.samplers.subprocess.run",
            return_value=result,
        ):
            sample = sampler.sample(session_id="s1")

        self.assertIsNotNone(sample)
        assert sample is not None
        self.assertEqual(sample.device_id, 1)
        self.assertEqual(sample.device_name, "GPU-1")
        self.assertEqual(sample.device_used_bytes, 3000 * 1024 * 1024)
        self.assertEqual(sample.gpu_utilization_percent, 42.0)


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class _BlockingClient:
    def __init__(self, *, target_active: int) -> None:
        self.target_active = target_active
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()
        self.release = threading.Event()

    def complete(
        self,
        *,
        prompt: str,
        output_tokens: int,
        stream: bool,
        stream_include_usage: bool,
        request_id: str | None = None,
        headers: dict[str, str] | None = None,
        on_sent: Callable[[int], None] | None = None,
        on_first_content: Callable[[int], None] | None = None,
    ) -> ChatCompletionResult:
        started_at_ns = time.time_ns()
        started_perf = time.perf_counter()
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if self.active >= self.target_active:
                self.release.set()
        self.release.wait(timeout=2)
        with self.lock:
            self.active -= 1
        ended_at_ns = time.time_ns()
        return ChatCompletionResult(
            text="hello world",
            started_at_ns=started_at_ns,
            ended_at_ns=ended_at_ns,
            e2e_latency_ms=(time.perf_counter() - started_perf) * 1000.0,
            ttft_ms=None,
            first_chunk_latency_ms=None,
            usage={
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7,
            },
            finish_reason="stop",
        )


if __name__ == "__main__":
    unittest.main()


def test_slow_samples_keep_the_sampling_rate(tmp_path: Path) -> None:
    # Each sample takes half the interval. Waiting a whole interval after
    # each one sampled at two thirds of the rate; a fixed grid keeps it.
    class SlowSampler:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def sample(self, *, session_id: str) -> Any:
            self.calls.append(time.monotonic())
            time.sleep(0.2)
            return None

    config = ProfileConfig(
        endpoint="http://127.0.0.1:1/v1/chat/completions",
        model="m",
        concurrency=(1,),
        input_tokens=(8,),
        output_tokens=(4,),
        output_path=str(tmp_path / "infer.jsonl"),
        system_sampler="none",
        tokenizer="none",
        sample_interval_seconds=0.4,
    )
    profiler = InferenceProfiler(config)
    sampler = SlowSampler()

    async def run() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(
            profiler._sample_system_loop(
                writer=None,  # type: ignore[arg-type]
                sampler=sampler,  # type: ignore[arg-type]
                stop_event=stop,
            )
        )
        await asyncio.sleep(2.05)
        stop.set()
        await task

    asyncio.run(run())
    # Slots at 0, 0.4, ..., 2.0 s: five or six, never the four of 0.6 s steps.
    assert len(sampler.calls) >= 5


def test_a_failing_sampler_still_stops_the_span_receiver_and_closes_the_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A system sampler that raises does not skip the rest of the shutdown."""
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
        output_path=str(out_path),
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


def test_a_failing_span_task_marks_export_incomplete_and_reports_failed_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure in span draining after workload completion marks the capture failed."""
    observed: dict[str, Any] = {
        "receiver_stopped": False,
        "offer_outcome": None,
        "offer_error_type": None,
        "close_completed": None,
    }

    class _FakeReceiver:
        listen = "127.0.0.1:4318"
        protobuf_available = True

        def config_record(self) -> dict[str, Any]:
            return {"listen": self.listen}

        def start(self) -> None:
            return None

        def stop(self) -> None:
            observed["receiver_stopped"] = True

        def drain(self) -> list[Any]:
            return []

        def capability_record(self) -> dict[str, Any]:
            return {"received": 0}

    class _FakeExport:
        observe = None

        def offer_capture(
            self, *, started_ns: int, outcome: str, error_type: str | None
        ) -> None:
            observed["offer_outcome"] = outcome
            observed["offer_error_type"] = error_type

    out_path = tmp_path / "capture.jsonl"
    config = ProfileConfig(
        endpoint="http://127.0.0.1:8000",
        model="test-model",
        output_path=str(out_path),
        concurrency=(1,),
        input_tokens=(8,),
        output_tokens=(4,),
        request_count=1,
        vllm_spans_listen="127.0.0.1:0",
        vllm_spans_drain_seconds=0.0,
    )
    profiler = InferenceProfiler(config)
    fake_receiver = _FakeReceiver()
    profiler.export = _FakeExport()  # type: ignore[assignment]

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
        lambda completed: observed.__setitem__("close_completed", completed),
    )

    async def _fast_case(**_kwargs: Any) -> None:
        await asyncio.sleep(0.01)

    async def _ok_sample_loop(**_kwargs: Any) -> None:
        return None

    async def _failing_span_loop(**_kwargs: Any) -> None:
        raise OSError("span drain write failed")

    monkeypatch.setattr(profiler, "_run_case", _fast_case)
    monkeypatch.setattr(profiler, "_probe_after", lambda writer: asyncio.sleep(0))
    monkeypatch.setattr(profiler, "_sample_system_loop", _ok_sample_loop)
    monkeypatch.setattr(profiler, "_drain_spans_loop", _failing_span_loop)

    with pytest.raises(OSError, match="span drain write failed"):
        asyncio.run(profiler._capture(out_path))

    assert observed["receiver_stopped"] is True
    assert observed["offer_outcome"] == "failed"
    assert observed["offer_error_type"] == "OSError"
    assert observed["close_completed"] is False


def test_secondary_capability_write_oserror_does_not_mask_primary_sampler_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When disk-full kills sampling, secondary write failures do not hide it."""
    warnings: list[str] = []
    out_path = tmp_path / "capture.jsonl"
    config = ProfileConfig(
        endpoint="http://127.0.0.1:8000",
        model="test-model",
        output_path=str(out_path),
        concurrency=(1,),
        input_tokens=(8,),
        output_tokens=(4,),
        request_count=1,
    )
    profiler = InferenceProfiler(config, on_warning=warnings.append)

    monkeypatch.setattr(profiler, "_start_span_receiver", lambda: None)
    monkeypatch.setattr(profiler, "_start_export", lambda: None)
    monkeypatch.setattr(profiler, "_write_run_records", lambda writer: None)
    monkeypatch.setattr(profiler, "_close_export", lambda completed: None)

    def _fail_capabilities(_writer: Any) -> None:
        raise OSError("secondary disk full in capabilities")

    async def _fast_case(**_kwargs: Any) -> None:
        await asyncio.sleep(0.01)

    async def _failing_sample_loop(**_kwargs: Any) -> None:
        raise OSError("primary disk full in sampler")

    monkeypatch.setattr(profiler, "_write_capabilities", _fail_capabilities)
    monkeypatch.setattr(profiler, "_run_case", _fast_case)
    monkeypatch.setattr(profiler, "_probe_after", lambda writer: asyncio.sleep(0))
    monkeypatch.setattr(profiler, "_sample_system_loop", _failing_sample_loop)

    with pytest.raises(OSError, match="primary disk full in sampler"):
        asyncio.run(profiler._capture(out_path))

    assert any("capability records" in msg for msg in warnings)
