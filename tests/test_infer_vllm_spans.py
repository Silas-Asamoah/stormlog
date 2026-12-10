"""vLLM span ingest: OTLP protobuf and JSON, the receiver, and the v2 mapping.

Protobuf payloads are built with the generated ``opentelemetry-proto``
classes, so the decoder is tested against the real wire format; those tests
skip when the ``infer-otlp`` extra is not installed. JSON bodies, the file
readers, the receiver's gate and the v2 mapping need no extra.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import http.client
import json
import os
import signal
import socket
import threading
import time
import urllib.error
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

import pytest
from jsonschema import Draft202012Validator

from stormlog.infer import otlp_wire, vllm_spans
from stormlog.infer.config import ProfileConfig
from stormlog.infer.correlation_events import RequestEvent, StageEvent
from stormlog.infer.profile import InferenceProfiler
from stormlog.infer.vllm_spans import (
    MAX_BODY_BYTES,
    OTLP_EXTRA_HINT,
    SPAN_BYTES,
    OtlpProtobufUnavailable,
    OtlpSpanReceiver,
    ProtobufDecodeError,
    RawSpan,
    ReceiverLimits,
    decode_otlp_json,
    decode_otlp_protobuf,
    gunzip_capped,
    parse_listen_address,
    read_span_file,
    span_clock_domain,
    span_record,
    spans_to_correlation_events,
)
from stormlog.infer.vllm_telemetry import SPAN_SOURCE_JSONL, SPAN_SOURCE_OTLP_JSON
from tests.otlp_test_helpers import (
    export_with,
    message_fields,
    repeated,
    repeated_scalar_fields,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "vllm"
SPAN_VALIDATOR = Draft202012Validator(
    json.loads((ROOT / "docs/schemas/inference_vllm_v1.schema.json").read_text())
)
V2_VALIDATOR = Draft202012Validator(
    json.loads((ROOT / "docs/schemas/inference_correlation_v2.schema.json").read_text())
)
METRICS_TEXT = (FIXTURES / "q05_c08_metrics_post.txt").read_text(encoding="utf-8")

REQUEST_ATTRIBUTES: dict[str, Any] = {
    "gen_ai.request.id": "chatcmpl-stormlog-run-1-c1_in8_out4_measured_0_1",
    "gen_ai.latency.time_in_queue": 0.001,
    "gen_ai.latency.time_in_model_prefill": 0.03,
    "gen_ai.latency.time_in_model_decode": 0.4,
    "gen_ai.latency.time_in_model_inference": 0.43,
    "gen_ai.latency.e2e": 0.5,
    "gen_ai.usage.prompt_tokens": 512,
    "gen_ai.usage.completion_tokens": 128,
    "gen_ai.request.n": 1,
    "gen_ai.request.top_p": 1.0,
    "custom.flag": True,
    "custom.list": ["a", 2],
    "custom.nested": {"k": "v"},
}
START_NS = 1_790_000_000_000_000_000
END_NS = START_NS + 500_000_000
TRACE_ID = bytes(range(16))
SPAN_ID = b"\x01\x02\x03\x04\x05\x06\x07\x08"


# ----------------------------------------------------------- generated classes
def _otlp() -> tuple[Any, Any, Any]:
    """The generated modules, or skip the test without the extra."""
    trace_service = pytest.importorskip(
        "opentelemetry.proto.collector.trace.v1.trace_service_pb2"
    )
    common = pytest.importorskip("opentelemetry.proto.common.v1.common_pb2")
    trace = pytest.importorskip("opentelemetry.proto.trace.v1.trace_pb2")
    return trace_service, common, trace


def _any_value(common: Any, value: Any) -> Any:
    any_value = common.AnyValue()
    if isinstance(value, bool):
        any_value.bool_value = value
    elif isinstance(value, int):
        any_value.int_value = value
    elif isinstance(value, float):
        any_value.double_value = value
    elif isinstance(value, str):
        any_value.string_value = value
    elif isinstance(value, bytes):
        any_value.bytes_value = value
    elif isinstance(value, list):
        any_value.array_value.values.extend(_any_value(common, item) for item in value)
    elif isinstance(value, dict):
        any_value.kvlist_value.values.extend(
            _key_value(common, key, item) for key, item in value.items()
        )
    else:
        raise TypeError(type(value))
    return any_value


def _key_value(common: Any, key: str, value: Any) -> Any:
    return common.KeyValue(key=key, value=_any_value(common, value))


def _span_message(
    name: str,
    *,
    attributes: dict[str, Any],
    start: int,
    end: int,
    kind: int = 2,
    status: int | None = 1,
) -> Any:
    _trace_service, common, trace = _otlp()
    span = trace.Span(
        name=name,
        trace_id=TRACE_ID,
        span_id=SPAN_ID,
        kind=kind,
        start_time_unix_nano=start,
        end_time_unix_nano=end,
    )
    span.attributes.extend(_key_value(common, k, v) for k, v in attributes.items())
    if status is not None:
        span.status.code = status
    return span


def _export_request(spans: list[Any]) -> bytes:
    trace_service, common, _trace = _otlp()
    request = trace_service.ExportTraceServiceRequest()
    resource_spans = request.resource_spans.add()
    resource_spans.resource.attributes.extend(
        [
            _key_value(common, "service.name", "vllm"),
            _key_value(common, "host.name", "gpu-box"),
        ]
    )
    scope_spans = resource_spans.scope_spans.add()
    scope_spans.scope.name = "vllm.llm_engine"
    scope_spans.scope.version = "0.30.0"
    scope_spans.spans.extend(spans)
    return bytes(request.SerializeToString())


def _request_payload() -> bytes:
    return _export_request(
        [
            _span_message(
                "llm_request", attributes=REQUEST_ATTRIBUTES, start=START_NS, end=END_NS
            ),
            _span_message(
                "Worker init", attributes={}, start=1, end=2, kind=1, status=None
            ),
        ]
    )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestProtobufDecoder:
    def test_decodes_every_value_kind(self) -> None:
        spans = decode_otlp_protobuf(_request_payload())
        assert [s.name for s in spans] == ["llm_request", "Worker init"]
        first = spans[0]
        assert first.attributes == REQUEST_ATTRIBUTES
        assert first.start_unix_ns == START_NS and first.end_unix_ns == END_NS
        assert first.trace_id == TRACE_ID.hex()
        assert first.span_id == SPAN_ID.hex()
        assert first.parent_span_id is None
        assert first.kind == "SERVER"
        assert first.status == {"code": "OK", "message": ""}
        assert first.resource == {"service.name": "vllm", "host.name": "gpu-box"}
        assert first.scope == {"name": "vllm.llm_engine", "version": "0.30.0"}
        assert first.dropped == {"attributes": 0, "events": 0, "links": 0}
        assert spans[1].kind == "INTERNAL"
        assert spans[1].status is None

    def test_negative_ints_and_bytes_values(self) -> None:
        payload = _export_request(
            [
                _span_message(
                    "x", attributes={"neg": -5, "raw": b"\x00\xff"}, start=1, end=2
                )
            ]
        )
        (decoded,) = decode_otlp_protobuf(payload)
        assert decoded.attributes == {"neg": -5, "raw": "00ff"}

    def test_malformed_bytes_raise(self) -> None:
        _otlp()
        with pytest.raises(ProtobufDecodeError):
            decode_otlp_protobuf(b"\x0a\xff\xff")

    def test_empty_request_has_no_spans(self) -> None:
        _otlp()
        assert decode_otlp_protobuf(b"") == []

    def test_without_the_extra_the_decoder_says_so(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vllm_spans, "_otlp_request_class", lambda: None)
        with pytest.raises(OtlpProtobufUnavailable, match="infer-otlp"):
            decode_otlp_protobuf(b"")
        assert not vllm_spans.otlp_protobuf_available()


class TestJsonReaders:
    def test_otlp_json_document(self) -> None:
        document = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "vllm"}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "vllm.llm_engine", "version": "0.30.0"},
                            "spans": [
                                {
                                    "traceId": "0af7",
                                    "spanId": "b7ad",
                                    "name": "llm_request",
                                    "kind": 2,
                                    "startTimeUnixNano": str(START_NS),
                                    "endTimeUnixNano": str(END_NS),
                                    "attributes": [
                                        {
                                            "key": "gen_ai.request.id",
                                            "value": {"stringValue": "cmpl-abc-0"},
                                        },
                                        {
                                            "key": "gen_ai.usage.prompt_tokens",
                                            "value": {"intValue": "512"},
                                        },
                                        {
                                            "key": "gen_ai.latency.e2e",
                                            "value": {"doubleValue": 0.5},
                                        },
                                        {
                                            "key": "custom.list",
                                            "value": {
                                                "arrayValue": {
                                                    "values": [{"stringValue": "a"}]
                                                }
                                            },
                                        },
                                    ],
                                    "droppedAttributesCount": 0,
                                    "status": {"code": 1},
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        (span,) = decode_otlp_json(document)
        assert span.attributes == {
            "gen_ai.request.id": "cmpl-abc-0",
            "gen_ai.usage.prompt_tokens": 512,
            "gen_ai.latency.e2e": 0.5,
            "custom.list": ["a"],
        }
        assert span.kind == "SERVER" and span.status == {"code": "OK"}
        assert span.start_unix_ns == START_NS
        assert span.resource == {"service.name": "vllm"}
        with pytest.raises(ValueError):
            decode_otlp_json({"nope": []})

    def test_read_span_file_detects_sink_jsonl_and_otlp_json(
        self, tmp_path: Path
    ) -> None:
        source, spans = read_span_file(FIXTURES / "q05_spans_sample.jsonl")
        assert source == SPAN_SOURCE_JSONL
        assert sum(1 for s in spans if s.name == "llm_request") == 12
        otlp = tmp_path / "export.json"
        otlp.write_text(
            json.dumps(
                {
                    "resourceSpans": [
                        {"scopeSpans": [{"spans": [{"name": "llm_request"}]}]}
                    ]
                }
            )
        )
        source, spans = read_span_file(otlp)
        assert source == SPAN_SOURCE_OTLP_JSON and [s.name for s in spans] == [
            "llm_request"
        ]
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"name": "ok"}\n{"attributes": {}}\n')
        with pytest.raises(ValueError, match="line 2"):
            read_span_file(bad)
        empty = tmp_path / "empty.jsonl"
        empty.write_text("")
        with pytest.raises(ValueError, match="empty"):
            read_span_file(empty)


def _small_message_export(shape: str, count: int) -> bytes:
    """An export of ``count`` small messages of one kind."""
    trace_service, _common, _trace = _otlp()
    request = trace_service.ExportTraceServiceRequest()
    if shape == "empty_resource_spans":
        for _ in range(count):
            request.resource_spans.add()
        return bytes(request.SerializeToString())
    spans = request.resource_spans.add().scope_spans.add().spans
    if shape == "empty_links":
        links = spans.add(name="s").links
        for _ in range(count):
            links.add()
        return bytes(request.SerializeToString())
    for _ in range(count):
        span = spans.add()
        if shape == "named_spans":
            span.name = "s"
    return bytes(request.SerializeToString())


def _length_delimited(number: int, payload: bytes) -> bytes:
    def varint(value: int) -> bytes:
        out = bytearray()
        while value >= 0x80:
            out.append(value & 0x7F | 0x80)
            value >>= 7
        return bytes(out) + bytes([value])

    return varint(number << 3 | 2) + varint(len(payload)) + payload


def _in_one_span(span: bytes) -> bytes:
    """An export of one span with these encoded fields."""
    return _length_delimited(1, _length_delimited(2, _length_delimited(2, span)))


_UNKNOWN_VARINT = bytes([0x98, 0x06, 0x01])  # field 99, which no span has
# Exports encoded by hand, by name: fields the parser keeps one by one
# outside any message, and text it decodes.
_ENCODED_EXPORTS = {
    "unknown_varints": lambda: _in_one_span(_UNKNOWN_VARINT * 100_000),
    "unknown_strings": lambda: _in_one_span(
        _length_delimited(99, b"x" * 1000) * 10_000
    ),
    "an_unknown_field_in_each_span": lambda: _length_delimited(
        1,
        _length_delimited(2, _length_delimited(2, _UNKNOWN_VARINT) * 100_000),
    ),
    # Span.start_time_unix_nano is a fixed64; as a varint it is unknown.
    "a_known_field_in_another_wire_type": lambda: _in_one_span(
        bytes([0x38, 0x01]) * 100_000
    ),
    # Span.name: pure Python stores all 4 million characters in 4 bytes each.
    "a_name_outside_the_basic_multilingual_plane": lambda: _in_one_span(
        _length_delimited(5, "\U0001f600".encode() + b"a" * 4_000_000)
    ),
}
# Every repeated field of the installed schema, by name.
_REPEATED_MESSAGE_FIELDS = {
    target.name: target for target in message_fields() if repeated(target.field)
}
_REPEATED_SCALAR_FIELDS = {target.name: target for target in repeated_scalar_fields()}
# Parse an export in a fresh process, as parse_otlp_protobuf does, from a
# bytearray as the receiver reads it; print how far its peak RSS grew and
# what the receiver charges for the parse. Anything held for a while and
# let go before the parse raises the peak first and hides as much of the
# parse's growth: so the body is read straight into its bytearray, without
# a copy, and stormlog is imported after the parse, since compiling its
# modules, when their bytecode is not cached, takes memory too.
_PARSE_RSS = """
import os, resource, sys
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2


def peak_rss():
    # Linux keeps ru_maxrss across exec, so a child's starts at the peak of
    # the pytest process it was forked from; VmHWM is this process's own.
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


body = bytearray(os.path.getsize(sys.argv[1]))
with open(sys.argv[1], "rb", buffering=0) as file:
    file.readinto(body)
request_class = trace_service_pb2.ExportTraceServiceRequest
request_class.FromString(b"")
before = peak_rss()
message = request_class.FromString(bytes(body))
grew = peak_rss() - before
from stormlog.infer import vllm_spans
from stormlog.infer.otlp_wire import count_trace_request
counts = count_trace_request(
    body, max_messages=10**12, max_spans=10**12, max_elements=10**12
)
print(grew, vllm_spans.protobuf_parse_estimate(counts, len(body)))
"""


# A client's patience with an export decoded under tracemalloc, which slows
# the receiver several times over (about 2 s of CPU with pure Python), or
# alongside seven others, and more on a loaded machine. The receiver's own
# deadlines are unchanged.
TRACED_POST_TIMEOUT_S = 30.0
# The request deadline also bounds the protobuf wire scan, which tracemalloc
# and a loaded machine slow down too; tests that measure memory, or scan a
# body to its message cap, give it as long as their client waits.
UNHURRIED = ReceiverLimits(request_deadline_seconds=TRACED_POST_TIMEOUT_S)


def _post(url: str, body: bytes, media: str, *, timeout: float = 5.0) -> int:
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": media}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return exc.code


JSON_EXPORT = json.dumps(
    {"resourceSpans": [{"scopeSpans": [{"spans": [{"name": "Worker init"}]}]}]}
).encode()


class TestReceiver:
    def test_receives_protobuf_and_json_and_rejects_others(self) -> None:
        payload = _request_payload()
        receiver = OtlpSpanReceiver(
            listen="127.0.0.1:0", session_id="s", run_id="run-1"
        )
        assert receiver.protobuf_available
        receiver.start()
        try:
            url = f"http://{receiver.listen}/v1/traces"
            assert _post(url, payload, "application/x-protobuf") == 200
            assert _post(url, JSON_EXPORT, "application/json") == 200
            assert _post(url, b"x", "text/plain") == 415
            assert _post(url, b"\xff\xff", "application/x-protobuf") == 400
            assert (
                _post(f"http://{receiver.listen}/other", b"", "application/x-protobuf")
                == 404
            )
        finally:
            receiver.stop()
        records = receiver.drain()
        assert [r.name for r in records] == [
            "llm_request",
            "Worker init",
            "Worker init",
        ]
        first = records[0]
        assert first.request_id == "stormlog-run-1-c1_in8_out4_measured_0_1"
        assert first.clock_domain == "gpu-box/unix_epoch_ns"
        assert first.source == "otlp_http_receiver"
        assert first.received_at_ns is not None
        for record in records:
            SPAN_VALIDATOR.validate(record.to_record())
        metadata = receiver.capability_metadata()
        assert metadata["requests"] == 4
        assert metadata["spans"] == 3
        assert metadata["decode_failures"] == 1
        assert metadata["unsupported_media"] == 1
        assert metadata["protobuf_unavailable"] == 0
        assert "otlp_http_protobuf" not in metadata
        assert receiver.enabled == ["otlp_http_protobuf", "otlp_http_json"]
        assert receiver.drain() == []

    def test_without_the_extra_protobuf_is_refused_and_recorded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vllm_spans, "_otlp_request_class", lambda: None)
        receiver = OtlpSpanReceiver(
            listen="127.0.0.1:0", session_id="s", run_id="run-1"
        )
        assert not receiver.protobuf_available
        assert receiver.enabled == ["otlp_http_json"]
        receiver.start()
        try:
            url = f"http://{receiver.listen}/v1/traces"
            assert _post(url, b"anything", "application/x-protobuf") == 415
            assert _post(url, JSON_EXPORT, "application/json") == 200
        finally:
            receiver.stop()
        metadata = receiver.capability_metadata()
        assert metadata["protobuf_unavailable"] == 1
        assert metadata["otlp_http_protobuf"] == OTLP_EXTRA_HINT
        assert [r.name for r in receiver.drain()] == ["Worker init"]
        assert receiver.config_record()["protobuf"] is False

    def test_listen_address_parsing(self) -> None:
        assert parse_listen_address("127.0.0.1:4318") == ("127.0.0.1", 4318)
        assert parse_listen_address(":0") == ("127.0.0.1", 0)
        assert parse_listen_address("[::1]:4318") == ("::1", 4318)
        for bad in ("4318", "host:port", "host:70000"):
            with pytest.raises(ValueError):
                parse_listen_address(bad)

    def test_clock_domain_prefers_the_resource_host(self) -> None:
        assert span_clock_domain({"host.name": "a/b"}, "1.2.3.4") == "a_b/unix_epoch_ns"
        assert span_clock_domain({}, "1.2.3.4") == "1.2.3.4/unix_epoch_ns"


@contextlib.contextmanager
def _receiver(
    listen: str = "127.0.0.1:0", limits: ReceiverLimits | None = None
) -> Iterator[OtlpSpanReceiver]:
    receiver = OtlpSpanReceiver(
        listen=listen, session_id="s", run_id="run-1", limits=limits
    )
    receiver.start()
    try:
        yield receiver
    finally:
        receiver.stop()


def _raw_post(listen: str, raw: bytes) -> bytes:
    host, port = parse_listen_address(listen.replace("[", "").replace("]", ""))
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(raw)
        sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)


class TestReceiverRobustness:
    def test_grpc_preface_is_counted_and_explained(self) -> None:
        with _receiver() as receiver:
            reply = _raw_post(receiver.listen, b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n")
            metadata = receiver.capability_metadata()
        assert reply == b""  # the connection is closed, no HTTP answer
        assert metadata["grpc_attempts"] == 1
        assert metadata["requests"] == 0
        assert "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf" in metadata["grpc"]

    def test_oversized_and_malformed_lengths_are_refused(self) -> None:
        with _receiver() as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            huge = _raw_post(
                receiver.listen,
                b"POST /v1/traces HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                b"Content-Length: 40000000\r\n\r\n{}",
            )
            bad = _raw_post(
                receiver.listen,
                b"POST /v1/traces HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                b"Content-Length: abc\r\n\r\n{}",
            )
            assert _post(url, JSON_EXPORT, "application/json") == 200
            metadata = receiver.capability_metadata()
        assert huge.startswith(b"HTTP/1.1 413")
        assert bad.startswith(b"HTTP/1.1 400")
        assert metadata["oversized"] == 1
        assert metadata["bad_requests"] == 1
        assert metadata["spans"] == 1

    def test_gzip_bodies_are_decoded_and_other_encodings_refused(self) -> None:
        import gzip

        with _receiver() as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            request = urllib.request.Request(
                url,
                data=gzip.compress(JSON_EXPORT),
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                assert response.status == 200
            broken = urllib.request.Request(
                url,
                data=b"\x1f\x8bnot gzip",
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                },
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(broken, timeout=5)
            assert exc_info.value.code == 400
            brotli = urllib.request.Request(
                url,
                data=JSON_EXPORT,
                headers={"Content-Type": "application/json", "Content-Encoding": "br"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(brotli, timeout=5)
            assert exc_info.value.code == 415
            assert [r.name for r in receiver.drain()] == ["Worker init"]
            metadata = receiver.capability_metadata()
        assert metadata["decode_failures"] == 1
        assert metadata["unsupported_media"] == 1

    def test_a_kept_alive_connection_cannot_export_after_stop(self) -> None:
        # stop() closed the listener but left accepted HTTP/1.1 connections
        # and their handlers alive, so an exporter on a persistent connection
        # kept getting 200 and its spans landed in the queue after the final
        # drain, where the next run's artifact could not see them.
        receiver = OtlpSpanReceiver(listen="127.0.0.1:0", session_id="s", run_id="r")
        receiver.start()
        host, port = receiver.listen.rsplit(":", 1)
        connection = http.client.HTTPConnection(host, int(port), timeout=5)

        def post() -> int:
            connection.request(
                "POST",
                "/v1/traces",
                body=JSON_EXPORT,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            response.read()
            return response.status

        try:
            assert post() == 200
            assert [r.name for r in receiver.drain()] == ["Worker init"]
            receiver.stop()
            assert receiver.drain() == []
            # The connection was shut down by the server: the next request
            # fails on the way out or gets no answer, and nothing is queued.
            with pytest.raises((http.client.HTTPException, OSError)):
                post()
            assert receiver.drain() == []
            assert receiver.stopped
        finally:
            connection.close()

    def test_a_gzip_bomb_is_refused_at_the_cap_not_after_inflating(self) -> None:
        import gzip

        # 64 MiB of zeros gzip to about 64 KB: under the raw cap, twice the
        # inflated one. It is refused as oversized, not read as a bad body.
        bomb = gzip.compress(bytes(64 * 1024 * 1024))
        assert len(bomb) < 128 * 1024
        with _receiver() as receiver:
            request = urllib.request.Request(
                f"http://{receiver.listen}/v1/traces",
                data=bomb,
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                },
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(request, timeout=30)
            assert exc_info.value.code == 413
            assert (
                _post(
                    f"http://{receiver.listen}/v1/traces",
                    JSON_EXPORT,
                    "application/json",
                )
                == 200
            )
            metadata = receiver.capability_metadata()
        assert metadata["oversized"] == 1
        assert metadata["decode_failures"] == 0
        assert metadata["spans"] == 1

    def test_gunzip_capped_stops_at_the_cap(self) -> None:
        import gzip

        payload = bytes(range(256)) * 16  # 4 KiB, incompressible enough
        body = gzip.compress(payload)
        assert gunzip_capped(body, len(payload)) == payload
        assert gunzip_capped(body, len(payload) - 1) is None
        # A stream cut before its trailer is an error, not a short result.
        with pytest.raises(ValueError):
            gunzip_capped(body[:-4], len(payload))
        with pytest.raises(zlib.error):
            gunzip_capped(b"\x1f\x8bnot gzip", len(payload))

    def test_a_handler_bug_is_counted_not_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def explode(document: Any) -> list[RawSpan]:
            raise RuntimeError("boom")

        monkeypatch.setattr(vllm_spans, "decode_otlp_json", explode)
        with _receiver() as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            assert _post(url, JSON_EXPORT, "application/json") == 400
            monkeypatch.undo()
            assert _post(url, JSON_EXPORT, "application/json") == 200
            metadata = receiver.capability_metadata()
        assert metadata["handler_errors"] == 1
        assert metadata["spans"] == 1

    def test_ipv6_listen_uses_an_ipv6_socket(self) -> None:
        try:
            probe = socket.socket(socket.AF_INET6)
            probe.bind(("::1", 0))
            probe.close()
        except OSError:
            pytest.skip("no IPv6 loopback")
        with _receiver("[::1]:0") as receiver:
            assert receiver.listen.startswith("[::1]:")
            assert (
                _post(
                    f"http://{receiver.listen}/v1/traces",
                    JSON_EXPORT,
                    "application/json",
                )
                == 200
            )
            assert receiver.drain()[0].clock_domain == "::1/unix_epoch_ns"


def _json_value(value: Any) -> dict[str, Any]:
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, list):
        return {"arrayValue": {"values": [{"stringValue": v} for v in value]}}
    return {"stringValue": value}


def _json_export(count: int) -> bytes:
    spans = [{"name": f"s{i}"} for i in range(count)]
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}).encode()


def _connect(listen: str) -> socket.socket:
    host, port = parse_listen_address(listen)
    return socket.create_connection((host, port), timeout=5)


class TestReceiverAdmission:
    def test_limits_are_validated(self) -> None:
        with pytest.raises(ValueError, match="max_connections"):
            ReceiverLimits(max_connections=0)
        # One full gzip body: its own bytes and its inflation.
        with pytest.raises(ValueError, match="hold one full gzip body"):
            ReceiverLimits(max_inflight_bytes=2 * MAX_BODY_BYTES - 1)
        ReceiverLimits(max_inflight_bytes=2 * MAX_BODY_BYTES)

    def test_connections_over_the_cap_get_503_without_a_handler(self) -> None:
        with _receiver(limits=ReceiverLimits(max_connections=2)) as receiver:
            held = [_connect(receiver.listen) for _ in range(2)]
            try:
                time.sleep(0.2)  # both accepted and held by handler threads
                with _connect(receiver.listen) as extra:
                    reply = extra.recv(4096)
                metadata = receiver.capability_metadata()
            finally:
                for sock in held:
                    sock.close()
            time.sleep(0.2)
            url = f"http://{receiver.listen}/v1/traces"
            assert _post(url, JSON_EXPORT, "application/json") == 200
        assert reply.startswith(b"HTTP/1.1 503")
        assert b"Retry-After: 1" in reply
        assert metadata["refused_connections"] == 1
        assert metadata["requests"] == 0

    def test_a_body_that_trickles_past_the_deadline_is_dropped(self) -> None:
        limits = ReceiverLimits(request_deadline_seconds=0.5)
        with _receiver(limits=limits) as receiver:
            with _connect(receiver.listen) as sock:
                sock.sendall(
                    b"POST /v1/traces HTTP/1.1\r\nHost: x\r\n"
                    b"Content-Type: application/json\r\nContent-Length: 1000\r\n\r\n{"
                )
                started = time.monotonic()
                # One byte every 0.2 s keeps every single read under its timeout.
                with contextlib.suppress(OSError):
                    for _ in range(10):
                        time.sleep(0.2)
                        sock.sendall(b" ")
                reply = b""
                with contextlib.suppress(OSError):
                    reply = sock.recv(4096)
                elapsed = time.monotonic() - started
            metadata = receiver.capability_metadata()
        assert metadata["body_timeouts"] == 1
        assert metadata["spans"] == 0
        assert reply == b"" or reply.startswith(b"HTTP/1.1 408")
        assert elapsed < 1.9  # cut off at the deadline, not at the end of the body

    @pytest.mark.parametrize(
        "opening",
        [
            b"POST /v1/tra",  # the request line itself
            b"POST /v1/traces HTTP/1.1\r\nHost: x\r\nX-Slow: ",  # a header
        ],
    )
    def test_a_request_head_that_trickles_cannot_hold_the_slots(
        self, opening: bytes
    ) -> None:
        """The deadline covers the request line and headers, not only the body."""
        limits = ReceiverLimits(max_connections=2, request_deadline_seconds=0.5)
        with _receiver(limits=limits) as receiver:
            tricklers = [_connect(receiver.listen) for _ in range(2)]
            for sock in tricklers:
                sock.sendall(opening)
            started = time.monotonic()
            closed_at: list[float] = []
            # One byte every 0.1 s keeps every single read under its timeout.
            for _ in range(20):
                time.sleep(0.1)
                for sock in list(tricklers):
                    try:
                        sock.sendall(b"x")
                    except OSError:
                        closed_at.append(time.monotonic() - started)
                        tricklers.remove(sock)
                        sock.close()
                if not tricklers:
                    break
            url = f"http://{receiver.listen}/v1/traces"
            status = _post(url, JSON_EXPORT, "application/json")
            for sock in tricklers:
                sock.close()
            metadata = receiver.capability_metadata()
        assert status == 200
        assert len(closed_at) == 2 and max(closed_at) < 1.5
        assert metadata["header_timeouts"] == 2
        assert metadata["body_timeouts"] == 0

    def test_an_idle_kept_alive_connection_is_closed_without_a_count(self) -> None:
        limits = ReceiverLimits(request_deadline_seconds=0.3)
        with _receiver(limits=limits) as receiver:
            with _connect(receiver.listen) as sock:
                sock.settimeout(3)
                started = time.monotonic()
                assert sock.recv(4096) == b""  # closed by the receiver
                elapsed = time.monotonic() - started
            metadata = receiver.capability_metadata()
        assert 0.2 < elapsed < 1.5
        assert metadata["header_timeouts"] == 0

    @pytest.mark.parametrize(
        "framing",
        [
            b"Transfer-Encoding: chunked\r\n\r\n4\r\n{}  \r\n0\r\n\r\n",
            b"\r\n",  # no length at all
        ],
    )
    def test_a_body_without_a_content_length_gets_411(self, framing: bytes) -> None:
        """Before, it read as an empty body: 200 with no span, or a decode
        failure, for an export that was never read."""
        with _receiver() as receiver:
            reply = _raw_post(
                receiver.listen,
                b"POST /v1/traces HTTP/1.1\r\nHost: x\r\n"
                b"Content-Type: application/json\r\n" + framing,
            )
            metadata = receiver.capability_metadata()
        assert reply.startswith(b"HTTP/1.1 411")
        assert metadata["bad_requests"] == 1
        assert metadata["decode_failures"] == 0

    def test_bodies_over_the_in_flight_budget_get_503(self) -> None:
        """Bodies still arriving hold their reservations; an export that does
        not fit beside them is answered 503 until one finishes."""
        head = (
            b"POST /v1/traces HTTP/1.1\r\nHost: x\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {MAX_BODY_BYTES}\r\n\r\n{{".encode()
        )
        limits = ReceiverLimits(max_inflight_bytes=2 * MAX_BODY_BYTES)
        with _receiver(limits=limits) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            held = [_connect(receiver.listen) for _ in range(2)]
            for sock in held:
                sock.sendall(head)
            time.sleep(0.2)  # both admitted, their bodies unfinished
            refused = _post(url, JSON_EXPORT, "application/json")
            held.pop().close()  # its handler reads EOF and lets go
            time.sleep(0.2)
            fits = _post(url, JSON_EXPORT, "application/json")
            held.pop().close()
            metadata = receiver.capability_metadata()
        assert refused == 503
        assert fits == 200
        assert metadata["busy"] == 1
        assert metadata["spans"] == 1

    def test_gzip_exports_are_charged_their_possible_inflation(self) -> None:
        """At most 1,032 times their length (DEFLATE's limit), so small gzip
        exports fit side by side: six held at once and a seventh, where a
        charge of the 32 MiB cap would let only three into 128 MiB."""
        import gzip

        compressed = gzip.compress(JSON_EXPORT)
        head = (
            b"POST /v1/traces HTTP/1.1\r\nHost: x\r\n"
            b"Content-Type: application/json\r\nContent-Encoding: gzip\r\n"
            + f"Content-Length: {len(compressed)}\r\n\r\n".encode()
        )
        with _receiver() as receiver, contextlib.ExitStack() as stack:
            for _ in range(6):
                held = stack.enter_context(_connect(receiver.listen))
                held.sendall(head + compressed[:10])
            time.sleep(0.2)  # admitted, their bodies not yet whole
            request = urllib.request.Request(
                f"http://{receiver.listen}/v1/traces",
                data=compressed,
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                status = response.status
            metadata = receiver.capability_metadata()
        assert status == 200
        assert metadata["busy"] == 0

    @pytest.mark.parametrize("media", ["application/json", "application/x-protobuf"])
    def test_an_export_too_large_to_decode_is_refused_before_it_is(
        self, media: str
    ) -> None:
        """150,000 minimal spans in under 2 MB: decoding them whole peaked
        near 100 MB before the span limit was checked."""
        import tracemalloc

        if media == "application/json":
            body = _json_export(150_000)
        else:
            _otlp()
            body = _export_request(
                [_span_message("s", attributes={}, start=1, end=2)] * 150_000
            )
        with _receiver(limits=UNHURRIED) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            tracemalloc.start()
            try:
                status = _post(url, body, media, timeout=TRACED_POST_TIMEOUT_S)
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            metadata = receiver.capability_metadata()
        assert status == 413
        assert peak < 4 * len(body) + 4 * 1024 * 1024
        assert metadata["spans"] == 0
        assert metadata["too_large"] + metadata["too_many_spans"] == 1

    def test_json_keys_written_with_escapes_are_still_charged(self) -> None:
        """ "na\\u006de" is the key "name": counted on the bytes, such spans
        and values went uncharged, and their decoding overran the charge."""
        import tracemalloc

        spans = ['{"na\\u006de":"s"}'] * 9000
        spans[0] = (
            '{"na\\u006de":"s","attributes":[{"key":"k","value":{"intV\\u0061lue":"7"}}]}'
        )
        body = (
            '{"resourceSpans":[{"scopeSpans":[{"spans":[' + ",".join(spans) + "]}]}]}"
        ).encode()
        charged: list[int] = []
        with _receiver(limits=UNHURRIED) as receiver:
            real_reserve = receiver._reserve

            def spy(handler: Any, reservation: Any, amount: int) -> bool:
                taken = real_reserve(handler, reservation, amount)
                charged.append(reservation.bytes)
                return taken

            receiver._reserve = spy  # type: ignore[method-assign]
            url = f"http://{receiver.listen}/v1/traces"
            tracemalloc.start()
            try:
                status = _post(
                    url, body, "application/json", timeout=TRACED_POST_TIMEOUT_S
                )
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            records = receiver.drain()
        assert status == 200
        assert len(records) == 9000
        assert records[0].attributes == {"k": 7}
        assert peak <= max(charged)

    def test_a_json_export_with_too_many_spans_is_refused_before_they_are_built(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built: list[int] = []
        monkeypatch.setattr(
            vllm_spans, "decode_otlp_json", lambda document: built.append(1)
        )
        limits = ReceiverLimits(max_spans_per_body=3)
        with _receiver(limits=limits) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            escaped = _json_export(4).replace(b'"name"', b'"na\\u006de"')
            assert _post(url, escaped, "application/json") == 413
            metadata = receiver.capability_metadata()
        assert metadata["too_many_spans"] == 1
        assert built == []

    @pytest.mark.parametrize("backend", ["installed", "python"])
    @pytest.mark.parametrize(
        "shape",
        [
            "named_spans",
            *_REPEATED_MESSAGE_FIELDS,
            *_REPEATED_SCALAR_FIELDS,
            *_ENCODED_EXPORTS,
        ],
    )
    def test_a_protobuf_parse_holds_no_more_than_it_is_charged(
        self, tmp_path: Path, shape: str, backend: str
    ) -> None:
        """Measured where upb's arena shows: the RSS of a fresh process.

        Small messages cost far more than their bytes: 100,000 empty spans
        are 200 KB on the wire and about 19 MB in upb's arena, against the
        4.8 MB a charge of 24 bytes a body byte allowed. Every repeated
        message field the installed descriptors define is measured, those
        a newer opentelemetry-proto adds included, and so are fields the
        parser keeps one by one: unknown ones, and repeated strings.
        """
        import os
        import subprocess
        import sys

        pytest.importorskip("resource")
        body = tmp_path / "export.pb"
        fields = {**_REPEATED_MESSAGE_FIELDS, **_REPEATED_SCALAR_FIELDS}
        if shape in fields:
            body.write_bytes(export_with(fields[shape], 100_000).SerializeToString())
        elif shape in _ENCODED_EXPORTS:
            body.write_bytes(_ENCODED_EXPORTS[shape]())
        else:
            body.write_bytes(_small_message_export(shape, 100_000))
        env = dict(os.environ)
        if backend == "python":
            env["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
        repo = Path(__file__).resolve().parents[1]
        env["PYTHONPATH"] = os.pathsep.join(
            [str(repo), *filter(None, [env.get("PYTHONPATH")])]
        )
        # Under memory pressure the system can page out the interpreter's
        # own memory, so a small parse may not lift the process past its
        # earlier peak and reads as no growth at all: that is no
        # measurement, and it is taken again.
        for _attempt in range(3):
            result = subprocess.run(
                [sys.executable, "-c", _PARSE_RSS, str(body)],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
                check=True,
            )
            grew, charged = (int(n) for n in result.stdout.split())
            if grew > 0:
                break
        assert grew > 0
        assert grew <= charged

    @pytest.mark.parametrize(
        ("shape", "count", "reason"),
        [
            ("empty_spans", 200_000, "too_many_spans"),
            ("empty_resource_spans", 1_000_000, "too_large"),
        ],
    )
    def test_a_protobuf_export_is_refused_on_its_wire_counts_before_parsing(
        self, shape: str, count: int, reason: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """2,684,322 empty spans in 5.4 MB grew the receiver by 301 MB before
        their 413: now nothing is parsed. A million empty resource_spans hold
        no span at all, and their messages alone could never fit."""
        body = _small_message_export(shape, count)
        parsed: list[int] = []
        monkeypatch.setattr(
            vllm_spans, "parse_otlp_protobuf", lambda data: parsed.append(len(data))
        )
        with _receiver(limits=UNHURRIED) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            status = _post(
                url, body, "application/x-protobuf", timeout=TRACED_POST_TIMEOUT_S
            )
            metadata = receiver.capability_metadata()
        assert status == 413
        assert metadata[reason] == 1
        assert parsed == []

    def test_a_protobuf_export_is_charged_the_parse_estimate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The receiver charges what protobuf_parse_estimate says, the
        function the RSS measurement checks, not a copy of its formula."""
        body = _small_message_export("named_spans", 10)
        estimates: list[int] = []
        parsed: list[int] = []

        def estimate(counts: Any, content_bytes: int) -> int:
            estimates.append(counts.spans)
            return ReceiverLimits().max_inflight_bytes

        monkeypatch.setattr(vllm_spans, "protobuf_parse_estimate", estimate)
        monkeypatch.setattr(
            vllm_spans, "parse_otlp_protobuf", lambda data: parsed.append(len(data))
        )
        with _receiver() as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            status = _post(url, body, "application/x-protobuf")
            metadata = receiver.capability_metadata()
        assert status == 413
        assert metadata["too_large"] == 1
        assert estimates == [10]
        assert parsed == []

    @pytest.mark.parametrize("media", ["application/json", "application/x-protobuf"])
    @pytest.mark.parametrize(
        "shape",
        [
            {"spans": 2_000, "attributes": {}},
            {"spans": 512, "attributes": {"k" + str(i): i for i in range(13)}},
            {"spans": 1, "attributes": {f"a{i}": i for i in range(20_000)}},
            {"spans": 1, "attributes": {"arr": ["a"] * 50_000}},
            {"spans": 32, "attributes": {"big": "x" * 100_000}},
        ],
        ids=["minimal", "realistic", "attributes", "array", "text"],
    )
    def test_decoding_stays_within_what_the_export_was_charged(
        self, media: str, shape: dict[str, Any]
    ) -> None:
        """The in-flight charge covers the decoded spans, not only the bytes.

        tracemalloc sees Python's allocations; upb's own parse arena, which it
        does not, is charged from its measured cost on top.
        """
        import tracemalloc

        attributes, count = shape["attributes"], shape["spans"]
        if media == "application/json":
            spans = [
                {
                    "name": "llm_request",
                    "traceId": TRACE_ID.hex(),
                    "spanId": SPAN_ID.hex(),
                    "attributes": [
                        {"key": k, "value": _json_value(v)}
                        for k, v in attributes.items()
                    ],
                }
                for _ in range(count)
            ]
            body = json.dumps(
                {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}
            ).encode()
        else:
            _otlp()
            span = _span_message(
                "llm_request", attributes=attributes, start=START_NS, end=END_NS
            )
            body = _export_request([span] * count)
        charged: list[int] = []
        with _receiver(limits=UNHURRIED) as receiver:
            real_reserve = receiver._reserve

            def spy(handler: Any, reservation: Any, amount: int) -> bool:
                taken = real_reserve(handler, reservation, amount)
                charged.append(reservation.bytes)
                return taken

            receiver._reserve = spy  # type: ignore[method-assign]
            url = f"http://{receiver.listen}/v1/traces"
            tracemalloc.start()
            try:
                status = _post(url, body, media, timeout=TRACED_POST_TIMEOUT_S)
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            queued = len(receiver.drain())
        assert status == 200
        assert queued == count
        assert peak <= max(charged)

    def test_concurrent_exports_never_hold_more_than_the_budget(self) -> None:
        """Eight exporters at once, each resending on 503 as OTLP asks."""
        import concurrent.futures

        _otlp()
        span = _span_message(
            "llm_request", attributes=REQUEST_ATTRIBUTES, start=START_NS, end=END_NS
        )
        bodies = [(_export_request([span] * 512), "application/x-protobuf")] * 4
        bodies += [(_json_export(512), "application/json")] * 4
        # Eight exports decoding at once share the GIL: on a two-core CI
        # runner one waited past the client's default 5 s.
        limits = ReceiverLimits(
            max_inflight_bytes=2 * MAX_BODY_BYTES,
            request_deadline_seconds=TRACED_POST_TIMEOUT_S,
        )
        held: list[int] = []
        with _receiver(limits=limits) as receiver:
            real_reserve = receiver._reserve

            def spy(handler: Any, reservation: Any, amount: int) -> bool:
                taken = real_reserve(handler, reservation, amount)
                held.append(receiver._inflight_bytes)
                return taken

            receiver._reserve = spy  # type: ignore[method-assign]
            url = f"http://{receiver.listen}/v1/traces"

            def export(body: bytes, media: str) -> int:
                # A connection over max_connections is refused before its
                # request is read, which can surface as a reset: retried too.
                for _ in range(200):
                    try:
                        status = _post(url, body, media, timeout=TRACED_POST_TIMEOUT_S)
                    except (urllib.error.URLError, ConnectionError):
                        status = 503
                    if status != 503:
                        return status
                    time.sleep(0.01)
                return 503

            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                statuses = list(pool.map(lambda job: export(*job), bodies))
            queued = len(receiver.drain())
        # A handler releases its bytes after it answers, so they are all
        # back only once stop() has waited for every handler to finish.
        left = receiver._inflight_bytes
        assert statuses == [200] * 8
        assert queued == 8 * 512
        assert max(held) <= limits.max_inflight_bytes
        assert left == 0

    def test_a_body_read_in_tiny_pieces_is_held_once(self) -> None:
        """Each read lands in one buffer of the announced length; a list of
        one-byte chunks joined at the end held over 90 MB for 1 MiB."""
        import io as std_io
        import tracemalloc

        length = 256 * 1024

        class _Trickle(std_io.RawIOBase):
            def readable(self) -> bool:
                return True

            def readinto(self, buffer: Any) -> int:
                buffer[:1] = b"x"
                return 1

        class _Handler:
            rfile = std_io.BufferedReader(_Trickle(), buffer_size=1)

        with _receiver() as receiver:
            tracemalloc.start()
            try:
                body = receiver._read_within_deadline(_Handler(), length)  # type: ignore[arg-type]
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        assert len(body) == length
        assert peak < 2 * length + 64 * 1024

    def test_a_protobuf_scan_past_the_request_deadline_is_answered_408(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The wire scan runs in Python, seconds for a body of millions of
        tiny fields; it stops at the request's own deadline."""
        deadlines: list[float | None] = []
        parsed: list[int] = []
        count = vllm_spans.count_trace_request

        def spy(data: Any, **caps: Any) -> Any:
            deadlines.append(caps["deadline"])
            # The scan finds its deadline passed at its first look at the
            # clock.
            monkeypatch.setattr(
                otlp_wire, "time", mock.Mock(monotonic=lambda: float("inf"))
            )
            return count(data, **caps)

        monkeypatch.setattr(vllm_spans, "count_trace_request", spy)
        monkeypatch.setattr(
            vllm_spans, "parse_otlp_protobuf", lambda data: parsed.append(len(data))
        )
        limits = ReceiverLimits(request_deadline_seconds=30.0)
        body = _small_message_export("empty_spans", 5_000)
        with _receiver(limits=limits) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            posted = time.monotonic()
            status = _post(url, body, "application/x-protobuf")
            metadata = receiver.capability_metadata()
        assert status == 408
        assert metadata["scan_timeouts"] == 1
        assert parsed == []
        (deadline,) = deadlines
        assert deadline is not None
        assert posted < deadline <= time.monotonic() + 30.0

    def test_too_many_spans_in_one_body_is_refused(self) -> None:
        with _receiver(limits=ReceiverLimits(max_spans_per_body=3)) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            assert _post(url, _json_export(4), "application/json") == 413
            assert _post(url, _json_export(3), "application/json") == 200
            metadata = receiver.capability_metadata()
        assert metadata["too_many_spans"] == 1
        assert metadata["spans"] == 3

    def test_a_body_that_does_not_fit_the_queue_is_refused_whole(self) -> None:
        with _receiver(limits=ReceiverLimits(max_queued_spans=5)) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            assert _post(url, _json_export(4), "application/json") == 200
            # Four more would make eight: none of them is queued.
            assert _post(url, _json_export(4), "application/json") == 503
            before_drain = receiver.capability_metadata()
            assert len(receiver.drain()) == 4
            # Draining frees the queue; the resent body now fits.
            assert _post(url, _json_export(4), "application/json") == 200
            after = receiver.capability_metadata()
        assert before_drain["dropped_queue_full"] == 4
        assert before_drain["queued"] == 4
        assert after["queued"] == 4
        assert after["spans"] == 8

    def test_the_queue_is_also_bounded_by_bytes(self) -> None:
        """Charged what the spans hold, at least 2 KiB each, never a share
        of the body rounded down."""
        body = _json_export(2)
        limits = ReceiverLimits(max_queued_bytes=3 * SPAN_BYTES)
        with _receiver(limits=limits) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            assert _post(url, body, "application/json") == 200
            assert _post(url, body, "application/json") == 503
            metadata = receiver.capability_metadata()
        assert metadata["dropped_queue_full"] == 2
        assert metadata["queued"] == 2

    def test_spans_share_their_resource_scope_and_clock_domain(self) -> None:
        """600 spans under one 128 KiB host.name held 79 MB, each with its own
        clock-domain string, while the queue was charged their 139 KB body."""
        import tracemalloc

        host = "h" * (128 * 1024)
        spans = [{"name": "s", "spanId": f"{i:016x}"} for i in range(600)]
        body = json.dumps(
            {
                "resourceSpans": [
                    {
                        "resource": {
                            "attributes": [
                                {"key": "host.name", "value": {"stringValue": host}}
                            ]
                        },
                        "scopeSpans": [{"scope": {"name": "vllm"}, "spans": spans}],
                    }
                ]
            }
        ).encode()
        with _receiver(limits=UNHURRIED) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            tracemalloc.start()
            try:
                assert (
                    _post(url, body, "application/json", timeout=TRACED_POST_TIMEOUT_S)
                    == 200
                )
                assert receiver._server.wait_idle(timeout=TRACED_POST_TIMEOUT_S)
                retained, _peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            charged = receiver._queued_bytes
            records = receiver.drain()
        assert len(records) == 600
        assert len({id(record.clock_domain) for record in records}) == 1
        assert len({id(record.resource) for record in records}) == 1
        assert retained < 4 * 1024 * 1024
        assert retained <= charged

    @pytest.mark.parametrize("cleanup_delay", [0.0, 0.25], ids=["normal", "delayed"])
    def test_a_span_s_request_id_and_status_are_charged_too(
        self, monkeypatch: pytest.MonkeyPatch, cleanup_delay: float
    ) -> None:
        """A record keeps its request ID apart from the attribute it came
        from, and its status: 200 spans with 50 KB IDs held 1.92 times
        their queue charge."""
        import tracemalloc

        respond = vllm_spans._respond

        def delayed_response(
            handler: BaseHTTPRequestHandler, status: int, body: bytes, media: str
        ) -> None:
            respond(handler, status, body, media)
            if cleanup_delay:
                time.sleep(cleanup_delay)

        monkeypatch.setattr(vllm_spans, "_respond", delayed_response)
        spans = [
            {
                "name": "s",
                "attributes": [
                    {
                        "key": "gen_ai.request.id",
                        "value": {"stringValue": f"chatcmpl-{i}-" + "x" * 50_000},
                    }
                ],
                "status": {"code": 2, "message": "m" * 20_000},
            }
            for i in range(200)
        ]
        body = json.dumps(
            {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}
        ).encode()
        with _receiver(limits=UNHURRIED) as receiver:
            url = f"http://{receiver.listen}/v1/traces"
            tracemalloc.start()
            try:
                assert (
                    _post(url, body, "application/json", timeout=TRACED_POST_TIMEOUT_S)
                    == 200
                )
                # HTTP 200 precedes the handler returning and releasing its
                # request body. Measure the queue after that temporary memory
                # is gone, including when cleanup is deliberately delayed.
                assert receiver._server.wait_idle(timeout=TRACED_POST_TIMEOUT_S)
                retained, _peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            charged = receiver._queued_bytes
            records = receiver.drain()
        assert len(records) == 200
        assert records[0].request_id is not None
        assert retained <= charged


def _raw_request_span(attributes: dict[str, Any]) -> RawSpan:
    return RawSpan(
        name="llm_request",
        span_id=SPAN_ID.hex(),
        start_unix_ns=START_NS,
        end_unix_ns=END_NS,
        attributes=attributes,
    )


class TestCorrelationMapping:
    def test_request_and_stage_events_validate(self) -> None:
        record = span_record(
            _raw_request_span(REQUEST_ATTRIBUTES),
            session_id="s",
            run_id="run-1",
            source="otlp_json_file",
            clock_domain="h/unix_epoch_ns",
        )
        events = spans_to_correlation_events([record])
        for event in events:
            V2_VALIDATOR.validate(event.to_record())
        request = events[0]
        assert isinstance(request, RequestEvent)
        assert request.request_ref.id == "stormlog-run-1-c1_in8_out4_measured_0_1"
        assert request.backend_request_ref is not None
        assert request.backend_request_ref.id == REQUEST_ATTRIBUTES["gen_ai.request.id"]
        assert (request.start_ns, request.end_ns) == (START_NS, END_NS)
        assert (request.input_tokens, request.output_tokens) == (512, 128)
        assert request.context.provenance == "reported"
        stages = [e for e in events if isinstance(e, StageEvent)]
        assert [s.name for s in stages] == ["queue", "prefill", "decode", "inference"]
        assert all(s.context.provenance == "estimated" for s in stages)
        queue, prefill, decode, inference = stages
        assert (queue.start_ns, queue.end_ns) == (START_NS, START_NS + 1_000_000)
        assert prefill.start_ns == queue.end_ns
        assert decode.start_ns == prefill.end_ns
        assert inference.start_ns == queue.end_ns
        assert queue.end_ns is not None
        assert inference.end_ns == queue.end_ns + 430_000_000
        assert stages[0].metadata["native_attribute"] == "gen_ai.latency.time_in_queue"
        assert "not GPU time" in stages[0].metadata["meaning"]

    def test_non_request_spans_and_missing_ids_are_skipped(self) -> None:
        worker = span_record(
            RawSpan(name="Worker init", start_unix_ns=1, end_unix_ns=2),
            session_id="s",
            run_id="r",
            source="otlp_json_file",
            clock_domain="h/unix_epoch_ns",
        )
        anonymous = span_record(
            _raw_request_span({"x": 1}),
            session_id="s",
            run_id="r",
            source="otlp_json_file",
            clock_domain="h/unix_epoch_ns",
        )
        assert spans_to_correlation_events([worker, anonymous]) == []


# ----------------------------------------------------------------- profile run
class _ExportingVllmHandler(BaseHTTPRequestHandler):
    """A chat endpoint that exports a span for each request, like vLLM does."""

    protocol_version = "HTTP/1.1"
    otlp_url = ""
    # Like vLLM's batch processor, the export may leave after the answer.
    export_delay_seconds = 0.0

    def do_GET(self) -> None:  # noqa: N802
        body = METRICS_TEXT.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        request_id = self.headers.get("X-Request-Id") or "none"
        if type(self).otlp_url:
            delay = type(self).export_delay_seconds
            if delay:
                threading.Timer(delay, self._export, args=(request_id,)).start()
            else:
                self._export(request_id)
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "hi"},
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

    def _export(self, request_id: str) -> None:
        attributes = {
            **REQUEST_ATTRIBUTES,
            "gen_ai.request.id": f"chatcmpl-{request_id}",
        }
        payload = _export_request(
            [
                _span_message(
                    "llm_request", attributes=attributes, start=START_NS, end=END_NS
                )
            ]
        )
        request = urllib.request.Request(
            type(self).otlp_url,
            data=payload,
            headers={"Content-Type": "application/x-protobuf"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=5):
                pass
        except OSError:
            # Like vLLM's exporter: a receiver that is gone loses the batch.
            pass

    def log_message(self, _format: str, *_args: object) -> None:
        return None


def _send_sigint_to_main(main_ident: int | None) -> None:
    """Deliver SIGINT to the main thread, as a terminal's Ctrl+C does."""
    if hasattr(signal, "pthread_kill") and main_ident is not None:
        signal.pthread_kill(main_ident, signal.SIGINT)
    else:
        os.kill(os.getpid(), signal.SIGINT)


@contextlib.contextmanager
def _exporting_vllm(otlp_url: str) -> Iterator[str]:
    _ExportingVllmHandler.otlp_url = otlp_url
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ExportingVllmHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _run(
    tmp_path: Path, origin: str, listen: str | None, drain_seconds: float = 0.0
) -> list[dict[str, Any]]:
    output = tmp_path / "infer.jsonl"
    warnings: list[str] = []
    InferenceProfiler(
        ProfileConfig(
            endpoint=f"{origin}/v1/chat/completions",
            model="fake-model",
            concurrency=(1,),
            input_tokens=(8,),
            output_tokens=(4,),
            output_path=str(output),
            stream=False,
            request_count=2,
            tokenizer="none",
            system_sampler="none",
            run_id="run-1",
            vllm_spans_listen=listen,
            vllm_spans_drain_seconds=drain_seconds,
        ),
        on_warning=warnings.append,
    ).run()
    records = [
        json.loads(line) for line in output.read_text().splitlines() if line.strip()
    ]
    records.append({"event_type": "_warnings", "warnings": warnings})
    return records


def _of_type(records: list[dict[str, Any]], event_type: str) -> list[dict[str, Any]]:
    return [r for r in records if r.get("event_type") == event_type]


def _records(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _receiver_config(
    origin: str, output: Path, listen: str, drain_seconds: float
) -> ProfileConfig:
    """Two quick requests, then a drain wait long enough to be interrupted in."""
    return ProfileConfig(
        endpoint=f"{origin}/v1/chat/completions",
        model="fake-model",
        concurrency=(1,),
        input_tokens=(8,),
        output_tokens=(4,),
        output_path=str(output),
        stream=False,
        request_count=2,
        tokenizer="none",
        system_sampler="none",
        run_id="run-1",
        vllm_spans_listen=listen,
        vllm_spans_drain_seconds=drain_seconds,
    )


def _assert_shutdown_completed(
    records: list[dict[str, Any]], profiler: InferenceProfiler
) -> None:
    """A stopped run still wrote its capabilities and closed its receiver."""
    components = [c["component"] for c in _of_type(records, "infer.capabilities")]
    assert components == ["vllm.spans"]
    assert records[-1]["event_type"] == "infer.session"
    assert records[-1]["status"] == "interrupted"
    assert profiler.span_receiver is not None
    assert profiler.span_receiver.stopped


def _span_capability(records: list[dict[str, Any]]) -> dict[str, Any]:
    return [
        r
        for r in _of_type(records, "infer.capabilities")
        if r["component"] == "vllm.spans"
    ][0]


class TestProfileReceiver:
    def test_spans_land_in_the_artifact_and_join_by_header(
        self, tmp_path: Path
    ) -> None:
        _otlp()
        port = _free_port()
        with _exporting_vllm(f"http://127.0.0.1:{port}/v1/traces") as origin:
            records = _run(tmp_path, origin, f"127.0.0.1:{port}")
        spans = _of_type(records, "infer.vllm_span")
        requests = _of_type(records, "infer.request")
        assert len(spans) == len(requests) == 2
        for span in spans:
            SPAN_VALIDATOR.validate(span)
        assert {s["request_id"] for s in spans} == {r["x_request_id"] for r in requests}
        session = _of_type(records, "infer.session")[0]
        assert session["config"]["vllm_spans"] == {
            "listen": f"127.0.0.1:{port}",
            "path": "/v1/traces",
            "protobuf": True,
            "limits": dataclasses.asdict(ReceiverLimits()),
            "drain_seconds": 0.0,
        }
        capability = _span_capability(records)
        assert capability["available"] is True
        assert capability["collected"] == ["otlp_http_protobuf"]
        assert capability["enabled"] == ["otlp_http_protobuf", "otlp_http_json"]
        assert capability["metadata"]["spans"] == 2
        assert records[-1]["warnings"] == []

    def test_drain_window_catches_a_batch_exported_after_the_last_request(
        self, tmp_path: Path
    ) -> None:
        """vLLM flushes spans on a schedule; the receiver waits for that batch."""
        _otlp()
        port = _free_port()
        _ExportingVllmHandler.export_delay_seconds = 0.4
        try:
            with _exporting_vllm(f"http://127.0.0.1:{port}/v1/traces") as origin:
                late = _run(tmp_path, origin, f"127.0.0.1:{port}", drain_seconds=0.0)
            with _exporting_vllm(f"http://127.0.0.1:{port}/v1/traces") as origin:
                caught = _run(tmp_path, origin, f"127.0.0.1:{port}", drain_seconds=1.5)
        finally:
            _ExportingVllmHandler.export_delay_seconds = 0.0
        assert len(_of_type(late, "infer.vllm_span")) < 2
        assert len(_of_type(caught, "infer.vllm_span")) == 2
        session = _of_type(caught, "infer.session")[0]
        assert session["config"]["vllm_spans"]["drain_seconds"] == 1.5

    def test_cancelling_during_the_drain_still_stops_and_records(
        self, tmp_path: Path
    ) -> None:
        # The drain wait is the one optional step of the shutdown. A cancel
        # landing in it must not skip the steps after it: stopping the
        # receiver, its last flush, and the capability records.
        _otlp()
        port = _free_port()
        output = tmp_path / "infer.jsonl"
        with _exporting_vllm(f"http://127.0.0.1:{port}/v1/traces") as origin:
            profiler = InferenceProfiler(
                _receiver_config(origin, output, f"127.0.0.1:{port}", 6.0)
            )
            entered = asyncio.Event()
            original = profiler._wait_for_late_spans

            async def observed() -> None:
                entered.set()
                await original()

            async def interrupt() -> float:
                run = asyncio.create_task(profiler._run_async())
                await entered.wait()
                started = time.perf_counter()
                run.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await run
                return time.perf_counter() - started

            with mock.patch.object(profiler, "_wait_for_late_spans", observed):
                try:
                    unwound = asyncio.run(interrupt())
                finally:
                    profiler.request_executor.shutdown(wait=True)
        assert unwound < 3.0
        _assert_shutdown_completed(_records(output), profiler)

    def test_a_real_sigint_during_the_drain_still_stops_and_records(
        self, tmp_path: Path
    ) -> None:
        # The same, with the signal itself: on Python 3.10 asyncio.run then
        # cancels every task, and the main one is asleep in the drain.
        _otlp()
        port = _free_port()
        output = tmp_path / "infer.jsonl"
        with _exporting_vllm(f"http://127.0.0.1:{port}/v1/traces") as origin:
            profiler = InferenceProfiler(
                _receiver_config(origin, output, f"127.0.0.1:{port}", 6.0)
            )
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
        assert elapsed < 4.0
        _assert_shutdown_completed(_records(output), profiler)

    def test_without_the_extra_the_run_warns_once_and_records_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(vllm_spans, "_otlp_request_class", lambda: None)
        port = _free_port()
        with _exporting_vllm("") as origin:
            records = _run(tmp_path, origin, f"127.0.0.1:{port}")
        assert [r["status"] for r in _of_type(records, "infer.request")] == ["ok", "ok"]
        capability = _span_capability(records)
        assert capability["available"] is True
        assert "otlp_http_protobuf" in capability["supported"]
        assert capability["enabled"] == ["otlp_http_json"]
        assert capability["collected"] == []
        assert capability["metadata"]["otlp_http_protobuf"] == OTLP_EXTRA_HINT
        warnings = records[-1]["warnings"]
        assert len(warnings) == 1 and "infer-otlp" in warnings[0]

    def test_port_in_use_is_recorded_not_fatal(self, tmp_path: Path) -> None:
        holder = socket.socket()
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        port = holder.getsockname()[1]
        try:
            with _exporting_vllm("") as origin:
                records = _run(tmp_path, origin, f"127.0.0.1:{port}")
        finally:
            holder.close()
        assert [r["status"] for r in _of_type(records, "infer.request")] == ["ok", "ok"]
        assert _of_type(records, "infer.vllm_span") == []
        session = _of_type(records, "infer.session")[0]
        assert session["config"]["vllm_spans"] is None
        capability = _span_capability(records)
        assert capability["available"] is False
        assert capability["supported"] == []
        assert capability["metadata"]["listen"] == f"127.0.0.1:{port}"
        assert "OSError" in capability["metadata"]["error"]
        warnings = records[-1]["warnings"]
        assert len(warnings) == 1 and "could not listen" in warnings[0]


def test_the_reply_names_its_media_type_with_the_receivers_own_constant() -> None:
    body = JSON_EXPORT
    request = (
        b"POST /v1/traces HTTP/1.1\r\nHost: collector\r\n"
        b"Content-Type: application/json; charset=utf-8\r\n"
        b"Content-Length: %d\r\n\r\n" % len(body)
    ) + body
    with _receiver() as receiver:
        reply = _raw_post(receiver.listen, request)
    head, _, content = reply.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.0 200") or head.startswith(b"HTTP/1.1 200")
    assert b"\r\nContent-Type: application/json\r\n" in head + b"\r\n"
    assert content == b"{}"


def _post_json_status(listen: str, body: bytes) -> int:
    request = (
        b"POST /v1/traces HTTP/1.1\r\nHost: collector\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: %d\r\n\r\n" % len(body)
    ) + body
    head = _raw_post(listen, request).split(b"\r\n", 1)[0]
    return int(head.split()[1])


def test_receiver_caps_cumulative_spans_and_bytes_across_drains() -> None:
    limits = ReceiverLimits(max_total_spans=2)
    with _receiver(limits=limits) as receiver:
        first = _post_json_status(receiver.listen, JSON_EXPORT)
        assert first == 200
        assert len(receiver.drain()) == 1
        second = _post_json_status(receiver.listen, JSON_EXPORT)
        assert second == 200
        assert len(receiver.drain()) == 1
        # Even after draining the queue, the cumulative cap refuses further spans.
        third = _post_json_status(receiver.listen, JSON_EXPORT)
        assert third == 429
        assert receiver.drain() == []
        assert receiver.stats.dropped_budget_exceeded == 1

    byte_limits = ReceiverLimits(max_total_bytes=3 * SPAN_BYTES)
    with _receiver(limits=byte_limits) as receiver:
        accepted = 0
        saw_429 = False
        for _ in range(10):
            status = _post_json_status(receiver.listen, JSON_EXPORT)
            if status == 429:
                saw_429 = True
                break
            assert status == 200
            accepted += len(receiver.drain())
        assert saw_429 is True
        assert accepted >= 1
        assert receiver.stats.dropped_budget_exceeded >= 1


def test_receiver_enforces_auth_token_and_non_loopback_guard() -> None:
    with pytest.raises(ValueError, match="auth_token"):
        OtlpSpanReceiver(
            listen="0.0.0.0:0",
            session_id="s",
            run_id="r",
        )

    receiver = OtlpSpanReceiver(
        listen="127.0.0.1:0",
        session_id="s",
        run_id="r",
        auth_token="receiver-secret-token",
    )
    receiver.start()
    try:
        unauth = (
            b"POST /v1/traces HTTP/1.1\r\nHost: collector\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: %d\r\n\r\n" % len(JSON_EXPORT)
        ) + JSON_EXPORT
        assert _raw_post(receiver.listen, unauth).startswith(b"HTTP/1.1 401")
        assert receiver.stats.unauthorized == 1
        assert receiver.drain() == []

        authed = (
            b"POST /v1/traces HTTP/1.1\r\nHost: collector\r\n"
            b"Authorization: Bearer receiver-secret-token\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: %d\r\n\r\n" % len(JSON_EXPORT)
        ) + JSON_EXPORT
        assert _raw_post(receiver.listen, authed).startswith(b"HTTP/1.1 200")
        assert len(receiver.drain()) == 1
    finally:
        receiver.stop()


def test_receiver_drops_unverified_spans_when_active_run_verification_is_on() -> None:
    receiver = OtlpSpanReceiver(
        listen="127.0.0.1:0",
        session_id="sess-active",
        run_id="run-active",
        verify_active_run=True,
    )
    receiver.start()
    try:
        forged_body = json.dumps(
            {
                "resourceSpans": [
                    {
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "traceId": "aa" * 16,
                                        "spanId": "11" * 8,
                                        "name": "llm_request",
                                        "startTimeUnixNano": "1000",
                                        "endTimeUnixNano": "2000",
                                        "attributes": [
                                            {
                                                "key": "gen_ai.request.id",
                                                "value": {
                                                    "stringValue": "stormlog-other-run-9"
                                                },
                                            }
                                        ],
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
        ).encode("utf-8")
        assert _post_json_status(receiver.listen, forged_body) == 200
        assert receiver.drain() == []
        assert receiver.stats.rejected_unverified == 1
        assert receiver.stats.spans == 0

        receiver.register_request("stormlog-run-active-req1", trace_id="bb" * 16)
        legit_body = json.dumps(
            {
                "resourceSpans": [
                    {
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "traceId": "cc" * 16,
                                        "spanId": "22" * 8,
                                        "name": "llm_request",
                                        "startTimeUnixNano": "1000",
                                        "endTimeUnixNano": "2000",
                                        "attributes": [
                                            {
                                                "key": "gen_ai.request.id",
                                                "value": {
                                                    "stringValue": "cmpl-stormlog-run-active-req1-0"
                                                },
                                            }
                                        ],
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
        ).encode("utf-8")
        assert _post_json_status(receiver.listen, legit_body) == 200
        records = receiver.drain()
        assert len(records) == 1
        assert records[0].run_id == "run-active"
        assert records[0].request_id == "stormlog-run-active-req1"
    finally:
        receiver.stop()
