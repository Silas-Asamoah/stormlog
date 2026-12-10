"""Active inference profiling runner."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import threading
import time
import urllib.error
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

from .. import __version__
from ..scrub import KnownSecrets, redact_url, url_secrets
from ..session import (
    SESSION_STATUS_INCOMPLETE,
    SESSION_STATUS_INTERRUPTED,
    create_session_summary,
    finalize_session_summary,
    new_session_id,
    session_summary_to_dict,
    update_session_summary,
)
from .analysis import analyze_inference_events
from .arrivals import arrival_offsets
from .cache_state import cache_state_record, reset_cache
from .completions_client import OpenAICompletionsClient
from .config import ProfileConfig, WorkloadCase
from .correlation_events import ArtifactIdentityEvent, CorrelationContext
from .engine_adapters import get_adapter
from .errors import InferInputError
from .events import (
    InferenceDispatchEvent,
    InferenceFirstContentEvent,
    InferencePhaseStartEvent,
    InferenceRequestEvent,
    InferenceSummaryEvent,
    JsonlEventWriter,
)
from .export import RECEIVER_HEALTH, ExportPipeline, ReceiverHealth
from .export_config import sampler_warnings
from .export_metrics import ProfileLabels
from .export_spans import SpanIdentity
from .host_clock import host_boot_id, wall_clock_domain
from .http_transport import RequestDeadlineExceeded, safe_error
from .manifest import BEFORE as MANIFEST_BEFORE
from .manifest import before_refusals, declared_record, description_record
from .omlx_stats import OmlxStatsSampler
from .open_loop import Arrival
from .openai_client import (
    ChatCompletionResult,
    ConnectError,
    CutResponseError,
    EndpointHTTPError,
    NoResponseError,
    OpenAIChatCompletionsClient,
    ignored_proxies,
)
from .prompts import Prompt, PromptSource
from .request_scheduler import AbandonedWait as _AbandonedWait
from .request_scheduler import LateCalls, RequestScheduler
from .samplers import SystemSampler, build_system_sampler
from .server_probe import (
    AFTER,
    BEFORE,
)
from .server_probe import NONE as NONE_PROBE
from .server_probe import (
    SERVER_INFO,
    SERVER_INFO_DEADLINE_SECONDS,
    ServerProbe,
    probe_server,
)
from .slo import slo_record
from .tokens import TokenCount, TokenCounter, build_token_counter
from .trace_capture import CUPTI, TraceCaptureConfig, TraceWindows
from .trace_context import OFF, TRACEPARENT, TraceIds, new_trace_ids, traceparent
from .vllm_execution_devices import WorkerIndex
from .vllm_execution_import import (
    flush_execution_log,
    import_execution_into_artifact,
    record_failed_execution_import,
)
from .vllm_scraper import (
    INTERRUPT_SCRAPE_TIMEOUT_SECONDS,
    VllmMetricsScraper,
    metrics_api_key,
)
from .vllm_spans import OTLP_EXTRA_HINT, OtlpSpanReceiver, span_capability_event
from .vllm_telemetry import MARKER_PHASE_END, MARKER_PHASE_START
from .workload import workload_record


@dataclass(frozen=True)
class PhaseEvent:
    """A phase's arrivals are about to start (``started``), or the phase has
    drained (``ended``, with its window's times as the artifact records them).
    ``at_ns`` is the wall clock when the caller was told."""

    case_id: str
    phase: str
    event: str
    at_ns: int
    window: dict[str, int] | None = None


class InferenceProfiler:
    """Profile an OpenAI-compatible chat completions endpoint.

    ``on_phase`` is told when each phase starts and ends, on the profiler's
    event loop; an exception it raises stops the profile.
    """

    def __init__(
        self,
        config: ProfileConfig,
        *,
        run_id: str | None = None,
        on_warning: Callable[[str], None] | None = None,
        on_notice: Callable[[str], None] | None = None,
        prober: Callable[[str], ServerProbe] | None = None,
        on_phase: Callable[[PhaseEvent], None] | None = None,
    ) -> None:
        """Build the run's clients and samplers, and check the config.

        Nothing is sent and no artifact is opened yet. ``run_id`` overrides the
        config's; without either, a new one is made. ``on_warning`` and
        ``on_notice`` each receive one line at a time. ``prober`` takes the
        server's description at a phase, by default with the configured HTTP
        probe. A setting the run cannot honour, such as a server description of
        another run or ``--trace cupti`` over several cases, raises
        ``ValueError`` here.
        """
        self.config = config
        self.on_warning = on_warning
        # What the run is doing when it would otherwise seem stuck.
        self.on_notice = on_notice
        self.prober = prober or self._probe_server
        self._before_probe: ServerProbe | None = None
        self.on_phase = on_phase
        # Set while the measured phase runs with a stop file, once it appears.
        self._ending: asyncio.Event | None = None
        self._ended_at_ns: int | None = None
        self.session = create_session_summary(source="stormlog.infer.profile")
        self.run_id = run_id or config.run_id or new_session_id()
        self._check_before_description()
        self.token_counter = build_token_counter(
            tokenizer=config.tokenizer,
            model=config.model,
            tokenizer_model=config.tokenizer_model,
            tiktoken_encoding=config.tiktoken_encoding,
            strict=config.strict_token_counts,
        )
        self.sampler = build_system_sampler(config.system_sampler)
        # Built now so a bad setting fails before the artifact is opened.
        self.prompt_spec = config.prompt_spec()
        self._check_schedules()
        self._check_trace_windows()
        # The repeated prompt by (seed, length): it is the same in every phase.
        self._repeated_prompts: dict[tuple[int, int], Prompt] = {}
        client_type: type[OpenAIChatCompletionsClient] = (
            OpenAICompletionsClient
            if config.task == "completion"
            else OpenAIChatCompletionsClient
        )
        self.client = client_type(
            endpoint=config.endpoint,
            model=config.model,
            timeout_seconds=config.timeout_seconds,
            request_deadline_seconds=config.request_deadline_seconds,
            api_key=config.api_key,
            max_tokens_field=config.max_tokens_field,
            extra_body=config.extra_body,
            max_response_bytes=config.max_response_bytes,
        )
        self.request_executor = ThreadPoolExecutor(
            max_workers=max(case.concurrency for case in config.cases()),
            thread_name_prefix="stormlog-infer",
        )
        # Requests on the pool, including ones a drain deadline gave up on:
        # their HTTP calls keep running until they finish or time out.
        self._late_calls = LateCalls()
        self._opened_artifact = False
        self._ctrl_c = _CtrlC()
        self.vllm_scraper = self._build_vllm_scraper()
        self.omlx_stats = (
            OmlxStatsSampler(
                url=config.omlx_stats_url,
                api_key=config.omlx_stats_api_key,
                cookie=config.omlx_stats_cookie,
                interval=config.omlx_stats_interval_seconds,
                timeout=config.timeout_seconds,
                session_id=self.session.session_id,
                run_id=self.run_id,
                server_version=config.server_version,
            )
            if config.omlx_stats_url is not None
            else None
        )
        self.span_receiver: OtlpSpanReceiver | None = None
        self._span_receiver_error: str | None = None
        self.traces = (
            TraceWindows(config.trace, api_key=config.api_key, on_warning=on_warning)
            if config.trace is not None
            else None
        )
        self.execution_dir = config.vllm_execution_dir
        # The traceparent IDs of requests in flight, by request ID; empty
        # unless --trace-context is on.
        self._trace_ids: dict[str, TraceIds] = {}
        # Built now so a budget or slot problem stops the run before it sends.
        self.export = self._build_export()
        for message in sampler_warnings(config.export):
            self._warn(message)

    def _build_export(self) -> ExportPipeline | None:
        config = self.config
        if not config.export.enabled:
            return None
        _check_span_file(config)
        labels = ProfileLabels(
            model=config.model,
            server=redact_url(config.endpoint, origin_only=True),
            cases=tuple((case.case_id, case.arrival.mode) for case in config.cases()),
            run_id=self.run_id,
            session_id=self.session.session_id,
            version=__version__,
            metrics_server=(
                redact_url(config.vllm_metrics_url, origin_only=True)
                if config.vllm_metrics_url is not None
                else None
            ),
            traces=config.trace is not None,
            case_label=config.export.prometheus_case_label,
        )
        health = (
            [(RECEIVER_HEALTH, ReceiverHealth.health_metrics())]
            if config.vllm_spans_listen is not None
            else []
        )
        pipeline = ExportPipeline(
            config.export,
            labels,
            health=health,
            forbidden_paths=[Path(config.output_path)],
            on_warning=self.on_warning,
            spans=SpanIdentity(
                run_id=self.run_id,
                session_id=self.session.session_id,
                model=config.model,
                endpoint=config.endpoint,
                sample_ratio=config.export.sample_ratio,
                content=config.export.export_content,
            ),
            secrets=self._known_secrets(),
            environ=os.environ,
            host=self.session.host,
        )
        return pipeline

    def _known_secrets(self) -> KnownSecrets:
        """Every credential this run was given, to redact from what it exports."""
        config = self.config
        secrets = KnownSecrets([config.api_key])
        urls = [
            config.endpoint,
            config.vllm_metrics_url,
            config.cache_reset_url,
            config.export.otlp_endpoint,
            config.trace.control_url if config.trace is not None else None,
        ]
        for url in urls:
            for value in url_secrets(url):
                secrets.add(value)
        return secrets

    def _build_vllm_scraper(self) -> VllmMetricsScraper | None:
        """The ``/metrics`` scraper when native vLLM telemetry is on."""
        config = self.config
        if config.vllm_metrics_url is None:
            return None
        return VllmMetricsScraper(
            url=config.vllm_metrics_url,
            interval_seconds=config.vllm_metrics_interval_seconds,
            timeout_seconds=config.timeout_seconds,
            session_id=self.session.session_id,
            run_id=self.run_id,
            clock_domain=wall_clock_domain(self.session.host, host_boot_id()),
            api_key=metrics_api_key(
                config.endpoint,
                config.vllm_metrics_url,
                config.api_key,
                on_warning=self.on_warning,
            ),
            on_warning=self.on_warning,
        )

    def _x_request_id(self, request_id: str) -> str:
        """The run-scoped ``X-Request-Id`` sent with a request and recorded on it."""
        return f"stormlog-{self.run_id}-{request_id}"

    def _check_before_description(self) -> None:
        """Refuse a before description of another run; warn when it is old."""
        description = self.config.server_description
        if description is None:
            return
        refusals = before_refusals(description, run_id=self.run_id)
        if refusals:
            raise InferInputError(
                "--describe-server: " + "; ".join(refusals) + ". Pass the run's "
                "--run-id, or describe the server for this run"
            )
        observed = description.get("observed_at_ns")
        age = (time.time_ns() - observed) / 1e9 if isinstance(observed, int) else None
        if age is not None and age > _STALE_DESCRIPTION_SECONDS and self.on_warning:
            self.on_warning(
                f"--describe-server was taken {age / 3600:.1f} h ago by the "
                "server's clock; describe the server again so it shows the "
                "server this run measures"
            )

    def _check_trace_windows(self) -> None:
        """Refuse ``--trace cupti`` for more than one case.

        Each server process's helper gives one window, as its stop writes the
        trace and ends the helper, so a second case would find nothing to
        trace. Raises ``ValueError``.
        """
        trace = self.config.trace
        if trace is not None and trace.mode == CUPTI and len(self.config.cases()) > 1:
            raise ValueError(
                "--trace cupti traces one window per server process; "
                "profile one case (a single --concurrency or --rate value)"
            )

    def _check_schedules(self) -> None:
        """Refuse an open-loop schedule above the arrival cap up front."""
        config = self.config
        phases = [(config.request_count, config.duration_seconds)]
        if config.warmup_requests > 0:
            phases.append((config.warmup_requests, None))
        for case in config.cases():
            for count, duration_seconds in phases if case.arrival.open_loop else ():
                arrival_offsets(
                    case.arrival,
                    count=count,
                    duration_seconds=duration_seconds,
                    seed=config.seed,
                )

    def prepare(self) -> None:
        """Take what the run will hold, before it sends anything.

        That is the textfile's slot, so a clash is an ``ExportUsageError``
        here rather than mid-run. ``run`` does it too; building a profiler
        takes nothing, so one that never runs holds nothing.
        """
        if self.export is not None:
            self.export.prepare()

    def run(self) -> dict[str, Any]:
        """Run profiling and return an aggregate report."""
        try:
            self.prepare()
            with _ctrl_c_raises(self._ctrl_c):
                try:
                    return asyncio.run(self._run_async())
                except asyncio.CancelledError:
                    self._ctrl_c.check()  # async_mode's cancel: a Ctrl+C
                    raise
        finally:
            self.request_executor.shutdown(wait=True, cancel_futures=True)
            self._end_export(
                interrupted=sys.exc_info()[0] is not None or self._ctrl_c.pressed
            )

    def _end_export(self, *, interrupted: bool) -> None:
        """Close (a no-op after the capture closed it), linger, stop serving.

        The close here is the first one when the capture never reached its
        own, so it has the interrupted run's deadline, not none.
        """
        export = self.export
        if export is None:
            return
        try:
            export.close(EXPORT_INTERRUPT_CLOSE_SECONDS)
            linger = self.config.export.prometheus_linger_seconds
            if linger > 0 and not interrupted and export.server is not None:
                if self.on_notice is not None:
                    self.on_notice(
                        f"Serving the final metrics at http://{export.server.address}"
                        f"/metrics for {linger:g} s; Ctrl+C ends the wait"
                    )
                try:
                    time.sleep(linger)
                except KeyboardInterrupt:
                    pass  # Ctrl+C during the linger only ends the linger
        finally:
            export.stop_serving()

    async def _run_async(self) -> dict[str, Any]:
        output_path = Path(self.config.output_path)
        with self._ctrl_c.async_mode():
            # Before the artifact is opened: a server still collecting its
            # environment is not measured, and no artifact says otherwise.
            self._before_probe = await asyncio.to_thread(self.prober, BEFORE)
            if self._before_probe.incomplete:
                answer = self._before_probe.answers[SERVER_INFO]
                raise InferInputError(
                    f"the server's /server_info gave no answer ({answer.status}, "
                    f"deadline {SERVER_INFO_DEADLINE_SECONDS:g} s), so vLLM's "
                    "environment collector (pip, nvidia-smi) may still be running in "
                    "it; restart the server before profiling, or pass --server-probe basic"
                )
            try:
                await self._capture(output_path)
                await self._import_server_evidence(output_path)
                self._ctrl_c.check()
            except BaseException as exc:
                # A crash or Ctrl+C still ends the artifact with a session record,
                # once this run has opened it; an older file at the path is left be.
                # The import of the server's evidence is covered too.
                if self._opened_artifact:
                    with self._ctrl_c.sync_mode():
                        self._write_terminal_session(
                            output_path=output_path,
                            report=None,
                            status=_stop_status(exc),
                        )
                raise
        try:
            report = analyze_inference_events(output_path)
        except Exception:
            self._write_terminal_session(output_path=output_path, report=None)
            raise
        self._write_terminal_session(output_path=output_path, report=report)
        return report

    async def _import_server_evidence(self, output_path: Path) -> None:
        """Traces, then the execution log, before the analysis reads the artifact.

        The hook's worker hellos name each traced process's GPU, so the log is
        flushed and indexed first. A failed import warns and records what was
        not collected instead of failing the finished run.
        """
        index = (
            await asyncio.to_thread(self._execution_index)
            if self.execution_dir is not None
            else None
        )
        if self.traces is not None:
            await asyncio.to_thread(
                self.traces.import_into,
                output_path,
                run_id=self.run_id,
                session=self.session,
                worker_index=index,
            )
        if self.execution_dir is not None:
            await asyncio.to_thread(self._import_execution, output_path)

    def _execution_index(self) -> WorkerIndex | None:
        """Seal the hook's open segments, then index its worker hellos."""
        directory = self.execution_dir
        assert directory is not None
        try:
            flush = flush_execution_log(
                directory, timeout_seconds=EXECUTION_FLUSH_TIMEOUT_SECONDS
            )
            if flush["timed_out"]:
                self._warn(
                    f"vLLM execution log {directory}: no heartbeat from "
                    f"{', '.join(flush['timed_out'])} within "
                    f"{EXECUTION_FLUSH_TIMEOUT_SECONDS:g} s of the flush request; "
                    "its last records may be missing from this import"
                )
            return WorkerIndex.from_directory(directory)
        except Exception as exc:
            self._warn(
                f"vLLM execution log {directory} could not be read ({exc}); "
                "traces are imported without its device map"
            )
            return None

    def _import_execution(self, output_path: Path) -> None:
        directory = self.execution_dir
        assert directory is not None
        try:
            import_execution_into_artifact(output_path, directory)
        except Exception as exc:  # a finished run must not fail on its import
            self._warn(
                f"vLLM execution log {directory} was not imported ({exc}); run "
                "`stormlog infer import-execution` on it"
            )
            try:
                record_failed_execution_import(output_path, directory, str(exc))
            except Exception as record_exc:
                self._warn(f"the failed import could not be recorded ({record_exc})")

    def _warn(self, message: str) -> None:
        if self.on_warning is not None:
            self.on_warning(message)

    def _probe_server(self, phase: str) -> ServerProbe:
        return probe_server(
            self.config.endpoint,
            mode=self.config.server_probe,
            phase=phase,
            api_key=self.config.api_key,
            allow_remote=self.config.allow_remote_probe,
        )

    async def _probe_after(self, writer: JsonlEventWriter) -> None:
        """Ask again after the last case, so drift shows in the artifact."""
        if self.config.server_probe == NONE_PROBE:
            return
        probe = await asyncio.to_thread(self.prober, AFTER)
        writer.append(probe.to_record(session_id=self.session.session_id))
        if probe.incomplete:
            self._warn(
                "the server's /server_info gave no answer after the run; the "
                "after-run probe is incomplete"
            )

    async def _capture(self, output_path: Path) -> None:
        self._start_span_receiver()
        self._start_export()
        observer = self.export.observe if self.export is not None else None
        with JsonlEventWriter(output_path, observer=observer) as writer:
            self._opened_artifact = True
            writer.append(self._session_record())
            self._write_run_records(writer)
            stop_sampling = asyncio.Event()
            sample_task = asyncio.create_task(
                self._sample_system_loop(
                    writer=writer,
                    sampler=self.sampler,
                    stop_event=stop_sampling,
                )
            )
            stop_spans = asyncio.Event()
            span_task = asyncio.create_task(
                self._drain_spans_loop(writer=writer, stop_event=stop_spans)
            )
            completed = False
            try:
                for case in self.config.cases():
                    await self._run_case(case=case, writer=writer)
                await self._probe_after(writer)
                completed = True
            finally:
                # The helpers are waited for, never awaited: under a real
                # Ctrl+C asyncio.run has cancelled them too, and a bare
                # await would raise here and skip the rest of this block.
                stop_sampling.set()
                try:
                    await _wait_for(sample_task)
                    # The one optional step of the shutdown: a cancel that
                    # lands in this wait must not skip the steps after it.
                    if completed:
                        await self._wait_for_late_spans()
                except BaseException:
                    completed = False
                    raise
                finally:
                    stop_spans.set()
                    try:
                        await _wait_for(span_task)
                    except BaseException:
                        completed = False
                        raise
                    finally:
                        try:
                            self._stop_span_receiver(writer)
                        except BaseException:
                            completed = False
                            raise
                        finally:
                            with self._ctrl_c.sync_mode():
                                try:
                                    # Before the capability records, so the export's
                                    # counts in them are final; synchronous, so a
                                    # cancellation cannot skip it, and an interrupt
                                    # inside it still finishes it.
                                    self._offer_capture_span(completed)
                                    self._close_export(completed)
                                finally:
                                    # Written on the way out of an interrupted run too,
                                    # so the artifact says what the engine exposed
                                    # before it says why the run stopped.
                                    primary_error = sys.exc_info()[1]
                                    try:
                                        self._write_capabilities(writer)
                                    except OSError as exc:
                                        if primary_error is None:
                                            raise
                                        self._warn(
                                            f"could not write capability records during shutdown: {exc}"
                                        )
            # A Ctrl+C whose KeyboardInterrupt was lost ends the run here.
            self._ctrl_c.check()

    def _start_export(self) -> None:
        export = self.export
        if export is None:
            return
        export.start(started_at=time.time())
        if self.span_receiver is not None:
            export.attach_health(RECEIVER_HEALTH, ReceiverHealth(self.span_receiver))

    def _offer_capture_span(self, completed: bool) -> None:
        if self.export is None:
            return
        error = sys.exc_info()[1]
        if self._ctrl_c.pressed:  # the press may have been lost, not raised
            outcome, error_type = "interrupted", None
        elif completed or error is None:
            outcome, error_type = "completed", None
        elif isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)):
            outcome, error_type = "interrupted", None
        else:
            outcome, error_type = "failed", type(error).__name__
        self.export.offer_capture(
            started_ns=self.session.started_at_ns,
            outcome=outcome,
            error_type=error_type,
        )

    def _close_export(self, completed: bool) -> None:
        if self.export is not None:
            deadline = self.config.export.otlp_flush_timeout_seconds
            if not completed or self._ctrl_c.pressed:
                deadline = min(deadline, EXPORT_INTERRUPT_CLOSE_SECONDS)
            self.export.close(deadline)

    def _session_record(self) -> dict[str, Any]:
        """The running session and its settings, observers included."""
        return {
            "schema_version": 1,
            "event_type": "infer.session",
            "session_id": self.session.session_id,
            "timestamp_ns": self.session.started_at_ns,
            "status": "running",
            "config": {
                "endpoint": redact_url(self.config.endpoint),
                "model": self.config.model,
                "concurrency": list(self.config.concurrency),
                "input_tokens": list(self.config.input_tokens),
                "output_tokens": list(self.config.output_tokens),
                "duration_seconds": self.config.duration_seconds,
                "request_count": self.config.request_count,
                "engine_adapter": get_adapter(
                    self.config.engine, self.config.task
                ).to_record(self.config.task, self.config.server_version),
                "stream": self.config.stream,
                "stream_include_usage": self.config.stream_include_usage,
                "tokenizer": self.config.tokenizer,
                "system_sampler": self.sampler.name,
                "sample_interval_seconds": self.config.sample_interval_seconds,
                "labels": self.config.labels,
                "trace": _trace_settings(self.config.trace),
                "arrivals": [spec.to_record() for spec in self.config.arrival_specs()],
                "max_in_flight": self.config.max_in_flight,
                "overflow": self.config.overflow,
                "prompts": self.prompt_spec.to_record(),
                "cache_state": self.config.cache_state,
                "cache_reset_url": redact_url(self.config.cache_reset_url),
                "cache_reset_timeout_seconds": (
                    self.config.cache_reset_timeout_seconds
                ),
                "vllm_metrics": (
                    self.vllm_scraper.config_record()
                    if self.vllm_scraper is not None
                    else None
                ),
                "vllm_spans": (
                    {
                        **self.span_receiver.config_record(),
                        "drain_seconds": self.config.vllm_spans_drain_seconds,
                    }
                    if self.span_receiver is not None
                    else None
                ),
                "vllm_execution_dir": (
                    str(self.execution_dir) if self.execution_dir is not None else None
                ),
                "environment_proxies": ignored_proxies(),
                "trace_context": {
                    "policy": self.config.export.trace_context,
                    "sample_ratio": self.config.export.sample_ratio,
                    # As the operator declared it; never verified.
                    "server_trace_sampler": self.config.export.server_trace_sampler,
                },
            },
        }

    def _write_run_records(self, writer: JsonlEventWriter) -> None:
        """What the run is: its identity, workload, SLO policy and server probe."""
        writer.append(self._artifact_identity().to_record())
        writer.append(
            workload_record(
                self.config,
                session_id=self.session.session_id,
                counter=self.token_counter,
                prompt_spec=self.prompt_spec,
            )
        )
        if self.config.slo is not None:
            writer.append(
                slo_record(
                    self.config.slo,
                    session_id=self.session.session_id,
                    source=self.config.slo_source or "flags",
                )
            )
        if self._before_probe is not None and self._before_probe.answers:
            writer.append(
                self._before_probe.to_record(session_id=self.session.session_id)
            )
        self._write_manifests(writer)

    def _write_manifests(self, writer: JsonlEventWriter) -> None:
        """The before description and the declarations the run was given."""
        session_id = self.session.session_id
        if self.config.server_description is not None:
            writer.append(
                description_record(
                    self.config.server_description,
                    role=MANIFEST_BEFORE,
                    session_id=session_id,
                    run_id=self.run_id,
                )
            )
        if self.config.declarations is not None:
            writer.append(
                declared_record(
                    self.config.declarations, session_id=session_id, run_id=self.run_id
                )
            )

    async def _wait_for_late_spans(self) -> None:
        """Keep the receiver up after the last phase for the exporter's last batch.

        vLLM's span exporter flushes on a schedule (5 s by default), so the
        spans of the final requests usually leave the server after the last
        request has been answered. The wait is skipped when no receiver runs.
        """
        if self.span_receiver is None or self.config.vllm_spans_drain_seconds <= 0:
            return
        await asyncio.sleep(self.config.vllm_spans_drain_seconds)

    def _start_span_receiver(self) -> None:
        """Bind the OTLP receiver before any request can produce a span."""
        listen = self.config.vllm_spans_listen
        if listen is None:
            return
        try:
            receiver = OtlpSpanReceiver(
                listen=listen,
                session_id=self.session.session_id,
                run_id=self.run_id,
                verify_active_run=True,
            )
            receiver.start()
        except OSError as exc:
            self._span_receiver_error = f"{type(exc).__name__}: {exc}"
            if self.on_warning is not None:
                self.on_warning(
                    f"vLLM span receiver could not listen on {listen}: "
                    f"{self._span_receiver_error}; spans are not collected"
                )
            return
        self.span_receiver = receiver
        if not receiver.protobuf_available and self.on_warning is not None:
            self.on_warning(
                f"vLLM span receiver on {receiver.listen} cannot decode OTLP "
                f"protobuf, which is what vLLM exports: {OTLP_EXTRA_HINT}; "
                "protobuf exports are refused and recorded"
            )

    def _stop_span_receiver(self, writer: JsonlEventWriter) -> None:
        receiver = self.span_receiver
        if receiver is None:
            return
        receiver.stop()
        primary_error = sys.exc_info()[1]
        for record in receiver.drain():
            try:
                writer.append(record.to_record())
            except OSError as exc:
                if primary_error is None:
                    raise
                self._warn(f"could not drain spans during shutdown: {exc}")
                return

    async def _drain_spans_loop(
        self, *, writer: JsonlEventWriter, stop_event: asyncio.Event
    ) -> None:
        """Move received spans onto the artifact from the event loop thread."""
        receiver = self.span_receiver
        if receiver is None:
            return
        while not stop_event.is_set():
            for record in receiver.drain():
                writer.append(record.to_record())
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=0.25)
            except asyncio.TimeoutError:
                pass

    def _write_capabilities(self, writer: JsonlEventWriter) -> None:
        """Say what the engine exposed, and what was exported, once the run knows.

        A Ctrl+C while these are written takes effect once they are, so an
        interrupted run still records its export's final counts.
        """
        with _ctrl_c_held():
            context = self._artifact_identity().context
            if self.export is not None:
                for event in self.export.capability_events(context):
                    writer.append(event.to_record())
            if self.vllm_scraper is not None:
                writer.append(self.vllm_scraper.capability_event(context).to_record())
            if self.config.vllm_spans_listen is not None:
                event = span_capability_event(
                    context,
                    receiver=self.span_receiver,
                    listen=self.config.vllm_spans_listen,
                    error=self._span_receiver_error,
                )
                writer.append(event.to_record())

    def _artifact_identity(self) -> ArtifactIdentityEvent:
        session = self.session
        boot_id = host_boot_id()
        return ArtifactIdentityEvent(
            context=CorrelationContext(
                run_id=self.run_id,
                session_id=session.session_id,
                producer_id="stormlog.infer.profile",
                source="stormlog.infer.profile",
                source_version=__version__,
                host=session.host,
                pid=session.pid,
                rank=session.rank,
                local_rank=session.local_rank,
                world_size=session.world_size,
                clock_domain=wall_clock_domain(session.host, boot_id),
                clock_kind="wall",
                collection_mode="active",
                provenance="observed",
            ),
            event_id="artifact",
            metadata={"boot_id": boot_id},
            artifact_kind="inference_jsonl",
            created_at_ns=session.started_at_ns,
        )

    def _write_terminal_session(
        self,
        *,
        output_path: Path,
        report: dict[str, Any] | None,
        status: str = SESSION_STATUS_INCOMPLETE,
    ) -> None:
        session = self.session
        if report is None:
            session = update_session_summary(session, status=status)
        completed_session = finalize_session_summary(session)
        with output_path.open("a", encoding="utf-8") as handle:
            if report is not None:
                event = InferenceSummaryEvent(
                    session_id=self.session.session_id,
                    timestamp_ns=time.time_ns(),
                    summary=report,
                )
                handle.write(json.dumps(event.to_record(), sort_keys=True) + "\n")
            handle.write(
                json.dumps(
                    {
                        "schema_version": 1,
                        "event_type": "infer.session",
                        "session_id": self.session.session_id,
                        "timestamp_ns": completed_session.ended_at_ns,
                        "status": completed_session.status,
                        "summary": session_summary_to_dict(completed_session),
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    async def _sample_system_loop(
        self,
        *,
        writer: JsonlEventWriter,
        sampler: SystemSampler,
        stop_event: asyncio.Event,
    ) -> None:
        interval = self.config.sample_interval_seconds
        next_at = time.monotonic()
        while not stop_event.is_set():
            try:
                sample = await asyncio.to_thread(
                    sampler.sample,
                    session_id=self.session.session_id,
                )
            except Exception:
                sample = None
            if sample is not None:
                writer.append(sample.to_record())
            # A fixed grid: a slow sample delays the next one, not the rate.
            next_at = max(next_at + interval, time.monotonic())
            try:
                await asyncio.wait_for(
                    stop_event.wait(), timeout=next_at - time.monotonic()
                )
            except asyncio.TimeoutError:
                pass

    async def _run_case(
        self,
        *,
        case: WorkloadCase,
        writer: JsonlEventWriter,
    ) -> None:
        # Let calls the previous case gave up on finish first, so the cache
        # reset does not land while they are still running on the server.
        abandoned: _AbandonedWait | None = await self._wait_for_abandoned()
        reset = None
        if self.config.cache_reset_url is not None:
            reset = await asyncio.to_thread(
                reset_cache,
                self.config.cache_reset_url,
                timeout_seconds=self.config.timeout_seconds,
                api_key=self.config.api_key,
                retry_seconds=self.config.cache_reset_timeout_seconds,
            )
            if not reset.succeeded and self.on_warning is not None:
                self.on_warning(
                    f"cache reset failed before {case.case_id} "
                    f"({reset.error or reset.status}); the case is not a cold start"
                )
        writer.append(
            cache_state_record(
                session_id=self.session.session_id,
                case_id=case.case_id,
                requested=self.config.cache_state,
                reset=reset,
                warmup_requests=self.config.warmup_requests,
            )
        )
        if self.config.warmup_requests > 0:
            await self._run_phase(
                case=case,
                writer=writer,
                phase="warmup",
                total_requests=self.config.warmup_requests,
                duration_seconds=None,
                abandoned=abandoned,
            )
            abandoned = None

        await self._run_phase(
            case=case,
            writer=writer,
            phase="measured",
            total_requests=self.config.request_count,
            duration_seconds=self.config.duration_seconds,
            abandoned=abandoned,
        )

    async def _run_phase(
        self,
        *,
        case: WorkloadCase,
        writer: JsonlEventWriter,
        phase: str,
        total_requests: int | None,
        duration_seconds: float | None,
        abandoned: "_AbandonedWait | None" = None,
    ) -> None:
        """Run one phase; ``abandoned`` is a wait already done for it."""
        prompts = PromptSource(
            self.prompt_spec,
            counter=self.token_counter,
            seed=self.config.seed,
            case_id=case.case_id,
            phase=phase,
            input_tokens=case.input_tokens,
            repeated=self._repeated_prompts,
        )
        request = _PhaseRequest(case, writer, prompts, phase)
        prompts.warm()
        if abandoned is None:
            abandoned = await self._wait_for_abandoned()
        # Append-only, so a reader of the growing artifact knows a phase is
        # open before its infer.phase_window record is written at the end.
        writer.append(
            InferencePhaseStartEvent(
                session_id=self.session.session_id,
                case_id=case.case_id,
                phase=phase,
                arrival_mode=case.arrival.mode,
                started_at_ns=time.time_ns(),
            ).to_record()
        )
        watcher = self._watch_stop_file() if phase == "measured" else None
        try:
            async with self._trace_window(case.case_id, phase):
                window = await self._run_scraped_phase(
                    request, total_requests, duration_seconds
                )
        finally:
            if watcher is not None:
                watcher.cancel()
            self._ending, self._ended_at_ns = None, None
            # Written on cancellation too, even one that lands while the
            # profiler start is in flight, so the artifact names the trace files.
            for record in self._trace_records():
                writer.append(record)
        writer.append(
            window.to_record(
                session_id=self.session.session_id,
                request=request,
                drain_timeout_seconds=self._drain_timeout(),
                abandoned=abandoned,
            )
        )
        # Told once the window is on record, so a caller that fails here
        # loses no record, and its marker never precedes the record.
        self._tell(case.case_id, phase, "ended", window.times())

    async def _run_scraped_phase(
        self,
        request: "_PhaseRequest",
        total_requests: int | None,
        duration_seconds: float | None,
    ) -> "_PhaseWindow":
        if self.omlx_stats is None:
            return await self._run_vllm_scraped_phase(
                request, total_requests, duration_seconds
            )
        async with self.omlx_stats.phase(
            request.writer.append, request.case.case_id, request.phase
        ):
            return await self._run_vllm_scraped_phase(
                request, total_requests, duration_seconds
            )

    async def _run_vllm_scraped_phase(
        self,
        request: "_PhaseRequest",
        total_requests: int | None,
        duration_seconds: float | None,
    ) -> "_PhaseWindow":
        """Run the phase's arrivals, scraping vLLM around and during them.

        The first scrape lands just before the first send and the last one
        after the drain, so counters and histograms between them cover the
        requests this phase completed; the interval scrapes catch the gauges
        while the phase runs.
        """
        scraper = self.vllm_scraper
        if scraper is None:
            return await self._run_phase_requests(
                request, total_requests, duration_seconds
            )
        case_id, phase, writer = request.case.case_id, request.phase, request.writer
        await self._scrape(scraper, MARKER_PHASE_START, case_id, phase, writer)
        stop_scraping = asyncio.Event()
        scrape_task = asyncio.create_task(
            scraper.interval_loop(
                append=writer.append,
                case_id=case_id,
                phase=phase,
                stop_event=stop_scraping,
            )
        )
        completed = False
        try:
            window = await self._run_phase_requests(
                request, total_requests, duration_seconds
            )
            completed = True
            return window
        finally:
            stop_scraping.set()
            # A finished phase keeps a straddling interval scrape, however
            # long its fetch takes. A cancelled one waits briefly for a
            # scrape in flight and then gives it up: its thread is dropped,
            # and its late result with it, so nothing from it is recorded.
            bound = None if completed else INTERRUPT_SCRAPE_TIMEOUT_SECONDS
            if not await _wait_for(scrape_task, bound):
                scrape_task.cancel()
                await _wait_for(scrape_task)
            # A cancelled phase still gets its end scrape, on a short clock.
            if completed:
                await self._scrape(scraper, MARKER_PHASE_END, case_id, phase, writer)
            else:
                await self._bounded_end_scrape(scraper, case_id, phase, writer)

    async def _bounded_end_scrape(
        self,
        scraper: VllmMetricsScraper,
        case_id: str,
        phase: str,
        writer: JsonlEventWriter,
    ) -> None:
        """The end scrape of a cancelled phase, under one overall deadline.

        The short timeout given to the fetch is a socket inactivity timeout,
        so a response that keeps dribbling bytes inside it would hold the
        stop open for as long as it liked. The same bound is applied to the
        scrape as a whole; past it the fetch is left to its daemon thread
        and the record says the deadline passed.
        """
        observed_at_ns = time.time_ns()
        deadline = INTERRUPT_SCRAPE_TIMEOUT_SECONDS
        task = asyncio.ensure_future(
            scraper.scrape_async(
                marker=MARKER_PHASE_END,
                case_id=case_id,
                phase=phase,
                timeout_seconds=deadline,
            )
        )
        if await _wait_for(task, deadline):
            record = task.result()
        else:
            task.cancel()
            await _wait_for(task)
            record = scraper.abandoned(
                marker=MARKER_PHASE_END,
                case_id=case_id,
                phase=phase,
                observed_at_ns=observed_at_ns,
                deadline_seconds=deadline,
            )
        writer.append(record.to_record())

    async def _run_phase_requests(
        self,
        request: "_PhaseRequest",
        total_requests: int | None,
        duration_seconds: float | None,
    ) -> "_PhaseWindow":
        self._tell(request.case.case_id, request.phase, "started")
        if request.case.arrival.open_loop:
            return await self._run_open_phase(request, total_requests, duration_seconds)
        return await self._run_closed_phase(request, total_requests, duration_seconds)

    def _tell(
        self, case_id: str, phase: str, event: str, window: dict[str, int] | None = None
    ) -> None:
        if self.on_phase is not None:
            self.on_phase(PhaseEvent(case_id, phase, event, time.time_ns(), window))

    async def _scrape(
        self,
        scraper: VllmMetricsScraper,
        marker: str,
        case_id: str,
        phase: str,
        writer: JsonlEventWriter,
        timeout_seconds: float | None = None,
    ) -> None:
        record = await scraper.scrape_async(
            marker=marker,
            case_id=case_id,
            phase=phase,
            timeout_seconds=timeout_seconds,
        )
        writer.append(record.to_record())

    def _trace_records(self) -> list[dict[str, Any]]:
        if self.traces is None:
            return []
        return self.traces.take_records(session_id=self.session.session_id)

    def _trace_window(self, case_id: str, phase: str) -> Any:
        if self.traces is None:
            return _no_trace_window()
        return self.traces.window(case_id, phase)

    def _track(self, call: Future[Any]) -> None:
        self._late_calls.track(call)

    def _untrack(self, call: Future[Any]) -> None:
        self._late_calls.untrack(call)

    def _running_calls(self) -> list[Future[Any]]:
        return self._late_calls.running()

    async def _wait_for_abandoned(self) -> "_AbandonedWait":
        return await self._late_calls.wait(self.config.timeout_seconds)

    def _scheduler(self, request: "_PhaseRequest") -> RequestScheduler:
        async def send(request_id: str, arrival: Arrival) -> None:
            await self._send(request_id, request, arrival)

        def drop(request_id: str, arrival: Arrival, reason: str) -> None:
            event = self._dropped_event(
                request_id=request_id, request=request, arrival=arrival, reason=reason
            )
            request.prompts.forget(arrival.index)
            request.writer.append(event.to_record())

        return RequestScheduler(
            case_id=request.case.case_id,
            phase=request.phase,
            arrival=request.case.arrival,
            concurrency=request.case.concurrency,
            seed=self.config.seed,
            overflow=self.config.overflow,
            drain_timeout=self._drain_timeout(),
            send=send,
            drop=drop,
            until=self._ending,
        )

    def _watch_stop_file(self) -> asyncio.Task[None] | None:
        """Watch for ``config.stop_file``; once it appears, ``_ending`` is set
        and the measured window ends as if its duration had run out."""
        if self.config.stop_file is None:
            return None
        path = Path(self.config.stop_file)
        ending = self._ending = asyncio.Event()

        async def watch() -> None:
            while not path.exists():
                await asyncio.sleep(STOP_FILE_POLL_SECONDS)
            self._ended_at_ns = time.time_ns()
            ending.set()

        return asyncio.create_task(watch())

    async def _run_closed_phase(
        self,
        request: "_PhaseRequest",
        total_requests: int | None,
        duration_seconds: float | None,
    ) -> "_PhaseWindow":
        window = await self._scheduler(request).closed(total_requests, duration_seconds)
        if self._ended_at_ns is not None:
            return _PhaseWindow(
                window.started_at_ns,
                self._ended_at_ns,
                window.drained_at_ns,
                stopped_early=True,
            )
        return _PhaseWindow(**asdict(window))

    async def _run_open_phase(
        self,
        request: "_PhaseRequest",
        total_requests: int | None,
        duration_seconds: float | None,
    ) -> "_PhaseWindow":
        window = await self._scheduler(request).open(total_requests, duration_seconds)
        return _PhaseWindow(
            **asdict(window), stopped_early=self._ended_at_ns is not None
        )

    async def _send(
        self, request_id: str, request: "_PhaseRequest", arrival: Arrival
    ) -> None:
        """Send one request and record it, or record that it was cancelled."""
        sent_at_ns = time.time_ns()
        export = self.config.export
        if export.trace_context != OFF:
            self._trace_ids[request_id] = new_trace_ids(export.sample_ratio)
        try:
            event, extras = await self._run_one_request(
                request_id=request_id, request=request, arrival=arrival
            )
        except asyncio.CancelledError:
            cancelled = self._cancelled_event(
                request_id=request_id,
                request=request,
                arrival=arrival,
                sent_at_ns=sent_at_ns,
            )
            request.writer.append(cancelled.to_record())
            request.prompts.forget(arrival.index)
            raise
        finally:
            self._trace_ids.pop(request_id, None)
        # Keep only the prompt's digest once its request is done.
        request.prompts.forget(arrival.index)
        request.writer.append(event.to_record(), extras)

    def _drain_timeout(self) -> float:
        if self.config.drain_timeout_seconds is not None:
            return self.config.drain_timeout_seconds
        return self.config.timeout_seconds

    def _request_fields(
        self,
        *,
        request_id: str,
        request: "_PhaseRequest",
        arrival: Arrival,
        prompt: Prompt,
        prompt_count: TokenCount,
        sent: bool = True,
    ) -> dict[str, Any]:
        """Fields every request event carries, whatever its outcome.

        ``prompt_count`` is the server's count when it reported one, an exact
        count made on the request's thread, or the planned size for a
        request that never completed. ``sent`` is False for a request that
        never went out, which therefore carried no ``X-Request-Id``.
        """
        case = request.case
        ids = self._trace_ids.get(request_id) if sent else None
        return {
            "session_id": self.session.session_id,
            "request_id": request_id,
            "x_request_id": self._x_request_id(request_id) if sent else None,
            "trace_id": ids.trace_id if ids is not None else None,
            "span_id": ids.span_id if ids is not None else None,
            "case_id": case.case_id,
            "phase": request.phase,
            "endpoint": redact_url(self.config.endpoint),
            "model": self.config.model,
            "engine": self.config.engine,
            "task": self.config.task,
            "concurrency": None if case.arrival.open_loop else case.concurrency,
            "max_in_flight": case.concurrency if case.arrival.open_loop else None,
            "target_input_tokens": case.input_tokens,
            "target_output_tokens": case.output_tokens,
            "stream": self.config.stream,
            "prompt_tokens": prompt_count.value,
            "prompt_token_source": prompt_count.source,
            "prompt_token_exact": prompt_count.exact,
            "arrival_mode": arrival.mode,
            "request_index": arrival.index,
            "intended_at_ns": arrival.intended_at_ns,
            "held_for_slot": arrival.held_for_slot,
            "in_flight_at_dispatch": arrival.in_flight_at_dispatch,
            "prompt_mode": request.prompts.spec.mode,
            "prompt_id": prompt.prompt_id,
            "prefix_group": prompt.prefix_group,
            "shared_prefix_tokens": prompt.shared_prefix_tokens,
            "prompt_digest": prompt.digest,
        }

    async def _run_one_request(
        self,
        *,
        request_id: str,
        request: "_PhaseRequest",
        arrival: Arrival,
    ) -> tuple[InferenceRequestEvent, dict[str, Any] | None]:
        """The request's event, and what an exporter may use beside it."""
        case = request.case
        prompt = request.prompts.take(arrival.index)
        ids = self._trace_ids.get(request_id)
        x_request_id = self._x_request_id(request_id)
        register = getattr(self.span_receiver, "register_request", None)
        if callable(register):
            register(x_request_id, trace_id=ids.trace_id if ids is not None else None)
        headers = (
            {TRACEPARENT: traceparent(ids, self.config.export.trace_context)}
            if ids is not None
            else None
        )
        on_sent, on_first_content = self._progress_records(request_id, request, arrival)
        call = self.request_executor.submit(
            self._call_and_count,
            prompt,
            partial(
                self.client.complete,
                prompt=prompt.text,
                output_tokens=case.output_tokens,
                stream=self.config.stream,
                stream_include_usage=self.config.stream_include_usage,
                request_id=x_request_id,
                headers=headers,
                on_sent=on_sent,
                on_first_content=on_first_content,
            ),
        )
        self._track(call)
        outcome = await asyncio.wrap_future(call)
        if outcome.error is None:
            try:
                event = self._ok_event(request_id, request, arrival, prompt, outcome)
                return event, outcome.extras
            except Exception as exc:
                outcome = replace(outcome, error=exc)
        event = self._failure_event(request_id, request, arrival, prompt, outcome)
        return event, outcome.extras

    def _progress_records(
        self, request_id: str, request: "_PhaseRequest", arrival: Arrival
    ) -> tuple[Callable[[int], None], Callable[[int], None]]:
        """Callbacks that record a request's send and its first content as
        they happen. The call runs on a pool thread, which only hands the
        stamp to the event loop; the loop builds and appends the record, so
        it lands before the request's ``infer.request`` record."""
        loop = asyncio.get_running_loop()
        writer = request.writer
        identity = {
            "session_id": self.session.session_id,
            "request_id": request_id,
            "x_request_id": self._x_request_id(request_id),
            "case_id": request.case.case_id,
            "phase": request.phase,
        }

        def append(record: dict[str, Any]) -> None:
            # A call a drain gave up on can outlive the capture's writer.
            if writer.is_open:
                writer.append(record)

        def sent(at_ns: int) -> None:
            event = InferenceDispatchEvent(
                **identity, intended_at_ns=arrival.intended_at_ns, started_at_ns=at_ns
            )
            append(event.to_record())

        def first_content(at_ns: int) -> None:
            append(
                InferenceFirstContentEvent(
                    **identity, first_content_at_ns=at_ns
                ).to_record()
            )

        def on_loop(callback: Callable[[int], None]) -> Callable[[int], None]:
            def call(at_ns: int) -> None:
                try:
                    loop.call_soon_threadsafe(callback, at_ns)
                except RuntimeError:  # the loop has closed: the run is over
                    pass

            return call

        return on_loop(sent), on_loop(first_content)

    def _call_and_count(
        self, prompt: Prompt, call: Callable[[], ChatCompletionResult]
    ) -> "_TimedCall":
        """Make the call, then any token counts it needs, on this pool thread.

        Counting a long prompt or answer takes milliseconds; on the event
        loop that time would delay every other request's dispatch.
        """
        outcome = _timed_call(call)
        result = outcome.result
        if self.export is not None:
            # Here, where the response is, so the event loop only copies a
            # fixed-size result for the exporters.
            outcome = replace(
                outcome,
                extras=self.export.request_extras(
                    prompt=prompt.text,
                    output=result.text if result is not None else None,
                    chunk_gaps_ms=(
                        result.chunk_interarrival_ms if result is not None else None
                    ),
                    error=outcome.error,
                ),
            )
        try:
            if result is None:
                return replace(outcome, prompt_count=prompt.count)
            output_count = _resolve_output_count(
                result.usage, result.text, self.token_counter
            )
            prompt_count = _server_prompt_count(result.usage) or prompt.count
        except Exception as exc:
            return replace(outcome, error=exc, prompt_count=prompt.planned_count)
        return replace(outcome, prompt_count=prompt_count, output_count=output_count)

    def _ok_event(
        self,
        request_id: str,
        request: "_PhaseRequest",
        arrival: Arrival,
        prompt: Prompt,
        outcome: "_TimedCall",
    ) -> InferenceRequestEvent:
        result = outcome.result
        output_count = outcome.output_count
        prompt_count = outcome.prompt_count
        assert result is not None and output_count and prompt_count
        total_tokens = _resolve_total_tokens(
            result.usage,
            prompt_count,
            output_count,
        )
        return InferenceRequestEvent(
            **self._request_fields(
                request_id=request_id,
                request=request,
                arrival=arrival,
                prompt=prompt,
                prompt_count=prompt_count,
            ),
            started_at_ns=result.started_at_ns,
            ended_at_ns=result.ended_at_ns,
            dispatch_lag_ms=_lag_ms(arrival, result.started_at_ns),
            status="ok",
            e2e_latency_ms=result.e2e_latency_ms,
            ttft_ms=result.ttft_ms,
            first_chunk_latency_ms=result.first_chunk_latency_ms,
            chunk_interarrival_ms=result.chunk_interarrival_ms,
            output_tokens=output_count.value,
            output_token_source=output_count.source,
            output_token_exact=output_count.exact,
            total_tokens=total_tokens,
            finish_reason=result.finish_reason,
            response_id=result.response_id,
            system_fingerprint=result.system_fingerprint,
            http_status=result.http_status,
        )

    def _failure_event(
        self,
        request_id: str,
        request: "_PhaseRequest",
        arrival: Arrival,
        prompt: Prompt,
        outcome: "_TimedCall",
    ) -> InferenceRequestEvent:
        error = outcome.error
        assert error is not None
        status, http_status = classify_failure(error)
        return InferenceRequestEvent(
            **self._request_fields(
                request_id=request_id,
                request=request,
                arrival=arrival,
                prompt=prompt,
                prompt_count=outcome.prompt_count or prompt.planned_count,
            ),
            started_at_ns=outcome.started_at_ns,
            ended_at_ns=outcome.ended_at_ns,
            dispatch_lag_ms=_lag_ms(arrival, outcome.started_at_ns),
            status=status,
            e2e_latency_ms=outcome.elapsed_ms,
            ttft_ms=None,
            first_chunk_latency_ms=None,
            error_type=type(error).__name__,
            error_message=safe_error(str(error), secrets=(self.config.api_key,)),
            http_status=http_status,
        )

    def _cancelled_event(
        self,
        *,
        request_id: str,
        request: "_PhaseRequest",
        arrival: Arrival,
        sent_at_ns: int,
    ) -> InferenceRequestEvent:
        """A request still running when the drain deadline passed."""
        prompt = request.prompts.take(arrival.index)
        return InferenceRequestEvent(
            **self._request_fields(
                request_id=request_id,
                request=request,
                arrival=arrival,
                prompt=prompt,
                prompt_count=prompt.planned_count,
            ),
            started_at_ns=sent_at_ns,
            ended_at_ns=time.time_ns(),
            dispatch_lag_ms=_lag_ms(arrival, sent_at_ns),
            status="cancelled",
            e2e_latency_ms=None,
            ttft_ms=None,
            first_chunk_latency_ms=None,
            error_message="still in flight when the drain deadline passed",
        )

    def _dropped_event(
        self,
        *,
        request_id: str,
        request: "_PhaseRequest",
        arrival: Arrival,
        reason: str,
    ) -> InferenceRequestEvent:
        """A request that was never sent; ``reason`` says why.

        The in-flight limit turned it away, or it was still waiting for a
        slot when the drain deadline passed.
        """
        prompt = request.prompts.take(arrival.index)
        now_ns = time.time_ns()
        return InferenceRequestEvent(
            **self._request_fields(
                request_id=request_id,
                request=request,
                arrival=arrival,
                prompt=prompt,
                prompt_count=prompt.planned_count,
                sent=False,
            ),
            started_at_ns=now_ns,
            ended_at_ns=now_ns,
            status="dropped",
            e2e_latency_ms=None,
            ttft_ms=None,
            first_chunk_latency_ms=None,
            error_message=reason,
        )


@dataclass(frozen=True)
class _PhaseRequest:
    """What every request of one case phase shares."""

    case: WorkloadCase
    writer: JsonlEventWriter
    prompts: PromptSource
    phase: str


@dataclass(frozen=True)
class _TimedCall:
    """A client call timed on the thread that made it, whatever its outcome."""

    started_at_ns: int
    ended_at_ns: int
    elapsed_ms: float
    result: ChatCompletionResult | None = None
    error: Exception | None = None
    prompt_count: TokenCount | None = None
    output_count: TokenCount | None = None
    # What the exporters need beyond the record; None when nothing exports.
    extras: dict[str, Any] | None = None


def _timed_call(call: Callable[[], ChatCompletionResult]) -> _TimedCall:
    """Run ``call`` on a pool thread; time starts when the thread picks it up.

    Timing a failure from before the pool would add any wait for a free
    thread to its dispatch lag in one place and not the other; a successful
    call is already timed by the client on its own thread.
    """
    started_at_ns = time.time_ns()
    started = time.perf_counter()
    try:
        result = call()
    except Exception as exc:
        return _TimedCall(
            started_at_ns,
            time.time_ns(),
            (time.perf_counter() - started) * 1000.0,
            error=exc,
        )
    return _TimedCall(
        started_at_ns,
        time.time_ns(),
        (time.perf_counter() - started) * 1000.0,
        result=result,
    )


@dataclass(frozen=True)
class _PhaseWindow:
    """When a phase's arrivals ran and when its last request finished.

    The window is when requests arrive: until the duration ends, or until
    the last scheduled or counted request is sent. The drain follows, until
    every request has finished or the drain deadline has passed, when the
    requests still running are cancelled and the open-loop arrivals still
    waiting for a slot are dropped.
    """

    started_at_ns: int
    window_ended_at_ns: int
    drained_at_ns: int
    scheduled_arrivals: int | None = None
    # Where the schedule's observation window ends, from the phase start: the
    # duration, or one whole slot after the last counted arrival.
    scheduled_endpoint_offset_ns: int | None = None
    # The stop file ended the window before its duration ran out.
    stopped_early: bool = False

    def times(self) -> dict[str, int]:
        return {
            "started_at_ns": self.started_at_ns,
            "window_ended_at_ns": self.window_ended_at_ns,
            "drained_at_ns": self.drained_at_ns,
        }

    def to_record(
        self,
        *,
        session_id: str,
        request: _PhaseRequest,
        drain_timeout_seconds: float,
        abandoned: _AbandonedWait,
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "event_type": "infer.phase_window",
            "session_id": session_id,
            "case_id": request.case.case_id,
            "phase": request.phase,
            "arrival_mode": request.case.arrival.mode,
            "started_at_ns": self.started_at_ns,
            "window_ended_at_ns": self.window_ended_at_ns,
            "drained_at_ns": self.drained_at_ns,
            "drain_timeout_seconds": drain_timeout_seconds,
            "scheduled_arrivals": self.scheduled_arrivals,
            "scheduled_endpoint_offset_ns": self.scheduled_endpoint_offset_ns,
            "stopped_early": self.stopped_early,
            "prompts_digest": request.prompts.digest(),
            "abandoned_requests": abandoned.to_record(),
        }


async def _wait_for(task: asyncio.Task[Any], timeout: float | None = None) -> bool:
    """Wait for a helper task; True once it has finished.

    ``await task`` would re-raise the CancelledError of a task that
    ``asyncio.run`` has already cancelled (a Ctrl+C on Python 3.10 cancels
    every task of the run at once) and abort the ``finally`` doing the
    waiting. A finished task's own failure is still raised, so a bug in a
    helper is not hidden.
    """
    done, _pending = await asyncio.wait({task}, timeout=timeout)
    if task in done and not task.cancelled():
        task.result()
    return task in done


class _CtrlC:
    """Whether a Ctrl+C reached the run, even if its KeyboardInterrupt did not.

    While async event-loop work runs (``async_mode``), the first SIGINT records
    the press and schedules cancellation of the main task via
    ``loop.call_soon_threadsafe`` instead of raising ``KeyboardInterrupt``
    synchronously into ``BaseEventLoop._run_once`` (which on Python 3.13+ can
    drop a popped ``Handle(Task.__step)`` and hang ``Runner.close``). A second
    SIGINT while in async mode raises ``KeyboardInterrupt`` immediately.

    During synchronous work (outside ``async_mode`` or inside ``sync_mode``),
    the handler records ``pressed = True`` and raises ``KeyboardInterrupt`` at
    once. If Python drops that exception in a weakref callback or ``__del__``,
    ``check()`` still ends the run.
    """

    def __init__(self) -> None:
        self.pressed = False
        self._installed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._main_task: asyncio.Task[Any] | None = None
        self._async_presses = 0
        self._cancelled_task = False

    def handler(self, _signum: int, _frame: FrameType | None) -> None:
        self.pressed = True
        loop = self._loop
        task = self._main_task
        if loop is not None and task is not None and not task.done():
            self._async_presses += 1
            if self._async_presses == 1:
                if not self._cancelled_task:
                    self._cancelled_task = True
                    try:
                        loop.call_soon_threadsafe(self._cancel_main_task, task)
                    except RuntimeError:
                        raise KeyboardInterrupt
                return
        raise KeyboardInterrupt

    @staticmethod
    def _cancel_main_task(task: asyncio.Task[Any]) -> None:
        if not task.done():
            task.cancel()

    def check(self) -> None:
        """Raise the KeyboardInterrupt of a press that was lost."""
        if self.pressed:
            raise KeyboardInterrupt

    @contextmanager
    def async_mode(self) -> Iterator[None]:
        """Cancel the running task on the first SIGINT and wire wakeup_fd."""
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        prior_fd: int | None = None
        try:
            self._loop = loop
            self._main_task = task
            self._async_presses = 0
            self._cancelled_task = False
            if (
                self._installed
                and threading.current_thread() is threading.main_thread()
            ):
                csock = getattr(loop, "_csock", None)
                if csock is not None:
                    try:
                        fd = csock.fileno()
                        if fd >= 0:
                            prior_fd = signal.set_wakeup_fd(
                                fd, warn_on_full_buffer=False
                            )
                    except (AttributeError, ValueError, OSError):
                        prior_fd = None
            self.check()
            yield
        finally:
            self._loop = None
            self._main_task = None
            if prior_fd is not None:
                try:
                    signal.set_wakeup_fd(prior_fd)
                except (ValueError, OSError):
                    pass

    @contextmanager
    def sync_mode(self) -> Iterator[None]:
        """Suspend async cancellation so SIGINT raises KeyboardInterrupt at once."""
        prev_loop = self._loop
        prev_task = self._main_task
        self._loop = None
        self._main_task = None
        try:
            yield
        finally:
            if not self.pressed:
                self._loop = prev_loop
                self._main_task = prev_task


@contextmanager
def _ctrl_c_raises(ctrl_c: _CtrlC) -> Iterator[None]:
    """Install ``ctrl_c.handler`` across ``asyncio.run`` on every Python.

    ``asyncio.run`` installs its own SIGINT handler only when SIGINT is still
    ``signal.default_int_handler``. Installing ``ctrl_c.handler`` lets the run
    cancel the main task cleanly during async awaits (``async_mode``), raise
    ``KeyboardInterrupt`` immediately during synchronous shutdown steps
    (``sync_mode`` and outside ``async_mode``), and record every press in
    ``ctrl_c.pressed``. Off the main thread, or under another handler, it does
    nothing.
    """
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGINT) is not signal.default_int_handler
    ):
        yield
        return
    signal.signal(signal.SIGINT, ctrl_c.handler)
    ctrl_c._installed = True
    try:
        yield
    finally:
        ctrl_c._installed = False
        signal.signal(signal.SIGINT, signal.default_int_handler)


@contextmanager
def _ctrl_c_held() -> Iterator[None]:
    """Hold a Ctrl+C back until the block ends, then deliver it.

    The held signal goes to the handler that was in place, which during a
    run raises KeyboardInterrupt (``_ctrl_c_raises``). A second Ctrl+C goes
    to it at once, so a write stuck in the block can still be broken off.
    Off the main thread, where no handler can be set, or under a handler
    not set from Python, the block runs as is.
    """
    previous = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or previous is None:
        yield
        return
    presses: list[int] = []

    def hold(signum: int, _frame: FrameType | None) -> None:
        presses.append(signum)
        if len(presses) > 1:
            signal.signal(signal.SIGINT, previous)
            signal.raise_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, hold)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if len(presses) == 1:
            signal.raise_signal(signal.SIGINT)


@asynccontextmanager
async def _no_trace_window() -> AsyncIterator[None]:
    yield None


def _trace_settings(trace: TraceCaptureConfig | None) -> dict[str, Any] | None:
    """What the profiler-trace observer was asked to capture, or None."""
    if trace is None:
        return None
    return {
        "mode": trace.mode,
        "phase": trace.phase,
        "control_url": redact_url(trace.control_url),
        "max_seconds": trace.max_seconds,
        "max_bytes": trace.max_bytes,
        "detail": trace.detail,
    }


def _stop_status(exc: BaseException) -> str:
    if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError)):
        return SESSION_STATUS_INTERRUPTED
    return SESSION_STATUS_INCOMPLETE


def _lag_ms(arrival: Arrival, sent_at_ns: int) -> float:
    return (sent_at_ns - arrival.intended_at_ns) / 1_000_000.0


def _check_span_file(config: ProfileConfig) -> None:
    """Refuse a span file another writer or reader of the run owns.

    The artifact, a file in the textfile collector's directory, or one the
    vLLM execution import reads: each would be written over or read as
    something it is not.
    """
    span_file = config.export.otlp_file
    if span_file is None:
        return
    target = Path(span_file).resolve()
    if _same_path(target, Path(config.output_path)):
        raise ValueError(
            f"--otlp-file {span_file} is the artifact, or differs from it only "
            "in case; choose another path"
        )
    for flag, directory in (
        ("--prometheus-textfile-dir", config.export.prometheus_textfile_dir),
        ("--vllm-execution-dir", config.vllm_execution_dir),
    ):
        if directory is not None and any(
            _same_path(parent, Path(directory)) for parent in target.parents
        ):
            raise ValueError(
                f"--otlp-file {span_file} is inside {flag} {directory}; "
                "choose a path of its own"
            )


def _same_path(a: Path, b: Path) -> bool:
    """Whether two paths may name one file or directory.

    The same inode when both exist. Otherwise the resolved paths compared
    ignoring case, since a case-insensitive disk (macOS's default) folds
    it: two names that differ only in case are taken as one everywhere.
    """
    try:
        return os.path.samefile(a, b)
    except OSError:
        return str(a.resolve()).casefold() == str(b.resolve()).casefold()


# How long closing the exporters may take after Ctrl+C, at most; otherwise
# --otlp-flush-timeout (5 s). They finish what is queued, then freeze.
EXPORT_INTERRUPT_CLOSE_SECONDS = 2.0


# A before description older than this, by the server's clock, gets a warning.
_STALE_DESCRIPTION_SECONDS = 3600.0
# The server declined the request: rate limited or overloaded.
REJECTED_HTTP_STATUSES = frozenset({429, 503})
# How long the finished run waits for the vLLM execution hook to seal its open
# segments (a heartbeat per second confirms it) before importing the log.
EXECUTION_FLUSH_TIMEOUT_SECONDS = 10.0
STOP_FILE_POLL_SECONDS = 0.1


def classify_failure(exc: BaseException) -> tuple[str, int | None]:
    """Return the request status for a failure and its HTTP status, if any.

    urllib wraps every error from connecting and sending in ``URLError``.
    A failure inside ``connect()``, before any byte of the request was sent,
    is ``unreachable``: the server never saw the request. A failure while
    sending, or a reset or close before the response's status line, is
    ``delivery_unknown``: the server may have received it. After the status
    line the server has answered, so a reset is the answer it gave: an
    ``error`` (or ``rejected``) with that status. A timeout while waiting
    for the response, or a read that stalls, is ``timeout``. Redirects are
    not followed, so a 3xx is an ``error``.
    """
    http_status = (
        exc.status
        if isinstance(
            exc, (EndpointHTTPError, CutResponseError, RequestDeadlineExceeded)
        )
        else None
    )
    if http_status in REJECTED_HTTP_STATUSES:
        return "rejected", http_status
    if isinstance(exc, NoResponseError):
        return "delivery_unknown", None
    if isinstance(exc, urllib.error.URLError) and not isinstance(
        exc, urllib.error.HTTPError
    ):
        if isinstance(exc.reason, ConnectError):
            return "unreachable", None
        return "delivery_unknown", None
    if isinstance(exc, TimeoutError):
        return "timeout", http_status
    return "error", http_status


def run_profile(
    config: ProfileConfig, *, on_warning: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Run an inference profile from a resolved config."""
    return InferenceProfiler(config, on_warning=on_warning).run()


def _server_prompt_count(usage: dict[str, Any] | None) -> TokenCount | None:
    if usage and isinstance(usage.get("prompt_tokens"), int):
        return TokenCount(
            value=int(usage["prompt_tokens"]),
            source="server_usage",
            exact=True,
        )
    return None


def _resolve_output_count(
    usage: dict[str, Any] | None,
    text: str,
    counter: TokenCounter,
) -> TokenCount:
    if usage and isinstance(usage.get("completion_tokens"), int):
        return TokenCount(
            value=int(usage["completion_tokens"]),
            source="server_usage",
            exact=True,
        )
    return counter.count_text(text)


def _resolve_total_tokens(
    usage: dict[str, Any] | None,
    prompt: TokenCount,
    output: TokenCount,
) -> int | None:
    if usage and isinstance(usage.get("total_tokens"), int):
        return int(usage["total_tokens"])
    return prompt.value + output.value
