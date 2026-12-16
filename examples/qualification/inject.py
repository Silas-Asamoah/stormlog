"""``inject``: run a victim, inject a plan's episodes, and write the truth.

One run (#221 design A.4) against a server someone else launched:

1. The victim starts (``examples.qualification.victim``) and the reference
   channel is polled every second.
2. **Priming**, then the priming check: the victim's median cached fraction
   over the last 10 s must be at least 0.9, or every episode of the run is
   a protocol failure.
3. **Baseline**, measured for recovery's thresholds.
4. **Episodes** in the plan's order. Each starts once the previous one's
   recovery has held, and no sooner than its minimum; a recovery timeout
   skips the rest, which are published as not actuated.
5. **Final recovery**, then the victim is stopped, and every attempted
   episode's ``stormlog.qualify.injection/1`` record is written with its
   four validity layers and status. The run is published atomically.

The harness never launches the server: it is given the server's URL, the
pid of each role it may pulse, and the hook directory the server writes.
"""

from __future__ import annotations

import hashlib
import json
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from stormlog.infer.correlation_codec import expand_inference_records
from stormlog.infer.host_clock import host_boot_id, wall_clock_domain
from stormlog.infer.qualify.ground_truth import (
    Expectation,
    Impact,
    Injection,
    Interval,
    Neutral,
    PhaseWindow,
    RunRecord,
    Times,
    Validity,
    assess_impact,
    decide_status,
    is_aligned,
    write_injections,
    write_run,
)
from stormlog.infer.qualify.recovery import (
    DOSE_CHECK_TOO_LONG_PER_HOLD,
    SECOND,
    START,
    TIMEOUT,
    WAIT,
    Actions,
    Baseline,
    Check,
    Context,
    GapStats,
    Signals,
    Thresholds,
    Timing,
    added_mechanisms,
    dose_check_rates,
    effect_timing,
    engine_stalled,
    never_longer,
    next_episode,
    observation_of,
    priming_check,
    realization,
    recovery_blocked,
)
from stormlog.infer.server_clock import client_clock_domain
from stormlog.infer.vllm_telemetry import VllmScrapeRecord

from .capture import capture_window
from .catalog import CAPTURE, NEIGHBOR, OUTAGE, PULSE, TP_TYPES, TRANSFER
from .fake_engine.process import _environment
from .neighbor import Neighbor
from .outages import OUTAGES, OutageCollector
from .outcomes import Slo, count_outcomes
from .plan import POLL_SECONDS, EpisodePlan, Plan
from .pulser import ContinuedByOther, Pulser, Target, handle_termination
from .reference import ReferenceChannel
from .run_dir import RunDirectory
from .short import ShortPredicate
from .transfer import peer_traffic, worker_pids
from .victim import read_marker

MARKER_TIMEOUT_SECONDS = 120.0
# The most record lag engine_stalled is allowed, however late the baseline's
# records came: 10 s, and no more than a tenth of the recovery timeout. A
# p99 of a minute (a buffered hook, a poll thread stalled for a while) would
# otherwise let a hung engine start the next episode (close-221-delta, N3).
RECORD_LAG_CAP_SECONDS = 10.0
# After its stop file appears the victim drains (its --timeout at most) and
# runs its post-run imports; past this it is interrupted instead.
VICTIM_STOP_SECONDS = 180.0
# How long an interrupted victim gets to record its end before it is killed.
VICTIM_INTERRUPT_SECONDS = 60.0
# How long the finish waits for the reference poller to stop; one still
# running then is abandoned, and the run says so.
POLLER_JOIN_SECONDS = 10.0
# The longest single sleep of the run's waits: CPython runs a Python signal
# handler only between bytecodes, so a signal that lands just before a
# sleep's syscall begins is acted on once that sleep returns.
SLEEP_SLICE_SECONDS = 0.1


def neighbor_name(run_id: str, index: int) -> str:
    """An opaque name for a run's ``index``-th neighbor: its request IDs reach
    the hook log a diagnosed configuration may import, so they must not give
    away the episode order (C.4)."""
    return hashlib.sha256(f"{run_id}:{index}".encode()).hexdigest()[:12]


def victim_prefix(run_id: str) -> str:
    """The victim's request IDs, as vLLM names them: the victim runs under the
    run's own label, so its artifact names the run its truth belongs to."""
    return f"chatcmpl-stormlog-{run_id}-"


@dataclass(frozen=True)
class Server:
    """The server under test, as the harness is given it."""

    base_url: str
    model: str
    hook_root: Path
    # Role (engine_core, api_server, sidecar, ...) -> the process it may
    # pulse, named by pid and start time when the run began.
    targets: dict[str, Target] = field(default_factory=dict)

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/v1/chat/completions"


@dataclass
class _Attempt:
    """An episode as it ran, before its status can be decided."""

    index: int
    plan: EpisodePlan
    actions: Actions
    action_onset_ns: int
    action_end_ns: int
    actuated: bool
    injected: dict[str, Any]
    timing: Timing
    decision: str
    realized: bool
    checks: list[dict[str, Any]]
    clean_since_ns: int
    actions_record: list[dict[str, Any]] = field(default_factory=list)
    # Mechanisms realized beyond the label's (A.4), as "kind@component".
    added: tuple[str, ...] = ()
    observation: str | None = None


@dataclass
class _Progress:
    """What a run has done so far, kept as it goes, so that a run that fails
    part way still publishes every episode it attempted."""

    started_ns: int
    attempts: list[_Attempt] = field(default_factory=list)
    measured_start: int | None = None
    priming_end: int | None = None
    baseline_end: int | None = None
    final_start: int | None = None
    priming: tuple[bool, float | None] = (False, None)
    failure: str | None = None
    # What was measured of the baseline for the rules, for run.json.
    baseline_checks: dict[str, Any] = field(default_factory=dict)

    def windows(self, now: int) -> _Windows:
        start = self.measured_start or self.started_ns
        priming_end = self.priming_end or start
        baseline_end = self.baseline_end or priming_end
        return _Windows(
            start,
            priming_end,
            baseline_end,
            self.final_start or now,
            now,
            self.baseline_checks,
        )

    def protocol_failure(self) -> str | None:
        if self.failure is not None:
            return self.failure
        return None if self.priming[0] else "priming_check_failed"


@dataclass(frozen=True)
class _Windows:
    """The run's own windows, on the victim's clock."""

    measured_start: int
    priming_end: int
    baseline_end: int
    final_start: int
    measured_end: int
    baseline_checks: Mapping[str, Any] = field(default_factory=dict)

    def run_record(
        self, run_id: str, clock_domain: str | None, failure: str | None
    ) -> RunRecord:
        return RunRecord(
            run_id=run_id,
            clock_domain=clock_domain,
            measured=Interval(self.measured_start, self.measured_end),
            priming=Interval(self.measured_start, self.priming_end),
            baseline=Interval(self.priming_end, self.baseline_end),
            final_recovery=Interval(self.final_start, self.measured_end),
            protocol_failure=failure,
            baseline_checks=self.baseline_checks,
        )


class InjectionRun:
    """One injection run."""

    def __init__(
        self,
        plan: Plan,
        directory: RunDirectory,
        server: Server,
        victim_arguments: Sequence[str] = (),
        *,
        poll_seconds: float = POLL_SECONDS,
        clock: Callable[[], int] = time.time_ns,
    ) -> None:
        self.plan = plan
        self.directory = directory
        self.server = server
        self.victim_arguments = list(victim_arguments)
        self.poll_seconds = poll_seconds
        self.clock = clock
        self.thresholds: Thresholds = plan.recovery_thresholds()
        self.channel: ReferenceChannel | None = None
        # The run's own failure, if it had one (episodes' are in the truth).
        self.failure: str | None = None
        # The published run directory, once there is one.
        self.published: Path | None = None
        # Why no episode can be judged, if none can: the run's own failure,
        # or its protocol check's.
        self.protocol_failure: str | None = None
        # What the harness gave up on while it finished, also in
        # ``probes/harness-notes.jsonl``: a run published despite them.
        self.notes: list[str] = []
        # Reentrant: on 3.14 a Ctrl+C handled just as ``with self._lock:``
        # takes it can leave it held, and the finish takes it again on the
        # same thread. Only the poller can then wait on it, and the finish
        # waits for the poller ``POLLER_JOIN_SECONDS`` at most, noting it.
        self._lock = threading.RLock()
        self._stop_polling = threading.Event()
        self._closed = False
        # The current episode's pulser, if it pulses, and an episode a
        # signal or Ctrl+C interrupted mid-action: (its index, what was done).
        self._pulser: Pulser | None = None
        self._interrupted: tuple[int, dict[str, Any]] | None = None
        # How late a step's record may reach the channel: at least a poll
        # period, until the baseline measures it.
        self._record_lag_ns = int(poll_seconds * SECOND)
        self._recent: deque[VllmScrapeRecord] = deque(
            maxlen=self.thresholds.window_ns // max(1, self._record_lag_ns) + 2
        )
        self._predicate: ShortPredicate | None = None
        self.collector: OutageCollector | None = None

    # ------------------------------------------------------------ the run

    def execute(self) -> Path:
        """Run the plan; return the published run directory. Whatever ends
        the run, every episode it attempted is written and published: an
        episode whose actuation raised is not actuated, and a run that fails
        or is interrupted records why in its run record (``self.failure``).
        An interruption is re-raised once the run is published: SIGTERM and
        SIGHUP become one from the start, not only once a pulser exists.

        Raises:
            FileExistsError: when the label is taken, by a published run or a
                partial one: nothing of either is touched.
        """
        if self.directory.final.exists() or self.directory.partial.exists():
            # Refused before anything starts; a run given the label
            # meanwhile is told apart by its nonce (close-221-final).
            raise FileExistsError(self.directory.label)
        handle_termination()
        poller = threading.Thread(target=self._poll_loop, name="reference", daemon=True)
        progress = _Progress(self.clock())
        victim: subprocess.Popen[bytes] | None = None
        held = _HeldSignals()
        try:
            try:
                # Signals are passed on until ``holding`` is set, and noted
                # after. Each way out of the episodes sets it first, by a
                # plain attribute store. CPython runs a Python signal handler
                # only where it checks for pending calls: a call (a frame's
                # RESUME), a backward jump, a C call's return, and, on 3.10,
                # the jump into an except block. From 3.11 nothing between
                # this except's match and its store is a check, so a signal
                # handled before the store raises into it, and one after is
                # noted. On 3.10 one handled as the inner except is entered
                # raises past it into the outer one; a passed-on signal sets
                # ``holding`` itself (_pass_on), so a further one, handled as
                # the outer except is entered, is noted. Either way the run
                # is published. Its directory is made inside the try too, so
                # a signal while the run sets up is published, not left in
                # .partial.
                held.__enter__()
                self._set_up(poller)
                victim = self._start_victim()
                self._episodes(victim, progress)
                held.holding = True
            except BaseException as error:
                held.holding = True
                if not isinstance(error, Exception) or not self.directory.owned():
                    # An interruption, published below; or a run that never
                    # claimed its label, with nothing of its own to publish.
                    raise
                progress.failure = f"run_failed: {error!r}"  # the run's own failure
        except BaseException:
            held.holding = True
            # Interrupted: publish what was done, then go on ending. Only a
            # directory this run claimed is published: before the claim, or
            # with the label another run's, there is nothing of this run's.
            progress.failure = "interrupted"
            if self.directory.owned():
                self._finish(victim, poller, progress, held)
            else:
                held.__exit__()
            raise
        published, signum = self._finish(victim, poller, progress, held)
        if signum is not None:
            _act_on(signum)
        return published

    def _set_up(self, poller: threading.Thread) -> None:
        """The run's directory, its plan, the reference channel and its
        poller."""
        directory = self.directory.create()
        (directory.truth / "plan.json").write_text(
            json.dumps(self.plan.to_record(), indent=2, sort_keys=True)
        )
        if any(e.type in TP_TYPES for e in self.plan.episodes):
            worker_pids(self.server.targets)
        if any(e.row.method == OUTAGE for e in self.plan.episodes):
            reserved = (
                "--otlp-endpoint",
                "--otlp-file",
                "--otlp-header",
                "--otlp-probe-interval",
            )
            if any(arg.split("=")[0] in reserved for arg in self.victim_arguments):
                raise ValueError(
                    "outage plans manage the victim's OTLP destination and probe interval"
                )
            self.collector = OutageCollector(directory.reference / "collector.jsonl")
            self.collector.start()
            self.victim_arguments.extend(
                [
                    "--otlp-endpoint",
                    f"http://{self.collector.address}",
                    "--otlp-probe-interval",
                    "1",
                ]
            )
        self.channel = self._channel()
        _start_unsignalled(poller)

    def _finish(
        self,
        victim: subprocess.Popen[bytes] | None,
        poller: threading.Thread,
        progress: _Progress,
        held: _HeldSignals,
    ) -> tuple[Path, int | None]:
        """Stop the victim, write the truth and publish the run, with
        SIGTERM, SIGHUP and SIGINT held: one that arrives meanwhile cuts the
        victim's drain short, and is returned to act on once the run is
        published, so it can't leave the run half written."""
        with held:
            try:
                if victim is not None:
                    self._stop_victim(victim, held)
            finally:
                if self.collector is not None:
                    self.collector.stop()
            if held.received and progress.failure is None:
                # The victim's drain was cut short: its artifact isn't whole.
                progress.failure = "interrupted"
            self._close_channel()
            if poller.ident is not None:  # started
                self._stop_poller(poller)
            if self.channel is not None:
                # The hook log the replay cuts by first-seen time, in the truth.
                self.channel.tailer.copy_to(self.directory.reference / "hook")
            self.failure = progress.failure
            self.protocol_failure = progress.protocol_failure()
            self._write_truth(progress)
            published = self.published = self.directory.publish()
        return published, held.received[0] if held.received else None

    def _stop_poller(self, poller: threading.Thread) -> None:
        """Wait for the poller to stop. One still running after
        ``POLLER_JOIN_SECONDS`` (waiting on the run's lock, which a Ctrl+C
        on 3.14 can leave held) is abandoned, and the run says so."""
        poller.join(timeout=POLLER_JOIN_SECONDS)
        if poller.is_alive():
            note = (
                "the reference poller did not stop; abandoned after "
                f"{POLLER_JOIN_SECONDS:g} s"
            )
            self.notes.append(note)
            with (self.directory.probes / "harness-notes.jsonl").open("a") as handle:
                handle.write(json.dumps({"at_ns": time.time_ns(), "note": note}) + "\n")

    def _episodes(self, victim: subprocess.Popen[bytes], progress: _Progress) -> None:
        t0 = progress.measured_start = self._wait_for_measured(victim)
        t = self.plan.timeline
        priming_end = progress.priming_end = t0 + int(t.priming * SECOND)
        self._sleep_until(priming_end)
        progress.priming = priming_check(self._signals(), self.clock(), self.thresholds)
        baseline_end = progress.baseline_end = priming_end + int(t.baseline * SECOND)
        self._sleep_until(baseline_end)
        baseline = self._measure_baseline(priming_end, baseline_end)
        progress.baseline_checks = _baseline_checks(baseline, self.thresholds)
        self._measure_record_lag(priming_end, baseline_end)
        # The baseline itself is the first episode's clean time.
        self._run_episodes(baseline, priming_end, progress.attempts)
        progress.final_start = self.clock()
        self._sleep_for(t.final_recovery)

    def _measure_baseline(self, start_ns: int, end_ns: int) -> Baseline:
        """The baseline, measured with the plan's thresholds: its long-gap
        factor sets which gaps are long, and the cap which are too long."""
        return Baseline.measure(self._signals(), start_ns, end_ns, self.thresholds)

    def _run_episodes(
        self, baseline: Baseline, clean_since: int, attempts: list[_Attempt]
    ) -> None:
        for index, episode in enumerate(self.plan.episodes):
            attempt = self._attempt(index, episode, baseline, clean_since)
            attempts.append(attempt)
            if attempt.decision == TIMEOUT:
                break
            # Clean from the start of the recovery hold: the effect's end.
            clean_since = attempt.timing.end_ns or self.clock()

    def _attempt(
        self, index: int, episode: EpisodePlan, baseline: Baseline, clean_since: int
    ) -> _Attempt:
        # An episode starts only once its clean time has passed (alignment).
        self._sleep_until(clean_since + int(self.plan.timeline.min_clean * SECOND))
        predicate = None
        if episode.type.startswith("S-"):
            predicate = ShortPredicate(
                episode.row.expects[0].kind,
                baseline,
                self.thresholds.window_ns,
                int(self.poll_seconds * SECOND),
            )
            with self._lock:
                for record in self._recent:
                    predicate.observe(record, warmup=True)
                self._predicate = predicate
        started, started_mono = self.clock(), time.monotonic_ns()
        self._pulser = None
        try:
            actions, actuated, injected = self._actuate(index, episode)
        except Exception as error:  # a failed actuation: not actuated, on record
            actions, actuated = Actions(), False
            injected = self._failed(episode, error)
        except BaseException:
            # Interrupted mid-action: what was done goes on record before the
            # run is published, then the interruption goes on.
            done = {**self._done_so_far(episode), "interrupted": True}
            self._interrupted = (index, done)
            raise
        ended, ended_mono = self.clock(), time.monotonic_ns()
        result = "ok" if actuated else str(injected.get("error", "failed"))
        actions_record = [
            {"kind": f"{episode.row.method}_start", "at_wall_ns": started,
             "at_mono_ns": started_mono, "result": "ok"},
            {"kind": f"{episode.row.method}_end", "at_wall_ns": ended,
             "at_mono_ns": ended_mono, "result": result},
        ]  # fmt: skip
        # The action's own span: a twin's realization is judged over all of
        # it, and a null run's slot is it.
        actions = replace(actions, action_end_ns=ended, slot_ns=(started, ended))
        onset = _action_onset(actions, started)
        decision, timing = self._recover(episode, baseline, actions, onset, ended)
        injected = {**injected, "recovery_lateness_ns": _lateness(timing, ended)}
        if predicate is not None:
            with self._lock:
                self._predicate = None
            injected["predicate"] = predicate.record()
        if episode.row.method == PULSE:
            self._mark_landings(injected)
        context = Context(
            self._signals(), baseline, actions, onset, self.clock(), self.thresholds
        )
        if episode.row.method == OUTAGE:
            assert self.collector is not None
            evidence = self.collector.evidence()
            injected.update(evidence)
            realized = evidence["affected_exports"] > 0
            checks = [
                Check("export_during_outage", realized, evidence["affected_exports"])
            ]
        else:
            realized, checks = realization(episode.type, context, timing)
        blocked = recovery_blocked(episode.type, context) if decision == TIMEOUT else ()
        if blocked:
            # Not just a timeout: recovery could never hold (N0).
            injected = {**injected, "recovery_blocked": list(blocked)}
        return _Attempt(
            index, episode, actions, onset, ended, actuated, injected, timing,
            decision, realized, [check.to_record() for check in checks], clean_since,
            actions_record, added_mechanisms(episode.type, checks),
            observation_of(checks),
        )  # fmt: skip

    def _failed(self, episode: EpisodePlan, error: Exception) -> dict[str, Any]:
        """What an actuation that raised did, with its error. A pulse someone
        continued before its stop was seen is named, as one continued during
        its hold is (gate-221, F2): the episode's actuation reads
        interrupted_by_other, not failed."""
        injected = {**self._done_so_far(episode), "error": repr(error)}
        pulses = injected.get("pulses") or []
        if isinstance(error, ContinuedByOther) and pulses:
            injected["interrupted_by_other"] = [len(pulses) - 1]
        return injected

    def _done_so_far(self, episode: EpisodePlan) -> dict[str, Any]:
        """What an episode cut short did: its dose, the pulses that
        completed before a failure or an interruption (each continued), and
        the one it cut short, if any, marked ``completed: false``."""
        done: dict[str, Any] = {
            "method": episode.row.method,
            "dose": dict(episode.dose),
        }
        pulser = self._pulser
        if pulser is not None:
            done["pulses"] = [pulse.to_record() for pulse in pulser.pulses]
            if pulser.cut_short is not None:
                done["pulses"].append(dict(pulser.cut_short))
        return done

    # ------------------------------------------------------------ actuation

    def _actuate(
        self, index: int, episode: EpisodePlan
    ) -> tuple[Actions, bool, dict[str, Any]]:
        method = episode.row.method
        if episode.type in TP_TYPES:
            workers = worker_pids(self.server.targets)
            if method == TRANSFER:
                traffic = peer_traffic(
                    episode.dose["devices"], self.plan.timeline.episode
                )
                return (
                    Actions(transfer_started_ns=traffic["start_ns"]),
                    True,
                    {
                        "method": TRANSFER,
                        "workers": workers,
                        "traffic": traffic,
                        "dose": dict(episode.dose),
                    },
                )
            actions, ok, injected = self._pulse(episode)
            return actions, ok, {**injected, "workers": workers}
        if method == OUTAGE:
            assert self.collector is not None
            try:
                self.collector.begin(episode.type)
                self._sleep_for(self.plan.timeline.episode)
            finally:
                self.collector.restore()
            return Actions(), True, {"method": OUTAGE, "mode": OUTAGES[episode.type]}
        if method == NEIGHBOR:
            return self._neighbor(index, episode)
        if method == PULSE:
            return self._pulse(episode)
        if method == CAPTURE:
            return self._capture(episode)
        self._sleep_for(self.plan.timeline.episode)
        return Actions(), True, {"method": "none"}

    def _neighbor(
        self, index: int, episode: EpisodePlan
    ) -> tuple[Actions, bool, dict[str, Any]]:
        neighbor = Neighbor(
            name=neighbor_name(self.directory.label, index),
            shape=episode.neighbor_shape(),
            endpoint=self.server.endpoint,
            model=self.server.model,
            duration_seconds=episode.duration(self.plan.timeline),
            output=self.directory.truth / f"neighbor-{index}.jsonl",
            seed=self.plan.seed + index,
        )
        neighbor.start(_start_unsignalled)
        neighbor.join()
        actuation = neighbor.actuation()
        with self._lock:
            assert self.channel is not None
            admitted = self.channel.view.first_admission(neighbor.external_prefix)
        actions = Actions(
            first_send_ns=actuation.first_send_ns, first_admission_ns=admitted
        )
        injected = {
            "method": NEIGHBOR,
            "dose": dict(episode.dose),
            "actuation": actuation.to_record(),
        }
        return actions, actuation.ok, injected

    def _pulse(self, episode: EpisodePlan) -> tuple[Actions, bool, dict[str, Any]]:
        role = episode.row.pulse_role or ""
        target = self.server.targets.get(role)
        if target is None:
            return (
                Actions(),
                False,
                {"method": PULSE, "error": f"no process for {role}"},
            )
        if not target.is_alive():
            # Named when the run began; a pid since reused is never signalled.
            error = f"the {role} process (pid {target.pid}) exited or was replaced"
            return Actions(), False, {"method": PULSE, "error": error}
        pulse_ms, period_ms = episode.dose["pulse_ms"], episode.dose["period_ms"]
        pulse_s, period_s = pulse_ms / 1000, period_ms / 1000
        # Every pulse that ends within the episode, one each period from its
        # start; counted in ms, since in seconds 9.9 // 1.1 is 8.0.
        episode_ms = episode.duration(self.plan.timeline) * 1000
        count = max(1, int((episode_ms - pulse_ms) // period_ms) + 1)
        with Pulser(target, max_pulse_seconds=pulse_s) as pulser:
            self._pulser = pulser  # kept for the record if interrupted
            pulses = pulser.run(pulse_s, period_s, count)
        actions = Actions(
            first_stop_confirmed_ns=pulses[0].stopped_ns,
            last_continue_ns=pulses[-1].continue_sent_ns,
            pulses=[(p.stopped_ns, p.continue_sent_ns) for p in pulses],
        )
        injected: dict[str, Any] = {
            "method": PULSE,
            "dose": dict(episode.dose),
            "target": target.to_record(),
            "pulses": [pulse.to_record() for pulse in pulses],
        }
        # A pulse someone else continued (an operator, the watchdog's limit)
        # wasn't the stop the dose asked for: the episode wasn't actuated.
        others = [i for i, pulse in enumerate(pulses) if pulse.continued_by_other]
        if others:
            injected["interrupted_by_other"] = others
        return actions, len(pulses) == count and not others, injected

    def _mark_landings(self, injected: dict[str, Any]) -> None:
        """Where each pulse landed in the step loop (A.4, #218 R12), from the
        hook records read by the end of its recovery, or by the run's end
        for an episode interrupted mid-action. A pulse cut short counts."""
        with self._lock:
            if self.channel is None:
                return
            view = self.channel.view
            for pulse in injected.get("pulses") or ():
                pulse["landed"] = view.landing(int(pulse["stop_sent_ns"]))

    def _capture(self, episode: EpisodePlan) -> tuple[Actions, bool, dict[str, Any]]:
        window = capture_window(self.server.base_url, float(episode.dose["seconds"]))
        stop = window.stop
        actions = Actions(
            # Started only once the server said so: an ambiguous start isn't.
            capture_started_ns=(
                window.start.returned_ns if window.start.status == 200 else None
            ),
            stop_requested_ns=None if stop is None else stop.requested_ns,
            stop_returned_ns=None if stop is None else stop.returned_ns,
        )
        return actions, window.ok, {"method": CAPTURE, "window": window.to_record()}

    # ------------------------------------------------------------ recovery

    def _recover(
        self,
        episode: EpisodePlan,
        baseline: Baseline,
        actions: Actions,
        onset: int,
        action_end: int,
    ) -> tuple[str, Timing]:
        """Wait until the next episode may start; the effect's timing. A
        recovery found earlier doesn't start the next episode while the
        engine looks hung now (G4): a request sent since may be stuck. A
        recovery that can never hold (a baseline too thin, or steps that
        fail G0's dose check) is a timeout at once, not after the full
        recovery timeout: nothing it could wait for would change that."""
        context = Context(
            self._signals(), baseline, actions, onset, self.clock(), self.thresholds
        )
        if recovery_blocked(episode.type, context):
            now = self.clock()
            return TIMEOUT, self._timing(
                episode, baseline, actions, onset, action_end, now
            )
        while True:
            now = self.clock()
            timing = self._timing(episode, baseline, actions, onset, action_end, now)
            decision = next_episode(
                action_end, timing.recovery_held_at_ns, now, self.thresholds
            )
            if decision == START and self._engine_stalled(baseline, actions, now):
                # next_episode says START past the deadline too, once the
                # hold was found in time: a hang that outlasts it times out.
                deadline = action_end + self.thresholds.recovery_timeout_ns
                decision = TIMEOUT if now >= deadline else WAIT
            if decision != WAIT:
                return decision, timing
            time.sleep(self.poll_seconds / 4)

    def _engine_stalled(self, baseline: Baseline, actions: Actions, now: int) -> bool:
        context = Context(self._signals(), baseline, actions, now, now, self.thresholds)
        return engine_stalled(context, now, self._record_lag_ns)

    def _measure_record_lag(self, start_ns: int, end_ns: int) -> None:
        """Allow engine_stalled the baseline's record lag, measured from the
        first-seen times the tailer notes, and never less than a poll
        period: a healthy engine's records arriving late must not read as a
        hang (Astra's H5). With no step record in the baseline to measure,
        the poll period stands. Nor more than the cap: a lag that long would
        keep a hung engine from being seen. What was used, and why, goes in
        ``probes/record-lag.json``."""
        with self._lock:
            assert self.channel is not None
            measured = self.channel.record_lag_ns(start_ns, end_ns)
            self.channel.stop_noting_lags()
        floor = self._record_lag_ns
        cap = max(floor, min(int(RECORD_LAG_CAP_SECONDS * SECOND),
                             self.thresholds.recovery_timeout_ns // 10))  # fmt: skip
        if measured is None:
            source = "poll_period: no step record in the baseline to measure"
        elif measured > cap:
            source, self._record_lag_ns = "cap: the measured lag was longer", cap
        elif measured > floor:
            source, self._record_lag_ns = "measured", measured
        else:
            source = "poll_period: longer than the measured lag"
        record = {
            "lag_ns": self._record_lag_ns,
            "source": source,
            "measured_p99_ns": measured,
            "poll_period_ns": floor,
            "cap_ns": cap,
            "baseline": [start_ns, end_ns],
        }
        (self.directory.probes / "record-lag.json").write_text(
            json.dumps(record, indent=2, sort_keys=True)
        )

    def _timing(
        self,
        episode: EpisodePlan,
        baseline: Baseline,
        actions: Actions,
        onset: int,
        action_end: int,
        now: int,
    ) -> Timing:
        if episode.row.method == OUTAGE:
            assert self.collector is not None
            return self.collector.timing(onset, action_end)
        context = Context(
            self._signals(), baseline, actions, onset, now, self.thresholds
        )
        return effect_timing(episode.type, context)

    # ------------------------------------------------------------ the truth

    def _write_truth(self, progress: _Progress) -> None:
        attempts, priming = progress.attempts, progress.priming
        records = self._victim_records()
        # The measured window ends where the victim's did, not after its
        # drain: drain time has completions but no arrivals to score.
        windows = progress.windows(_measured_end(records) or self.clock())
        victim_clock = _victim_clock(records)
        # A victim that never wrote a context (one that failed before
        # measuring) leaves the harness's own stamps: this host's clock.
        clock = victim_clock or _harness_clock()
        truth = _Truth(
            run_id=self.directory.label,
            window=PhaseWindow(windows.measured_start, windows.measured_end),
            priming=priming,
            slo=Slo(self.plan.victim.slo_ttft_ms, self.plan.victim.slo_e2e_ms),
            records=records,
            baseline=(windows.priming_end, windows.baseline_end),
            clock_domain=clock,
            same_clock=victim_clock is not None and victim_clock == _harness_clock(),
            producers=tuple(self.channel.view.producers if self.channel else ()),
        )
        write_run(
            self.directory.truth / "run.json",
            windows.run_record(
                self.directory.label, clock, progress.protocol_failure()
            ),
        )
        injections = [self._injection(attempt, truth) for attempt in attempts]
        injections += [
            self._unfinished(truth, index, episode, progress)
            for index, episode in enumerate(self.plan.episodes)
            if index >= len(attempts)
        ]
        write_injections(self.directory.truth / "injections.jsonl", injections)
        episodes = [
            {
                "index": a.index,
                "type": a.plan.type,
                "injected": a.injected,
                "decision": a.decision,
            }
            for a in attempts
        ]
        (self.directory.truth / "episodes.json").write_text(
            json.dumps(episodes, indent=2, sort_keys=True)
        )

    def _unfinished(
        self, truth: _Truth, index: int, episode: EpisodePlan, progress: _Progress
    ) -> Injection:
        """An episode the run never finished: interrupted mid-action, with
        what was done, or skipped, after a recovery timeout or the run's end."""
        if self._interrupted is not None and self._interrupted[0] == index:
            done = self._interrupted[1]
            if episode.row.method == PULSE:
                # The stops it sent landed somewhere, as a whole episode's do.
                self._mark_landings(done)
            return _skipped(truth, index, episode, done, "interrupted")
        reason = "run_ended" if progress.failure else _timeout_reason(progress)
        injected = {"method": episode.row.method, "skipped": reason}
        return _skipped(truth, index, episode, injected, "skipped")

    def _injection(self, attempt: _Attempt, truth: _Truth) -> Injection:
        row = attempt.plan.row
        times = Times(
            action_onset_ns=attempt.action_onset_ns,
            action_end_ns=attempt.action_end_ns,
            effect_onset_ns=attempt.timing.onset_ns,
            effect_end_ns=attempt.timing.end_ns,
            effect_basis=attempt.timing.basis,
            recovery_held_at_ns=attempt.timing.recovery_held_at_ns,
            priming_check=truth.priming_record(),
            predicate_duration_ns=attempt.injected.get("predicate", {}).get(
                "duration_ns"
            ),
        )
        impact = _impact(attempt.timing, truth.slo, truth.records, truth.baseline)
        status = decide_status(
            protocol_failure=not truth.priming[0],
            same_clock=truth.same_clock,
            actuated=attempt.actuated,
            aligned=is_aligned(
                times,
                truth.window,
                clean_since_ns=attempt.clean_since_ns,
                min_baseline_ns=int(self.plan.timeline.min_clean * SECOND),
            ),
            realized=attempt.realized,
            recovered=attempt.decision == START,
        )
        if row.id in ("F5", "F6"):
            attempt.injected["recovered"] = attempt.decision == START
        labelled = [f"{e.kind}@{e.component}" for e in row.expects]
        validity = Validity(
            actuation=_actuation(attempt),
            realization="realized" if attempt.realized else "not_realized",
            # "incomplete" when the reference channel lacked a signal a check
            # needed; the diagnosed configuration's capture is PR D's.
            observation=attempt.observation or "not_assessed",
            impact=impact,
            realized_mechanisms=tuple(
                (labelled if attempt.realized else []) + list(attempt.added)
            ),
            checks=tuple(attempt.checks),
        )
        # A mechanism the episode realized beyond its label is allowed: a
        # diagnosis naming it is not wrong.
        allows = row.allows + tuple(_neutral(mechanism) for mechanism in attempt.added)
        return Injection(
            episode_id=f"{truth.run_id}-e{attempt.index}",
            run_id=truth.run_id,
            episode_type=row.id,
            cause_class=row.cause_class,
            injected=attempt.injected,
            expects=name_engine(row.expects, truth.producer_at(times.action_onset_ns)),
            secondary=row.secondary,
            allows=allows,
            times=times,
            clock_domain=truth.clock_domain,
            status=status,
            actions=tuple(attempt.actions_record),
            validity=validity,
        )

    # ------------------------------------------------------------ helpers

    def _channel(self) -> ReferenceChannel:
        channel = ReferenceChannel(
            hook_root=self.server.hook_root,
            metrics_url=f"{self.server.base_url}/metrics",
            victim_prefix=victim_prefix(self.directory.label),
            shared_prefix_tokens=max(1, self.plan.victim.shared_prefix_tokens),
            reference_dir=self.directory.reference,
            probes_dir=self.directory.probes,
            victim_artifact=self.directory.run / "victim.jsonl",
        )

        if any(e.type.startswith("S-") for e in self.plan.episodes):
            channel.observe = self._observe
        return channel

    def _observe(self, record: VllmScrapeRecord) -> None:
        self._recent.append(record)
        if self._predicate is not None:
            self._predicate.observe(record)

    def _poll_loop(self) -> None:
        """Read the hook and scrape once a second. A poll that fails is
        recorded in ``probes/poll-errors.jsonl``, and polling goes on."""
        while not self._stop_polling.wait(self.poll_seconds):
            with self._lock:
                if self._closed:
                    return
                assert self.channel is not None
                try:
                    self.channel.poll()
                except Exception as error:  # the judge must outlive one bad poll
                    _append_error(self.directory.probes / "poll-errors.jsonl", error)

    def _close_channel(self) -> None:
        """Stop polling, after one last read of the hook: the lock waits out
        a poll in progress, so nothing is appended to the run once it is
        hashed, and the run's signals end with what the hook log held as
        the finish copies it."""
        self._stop_polling.set()
        with self._lock:
            if self.channel is not None:
                try:
                    self._read_hook()
                except Exception as error:  # the finish must outlive one bad poll
                    _append_error(self.directory.probes / "poll-errors.jsonl", error)
            self._closed = True

    def _signals(self) -> Signals:
        """The signals so far, with the hook read up to now."""
        with self._lock:
            assert self.channel is not None
            self._read_hook()
            return self.channel.signals()

    def _read_hook(self) -> None:
        """Read the hook up to now (scrapes stay at the poller's cadence),
        with the run's lock held."""
        assert self.channel is not None
        # Whole: a signal waits until what the poll read is applied, so none
        # can land inside a record's apply and have it applied twice.
        with _signals_blocked():
            self.channel.poll(scrape=False)

    def _start_victim(self) -> subprocess.Popen[bytes]:
        victim = self.plan.victim
        arguments = [
            "--endpoint", self.server.endpoint,
            "--model", self.server.model,
            "--arrival", "poisson",
            "--rate", str(victim.rate_per_second),
            "--duration", str(self.plan.victim_duration_seconds()),
            "--input-tokens", str(victim.input_tokens),
            "--output-tokens", str(victim.output_tokens),
            "--prompt-mode", "shared-prefix",
            "--shared-prefix-ratio", str(victim.shared_prefix_ratio),
            "--prefix-groups", str(victim.prefix_groups),
            "--seed", str(self.plan.seed),
            "--run-id", self.directory.label,
            "--stop-file", str(self._victim_stop_file),
            "--output", str(self.directory.run / "victim.jsonl"),
            *self.victim_arguments,
        ]  # fmt: skip
        command = [
            sys.executable, "-m", "examples.qualification.victim",
            "--probes", str(self.directory.probes), "--", *arguments,
        ]  # fmt: skip
        environment = _environment()
        if self.collector is not None:
            for name in (
                "OTEL_EXPORTER_OTLP_HEADERS",
                "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
            ):
                environment.pop(name, None)
        log = (self.directory.probes / "victim.log").open("wb")
        return subprocess.Popen(
            command, env=environment, stdout=log, stderr=subprocess.STDOUT
        )

    @property
    def _victim_stop_file(self) -> Path:
        return self.directory.probes / "stop-victim"

    def _stop_victim(self, victim: subprocess.Popen[bytes], held: _HeldSignals) -> None:
        """End the victim's measured window with its stop file, so it drains,
        imports and completes. Interrupt it if that doesn't end it, or once a
        signal arrives meanwhile; kill it if that doesn't either, or once a
        second signal arrives."""
        if victim.poll() is not None:
            return
        self._victim_stop_file.touch()
        if _exited(victim, VICTIM_STOP_SECONDS, lambda: len(held.received) > 0):
            return
        victim.send_signal(signal.SIGINT)
        if _exited(victim, VICTIM_INTERRUPT_SECONDS, lambda: len(held.received) > 1):
            return
        victim.kill()
        victim.wait()

    def _wait_for_measured(self, victim: subprocess.Popen[bytes]) -> int:
        deadline = time.monotonic() + MARKER_TIMEOUT_SECONDS
        markers = self.directory.probes / "markers"
        while time.monotonic() < deadline:
            marker = read_marker(markers, "measured", "started")
            if marker is not None:
                return int(marker["at_ns"])
            if victim.poll() is not None:
                raise RuntimeError(
                    f"the victim exited with {victim.returncode} before measuring"
                )
            time.sleep(0.05)
        raise TimeoutError("the victim never started measuring")

    def _victim_records(self) -> list[dict[str, Any]]:
        return _complete_records(self.directory.run / "victim.jsonl")

    def _sleep_until(self, at_ns: int) -> None:
        """Sleep until ``at_ns`` on the run's clock, a slice at a time: these
        waits last minutes, and a signal that lands just before one sleep
        begins is acted on only when it returns (gate-221-final, H2)."""
        while (delay := (at_ns - self.clock()) / SECOND) > 0:
            time.sleep(min(delay, SLEEP_SLICE_SECONDS))

    def _sleep_for(self, seconds: float) -> None:
        """Sleep ``seconds`` on the monotonic clock, a slice at a time as
        above: a step of the wall clock neither stretches nor cuts it."""
        end = time.monotonic() + seconds
        while (delay := end - time.monotonic()) > 0:
            time.sleep(min(delay, SLEEP_SLICE_SECONDS))


class _HeldSignals:
    """SIGTERM, SIGHUP and SIGINT, handled for the whole run: passed on to
    the handlers they replaced until ``holding`` is set, then noted instead
    of acted on while the run is published. ``holding`` is a plain
    attribute, so setting it runs no handler: entered at the run's start,
    nothing is left to install when the run ends, which is what left a
    signal room to land unheld (Astra's H6). Handlers can be set only from
    the main thread; elsewhere nothing is held. Entering again installs
    what isn't yet, and keeps the handlers first replaced. A third held
    signal is not held: a publish that hangs (a full disk) can still be
    ended, by the handlers held before, as if nothing had been held."""

    SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    # The signal that is acted on at once rather than noted.
    GIVE_UP_AT = 3

    def __init__(self) -> None:
        self.received: list[int] = []
        self.holding = False
        self._previous: dict[int, Any] = {}

    @property
    def installed(self) -> bool:
        return bool(self._previous)

    def __enter__(self) -> _HeldSignals:
        """Install the note-taker for each signal: a signal landing between
        two installs leaves the rest to the next entry (close-221-delta, N1),
        which the finish makes."""
        if threading.current_thread() is not threading.main_thread():
            return self
        for signum in self.SIGNALS:
            # The handler replaced is kept before the install, so a signal
            # handled as the install returns finds it to pass on to
            # (close-221-final); the first one kept stays.
            self._previous.setdefault(signum, signal.getsignal(signum))
            signal.signal(signum, self._note)
        return self

    def __exit__(self, *_exc: object) -> None:
        previous, self._previous = self._previous, {}
        for signum, handler in previous.items():
            # A handler installed from C reads as None: the default stands in.
            signal.signal(signum, signal.SIG_DFL if handler is None else handler)

    def _note(self, signum: int, frame: Any) -> None:
        if not self.holding:
            self._pass_on(signum, frame)
            return
        self.received.append(signum)
        if len(self.received) >= self.GIVE_UP_AT:
            self.__exit__()
            signal.raise_signal(signum)

    def _pass_on(self, signum: int, frame: Any) -> None:
        """Act on a signal as the handler it replaced would have. That one
        ends the run (KeyboardInterrupt, the pulser's SystemExit), so signals
        are held from here: a second one, during the unwind or as it reaches
        the run's except block, is noted rather than raised over the first.
        If the handler returns instead, the run goes on unheld."""
        previous = self._previous.get(signum)
        if previous == signal.SIG_IGN:
            return
        self.holding = True
        if callable(previous):
            previous(signum, frame)
            self.holding = False
        else:  # the default, or one set from C
            self.__exit__()
            signal.raise_signal(signum)


def _start_unsignalled(thread: threading.Thread) -> None:
    """Start ``thread`` with the run's signals blocked in this one, so none
    is handled inside ``Thread.start``: a Ctrl+C there came out as
    RuntimeError('release unlocked lock'), a run failure, or left the
    thread started but unjoinable and the run in .partial
    (close-221-final). A signal sent meanwhile is handled once they are
    unblocked; the thread keeps them blocked, so they reach this one. The
    mask is read before it is changed, so a signal handled as the block
    returns can't leave the three blocked for good (gate-221-bisect)."""
    with _signals_blocked():
        thread.start()


@contextmanager
def _signals_blocked() -> Iterator[None]:
    """The run's three signals blocked in this thread for the block's
    length; one sent meanwhile is handled as it ends. The mask is read
    before it changes and restored in a finally."""
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    try:
        signal.pthread_sigmask(signal.SIG_BLOCK, _HeldSignals.SIGNALS)
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def _baseline_checks(baseline: Baseline, thresholds: Thresholds) -> dict[str, Any]:
    """What run.json says of the baseline: each cadence series' gaps too
    long for a hold, per hold, against the dose check's limit, with the
    series' p99 and the longest gap a hold may hold, in seconds (a series
    too thin to judge has none). A slow step as common as one in a hundred
    is the p99 itself, so its rate reads 0, and only those two show it
    (close-221-final)."""
    rates = dose_check_rates(baseline, thresholds)
    series = {"busy step gaps": baseline.steps, "chunk gaps": baseline.chunks}
    p99: dict[str, float | None] = {}
    longest: dict[str, float | None] = {}
    for name, stats in series.items():
        judged = rates[name] is not None
        p99[name] = stats.p99 if judged else None
        longest[name] = _never_longer(stats, thresholds) if judged else None
    return {
        "dose_check": {
            "limit_per_hold": DOSE_CHECK_TOO_LONG_PER_HOLD,
            "per_hold": rates,
            "p99_s": p99,
            "never_longer_s": longest,
        }
    }


def _never_longer(stats: GapStats, thresholds: Thresholds) -> float:
    return never_longer(
        stats.p99,
        stats.p999,
        thresholds.long_gap_factor,
        thresholds.long_gap_tolerance_cap_s,
    )


def _lateness(timing: Timing, action_end_ns: int) -> int | None:
    """How long after its action an episode's effect ended, or None if it
    never did. The action ends once the harness has undone it (a pulser's
    last continue and teardown, a neighbor's drain), which the effect may
    not outlast: an effect over by then was not late, 0 (close-221-final)."""
    return None if timing.end_ns is None else max(0, timing.end_ns - action_end_ns)


def _act_on(signum: int) -> None:
    """End the harness as the held signal would have."""
    if signum == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


def _exited(
    process: subprocess.Popen[bytes], seconds: float, hurry: Callable[[], bool]
) -> bool:
    """Wait up to ``seconds`` for ``process``; give up early once ``hurry``
    says so. Whether it exited."""
    deadline = time.monotonic() + seconds
    while not hurry():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            process.wait(timeout=min(0.1, remaining))
            return True
        except subprocess.TimeoutExpired:
            continue
    return process.poll() is not None


def _action_onset(actions: Actions, started: int) -> int:
    for value in (
        actions.first_stop_confirmed_ns,
        actions.transfer_started_ns,
        actions.first_send_ns,
        actions.stop_requested_ns,
    ):
        if value is not None:
            return value
    return started


def _impact(
    timing: Timing,
    slo: Slo,
    records: list[dict[str, Any]],
    baseline: tuple[int, int],
) -> Impact | None:
    if not slo.defined or timing.onset_ns is None or timing.end_ns is None:
        return None
    effect = count_outcomes(records, timing.onset_ns, timing.end_ns, slo)
    reference = count_outcomes(records, baseline[0], baseline[1], slo)
    return assess_impact(effect, reference)


def _neutral(mechanism: str) -> Neutral:
    kind, _, component = mechanism.partition("@")
    return Neutral(kind, component)


def _append_error(path: Path, error: Exception) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at_ns": time.time_ns(), "error": repr(error)}) + "\n")


@dataclass(frozen=True)
class _Truth:
    """What every injection record of a run shares."""

    run_id: str
    window: PhaseWindow
    priming: tuple[bool, float | None]
    slo: Slo
    records: list[dict[str, Any]]
    baseline: tuple[int, int]
    clock_domain: str | None
    same_clock: bool
    # The engine epochs' producers, from their hellos: (wall ns, producer).
    producers: tuple[tuple[int, str], ...] = ()

    def priming_record(self) -> dict[str, Any]:
        return {"passed": self.priming[0], "cached_fraction_median": self.priming[1]}

    def producer_at(self, at_ns: int | None) -> str | None:
        """The engine serving at ``at_ns``: the last to say hello by then,
        else the first."""
        ordered = sorted(self.producers)
        before = [p for t, p in ordered if at_ns is not None and t <= at_ns]
        return before[-1] if before else (ordered[0][1] if ordered else None)


# Where #218 names the engine on a finding (``location.engine_producer``):
# the engine's own components and the API server in front of it (opus-218,
# 2026-10-04). A label there names the engine too, for L2.
ENGINE_COMPONENTS = frozenset(
    {"scheduler", "kv_cache", "prefix_cache", "engine_core", "api_server"}
)


def name_engine(
    expects: tuple[Expectation, ...], producer: str | None
) -> tuple[Expectation, ...]:
    """The expectations, each at an engine component naming ``producer``."""
    if producer is None:
        return expects
    return tuple(
        replace(e, engine=producer) if e.component in ENGINE_COMPONENTS else e
        for e in expects
    )


def _complete_records(path: Path) -> list[dict[str, Any]]:
    """The records on a growing artifact's complete lines, contexts restored."""
    if not path.exists():
        return []
    data = path.read_bytes()
    complete = data[: data.rfind(b"\n") + 1]
    return expand_inference_records(
        json.loads(line) for line in complete.splitlines() if line.strip()
    )


def _measured_end(records: list[dict[str, Any]]) -> int | None:
    """When the victim's measured window ended, from its phase window."""
    ends = [
        int(record["window_ended_at_ns"])
        for record in records
        if record.get("event_type") == "infer.phase_window"
        and record.get("phase") == "measured"
        and record.get("window_ended_at_ns") is not None
    ]
    return ends[-1] if ends else None


def _actuation(attempt: _Attempt) -> str:
    """The actuation layer: ``ok``, ``interrupted_by_other`` when someone
    else continued a pulse's target, or ``failed``."""
    if attempt.actuated:
        return "ok"
    if attempt.injected.get("interrupted_by_other"):
        return "interrupted_by_other"
    return "failed"


def _timeout_reason(progress: _Progress) -> str:
    """Why a run stopped attempting episodes early: a recovery timeout, or
    the kind of the first reason it could never hold (a baseline series
    too thin, ``baseline_too_thin``, or steps that fail G0's dose check,
    ``dose_check_failed``)."""
    last = progress.attempts[-1] if progress.attempts else None
    blocked = last.injected.get("recovery_blocked") if last is not None else None
    if blocked:
        return str(blocked[0]).split(":", 1)[0]
    return "recovery_timeout"


def _victim_clock(records: list[dict[str, Any]]) -> str | None:
    """The victim artifact's wall clock domain, from its first context."""
    for record in records:
        if "context" in record:
            return client_clock_domain(record)
    return None


def _harness_clock() -> str:
    """The clock the harness stamps its own times on: this host's."""
    return wall_clock_domain(socket.gethostname(), host_boot_id())


def _skipped(
    truth: _Truth,
    index: int,
    episode: EpisodePlan,
    injected: dict[str, Any],
    actuation: str,
) -> Injection:
    """An episode the run didn't finish, published not actuated."""
    row = episode.row
    return Injection(
        episode_id=f"{truth.run_id}-e{index}",
        run_id=truth.run_id,
        episode_type=row.id,
        cause_class=row.cause_class,
        injected=injected,
        expects=row.expects,
        secondary=row.secondary,
        allows=row.allows,
        times=Times(priming_check=truth.priming_record()),
        clock_domain=truth.clock_domain,
        status=decide_status(protocol_failure=not truth.priming[0], actuated=False),
        validity=Validity(
            actuation=actuation, realization="not_assessed", observation="not_assessed"
        ),
    )


__all__ = [
    "ENGINE_COMPONENTS",
    "InjectionRun",
    "Server",
    "name_engine",
    "neighbor_name",
    "victim_prefix",
]
