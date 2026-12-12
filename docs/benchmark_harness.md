[← Back to main docs](index.md)

# Benchmark Harness (v0.4)

> **Source checkout only.** `python -m examples.cli.benchmark_harness` requires
> the repository `examples/` package and `docs/benchmarks/`. It is not shipped
> in the PyPI package.

The v0.4 benchmark harness measures always-on monitoring as a benchmarked
operability budget, not just as a point-in-time benchmark.

It supports three gate modes:

- `record`: collect metrics and check runtime health and retention during calibration
- `budget`: compare current metrics to absolute max thresholds
- `regression`: compare current metrics to a checked-in baseline plus allowed deltas

On top of that, v0.4 extends the benchmark coverage to:

- `gpumemprof` CPU fallback (`gpumemprof_cpu`)
- `tfmemprof --device /CPU:0` (`tfmemprof_cpu`)
- accelerated soak qualification
- rollover and retention validation
- history truncation diagnostics
- actionable failure reporting

## New JAX CPU and native MLX benchmark lanes

Select a new lane with `--runtime jax_cpu` or `--runtime mlx_metal`.
The default invocation runs the original two CPU lanes. All four use the
same reference allocation workload, overhead trial selection, process RSS
checkpoints and forced-retention exercise.

- **JAX CPU** uses a real CPU device and the JAX tracker's phase API. Each
  scheduled sample opens and closes a phase, producing two sink events. JAX CPU
  can lack device allocator counters. The tracker records counter availability in
  `events.json`. Soak RSS comes from the host process.
- **Native MLX** reads the Metal process allocator through the MLX tracker
  and emits one sample per scheduled interval. The runtime requires a usable Metal device.
  The dedicated `Native MLX Metal benchmark` workflow runs on a manually
  selected revision on the project's Apple Silicon runner. PR CI runs the
  JAX CPU benchmark on Ubuntu. Both workflows publish the JSON report.

Run each gate from a source checkout with the corresponding optional
dependency installed (`.[jax]` or `.[mlx]`).

```bash
# Ubuntu with a RAM-backed scratch directory
JAX_PLATFORMS=cpu python -m examples.cli.benchmark_harness --runtime jax_cpu --check \
  --overhead-scratch-root /dev/shm/stormlog-benchmark --output artifacts/jax_cpu.json

# Apple M5 Pro with native Metal
python -m examples.cli.benchmark_harness --runtime mlx_metal --check \
  --output artifacts/mlx_metal.json
```

Each command selects its own six-hour PR regression baseline. Use
`--gate-mode record` to collect a different profile, run a single scenario,
or measure another chip. With `--check`, record mode still fails on an
unavailable runtime or failed retention checks. Budget mode for a new lane
requires a matching `--budgets` file.

## Default operating assumptions

The harness models the always-on default runtime mode as:

- `track` with append-only sink enabled
- `flush_every_seconds=2.0`
- `rollover_max_bytes=64 MB`
- `retention_max_files=8`
- `retention_max_total_bytes=512 MB`

Retention validation also runs a forced-churn subtest with tighter limits so
rollover and pruning are exercised even in fast local runs.

## Profiles

- `pr`: accelerated `6h`-equivalent soak plus default-interval overhead checks
- `nightly`: accelerated `24h`-equivalent soak plus the same overhead checks

“24h-equivalent” means the harness does not sleep between samples. Instead, it
collects the same number of samples that a 24-hour run would emit at the
runtime’s default interval:

- `gpumemprof_cpu` and `mlx_metal` each emit `864000` samples at `0.1s`
- `tfmemprof_cpu` emits `86400` samples at `1.0s`
- `jax_cpu` emits `86400` phase pairs at `1.0s`

## Modes

- `overhead`: run only the unprofiled vs tracked overhead comparison
- `soak`: run only the accelerated soak and retention validation
- `all`: run both

## Run the harness

```bash
python -m examples.cli.benchmark_harness \
  --profile pr \
  --mode all \
  --output artifacts/benchmarks/latest_v0.4.json
```

## Enforce Regression Gate

```bash
python -m examples.cli.benchmark_harness \
  --check \
  --profile pr \
  --mode all \
  --gate-mode regression \
  --iterations 5000 \
  --baseline docs/benchmarks/v0.4_baseline.json \
  --tolerances docs/benchmarks/v0.4_tolerances.json \
  --output artifacts/benchmarks/latest_v0.4_regression.json
```

This is the policy used by the pull-request memory gate in CI, which also
passes `--overhead-scratch-root /dev/shm/stormlog-benchmark` so the overhead
trials run on RAM-backed storage (see "Overhead measurement" below).
The checked-in regression assets intentionally cover only the default `pr`
profile.

With `--check`, a failed gate exits `4` (`GATE_FAILED`); without it the
report is still written and the command exits `0`. A missing, malformed,
non-object, wrong-version, or incomplete budget, baseline, or tolerance
file exits `5` (`INVALID_INPUT`) with a one-line message. Problems with a
file itself (missing, unparsable, not an object, wrong version, non-numeric,
baseline config mismatch) are caught before any scenario runs, so a typo
does not cost the run; a budget for a metric the run never produced is
caught after it. An
`--artifact-root` or `--output` that cannot be written exits `1`. See the
[Report and Exit-Code Contract](report_contract.md).

## Enforce Budgets

```bash
python -m examples.cli.benchmark_harness \
  --check \
  --profile pr \
  --mode all \
  --gate-mode budget \
  --iterations 5000 \
  --budgets docs/benchmarks/v0.4_operating_budget.json \
  --output artifacts/benchmarks/latest_v0.4_budget.json
```

Use budget mode when you want a short benchmark run checked against absolute
operating thresholds rather than baseline deltas.

## Nightly operating-budget gate

```bash
python -m examples.cli.benchmark_harness \
  --check \
  --profile nightly \
  --mode all \
  --gate-mode budget \
  --iterations 5000 \
  --budgets docs/benchmarks/v0.4_operating_budget.json \
  --output artifacts/benchmarks/latest_v0.4_nightly.json
```

This keeps budget enforcement in place for the longer nightly soak profile, so
the short-run checks and long-run checks use the same benchmark policy model.

## What it measures

- `runtime_overhead_pct`: wall-clock overhead of the tracked default mode vs the unprofiled workload.
- `cpu_overhead_pct`: CPU-time overhead of the tracked default mode vs the unprofiled workload.
- `artifact_growth_bytes`: tracked-output size minus the unprofiled output size.
- `rss_growth_per_24h_equiv`: in-loop RSS delta (last soak sample minus the
  warmup baseline) normalized to a 24-hour-equivalent run.
- `max_rss_delta_bytes`: largest RSS increase above the warmup baseline seen at
  any soak checkpoint.
- `final_retained_files`: retained append-only segment count after pruning.
- `final_retained_bytes`: retained append-only bytes after pruning.
- `rollover_count`, `pruned_segment_count`, `pruned_bytes`: sink churn under sustained load.
- `history_dropped_*`: bounded-history eviction counts surfaced by the runtime.
- `collector_failure_event_count`: degraded/recovered collector transitions seen during the run.

### Overhead measurement

Each overhead trial times the unprofiled workload and then the same workload
with the runtime emitting one sample per iteration; the trial at the 25th
percentile of wall overhead is reported so a single runner stall does not win.
The tracked run emits its samples synchronously, so every sink flush (a write,
an `fsync`, and a manifest rewrite every 50 events) lands on the workload's
critical path. The unprofiled reference does no I/O at all, which means the
storage latency of the trial directory enters `runtime_overhead_pct` directly
and dominates it on shared runners with slow disks, while `cpu_overhead_pct`
is unaffected.

Pass `--overhead-scratch-root` pointing at a RAM-backed filesystem (CI uses
`/dev/shm/stormlog-benchmark`) to keep the trials' sink I/O out of the wall
measurement. In real use the tracker flushes from its own thread, off the
workload's path, so this is the more faithful comparison. The selected trial
is still promoted into `--artifact-root`, and the scratch root is recorded in
the report as `config.overhead_scratch_root` and `overhead.scratch_root`.
Regressions that add wall time per sample (a sleep, a lock wait) still fail
the gate; see the injected-sleep test in `tests/test_benchmark_harness.py`.

### Soak RSS measurement window

The soak reads process RSS at 50 evenly spaced checkpoints while samples are
emitted. The first checkpoint (2% of the samples) is the warmup boundary and
becomes `rss_baseline_bytes`; the last checkpoint is the final sample and
becomes `rss_final_bytes`. Both RSS gates are computed from those in-loop
readings only, and the 24-hour extrapolation uses the measured window
(`rss_measured_equivalent_seconds`), not the whole soak.

Session finalization is deliberately outside that window. Closing the sink
loads every retained segment back into memory to build rollups and the runtime
then exports its bounded history, which is a one-shot transient of a few
hundred megabytes on the PR profile. How much of it stays resident afterwards
depends on the allocator, not on tracker growth, so the harness reports it as
`finalization_rss_delta_bytes` (and `rss_after_finish_bytes`) for inspection
without gating it. A genuine leak shows up as a positive slope across the
checkpoints and still fails the gate; see the synthetic leak test in
`tests/test_benchmark_harness.py`.

## Output format

The v0.4 report includes:

- `profile`, `mode`, `gate_mode`
- `config`: comparison config plus runtime-specific sample counts
- `runtimes`: per-runtime overhead, soak, retention-validation, and diagnostic data
- `metrics`: flattened per-runtime metrics used for gating
- `budget_checks` or `regression_checks` when comparing against thresholds
- `failure_diagnostics`: actionable failures with collector, sink, and history context
- `passed`

## Interpreting failures

Failure lines are intentionally verbose. A budget or regression failure includes:

- the failing metric and threshold
- the runtime name
- collector health state
- collector failure count
- rollover and prune counts
- retained file and byte totals
- retained and dropped history counters

Typical examples:

- overhead regression: runtime or CPU overhead jumped materially above baseline
- retention failure: retained files or bytes exceeded the configured sink budget
- collector failure: degraded-mode transitions occurred during the soak
- history drift: dropped-event or dropped-sample counts grew beyond the expected envelope

## Tuning order

When a run fails, adjust knobs in this order:

1. sampling interval
2. sink flush cadence
3. rollover size or rollover event count
4. retention file and byte limits
5. TensorFlow `max_history` if sample/event windows are too large for the deployment

## Versioned assets

The v0.4 harness reads:

- `docs/benchmarks/v0.4_operating_budget.json`
- `docs/benchmarks/v0.4_baseline.json`
- `docs/benchmarks/v0.4_jax_cpu_baseline.json`
- `docs/benchmarks/v0.4_mlx_metal_baseline.json`
- `docs/benchmarks/v0.4_tolerances.json`

### Calibrating the new lanes

The December 11, 2026 JAX CPU baseline uses the median of each metric from
[ten Ubuntu jobs in one workflow](https://github.com/Silas-Asamoah/stormlog/actions/runs/48828227866).
The native MLX baseline uses ten consecutive runs on one Apple M5 Pro with
local disk storage. Each baseline records its environment and source revision.
To repeat the measurements, run the matching command above ten times with
`--gate-mode record` and unique output paths. Check both the runtime status
and retention checks before taking per-metric medians.

The largest CPU or wall-time increase above the median was about 27 points
for JAX and 78 points for MLX in the calibration runs. The initial allowances
are 100 and 250 percentage points respectively, giving room for variation
across runs. Both lanes use the CPU fallback's byte and RSS allowances.
The event, sample, file, rollover and pruning counts were constant, so their
allowed increases are zero. A negative RSS growth value means the process
released memory between the warmup and final checkpoints.

### Refreshing the original CPU baselines

Telemetry v4 stores the memory-capability declaration in each event so readers
can interpret individual JSONL records. When an intentional format change
affects sink size, update the baseline in the same PR and explain the expected
cost. The byte tolerances express how much *additional* growth CI will allow.

1. Select about two weeks of upstream `benchmark-regression-artifacts` with
   head branch `main` or `release/dev`. Use at least ten distinct runs of the
   PR profile, counting each run once. Check the workflow flags, both runtime
   statuses, sample counts, and scratch root. For a format change, confirm
   the reports contain the new format before using them for its size baseline.
2. Download each report with
   `gh run download RUN_ID -R Silas-Asamoah/stormlog -n benchmark-regression-artifacts -D reports/RUN_ID`.
   For each affected key, take the median of its top-level `metrics` value in
   `ci_regression.json`. Each report already contains the selected overhead
   trial. Cross-check overhead against the nightly reports. Use the six-hour
   PR profile for soak RSS and sink sizes.
3. Record the run IDs, checked-out commits, runner images, Python version and
   flags here. Replay the proposed baseline and tolerances against recent PR
   reports with `evaluate_regressions`. On a fresh PR gate, inspect the byte
   deltas in both lanes and verify the overhead and RSS checks pass.

#### November–December 2026 measurements

The November 27–December 10 UTC window contained 12 qualifying PR-profile
runs. Each used GitHub Actions `ubuntu-24.04`, Python 3.10.22,
`tensorflow-cpu==2.15.0`, and the following workload flags. The output and
artifact directories were `artifacts/benchmarks/ci_regression.json` and
`artifacts/benchmarks/ci_scenarios`.

```text
--check --profile pr --mode all --gate-mode regression --iterations 5000
--baseline docs/benchmarks/v0.4_baseline.json
--tolerances docs/benchmarks/v0.4_tolerances.json
--overhead-scratch-root /dev/shm/stormlog-benchmark
```

| Actions run | Checked-out commit | Runner image version |
| --- | --- | --- |
| [46409459829](https://github.com/Silas-Asamoah/stormlog/actions/runs/46409459829) | `9a497b219300` | `20261122.23.1` |
| [47114107992](https://github.com/Silas-Asamoah/stormlog/actions/runs/47114107992) | `a5b3fbf00807` | `20261122.23.1` |
| [47114193352](https://github.com/Silas-Asamoah/stormlog/actions/runs/47114193352) | `c3f1f7795ab9` | `20261122.23.1` |
| [47191650916](https://github.com/Silas-Asamoah/stormlog/actions/runs/47191650916) | `2c0008ab5486` | `20261129.29.1` |
| [47192511471](https://github.com/Silas-Asamoah/stormlog/actions/runs/47192511471) | `4c1c6219bb84` | `20261129.29.1` |
| [47386685589](https://github.com/Silas-Asamoah/stormlog/actions/runs/47386685589) | `7254343d3405` | `20261129.29.1` |
| [48038292805](https://github.com/Silas-Asamoah/stormlog/actions/runs/48038292805) | `85c3b048f8fd` | `20261129.29.1` |
| [48533100522](https://github.com/Silas-Asamoah/stormlog/actions/runs/48533100522) | `08d2015979c4` | `20261129.29.1` |
| [48533320286](https://github.com/Silas-Asamoah/stormlog/actions/runs/48533320286) | `00c878a6dac6` | `20261129.29.1` |
| [48558408965](https://github.com/Silas-Asamoah/stormlog/actions/runs/48558408965) | `2dd2236d96ce` | `20261129.29.1` |
| [48558589190](https://github.com/Silas-Asamoah/stormlog/actions/runs/48558589190) | `6d4922844db9` | `20261129.29.1` |
| [48568416295](https://github.com/Silas-Asamoah/stormlog/actions/runs/48568416295) | `3e5461233061` | `20261129.29.1` |

The `gpumemprof_cpu` CPU-overhead median was 706.38%, with individual results
from 513.89% to 825.34%. Thirteen nightly reports in the same window had a
526.66% median. Pooling all 34 PR-profile reports across branches with the
13 nightly reports would give 634.15% and fail four historical PR runs with
the 150-point tolerance. The main and release branch median passed all 34
replays. The three restored `gpumemprof_cpu` allowances are 2 MB for artifact
growth, 16 MB for retained bytes, and 64 MB for pruned bytes (decimal MB).
