import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Literal

import pytest

from examples.cli import benchmark_harness
from stormlog.exit_codes import ExitCode


class _UnusedRuntimeSession(benchmark_harness.RuntimeSession):
    def start(self) -> None:
        return None

    def emit_sample(self, index: int) -> None:
        _ = index

    def finish(self) -> dict[str, object]:
        return {
            "stats": {},
            "event_count": 0,
            "collector_failure_event_count": 0,
            "output_path": "",
        }


class _FailingRuntimeSession(benchmark_harness.RuntimeSession):
    def __init__(self) -> None:
        self.finish_calls = 0

    def start(self) -> None:
        return None

    def emit_sample(self, index: int) -> None:
        _ = index
        raise RuntimeError("sample failed")

    def finish(self) -> dict[str, object]:
        self.finish_calls += 1
        return {
            "stats": {},
            "event_count": 0,
            "collector_failure_event_count": 0,
            "output_path": "",
        }


class _FinishFailingRuntimeSession(benchmark_harness.RuntimeSession):
    def __init__(self) -> None:
        self.finish_calls = 0

    def start(self) -> None:
        return None

    def emit_sample(self, index: int) -> None:
        _ = index

    def finish(self) -> dict[str, object]:
        self.finish_calls += 1
        raise RuntimeError("finish failed")


def _write_budget_file(
    path: Path,
    budgets: dict[str, float],
    *,
    version: str = benchmark_harness.REPORT_VERSION,
) -> None:
    path.write_text(
        json.dumps(
            {
                "version": version,
                "budgets": budgets,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _write_baseline_file(
    path: Path,
    *,
    config: dict[str, object],
    metrics: dict[str, float],
    version: str = benchmark_harness.REPORT_VERSION,
) -> None:
    path.write_text(
        json.dumps(
            {
                "version": version,
                "config": config,
                "metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _write_tolerance_file(
    path: Path,
    *,
    tolerances: dict[str, float],
    version: str = benchmark_harness.REPORT_VERSION,
) -> None:
    path.write_text(
        json.dumps(
            {
                "version": version,
                "tolerances": tolerances,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _runtime_report(
    *,
    default_interval: float,
    runtime_overhead_pct: float,
    cpu_overhead_pct: float,
    artifact_growth_bytes: float,
    rss_growth_per_24h_equiv: float,
    max_rss_delta_bytes: float,
    collector_failure_event_count: int = 0,
    history_dropped_events: int = 0,
    history_dropped_samples: int = 0,
    history_dropped_alerts: int = 0,
    rollover_count: int = 1,
    pruned_segment_count: int = 1,
    pruned_bytes: int = 512,
    final_retained_files: int = 2,
    final_retained_bytes: int = 2048,
    collector_health_status: str = "healthy",
) -> dict[str, object]:
    tracked_stats = {
        "collector_health_status": collector_health_status,
        "rollover_count": rollover_count,
        "pruned_segment_count": pruned_segment_count,
        "pruned_bytes": pruned_bytes,
        "final_retained_files": final_retained_files,
        "final_retained_bytes": final_retained_bytes,
        "history_retained_events": 24,
        "history_dropped_events": history_dropped_events,
        "history_retained_samples": 48,
        "history_dropped_samples": history_dropped_samples,
        "history_retained_alerts": 4,
        "history_dropped_alerts": history_dropped_alerts,
    }
    return {
        "status": "ok",
        "default_interval": default_interval,
        "overhead": {
            "scenarios": {
                "unprofiled": {
                    "wall_seconds": 0.1,
                    "cpu_seconds": 0.1,
                    "artifact_size_bytes": 0,
                },
                "tracked_default": {
                    "wall_seconds": 0.11,
                    "cpu_seconds": 0.105,
                    "artifact_size_bytes": int(artifact_growth_bytes),
                    "collector_failure_event_count": collector_failure_event_count,
                    "stats": tracked_stats,
                },
            },
            "metrics": {
                "runtime_overhead_pct": runtime_overhead_pct,
                "cpu_overhead_pct": cpu_overhead_pct,
                "artifact_growth_bytes": artifact_growth_bytes,
            },
        },
        "soak": {
            "sample_count": 64,
            "equivalent_seconds": 6.4,
            "equivalent_hours": 6.0,
            "wall_seconds": 0.02,
            "cpu_seconds": 0.01,
            "artifact_size_bytes": 4096,
            "rss_growth_per_24h_equiv": rss_growth_per_24h_equiv,
            "max_rss_delta_bytes": max_rss_delta_bytes,
            "collector_failure_event_count": collector_failure_event_count,
            "history_dropped_events": history_dropped_events,
            "history_dropped_samples": history_dropped_samples,
            "history_dropped_alerts": history_dropped_alerts,
            "rollover_count": rollover_count,
            "pruned_segment_count": pruned_segment_count,
            "pruned_bytes": pruned_bytes,
            "final_retained_files": final_retained_files,
            "final_retained_bytes": final_retained_bytes,
            "history_retained_events": 24,
            "history_retained_samples": 48,
            "history_retained_alerts": 4,
            "collector_health_status": collector_health_status,
            "retention_validation": {
                "sample_limit": 64,
                "stats": tracked_stats,
                "checks": {
                    "rollover_observed": True,
                    "pruning_observed": True,
                    "retained_files_bounded": True,
                    "retained_bytes_bounded": True,
                },
                "passed": True,
                "artifact_dir": "/tmp/fake",
                "output_path": "/tmp/fake/output.json",
            },
        },
    }


def _install_fake_runtimes(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime_reports = {
        "gpumemprof_cpu": _runtime_report(
            default_interval=0.1,
            runtime_overhead_pct=4.0,
            cpu_overhead_pct=3.0,
            artifact_growth_bytes=1024.0,
            rss_growth_per_24h_equiv=4096.0,
            max_rss_delta_bytes=2048.0,
        ),
        "tfmemprof_cpu": _runtime_report(
            default_interval=1.0,
            runtime_overhead_pct=6.0,
            cpu_overhead_pct=5.0,
            artifact_growth_bytes=2048.0,
            rss_growth_per_24h_equiv=8192.0,
            max_rss_delta_bytes=4096.0,
        ),
    }

    def _fake_run_runtime_report(
        spec: benchmark_harness.RuntimeSpec,
        runtime_dir: Path,
        *,
        profile: str,
        mode: str,
        iterations: int,
        allocation_kb: int,
        overhead_scratch_root: Path | None = None,
    ) -> dict[str, object]:
        _ = runtime_dir, profile, mode, iterations, allocation_kb
        _ = overhead_scratch_root
        return runtime_reports[spec.name]

    monkeypatch.setattr(
        benchmark_harness,
        "_RUNTIME_SPECS",
        {
            "gpumemprof_cpu": benchmark_harness.RuntimeSpec(
                name="gpumemprof_cpu",
                default_interval=0.1,
                factory=lambda artifact_dir, interval, sink_overrides: _UnusedRuntimeSession(),
            ),
            "tfmemprof_cpu": benchmark_harness.RuntimeSpec(
                name="tfmemprof_cpu",
                default_interval=1.0,
                factory=lambda artifact_dir, interval, sink_overrides: _UnusedRuntimeSession(),
            ),
        },
    )
    monkeypatch.setattr(
        benchmark_harness,
        "_run_runtime_report",
        _fake_run_runtime_report,
    )


def test_runtime_config_uses_equivalent_time_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(benchmark_harness.PROFILE_EQUIVALENT_HOURS, "pr", 1.0 / 3600.0)

    config = benchmark_harness._runtime_config(
        "pr",
        30,
        ["gpumemprof_cpu", "tfmemprof_cpu"],
    )

    assert config["gpumemprof_cpu"]["default_interval"] == 0.1
    assert config["gpumemprof_cpu"]["overhead_sample_count"] == 30
    assert config["gpumemprof_cpu"]["soak_sample_count"] == 10
    assert config["tfmemprof_cpu"]["default_interval"] == 1.0
    assert config["tfmemprof_cpu"]["overhead_sample_count"] == 3
    assert config["tfmemprof_cpu"]["soak_sample_count"] == 1


def test_runtime_asset_paths_follow_benchmark_naming() -> None:
    assert (
        benchmark_harness._default_runtime_baseline_path().name == "v0.4_baseline.json"
    )
    assert (
        benchmark_harness._default_runtime_tolerances_path().name
        == "v0.4_tolerances.json"
    )


def test_main_requires_explicit_regression_assets_for_non_default_profiles(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        benchmark_harness.main(
            [
                "--profile",
                "nightly",
                "--gate-mode",
                "regression",
            ]
        )

    assert excinfo.value.code == ExitCode.USAGE
    assert (
        "Regression defaults are only checked in for the pr profile"
        in capsys.readouterr().err
    )


_BUDGET_METRICS = (
    "runtime_overhead_pct",
    "cpu_overhead_pct",
    "artifact_growth_bytes",
    "rss_growth_per_24h_equiv",
    "max_rss_delta_bytes",
    "final_retained_bytes",
    "final_retained_files",
    "collector_failure_event_count",
    "history_dropped_events",
    "history_dropped_samples",
    "history_dropped_alerts",
    "rollover_count",
    "pruned_segment_count",
    "pruned_bytes",
)


def _budgets_for_all_runtimes(value: float) -> dict[str, float]:
    return {
        f"{runtime}.{metric}": value
        for runtime in ("gpumemprof_cpu", "tfmemprof_cpu")
        for metric in _BUDGET_METRICS
    }


def _main_budget_argv(tmp_path: Path, budgets_path: Path, *extra: str) -> list[str]:
    return [
        "--check",
        "--profile",
        "pr",
        "--mode",
        "all",
        "--gate-mode",
        "budget",
        "--budgets",
        str(budgets_path),
        "--output",
        str(tmp_path / "report.json"),
        "--artifact-root",
        str(tmp_path / "artifacts"),
        *extra,
    ]


def test_main_returns_ok_when_every_budget_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_runtimes(monkeypatch)
    budgets_path = tmp_path / "budgets.json"
    _write_budget_file(budgets_path, _budgets_for_all_runtimes(1_000_000.0))

    assert benchmark_harness.main(_main_budget_argv(tmp_path, budgets_path)) == 0
    assert (tmp_path / "report.json").exists()


def test_main_returns_gate_failed_when_check_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_fake_runtimes(monkeypatch)
    budgets_path = tmp_path / "budgets.json"
    _write_budget_file(budgets_path, _budgets_for_all_runtimes(-1.0))

    exit_code = benchmark_harness.main(_main_budget_argv(tmp_path, budgets_path))

    assert exit_code == ExitCode.GATE_FAILED
    assert int(exit_code) == 4
    assert "Overall status: FAIL" in capsys.readouterr().out
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] is False


def test_main_without_check_exits_ok_even_when_a_budget_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_runtimes(monkeypatch)
    budgets_path = tmp_path / "budgets.json"
    _write_budget_file(budgets_path, _budgets_for_all_runtimes(-1.0))
    argv = [
        arg for arg in _main_budget_argv(tmp_path, budgets_path) if arg != "--check"
    ]

    assert benchmark_harness.main(argv) == 0


@pytest.mark.parametrize(
    ("prepare", "expected_message"),
    [
        (lambda path: None, "cannot be read"),
        (lambda path: path.write_text("{", encoding="utf-8"), "cannot be read"),
        (lambda path: path.write_text("[]", encoding="utf-8"), "must be a JSON object"),
        (lambda path: path.write_text("42", encoding="utf-8"), "must be a JSON object"),
        (
            lambda path: _write_budget_file(path, {"only.one": 1.0}, version="v0.3"),
            "Budget file version must be v0.4",
        ),
        (
            lambda path: path.write_text(
                json.dumps({"version": "v0.4", "budgets": {"a.b": "abc"}}),
                encoding="utf-8",
            ),
            "is not a number",
        ),
        (
            lambda path: _write_budget_file(path, {"only.one": 1.0}),
            "Budget file missing metric keys",
        ),
    ],
)
def test_main_returns_invalid_input_for_unusable_budget_assets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    prepare: Callable[[Path], object],
    expected_message: str,
) -> None:
    _install_fake_runtimes(monkeypatch)
    budgets_path = tmp_path / "budgets.json"
    prepare(budgets_path)

    exit_code = benchmark_harness.main(_main_budget_argv(tmp_path, budgets_path))

    assert exit_code == ExitCode.INVALID_INPUT
    assert expected_message in capsys.readouterr().err


def test_main_rejects_unusable_assets_before_running_any_scenario(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_runtimes(monkeypatch)
    runs: list[str] = []

    def _record_run(spec: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        runs.append(str(spec))
        raise AssertionError("scenarios must not run when an asset is unusable")

    monkeypatch.setattr(benchmark_harness, "_run_runtime_report", _record_run)
    budgets_path = tmp_path / "budgets.json"
    budgets_path.write_text("[]", encoding="utf-8")

    exit_code = benchmark_harness.main(_main_budget_argv(tmp_path, budgets_path))

    assert exit_code == ExitCode.INVALID_INPUT
    assert runs == []
    assert not (tmp_path / "artifacts").exists()


def _main_regression_argv(
    tmp_path: Path, baseline_path: Path, tolerances_path: Path
) -> list[str]:
    return [
        "--check",
        "--profile",
        "pr",
        "--mode",
        "all",
        "--gate-mode",
        "regression",
        "--baseline",
        str(baseline_path),
        "--tolerances",
        str(tolerances_path),
        "--output",
        str(tmp_path / "report.json"),
        "--artifact-root",
        str(tmp_path / "artifacts"),
    ]


def _pr_baseline_config() -> dict[str, Any]:
    return {
        "profile": "pr",
        "mode": "all",
        "iterations": 5000,
        "allocation_kb": 512,
        "profile_equivalent_hours": benchmark_harness.PROFILE_EQUIVALENT_HOURS["pr"],
        "runtimes": benchmark_harness._runtime_config(
            "pr", 5000, ["gpumemprof_cpu", "tfmemprof_cpu"]
        ),
        "retention_validation": dict(benchmark_harness.DEFAULT_RETENTION_VALIDATION),
    }


@pytest.mark.parametrize(
    ("mutate", "expected_message"),
    [
        (
            lambda config: config["runtimes"]["gpumemprof_cpu"].pop("default_interval"),
            "Baseline file runtime 'gpumemprof_cpu' missing config keys: "
            "default_interval",
        ),
        (
            lambda config: config["runtimes"]["gpumemprof_cpu"].update(
                overhead_sample_count="many"
            ),
            "Baseline file runtime 'gpumemprof_cpu' config key "
            "'overhead_sample_count' is not a valid int: 'many'",
        ),
        (
            lambda config: config["retention_validation"].update(
                flush_every_events=None
            ),
            "Baseline file retention_validation config key 'flush_every_events' "
            "is not a valid int: None",
        ),
        (
            lambda config: config["retention_validation"].pop("sample_limit"),
            "Baseline file retention_validation missing config keys: sample_limit",
        ),
        (
            lambda config: config.update(iterations="lots"),
            "Baseline file config key 'iterations' is not a valid int: 'lots'",
        ),
        (
            lambda config: config.update(profile="nightly"),
            "Baseline config mismatch: current=",
        ),
    ],
)
def test_main_returns_invalid_input_for_unusable_baseline_configs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mutate: Callable[[dict[str, Any]], object],
    expected_message: str,
) -> None:
    # A baseline whose nested config is incomplete or holds the wrong type
    # is an unusable asset like any other: INVALID_INPUT, not a traceback.
    _install_fake_runtimes(monkeypatch)
    config = _pr_baseline_config()
    mutate(config)
    baseline_path = tmp_path / "baseline.json"
    tolerances_path = tmp_path / "tolerances.json"
    _write_baseline_file(
        baseline_path,
        config=config,
        metrics={"gpumemprof_cpu.runtime_overhead_pct": 0.0},
    )
    _write_tolerance_file(
        tolerances_path, tolerances={"gpumemprof_cpu.runtime_overhead_pct": 10.0}
    )

    exit_code = benchmark_harness.main(
        _main_regression_argv(tmp_path, baseline_path, tolerances_path)
    )

    assert exit_code == ExitCode.INVALID_INPUT
    assert expected_message in capsys.readouterr().err
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("broken", ["--artifact-root", "--output"])
def test_main_returns_error_when_the_output_location_is_a_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    broken: str,
) -> None:
    _install_fake_runtimes(monkeypatch)
    budgets_path = tmp_path / "budgets.json"
    _write_budget_file(budgets_path, _budgets_for_all_runtimes(1_000_000.0))
    blocker = tmp_path / "afile"
    blocker.write_text("x", encoding="utf-8")
    argv = _main_budget_argv(tmp_path, budgets_path)
    index = argv.index(broken) + 1
    argv[index] = str(blocker if broken == "--artifact-root" else blocker / "r.json")

    exit_code = benchmark_harness.main(argv)

    assert exit_code == ExitCode.ERROR
    assert "Error:" in capsys.readouterr().err


def test_unprofiled_scenario_summary_persists_final_artifact_size(
    tmp_path: Path,
) -> None:
    summary = benchmark_harness._run_unprofiled_scenario(
        tmp_path / "unprofiled",
        iterations=4,
        allocation_kb=16,
    )

    summary_path = Path(summary["artifact_dir"]) / "summary.json"
    persisted = json.loads(summary_path.read_text(encoding="utf-8"))
    final_size = benchmark_harness._directory_size_bytes(summary_path.parent)

    assert summary["artifact_size_bytes"] == final_size
    assert persisted["artifact_size_bytes"] == final_size


def test_run_overhead_report_uses_low_quantile_wall_overhead_trial(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    trial_wall_seconds = {
        1: (0.10, 0.20),  # 100%
        2: (0.10, 0.22),  # 120% selected low quantile
        3: (0.10, 0.30),  # 200%
        4: (0.10, 0.90),  # 800% outlier
        5: (0.10, 1.10),  # 1000% outlier
    }
    trial_cpu_seconds = {
        1: (0.10, 0.18),
        2: (0.10, 0.19),
        3: (0.10, 0.17),
        4: (0.10, 0.21),
        5: (0.10, 0.22),
    }

    def _trial_number(scenario_dir: Path) -> int:
        return int(scenario_dir.parent.name.split("_")[-1])

    def _fake_unprofiled_scenario(
        scenario_dir: Path,
        *,
        iterations: int,
        allocation_kb: int,
    ) -> dict[str, object]:
        _ = iterations, allocation_kb
        trial_number = _trial_number(scenario_dir)
        scenario_dir.mkdir(parents=True, exist_ok=True)
        (scenario_dir / "payload.bin").write_bytes(b"u" * trial_number)
        return benchmark_harness._finalize_scenario_summary(
            scenario_dir,
            {
                "name": "unprofiled",
                "wall_seconds": trial_wall_seconds[trial_number][0],
                "cpu_seconds": trial_cpu_seconds[trial_number][0],
                "checksum": trial_number,
                "artifact_dir": str(scenario_dir),
            },
        )

    def _fake_tracked_scenario(
        spec: benchmark_harness.RuntimeSpec,
        scenario_dir: Path,
        *,
        iterations: int,
        allocation_kb: int,
        sample_count: int,
        sink_overrides: benchmark_harness.SinkOverrides | None = None,
    ) -> dict[str, object]:
        _ = spec, iterations, allocation_kb, sample_count, sink_overrides
        trial_number = _trial_number(scenario_dir)
        scenario_dir.mkdir(parents=True, exist_ok=True)
        output_path = scenario_dir / "events.json"
        output_path.write_text("{}", encoding="utf-8")
        return benchmark_harness._finalize_scenario_summary(
            scenario_dir,
            {
                "name": "gpumemprof_cpu",
                "wall_seconds": trial_wall_seconds[trial_number][1],
                "cpu_seconds": trial_cpu_seconds[trial_number][1],
                "checksum": trial_number,
                "sample_count": 5,
                "emitted_samples": 5,
                "event_count": 7,
                "collector_failure_event_count": 0,
                "stats": {},
                "artifact_dir": str(scenario_dir),
                "output_path": str(output_path),
            },
        )

    monkeypatch.setattr(
        benchmark_harness,
        "_run_unprofiled_scenario",
        _fake_unprofiled_scenario,
    )
    monkeypatch.setattr(
        benchmark_harness,
        "_run_tracked_scenario",
        _fake_tracked_scenario,
    )
    monkeypatch.setattr(benchmark_harness, "DEFAULT_OVERHEAD_TRIAL_COUNT", 5)
    monkeypatch.setattr(benchmark_harness, "DEFAULT_OVERHEAD_TRIAL_QUANTILE", 0.25)

    report = benchmark_harness._run_overhead_report(
        benchmark_harness.RuntimeSpec(
            name="gpumemprof_cpu",
            default_interval=0.1,
            factory=lambda artifact_dir, interval, sink_overrides: _UnusedRuntimeSession(),
        ),
        tmp_path / "gpumemprof_cpu",
        iterations=10,
        allocation_kb=64,
    )

    assert report["trial_count"] == 5
    assert report["trial_quantile"] == pytest.approx(0.25)
    assert report["selected_trial"] == 2
    assert report["metrics"]["runtime_overhead_pct"] == pytest.approx(120.0)
    assert len(report["trial_metrics"]) == 5
    assert Path(report["scenarios"]["unprofiled"]["artifact_dir"]).name == "unprofiled"
    assert (
        Path(report["scenarios"]["tracked_default"]["artifact_dir"]).name
        == "tracked_default"
    )
    assert Path(report["scenarios"]["tracked_default"]["output_path"]).exists()
    assert not (tmp_path / "gpumemprof_cpu" / ".overhead_trials").exists()
    assert report["scratch_root"] is None


def test_run_overhead_report_runs_trials_under_scratch_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    scratch_root = tmp_path / "scratch"
    runtime_dir = tmp_path / "artifacts" / "gpumemprof_cpu"
    trial_dirs: list[Path] = []

    def _fake_unprofiled_scenario(
        scenario_dir: Path,
        *,
        iterations: int,
        allocation_kb: int,
    ) -> dict[str, object]:
        _ = iterations, allocation_kb
        trial_dirs.append(scenario_dir)
        scenario_dir.mkdir(parents=True, exist_ok=True)
        return benchmark_harness._finalize_scenario_summary(
            scenario_dir,
            {
                "name": "unprofiled",
                "wall_seconds": 0.1,
                "cpu_seconds": 0.1,
                "checksum": 1,
                "artifact_dir": str(scenario_dir),
            },
        )

    def _fake_tracked_scenario(
        spec: benchmark_harness.RuntimeSpec,
        scenario_dir: Path,
        *,
        iterations: int,
        allocation_kb: int,
        sample_count: int,
        sink_overrides: benchmark_harness.SinkOverrides | None = None,
    ) -> dict[str, object]:
        _ = spec, iterations, allocation_kb, sample_count, sink_overrides
        trial_dirs.append(scenario_dir)
        scenario_dir.mkdir(parents=True, exist_ok=True)
        output_path = scenario_dir / "events.json"
        output_path.write_text("{}", encoding="utf-8")
        return benchmark_harness._finalize_scenario_summary(
            scenario_dir,
            {
                "name": "gpumemprof_cpu",
                "wall_seconds": 0.2,
                "cpu_seconds": 0.2,
                "checksum": 1,
                "sample_count": 1,
                "emitted_samples": 1,
                "event_count": 1,
                "collector_failure_event_count": 0,
                "stats": {},
                "artifact_dir": str(scenario_dir),
                "output_path": str(output_path),
            },
        )

    monkeypatch.setattr(
        benchmark_harness, "_run_unprofiled_scenario", _fake_unprofiled_scenario
    )
    monkeypatch.setattr(
        benchmark_harness, "_run_tracked_scenario", _fake_tracked_scenario
    )
    monkeypatch.setattr(benchmark_harness, "DEFAULT_OVERHEAD_TRIAL_COUNT", 2)

    report = benchmark_harness._run_overhead_report(
        benchmark_harness.RuntimeSpec(
            name="gpumemprof_cpu",
            default_interval=0.1,
            factory=lambda artifact_dir, interval, sink_overrides: _UnusedRuntimeSession(),
        ),
        runtime_dir,
        iterations=10,
        allocation_kb=64,
        scratch_root=scratch_root,
    )

    assert len(trial_dirs) == 4
    assert all(
        path.is_relative_to(scratch_root / "gpumemprof_cpu" / "overhead_trials")
        for path in trial_dirs
    )
    assert report["scratch_root"] == str(scratch_root)
    unprofiled_dir = Path(report["scenarios"]["unprofiled"]["artifact_dir"])
    tracked_dir = Path(report["scenarios"]["tracked_default"]["artifact_dir"])
    assert unprofiled_dir == runtime_dir / "overhead" / "unprofiled"
    assert tracked_dir == runtime_dir / "overhead" / "tracked_default"
    assert (unprofiled_dir / "summary.json").exists()
    assert Path(report["scenarios"]["tracked_default"]["output_path"]).exists()
    assert not (scratch_root / "gpumemprof_cpu").exists()
    assert not (runtime_dir / ".overhead_trials").exists()


class _SleepingRuntimeSession(benchmark_harness.RuntimeSession):
    """Session whose only per-sample cost is an injected sleep."""

    def __init__(self, sleep_seconds: float) -> None:
        self.sleep_seconds = sleep_seconds

    def start(self) -> None:
        return None

    def emit_sample(self, index: int) -> None:
        _ = index
        if self.sleep_seconds:
            time.sleep(self.sleep_seconds)

    def finish(self) -> dict[str, object]:
        return {
            "stats": {},
            "event_count": 0,
            "collector_failure_event_count": 0,
            "output_path": "",
        }


def _overhead_pct_for_session(
    tmp_path: Path, session: benchmark_harness.RuntimeSession
) -> float:
    spec = benchmark_harness.RuntimeSpec(
        name="gpumemprof_cpu",
        default_interval=0.1,
        factory=lambda artifact_dir, interval, sink_overrides: session,
    )
    report = benchmark_harness._run_overhead_report(
        spec,
        tmp_path / "gpumemprof_cpu",
        iterations=500,
        allocation_kb=64,
        scratch_root=tmp_path / "scratch",
    )
    return float(report["metrics"]["runtime_overhead_pct"])


def test_regression_gate_catches_injected_sleep_per_sample(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(benchmark_harness, "DEFAULT_OVERHEAD_TRIAL_COUNT", 2)
    baseline = benchmark_harness.load_regression_baseline(
        benchmark_harness._default_runtime_baseline_path()
    )
    tolerances = benchmark_harness.load_regression_tolerances(
        benchmark_harness._default_runtime_tolerances_path()
    )
    metric = "gpumemprof_cpu.runtime_overhead_pct"

    healthy = _overhead_pct_for_session(
        tmp_path / "healthy", _SleepingRuntimeSession(0.0)
    )
    # 1 ms per sample over 500 samples adds 0.5 s of wall time to a workload
    # that takes a few milliseconds, so the ratio climbs by thousands of points
    # regardless of how fast the machine is.
    regressed = _overhead_pct_for_session(
        tmp_path / "regressed", _SleepingRuntimeSession(0.001)
    )

    assert regressed - healthy > float(tolerances[metric])
    checks = benchmark_harness.evaluate_regressions(
        {metric: regressed}, baseline["metrics"], tolerances
    )
    assert checks[metric]["passed"] is False, checks
    checks = benchmark_harness.evaluate_regressions(
        {metric: healthy}, baseline["metrics"], tolerances
    )
    assert checks[metric]["passed"] is True, checks


# Off-CPU cost per emitted sample at which the shipped v0.4 regression gate
# flips for runtime_overhead_pct, given a tracked run at the baseline's CPU
# overhead and a 0.10 s unprofiled workload: (706.23 + 150 - 706.38) points of
# a 0.10 s reference spread over 5,000 samples. A baseline or tolerance change
# that moves this number changes the gate's resolution and must be deliberate.
OVERHEAD_GATE_OFF_CPU_THRESHOLD_US_PER_SAMPLE = 30.0


def _overhead_metrics_for_off_cpu_cost(
    off_cpu_us_per_sample: float,
    *,
    cpu_overhead_pct: float,
    sample_count: int,
    unprofiled_seconds: float = 0.10,
) -> dict[str, float]:
    """Synthetic trial timings: a CPU-bound reference plus an off-CPU cost."""
    tracked_cpu = unprofiled_seconds * (1.0 + cpu_overhead_pct / 100.0)
    tracked_wall = tracked_cpu + off_cpu_us_per_sample * 1e-6 * sample_count
    unprofiled = {
        "wall_seconds": unprofiled_seconds,
        "cpu_seconds": unprofiled_seconds,
        "artifact_size_bytes": 0,
    }
    tracked = {
        "wall_seconds": tracked_wall,
        "cpu_seconds": tracked_cpu,
        "artifact_size_bytes": 0,
    }
    return benchmark_harness._build_overhead_metrics(unprofiled, tracked)


def test_regression_gate_resolution_for_off_cpu_cost_per_sample() -> None:
    baseline = benchmark_harness.load_regression_baseline(
        benchmark_harness._default_runtime_baseline_path()
    )
    tolerances = benchmark_harness.load_regression_tolerances(
        benchmark_harness._default_runtime_tolerances_path()
    )
    runtime_metric = "gpumemprof_cpu.runtime_overhead_pct"
    cpu_metric = "gpumemprof_cpu.cpu_overhead_pct"
    sample_count = benchmark_harness._overhead_sample_count(
        benchmark_harness._RUNTIME_SPECS["gpumemprof_cpu"],
        benchmark_harness.DEFAULT_ITERATIONS,
    )
    assert sample_count == 5_000

    implied_threshold_us = (
        (
            baseline["metrics"][runtime_metric]
            + tolerances[runtime_metric]
            - baseline["metrics"][cpu_metric]
        )
        / 100.0
        * 0.10
        / sample_count
        * 1e6
    )
    assert implied_threshold_us == pytest.approx(
        OVERHEAD_GATE_OFF_CPU_THRESHOLD_US_PER_SAMPLE, abs=0.1
    )

    def _gate(off_cpu_us_per_sample: float) -> dict[str, dict[str, object]]:
        metrics = _overhead_metrics_for_off_cpu_cost(
            off_cpu_us_per_sample,
            cpu_overhead_pct=baseline["metrics"][cpu_metric],
            sample_count=sample_count,
        )
        return benchmark_harness.evaluate_regressions(
            {
                runtime_metric: metrics["runtime_overhead_pct"],
                cpu_metric: metrics["cpu_overhead_pct"],
            },
            baseline["metrics"],
            tolerances,
        )

    below = _gate(OVERHEAD_GATE_OFF_CPU_THRESHOLD_US_PER_SAMPLE - 0.5)
    above = _gate(OVERHEAD_GATE_OFF_CPU_THRESHOLD_US_PER_SAMPLE + 0.5)

    assert below[cpu_metric]["delta"] == pytest.approx(0.0, abs=1e-9)
    assert below[runtime_metric]["passed"] is True, below
    assert above[cpu_metric]["passed"] is True, above
    assert above[runtime_metric]["passed"] is False, above


def test_run_tracked_scenario_finalizes_session_on_emit_failure(
    tmp_path: Path,
) -> None:
    session = _FailingRuntimeSession()
    spec = benchmark_harness.RuntimeSpec(
        name="gpumemprof_cpu",
        default_interval=0.1,
        factory=lambda artifact_dir, interval, sink_overrides: session,
    )

    with pytest.raises(RuntimeError, match="sample failed"):
        benchmark_harness._run_tracked_scenario(
            spec,
            tmp_path / "tracked",
            iterations=4,
            allocation_kb=16,
            sample_count=1,
        )

    assert session.finish_calls == 1


@pytest.mark.parametrize(
    ("rss_delta_bytes", "expected_daily_growth", "budget_passed"),
    [
        pytest.param(-16_384, -4_718_592_000.0, True, id="decreasing-rss"),
        pytest.param(0, 0.0, True, id="stable-rss"),
        pytest.param(16_384, 4_718_592_000.0, False, id="growth-exceeds-budget"),
    ],
)
def test_run_soak_scenario_normalizes_rss_growth_and_enforces_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rss_delta_bytes: int,
    expected_daily_growth: float,
    budget_passed: bool,
) -> None:
    monkeypatch.setitem(benchmark_harness.PROFILE_EQUIVALENT_HOURS, "pr", 0.0001)
    baseline_rss = 128 * 1024 * 1024
    # Four samples, one checkpoint each: the warmup checkpoint supplies the
    # baseline, then a transient peak, a return to baseline, and the final
    # in-loop reading. The last reading is taken after session.finish() and
    # must not feed the growth metrics.
    rss_readings = iter(
        [
            baseline_rss,
            baseline_rss + 65_536,
            baseline_rss,
            baseline_rss + rss_delta_bytes,
            baseline_rss + rss_delta_bytes + 100 * 1024 * 1024,
        ]
    )
    monkeypatch.setattr(
        benchmark_harness, "_process_rss_bytes", lambda: next(rss_readings)
    )
    spec = benchmark_harness.RuntimeSpec(
        name="gpumemprof_cpu",
        default_interval=0.1,
        factory=lambda artifact_dir, interval, sink_overrides: _UnusedRuntimeSession(),
    )

    summary = benchmark_harness._run_soak_scenario(
        spec, tmp_path / "soak", profile="pr"
    )

    assert summary["sample_count"] == 4
    assert summary["equivalent_seconds"] == pytest.approx(0.4)
    assert summary["rss_warmup_sample_count"] == 1
    assert summary["rss_measured_sample_count"] == 3
    assert summary["rss_measured_equivalent_seconds"] == pytest.approx(0.3)
    assert summary["rss_checkpoint_count"] == 4
    assert summary["rss_baseline_bytes"] == baseline_rss
    assert summary["rss_final_bytes"] == baseline_rss + rss_delta_bytes
    assert summary["rss_delta_bytes"] == rss_delta_bytes
    assert summary["max_rss_delta_bytes"] == 65_536.0
    assert summary["rss_growth_per_24h_equiv"] == pytest.approx(expected_daily_growth)
    assert summary["finalization_rss_delta_bytes"] == 100 * 1024 * 1024

    metric = "gpumemprof_cpu.rss_growth_per_24h_equiv"
    checks = benchmark_harness.evaluate_budgets(
        {metric: summary["rss_growth_per_24h_equiv"]},
        {metric: 1_000_000_000.0},
    )
    assert checks[metric]["passed"] is budget_passed


class _RssModelRuntimeSession(benchmark_harness.RuntimeSession):
    """Session whose simulated RSS is driven by sample and finish activity."""

    def __init__(
        self,
        *,
        base_rss: int,
        startup_bytes: int = 0,
        leak_bytes_per_sample: int = 0,
        finish_bytes: int = 0,
    ) -> None:
        self.rss = base_rss
        self.startup_bytes = startup_bytes
        self.leak_bytes_per_sample = leak_bytes_per_sample
        self.finish_bytes = finish_bytes

    def start(self) -> None:
        return None

    def emit_sample(self, index: int) -> None:
        if index == 0:
            self.rss += self.startup_bytes
        self.rss += self.leak_bytes_per_sample

    def finish(self) -> dict[str, object]:
        self.rss += self.finish_bytes
        return {
            "stats": {},
            "event_count": 0,
            "collector_failure_event_count": 0,
            "output_path": "",
        }


def _soak_with_rss_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    session: _RssModelRuntimeSession,
) -> dict[str, Any]:
    monkeypatch.setattr(benchmark_harness, "_process_rss_bytes", lambda: session.rss)
    spec = benchmark_harness.RuntimeSpec(
        name="gpumemprof_cpu",
        default_interval=0.1,
        factory=lambda artifact_dir, interval, sink_overrides: session,
    )
    return benchmark_harness._run_soak_scenario(spec, tmp_path / "soak", profile="pr")


def test_soak_rss_checkpoints_cover_warmup_and_final_sample() -> None:
    checkpoints = benchmark_harness._soak_rss_checkpoints(216_000)
    assert len(checkpoints) == benchmark_harness.SOAK_RSS_CHECKPOINT_COUNT
    assert checkpoints[0] == 4_319
    assert checkpoints[-1] == 215_999
    assert benchmark_harness._soak_rss_checkpoints(1) == [0]
    assert benchmark_harness._soak_rss_checkpoints(4) == [0, 1, 2, 3]
    # A sample count that is not a multiple of the stride still ends on the
    # final sample.
    assert benchmark_harness._soak_rss_checkpoints(101)[-1] == 100


def test_run_soak_scenario_excludes_finalization_and_startup_from_rss_growth(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # A real CPU session loads every retained sink segment back into memory
    # while closing (rollups) and exports its history; the residual RSS after
    # that transient is allocator-dependent and must not be read as a leak.
    session = _RssModelRuntimeSession(
        base_rss=40 * 1024 * 1024,
        startup_bytes=16 * 1024 * 1024,
        finish_bytes=70 * 1024 * 1024,
    )

    summary = _soak_with_rss_model(monkeypatch, tmp_path, session)

    assert summary["sample_count"] == 216_000
    assert summary["rss_warmup_sample_count"] == 4_320
    assert summary["rss_measured_sample_count"] == 211_680
    assert summary["rss_baseline_bytes"] == 56 * 1024 * 1024
    assert summary["max_rss_delta_bytes"] == 0.0
    assert summary["rss_delta_bytes"] == 0
    assert summary["rss_growth_per_24h_equiv"] == 0.0
    assert summary["rss_after_finish_bytes"] == 126 * 1024 * 1024
    assert summary["finalization_rss_delta_bytes"] == 70 * 1024 * 1024


@pytest.mark.parametrize(
    ("leak_bytes_per_sample", "expected_passed"),
    [
        pytest.param(64, True, id="below-tolerance"),
        pytest.param(1_024, False, id="synthetic-leak"),
    ],
)
def test_regression_gate_catches_synthetic_soak_leak(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    leak_bytes_per_sample: int,
    expected_passed: bool,
) -> None:
    session = _RssModelRuntimeSession(
        base_rss=40 * 1024 * 1024,
        leak_bytes_per_sample=leak_bytes_per_sample,
        finish_bytes=70 * 1024 * 1024,
    )

    summary = _soak_with_rss_model(monkeypatch, tmp_path, session)

    baseline = benchmark_harness.load_regression_baseline(
        benchmark_harness._default_runtime_baseline_path()
    )
    tolerances = benchmark_harness.load_regression_tolerances(
        benchmark_harness._default_runtime_tolerances_path()
    )
    metrics = {
        "gpumemprof_cpu.max_rss_delta_bytes": float(summary["max_rss_delta_bytes"]),
        "gpumemprof_cpu.rss_growth_per_24h_equiv": float(
            summary["rss_growth_per_24h_equiv"]
        ),
    }
    checks = benchmark_harness.evaluate_regressions(
        metrics, baseline["metrics"], tolerances
    )

    assert summary["max_rss_delta_bytes"] == 211_680 * leak_bytes_per_sample
    assert all(check["passed"] is expected_passed for check in checks.values()), checks


def test_run_soak_scenario_finalizes_session_on_emit_failure(tmp_path: Path) -> None:
    session = _FailingRuntimeSession()
    spec = benchmark_harness.RuntimeSpec(
        name="gpumemprof_cpu",
        default_interval=0.1,
        factory=lambda artifact_dir, interval, sink_overrides: session,
    )

    with pytest.raises(RuntimeError, match="sample failed"):
        benchmark_harness._run_soak_scenario(
            spec,
            tmp_path / "soak",
            profile="pr",
        )

    assert session.finish_calls == 1


def test_run_retention_validation_finalizes_session_on_emit_failure(
    tmp_path: Path,
) -> None:
    session = _FailingRuntimeSession()
    spec = benchmark_harness.RuntimeSpec(
        name="gpumemprof_cpu",
        default_interval=0.1,
        factory=lambda artifact_dir, interval, sink_overrides: session,
    )

    with pytest.raises(RuntimeError, match="sample failed"):
        benchmark_harness._run_retention_validation(
            spec,
            tmp_path / "retention",
        )

    assert session.finish_calls == 1


def test_run_tracked_scenario_does_not_retry_finish_after_finish_failure(
    tmp_path: Path,
) -> None:
    session = _FinishFailingRuntimeSession()
    spec = benchmark_harness.RuntimeSpec(
        name="gpumemprof_cpu",
        default_interval=0.1,
        factory=lambda artifact_dir, interval, sink_overrides: session,
    )

    with pytest.raises(RuntimeError, match="finish failed"):
        benchmark_harness._run_tracked_scenario(
            spec,
            tmp_path / "tracked",
            iterations=4,
            allocation_kb=16,
            sample_count=1,
        )

    assert session.finish_calls == 1


def test_run_soak_scenario_does_not_retry_finish_after_finish_failure(
    tmp_path: Path,
) -> None:
    session = _FinishFailingRuntimeSession()
    spec = benchmark_harness.RuntimeSpec(
        name="gpumemprof_cpu",
        default_interval=0.1,
        factory=lambda artifact_dir, interval, sink_overrides: session,
    )

    with pytest.raises(RuntimeError, match="finish failed"):
        benchmark_harness._run_soak_scenario(
            spec,
            tmp_path / "soak",
            profile="pr",
        )

    assert session.finish_calls == 1


def test_run_retention_validation_does_not_retry_finish_after_finish_failure(
    tmp_path: Path,
) -> None:
    session = _FinishFailingRuntimeSession()
    spec = benchmark_harness.RuntimeSpec(
        name="gpumemprof_cpu",
        default_interval=0.1,
        factory=lambda artifact_dir, interval, sink_overrides: session,
    )

    with pytest.raises(RuntimeError, match="finish failed"):
        benchmark_harness._run_retention_validation(
            spec,
            tmp_path / "retention",
        )

    assert session.finish_calls == 1


def test_benchmark_harness_writes_v04_report_with_expected_shape(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_runtimes(monkeypatch)
    budgets_path = tmp_path / "budgets.json"
    _write_budget_file(
        budgets_path,
        {
            "gpumemprof_cpu.runtime_overhead_pct": 100.0,
            "gpumemprof_cpu.cpu_overhead_pct": 100.0,
            "gpumemprof_cpu.artifact_growth_bytes": 10_000.0,
            "gpumemprof_cpu.rss_growth_per_24h_equiv": 50_000.0,
            "gpumemprof_cpu.max_rss_delta_bytes": 50_000.0,
            "gpumemprof_cpu.final_retained_bytes": 50_000.0,
            "gpumemprof_cpu.final_retained_files": 10.0,
            "gpumemprof_cpu.collector_failure_event_count": 1.0,
            "gpumemprof_cpu.history_dropped_events": 100.0,
            "gpumemprof_cpu.history_dropped_samples": 100.0,
            "gpumemprof_cpu.history_dropped_alerts": 100.0,
            "gpumemprof_cpu.rollover_count": 10.0,
            "gpumemprof_cpu.pruned_segment_count": 10.0,
            "gpumemprof_cpu.pruned_bytes": 10_000.0,
            "tfmemprof_cpu.runtime_overhead_pct": 100.0,
            "tfmemprof_cpu.cpu_overhead_pct": 100.0,
            "tfmemprof_cpu.artifact_growth_bytes": 10_000.0,
            "tfmemprof_cpu.rss_growth_per_24h_equiv": 50_000.0,
            "tfmemprof_cpu.max_rss_delta_bytes": 50_000.0,
            "tfmemprof_cpu.final_retained_bytes": 50_000.0,
            "tfmemprof_cpu.final_retained_files": 10.0,
            "tfmemprof_cpu.collector_failure_event_count": 1.0,
            "tfmemprof_cpu.history_dropped_events": 100.0,
            "tfmemprof_cpu.history_dropped_samples": 100.0,
            "tfmemprof_cpu.history_dropped_alerts": 100.0,
            "tfmemprof_cpu.rollover_count": 10.0,
            "tfmemprof_cpu.pruned_segment_count": 10.0,
            "tfmemprof_cpu.pruned_bytes": 10_000.0,
        },
    )

    output_path = tmp_path / "report.json"
    artifact_root = tmp_path / "artifacts"

    report = benchmark_harness.run_benchmark_harness(
        profile="pr",
        mode="all",
        gate_mode="budget",
        budgets_path=budgets_path,
        baseline_path=None,
        tolerances_path=None,
        artifact_root=artifact_root,
        output_path=output_path,
    )

    assert output_path.exists()
    assert report["version"] == benchmark_harness.REPORT_VERSION
    assert report["passed"] is True
    assert report["gate_mode"] == "budget"
    assert set(report["runtimes"].keys()) == {"gpumemprof_cpu", "tfmemprof_cpu"}
    assert (
        report["runtimes"]["gpumemprof_cpu"]["soak"]["retention_validation"]["passed"]
        is True
    )
    assert report["metrics"]["tfmemprof_cpu.max_rss_delta_bytes"] == 4096.0
    assert (
        report["budget_checks"]["gpumemprof_cpu.runtime_overhead_pct"]["passed"] is True
    )
    assert report["failure_diagnostics"] == []


def test_benchmark_harness_budget_mode_fails_intentional_violation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_runtimes(monkeypatch)
    budgets_path = tmp_path / "strict_budgets.json"
    _write_budget_file(
        budgets_path,
        {
            "gpumemprof_cpu.runtime_overhead_pct": 1.0,
            "gpumemprof_cpu.cpu_overhead_pct": 1.0,
            "gpumemprof_cpu.artifact_growth_bytes": 10.0,
            "gpumemprof_cpu.rss_growth_per_24h_equiv": 10.0,
            "gpumemprof_cpu.max_rss_delta_bytes": 10.0,
            "gpumemprof_cpu.final_retained_bytes": 10.0,
            "gpumemprof_cpu.final_retained_files": 1.0,
            "gpumemprof_cpu.collector_failure_event_count": 0.0,
            "gpumemprof_cpu.history_dropped_events": 0.0,
            "gpumemprof_cpu.history_dropped_samples": 0.0,
            "gpumemprof_cpu.history_dropped_alerts": 0.0,
            "gpumemprof_cpu.rollover_count": 0.0,
            "gpumemprof_cpu.pruned_segment_count": 0.0,
            "gpumemprof_cpu.pruned_bytes": 0.0,
        },
    )

    report = benchmark_harness.run_benchmark_harness(
        profile="pr",
        mode="all",
        gate_mode="budget",
        budgets_path=budgets_path,
        baseline_path=None,
        tolerances_path=None,
        artifact_root=tmp_path / "artifacts",
        output_path=tmp_path / "report.json",
        runtime_names=["gpumemprof_cpu"],
    )

    assert report["passed"] is False
    assert (
        report["budget_checks"]["gpumemprof_cpu.runtime_overhead_pct"]["passed"]
        is False
    )
    assert any("collector=healthy" in item for item in report["failure_diagnostics"])
    assert any(
        "history_retained_events=24" in item for item in report["failure_diagnostics"]
    )


def test_evaluate_regressions_accepts_metric_improvements() -> None:
    metrics = {
        "gpumemprof_cpu.runtime_overhead_pct": 8.0,
        "gpumemprof_cpu.cpu_overhead_pct": 7.0,
    }
    baseline_metrics = {
        "gpumemprof_cpu.runtime_overhead_pct": 10.0,
        "gpumemprof_cpu.cpu_overhead_pct": 9.0,
    }
    tolerances = {
        "gpumemprof_cpu.runtime_overhead_pct": 0.5,
        "gpumemprof_cpu.cpu_overhead_pct": 0.5,
    }

    checks = benchmark_harness.evaluate_regressions(
        metrics,
        baseline_metrics,
        tolerances,
    )

    assert all(check["passed"] for check in checks.values())
    assert checks["gpumemprof_cpu.runtime_overhead_pct"]["delta"] == -2.0


def test_pct_overhead_preserves_signed_values() -> None:
    assert benchmark_harness._pct_overhead(100.0, 98.0) == pytest.approx(-2.0)
    assert benchmark_harness._pct_overhead(100.0, 103.5) == pytest.approx(3.5)


def test_normalize_comparison_config_preserves_integral_fields() -> None:
    config = benchmark_harness._normalize_comparison_config(
        {
            "profile": "pr",
            "mode": "all",
            "iterations": 10,
            "allocation_kb": 64,
            "profile_equivalent_hours": 6.0,
            "runtimes": {
                "gpumemprof_cpu": {
                    "default_interval": 0.1,
                    "overhead_sample_count": 10,
                    "soak_sample_count": 216000,
                }
            },
            "retention_validation": benchmark_harness.DEFAULT_RETENTION_VALIDATION,
        },
        label="Baseline file",
    )

    assert config["iterations"] == 10
    assert config["allocation_kb"] == 64
    assert isinstance(config["iterations"], int)
    assert isinstance(config["allocation_kb"], int)
    assert isinstance(
        config["runtimes"]["gpumemprof_cpu"]["overhead_sample_count"],
        int,
    )


def test_run_benchmark_harness_regression_mode_writes_comparison_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_runtimes(monkeypatch)
    output_path = tmp_path / "report.json"
    artifact_root = tmp_path / "artifacts"

    config = {
        "profile": "pr",
        "mode": "all",
        "iterations": 5000,
        "allocation_kb": 512,
        "profile_equivalent_hours": benchmark_harness.PROFILE_EQUIVALENT_HOURS["pr"],
        "runtimes": benchmark_harness._runtime_config(
            "pr",
            5000,
            ["gpumemprof_cpu", "tfmemprof_cpu"],
        ),
        "retention_validation": dict(benchmark_harness.DEFAULT_RETENTION_VALIDATION),
    }
    metrics = {
        "gpumemprof_cpu.runtime_overhead_pct": 4.0,
        "gpumemprof_cpu.cpu_overhead_pct": 3.0,
        "gpumemprof_cpu.artifact_growth_bytes": 1024.0,
        "gpumemprof_cpu.rss_growth_per_24h_equiv": 4096.0,
        "gpumemprof_cpu.max_rss_delta_bytes": 2048.0,
        "gpumemprof_cpu.final_retained_bytes": 2048.0,
        "gpumemprof_cpu.final_retained_files": 2.0,
        "gpumemprof_cpu.collector_failure_event_count": 0.0,
        "gpumemprof_cpu.history_dropped_events": 0.0,
        "gpumemprof_cpu.history_dropped_samples": 0.0,
        "gpumemprof_cpu.history_dropped_alerts": 0.0,
        "gpumemprof_cpu.rollover_count": 1.0,
        "gpumemprof_cpu.pruned_segment_count": 1.0,
        "gpumemprof_cpu.pruned_bytes": 512.0,
        "tfmemprof_cpu.runtime_overhead_pct": 6.0,
        "tfmemprof_cpu.cpu_overhead_pct": 5.0,
        "tfmemprof_cpu.artifact_growth_bytes": 2048.0,
        "tfmemprof_cpu.rss_growth_per_24h_equiv": 8192.0,
        "tfmemprof_cpu.max_rss_delta_bytes": 4096.0,
        "tfmemprof_cpu.final_retained_bytes": 2048.0,
        "tfmemprof_cpu.final_retained_files": 2.0,
        "tfmemprof_cpu.collector_failure_event_count": 0.0,
        "tfmemprof_cpu.history_dropped_events": 0.0,
        "tfmemprof_cpu.history_dropped_samples": 0.0,
        "tfmemprof_cpu.history_dropped_alerts": 0.0,
        "tfmemprof_cpu.rollover_count": 1.0,
        "tfmemprof_cpu.pruned_segment_count": 1.0,
        "tfmemprof_cpu.pruned_bytes": 512.0,
    }
    baseline_path = tmp_path / "baseline.json"
    tolerances_path = tmp_path / "tolerances.json"
    _write_baseline_file(baseline_path, config=config, metrics=metrics)
    _write_tolerance_file(
        tolerances_path,
        tolerances={metric_key: 50.0 for metric_key in metrics},
    )

    report = benchmark_harness.run_benchmark_harness(
        profile="pr",
        mode="all",
        gate_mode="regression",
        budgets_path=None,
        baseline_path=baseline_path,
        tolerances_path=tolerances_path,
        artifact_root=artifact_root,
        output_path=output_path,
    )

    assert output_path.exists()
    assert report["gate_mode"] == "regression"
    assert report["passed"] is True
    assert report["baseline"]["config"]["iterations"] == 5000
    assert report["regression_checks"]["tfmemprof_cpu.pruned_bytes"]["passed"] is True


def test_benchmark_harness_regression_mode_fails_intentional_regression(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_runtimes(monkeypatch)
    config = {
        "profile": "pr",
        "mode": "all",
        "iterations": 5000,
        "allocation_kb": 512,
        "profile_equivalent_hours": benchmark_harness.PROFILE_EQUIVALENT_HOURS["pr"],
        "runtimes": benchmark_harness._runtime_config("pr", 5000, ["gpumemprof_cpu"]),
        "retention_validation": dict(benchmark_harness.DEFAULT_RETENTION_VALIDATION),
    }
    baseline_metrics = {
        "gpumemprof_cpu.runtime_overhead_pct": 0.0,
        "gpumemprof_cpu.cpu_overhead_pct": 0.0,
        "gpumemprof_cpu.artifact_growth_bytes": 0.0,
        "gpumemprof_cpu.rss_growth_per_24h_equiv": 0.0,
        "gpumemprof_cpu.max_rss_delta_bytes": 0.0,
        "gpumemprof_cpu.final_retained_bytes": 0.0,
        "gpumemprof_cpu.final_retained_files": 0.0,
        "gpumemprof_cpu.collector_failure_event_count": 0.0,
        "gpumemprof_cpu.history_dropped_events": 0.0,
        "gpumemprof_cpu.history_dropped_samples": 0.0,
        "gpumemprof_cpu.history_dropped_alerts": 0.0,
        "gpumemprof_cpu.rollover_count": 0.0,
        "gpumemprof_cpu.pruned_segment_count": 0.0,
        "gpumemprof_cpu.pruned_bytes": 0.0,
    }
    baseline_path = tmp_path / "baseline.json"
    tolerances_path = tmp_path / "tolerances.json"
    _write_baseline_file(
        baseline_path,
        config=config,
        metrics=baseline_metrics,
    )
    _write_tolerance_file(
        tolerances_path,
        tolerances={metric_key: 0.0 for metric_key in baseline_metrics},
    )

    report = benchmark_harness.run_benchmark_harness(
        profile="pr",
        mode="all",
        gate_mode="regression",
        budgets_path=None,
        baseline_path=baseline_path,
        tolerances_path=tolerances_path,
        artifact_root=tmp_path / "artifacts",
        output_path=tmp_path / "report.json",
        runtime_names=["gpumemprof_cpu"],
    )

    assert report["passed"] is False
    assert (
        report["regression_checks"]["gpumemprof_cpu.runtime_overhead_pct"]["passed"]
        is False
    )
    assert any(
        "gpumemprof_cpu.runtime_overhead_pct" in item
        for item in report["failure_diagnostics"]
    )


def test_run_benchmark_harness_rejects_baseline_config_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_runtimes(monkeypatch)
    baseline_path = tmp_path / "baseline.json"
    tolerances_path = tmp_path / "tolerances.json"

    _write_baseline_file(
        baseline_path,
        config={
            "profile": "nightly",
            "mode": "all",
            "iterations": 99,
            "allocation_kb": 64,
            "profile_equivalent_hours": 24.0,
            "runtimes": benchmark_harness._runtime_config(
                "nightly",
                99,
                ["gpumemprof_cpu"],
            ),
            "retention_validation": dict(
                benchmark_harness.DEFAULT_RETENTION_VALIDATION
            ),
        },
        metrics={"gpumemprof_cpu.runtime_overhead_pct": 0.0},
    )
    _write_tolerance_file(
        tolerances_path,
        tolerances={"gpumemprof_cpu.runtime_overhead_pct": 10.0},
    )

    with pytest.raises(ValueError, match="Baseline config mismatch"):
        benchmark_harness.run_benchmark_harness(
            profile="pr",
            mode="all",
            gate_mode="regression",
            budgets_path=None,
            baseline_path=baseline_path,
            tolerances_path=tolerances_path,
            artifact_root=tmp_path / "artifacts",
            output_path=tmp_path / "report.json",
            runtime_names=["gpumemprof_cpu"],
        )


def test_load_regression_baseline_rejects_wrong_version(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    _write_baseline_file(
        baseline_path,
        config={
            "profile": "pr",
            "mode": "all",
            "iterations": 8,
            "allocation_kb": 64,
            "profile_equivalent_hours": 6.0,
            "runtimes": benchmark_harness._runtime_config(
                "pr",
                8,
                ["gpumemprof_cpu"],
            ),
            "retention_validation": dict(
                benchmark_harness.DEFAULT_RETENTION_VALIDATION
            ),
        },
        metrics={"gpumemprof_cpu.runtime_overhead_pct": 0.0},
        version="v0.3",
    )

    with pytest.raises(ValueError, match="Baseline file version"):
        benchmark_harness.load_regression_baseline(baseline_path)


def test_load_budget_thresholds_rejects_wrong_version(tmp_path: Path) -> None:
    budget_path = tmp_path / "budget.json"
    _write_budget_file(
        budget_path,
        {"gpumemprof_cpu.runtime_overhead_pct": 10.0},
        version="v0.3",
    )

    with pytest.raises(ValueError, match="Budget file version"):
        benchmark_harness.load_budget_thresholds(budget_path)


def test_load_regression_tolerances_requires_all_metrics(tmp_path: Path) -> None:
    tolerances_path = tmp_path / "tolerances.json"
    _write_tolerance_file(
        tolerances_path,
        tolerances={
            "gpumemprof_cpu.runtime_overhead_pct": 10.0,
        },
    )

    with pytest.raises(ValueError, match="missing metric keys"):
        benchmark_harness.evaluate_regressions(
            metrics={
                "gpumemprof_cpu.runtime_overhead_pct": 1.0,
                "gpumemprof_cpu.cpu_overhead_pct": 1.0,
            },
            baseline_metrics={
                "gpumemprof_cpu.runtime_overhead_pct": 0.0,
                "gpumemprof_cpu.cpu_overhead_pct": 0.0,
            },
            tolerances=benchmark_harness.load_regression_tolerances(tolerances_path),
        )


def test_failure_diagnostics_include_runtime_context_for_budget_failures() -> None:
    report = {
        "runtimes": {
            "gpumemprof_cpu": _runtime_report(
                default_interval=0.1,
                runtime_overhead_pct=8.0,
                cpu_overhead_pct=7.0,
                artifact_growth_bytes=1024.0,
                rss_growth_per_24h_equiv=4096.0,
                max_rss_delta_bytes=2048.0,
                history_dropped_events=5,
                history_dropped_samples=11,
                history_dropped_alerts=2,
                rollover_count=3,
                pruned_segment_count=2,
                pruned_bytes=1536,
                final_retained_files=2,
                final_retained_bytes=2048,
            )
        },
        "budget_checks": {
            "gpumemprof_cpu.runtime_overhead_pct": {
                "value": 8.0,
                "max_allowed": 1.0,
                "passed": False,
            }
        },
    }

    failures = benchmark_harness._failure_diagnostics(report)

    assert len(failures) == 1
    assert "gpumemprof_cpu.runtime_overhead_pct" in failures[0]
    assert "collector=healthy" in failures[0]
    assert "rollover_count=3" in failures[0]
    assert "pruned_segment_count=2" in failures[0]
    assert "history_dropped_samples=11" in failures[0]


def test_tensorflow_runtime_session_uses_monotonic_failure_counter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class _FakeStopEvent:
        def clear(self) -> None:
            return None

    class _FakeLock:
        def __enter__(self) -> "_FakeLock":
            return self

        def __exit__(
            self,
            exc_type: object,
            exc: BaseException | None,
            traceback: object,
        ) -> Literal[False]:
            _ = exc_type, exc, traceback
            return False

    class _FakeTensorFlowTracker:
        def __init__(
            self,
            *,
            sampling_interval: float,
            device: str,
            enable_logging: bool,
            telemetry_sink_config: object,
        ) -> None:
            _ = sampling_interval, device, enable_logging, telemetry_sink_config
            self._stop_event = _FakeStopEvent()
            self._lock = _FakeLock()
            self._session_start_time = None
            self._session_end_time = None
            self._session_summary = None
            self._last_successful_memory_mb = None
            self.tracking = False

        def _reset_history(self) -> None:
            return None

        def _set_collector_health(
            self,
            *,
            status: str,
            telemetry_partial: bool,
        ) -> None:
            _ = status, telemetry_partial

        def _ensure_session_summary(self) -> None:
            return None

        def _append_event(self, **kwargs: object) -> None:
            _ = kwargs

        def _status_memory_value(self) -> float:
            return 0.0

        def _run_tracking_iteration(self) -> None:
            return None

        def stop_tracking(self) -> SimpleNamespace:
            return SimpleNamespace(
                peak_memory=32.0,
                average_memory=24.0,
                duration=1.0,
                memory_usage=[24.0, 32.0],
                timestamps=[1.0, 2.0],
                alerts_triggered=[],
                events=[{"type": "sample"}],
                history_window_limit=4,
                history_retained_samples=2,
                history_dropped_samples=0,
                history_retained_events=1,
                history_dropped_events=5,
                history_retained_alerts=0,
                history_dropped_alerts=0,
            )

        def get_statistics(self) -> dict[str, int]:
            return {"collector_failure_event_count": 2}

    monkeypatch.setattr(
        benchmark_harness.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(MemoryTracker=_FakeTensorFlowTracker)
            if name == "stormlog.tensorflow.tracker"
            else None
        ),
    )

    session = benchmark_harness.TensorFlowRuntimeSession(tmp_path, 1.0)
    session.start()
    report = session.finish()

    assert report["collector_failure_event_count"] == 2
    assert report["event_count"] == 6
    assert Path(report["output_path"]).exists()


def test_run_benchmark_harness_cpu_runtime_integration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(benchmark_harness.PROFILE_EQUIVALENT_HOURS, "pr", 0.0001)
    # Four samples amplify small allocator changes into GB/day. Keep this
    # integration check deterministic; RSS math and rejection are tested above.
    monkeypatch.setattr(
        benchmark_harness, "_process_rss_bytes", lambda: 128 * 1024 * 1024
    )
    monkeypatch.setattr(
        benchmark_harness,
        "DEFAULT_RETENTION_VALIDATION",
        {
            "flush_every_events": 10,
            "flush_every_seconds": 2.0,
            "rollover_max_bytes": 2048,
            "rollover_max_events": 20,
            "retention_max_files": 2,
            "retention_max_total_bytes": 8192,
            "sample_limit": 128,
        },
    )

    budgets_path = tmp_path / "budgets.json"
    _write_budget_file(
        budgets_path,
        {
            "gpumemprof_cpu.runtime_overhead_pct": 1_000_000.0,
            "gpumemprof_cpu.cpu_overhead_pct": 1_000_000.0,
            "gpumemprof_cpu.artifact_growth_bytes": 1_000_000.0,
            "gpumemprof_cpu.rss_growth_per_24h_equiv": 1_000_000_000.0,
            "gpumemprof_cpu.max_rss_delta_bytes": 1_000_000_000.0,
            "gpumemprof_cpu.final_retained_bytes": 1_000_000.0,
            "gpumemprof_cpu.final_retained_files": 100.0,
            "gpumemprof_cpu.collector_failure_event_count": 0.0,
            "gpumemprof_cpu.history_dropped_events": 10_000.0,
            "gpumemprof_cpu.history_dropped_samples": 10_000.0,
            "gpumemprof_cpu.history_dropped_alerts": 10_000.0,
            "gpumemprof_cpu.rollover_count": 10_000.0,
            "gpumemprof_cpu.pruned_segment_count": 10_000.0,
            "gpumemprof_cpu.pruned_bytes": 1_000_000.0,
        },
    )

    report = benchmark_harness.run_benchmark_harness(
        profile="pr",
        mode="all",
        gate_mode="budget",
        budgets_path=budgets_path,
        baseline_path=None,
        tolerances_path=None,
        artifact_root=tmp_path / "artifacts",
        output_path=tmp_path / "report.json",
        iterations=32,
        allocation_kb=32,
        runtime_names=["gpumemprof_cpu"],
    )

    soak = report["runtimes"]["gpumemprof_cpu"]["soak"]
    assert report["passed"] is True, report["failure_diagnostics"]
    assert soak["rss_growth_per_24h_equiv"] == 0.0
    assert soak["sample_count"] == 4
    assert soak["retention_validation"]["passed"] is True
    assert soak["retention_validation"]["checks"]["rollover_observed"] is True
    assert soak["retention_validation"]["checks"]["pruning_observed"] is True


def test_record_selected_runtime_without_gate_assets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_runtimes(monkeypatch)
    output = tmp_path / "record.json"
    assert (
        benchmark_harness.main(
            [
                "--runtime",
                "tfmemprof_cpu",
                "--check",
                "--gate-mode",
                "record",
                "--budgets",
                str(tmp_path / "missing.json"),
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--output",
                str(output),
            ]
        )
        == ExitCode.OK
    )
    report = json.loads(output.read_text())
    assert set(report["runtimes"]) == {"tfmemprof_cpu"}
    assert report["passed"] and report["metrics"]


def test_record_fails_when_selected_runtime_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Metal unavailable")

    monkeypatch.setattr(benchmark_harness, "_run_runtime_report", unavailable)
    output = tmp_path / "record.json"
    assert (
        benchmark_harness.main(
            [
                "--runtime",
                "mlx_metal",
                "--check",
                "--gate-mode",
                "record",
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--output",
                str(output),
            ]
        )
        == ExitCode.GATE_FAILED
    )
    assert json.loads(output.read_text())["failure_diagnostics"] == [
        "mlx_metal: unavailable - Metal unavailable"
    ]


@pytest.mark.parametrize("lane", ["jax_cpu", "mlx_metal"])
def test_new_lane_uses_its_own_regression_baseline(
    lane: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = benchmark_harness.load_regression_baseline(
        benchmark_harness._default_runtime_baseline_path(lane)
    )
    assert set(baseline["config"]["runtimes"]) == {lane}
    metrics = baseline["metrics"]
    assert set(metrics) == {f"{lane}.{key}" for key in _BUDGET_METRICS}
    output = tmp_path / "report.json"
    argv = [
        "--runtime",
        lane,
        "--check",
        "--output",
        str(output),
        "--artifact-root",
        str(tmp_path / "artifacts"),
    ]

    def replay(
        spec: benchmark_harness.RuntimeSpec, *args: Any, **kwargs: Any
    ) -> dict[str, Any]:
        assert spec.name == lane
        return {
            "status": "ok",
            "overhead": {
                "metrics": {key.split(".")[1]: value for key, value in metrics.items()}
            },
        }

    monkeypatch.setattr(benchmark_harness, "_run_runtime_report", replay)
    assert benchmark_harness.main(argv) == ExitCode.OK
    report = json.loads(output.read_text())
    assert set(report["regression_checks"]) == set(metrics)
    metric = f"{lane}.artifact_growth_bytes"
    metrics[metric] += report["tolerances"][metric] + 1
    assert benchmark_harness.main(argv) == ExitCode.GATE_FAILED
    assert not json.loads(output.read_text())["regression_checks"][metric]["passed"]


def test_mlx_benchmark_exercises_real_sink_with_fake_metal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stormlog.mlx import tracker
    from tests.mlx_fakes import FakeCore, make_runtime

    core = FakeCore()
    monkeypatch.setattr(tracker, "MLXRuntime", lambda device_id: make_runtime(core))
    validation = benchmark_harness._run_retention_validation(
        benchmark_harness._RUNTIME_SPECS["mlx_metal"], tmp_path / "retention"
    )
    assert validation["passed"]
    assert validation["stats"]["final_retained_bytes"] > 0
    assert validation["stats"]["history_retained_samples"] > 2
    assert "active_memory" in core.calls
