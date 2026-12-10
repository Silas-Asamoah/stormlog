"""Regression tests for symlink-safe writes in reused artifact directories."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from stormlog._mlflow.core import materialize_html_file as mlflow_materialize_html
from stormlog._safe_fs import atomic_write_bytes, atomic_write_text, open_nofollow
from stormlog._wandb.core import materialize_html_file as wandb_materialize_html
from stormlog.exit_codes import ExitCode
from stormlog.infer.vllm_hook.writer import _replace_json
from stormlog.infer.watch.store import (
    STORE_LOCK_FILENAME,
    IncidentStore,
    StoreLimits,
)
from stormlog.report import build_report, write_report
from stormlog.telemetry_sink import AppendOnlyTelemetrySink, TelemetrySinkConfig


def test_atomic_write_refuses_target_symlink_and_ignores_predictable_tmp_symlink(
    tmp_path: Path,
) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("original", encoding="utf-8")

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    # Attacker pre-creates predictable <name>.tmp symlink pointing at victim.
    (out_dir / "artifact.json.tmp").symlink_to(victim)
    atomic_write_text(out_dir / "artifact.json", '{"ok": true}\n')
    assert (out_dir / "artifact.json").read_text(encoding="utf-8") == '{"ok": true}\n'
    assert victim.read_text(encoding="utf-8") == "original"

    # Attacker pre-creates target itself as a symlink pointing at victim.
    symlink_target = out_dir / "linked.json"
    symlink_target.symlink_to(victim)
    with pytest.raises(OSError, match="symlink"):
        atomic_write_bytes(symlink_target, b"clobber")
    assert victim.read_text(encoding="utf-8") == "original"


def test_open_nofollow_refuses_symlink_lock_or_append_file(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    link = tmp_path / "experiment.lock"
    link.symlink_to(victim)

    with pytest.raises(OSError):
        open_nofollow(link, os.O_RDWR | os.O_CREAT, 0o600)
    assert victim.read_text(encoding="utf-8") == "keep"


def test_report_sink_watch_hook_and_dashboard_writes_do_not_follow_symlinks(
    tmp_path: Path,
) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched", encoding="utf-8")

    # 1. write_report ignores planted report.json.tmp symlink
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    (report_dir / "report.json.tmp").symlink_to(victim)
    report = build_report(
        report_kind="diagnose",
        exit_code=ExitCode.OK,
        summary="ok",
        tool_name="stormlog",
        command="diagnose",
    )
    write_report(report_dir / "report.json", report)
    assert (report_dir / "report.json").exists()
    assert victim.read_text(encoding="utf-8") == "untouched"

    # 2. AppendOnlyTelemetrySink ignores planted manifest.tmp symlink
    sink_dir = tmp_path / "sink"
    sink_dir.mkdir()
    (sink_dir / "manifest.tmp").symlink_to(victim)
    sink = AppendOnlyTelemetrySink(
        TelemetrySinkConfig(
            root_dir=sink_dir, flush_every_events=1, write_rollups=False
        )
    )
    sink.append({"seq": 1})
    sink.close()
    assert victim.read_text(encoding="utf-8") == "untouched"

    # 3. vllm_hook _replace_json ignores planted status.json.tmp symlink
    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()
    (hook_dir / "status.json.tmp").symlink_to(victim)
    assert _replace_json(hook_dir / "status.json", {"ok": True}) is True
    assert victim.read_text(encoding="utf-8") == "untouched"

    # 4. IncidentStore refuses symlinked .store.lock
    watch_dir = tmp_path / "watch"
    incidents_dir = watch_dir / "incidents"
    incidents_dir.mkdir(parents=True)
    (incidents_dir / STORE_LOCK_FILENAME).symlink_to(victim)
    with pytest.raises(OSError):
        IncidentStore(watch_dir, StoreLimits())
    assert victim.read_text(encoding="utf-8") == "untouched"

    # 5. W&B and MLflow materialize_html_file refuse target symlink
    dash_dir = tmp_path / "dash"
    dash_dir.mkdir()
    (dash_dir / "dash.html").symlink_to(victim)
    with pytest.raises(OSError, match="symlink"):
        wandb_materialize_html(
            html_text="<html></html>", file_name="dash.html", output_root=dash_dir
        )
    with pytest.raises(OSError, match="symlink"):
        mlflow_materialize_html(
            html_text="<html></html>", file_name="dash.html", output_root=dash_dir
        )
    assert victim.read_text(encoding="utf-8") == "untouched"
