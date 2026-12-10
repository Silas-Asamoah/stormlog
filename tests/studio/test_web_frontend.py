"""The frontend's module graph, and its Node unit tests when Node exists.

The page runs under ``script-src 'self'`` with no import map, so every
import must be a relative path to a file the static manifest serves.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "stormlog" / "studio" / "static"
WEB_TESTS = Path(__file__).resolve().parent / "web"
IMPORT = re.compile(
    r"""(?:^|\n)\s*(?:import|export)\b[^;'"]*?from\s*["']([^"']+)["']"""
)


def _served() -> set[str]:
    manifest = json.loads((STATIC / "manifest.json").read_text(encoding="utf-8"))
    return set(manifest["files"])


def _own_modules() -> list[Path]:
    return sorted(STATIC.glob("*.js"))


def test_every_import_is_a_served_relative_module() -> None:
    served = _served()
    modules = _own_modules()
    assert modules, "the frontend ships no modules"
    for module in modules:
        for specifier in IMPORT.findall(module.read_text(encoding="utf-8")):
            assert specifier.startswith(
                "./"
            ), f"{module.name}: bare import {specifier!r}"
            target = (module.parent / specifier).resolve().relative_to(STATIC)
            assert (
                target.as_posix() in served
            ), f"{module.name}: {specifier} is not served"


def test_the_page_loads_only_served_files() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    served = _served()
    for reference in re.findall(r'(?:src|href)="/static/([^"]+)"', page):
        assert reference in served, reference


def test_every_served_module_is_reachable_from_main() -> None:
    reached: set[str] = set()
    pending = ["main.js"]
    while pending:
        name = pending.pop()
        if name in reached:
            continue
        reached.add(name)
        source = (STATIC / name).read_text(encoding="utf-8")
        for specifier in IMPORT.findall(source):
            pending.append(
                (STATIC / name)
                .parent.joinpath(specifier)
                .resolve()
                .relative_to(STATIC)
                .as_posix()
            )
    unreached = {name for name in _served() if name.endswith(".js")} - reached
    assert not unreached, f"served but never imported: {sorted(unreached)}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_node_unit_tests_pass() -> None:
    result = subprocess.run(
        ["node", "--test", *sorted(str(p) for p in WEB_TESTS.glob("*.test.mjs"))],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
