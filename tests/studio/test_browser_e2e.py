"""The shipped page in a real browser, against ``stormlog studio <dir>``.

Runs only where Playwright for Python and a Chrome or Chromium it can
launch are installed (``pip install playwright``, then either an installed
Google Chrome or ``playwright install chromium``); skipped otherwise,
unless ``STORMLOG_REQUIRE_BROWSER=1`` makes a missing browser a failure.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from tests.studio.conftest import StandardArtifacts

# CI sets this so a missing browser fails instead of passing as a skip.
REQUIRED = os.environ.get("STORMLOG_REQUIRE_BROWSER") == "1"
if REQUIRED:
    import playwright.sync_api as sync_api
else:
    sync_api = pytest.importorskip("playwright.sync_api")

REPO = Path(__file__).resolve().parents[2]
WAIT_MS = 20_000
_LINES = {
    "open": re.compile(r"^Open (http://127\.0\.0\.1:[0-9]+)\s*$"),
    "code": re.compile(r"^Code ([0-9A-Z]{4}-[0-9A-Z]{4}) "),
    "direct": re.compile(r"^Direct (http://\S+)\s*$"),
}


def _read(stream: Any, sink: queue.Queue[str]) -> None:
    for line in stream:
        sink.put(line)


@pytest.fixture(scope="module")
def studio(
    studio_artifacts: StandardArtifacts, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[dict[str, str]]:
    """``stormlog studio`` over a folder with two artifacts; its printed lines."""
    root = tmp_path_factory.mktemp("browser-runs")
    shutil.copy2(studio_artifacts["mixed"], root / "mixed.jsonl")
    shutil.copy2(studio_artifacts["tokens_mixed"], root / "tokens_mixed.jsonl")
    state = tmp_path_factory.mktemp("browser-state")
    env = dict(os.environ, XDG_STATE_HOME=str(state), PYTHONPATH=str(REPO))
    process = subprocess.Popen(
        [sys.executable, "-m", "stormlog", "studio", str(root)]
        + ["--port", "0", "--no-browser"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    lines: queue.Queue[str] = queue.Queue()
    threading.Thread(target=_read, args=(process.stdout, lines), daemon=True).start()
    printed: dict[str, str] = {}
    deadline = time.monotonic() + 60
    try:
        while len(printed) < len(_LINES) and time.monotonic() < deadline:
            try:
                line = lines.get(timeout=0.5)
            except queue.Empty:
                assert process.poll() is None, "stormlog studio exited"
                continue
            for name, pattern in _LINES.items():
                found = pattern.search(line)
                if found:
                    printed[name] = found.group(1)
        assert len(printed) == len(_LINES), f"launch lines missing: {printed}"
        yield printed
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@pytest.fixture(scope="module")
def browser(studio: dict[str, str]) -> Iterator[Any]:
    # After `studio`: building its fixtures calls asyncio.run(), which fails
    # once Playwright's sync API has an event loop running.
    del studio
    with sync_api.sync_playwright() as playwright:
        launched = None
        for options in ({"channel": "chrome"}, {}):
            try:
                launched = playwright.chromium.launch(headless=True, **options)
                break
            except sync_api.Error:
                continue
        if launched is None:
            reason = "no Chrome or Chromium that Playwright can launch"
            if REQUIRED:
                pytest.fail(reason)
            pytest.skip(reason)
        yield launched
        launched.close()


@pytest.fixture
def page(browser: Any) -> Iterator[Any]:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    opened = context.new_page()
    opened.set_default_timeout(WAIT_MS)
    problems: list[str] = []
    opened.on("pageerror", lambda error: problems.append(f"pageerror: {error}"))
    opened.on(
        "response",
        lambda reply: (
            problems.append(f"{reply.status} {reply.url}")
            if reply.status >= 400 and not reply.url.endswith("/api/v1/session")
            else None
        ),
    )
    yield opened
    context.close()
    assert not problems, problems


def _expect(locator: Any) -> Any:
    return sync_api.expect(locator)


def test_sign_in_with_the_printed_code(page: Any, studio: dict[str, str]) -> None:
    page.goto(studio["open"] + "/")
    field = page.locator("#signin-code")
    _expect(field).to_be_visible()

    field.fill("zzzz0000")
    field.press("Enter")
    _expect(page.get_by_role("alert")).to_contain_text("tries left")

    # Typed lowercase and without the dash: the form and server forgive both.
    field.fill(studio["code"].replace("-", "").lower())
    field.press("Enter")
    _expect(page.get_by_role("heading", name="Workspace", level=1)).to_be_visible()
    _expect(page.get_by_role("link", name="mixed.jsonl", exact=True)).to_be_visible()


def test_investigate_an_artifact_from_the_direct_link(
    page: Any, studio: dict[str, str]
) -> None:
    page.goto(studio["direct"])
    _expect(page.get_by_role("heading", name="Workspace", level=1)).to_be_visible()
    assert "t=" not in page.url, "the bootstrap token stayed in the address bar"

    page.get_by_role("link", name="mixed.jsonl", exact=True).click()
    _expect(page.get_by_role("heading", name="Requests", level=1)).to_be_visible()
    strip = page.get_by_label("Selection summary")
    _expect(strip).to_contain_text("Failure rate")
    _expect(page.locator(".scope-line")).to_contain_text("recorded requests")

    # Status filter: only failures, reflected in the URL and the table.
    page.locator(".chips").get_by_role("button", name="Error").click()
    _expect(page).to_have_url(re.compile(r"status=error"))
    _expect(page.locator(".is-stale")).to_have_count(0)
    _expect(page.locator("tbody .row-select").first).to_be_visible()
    for badge in page.locator("tbody tr td:nth-child(2)").all_inner_texts():
        assert "Success" not in badge
    page.locator(".chips").get_by_role("button", name="Error").click()

    # A histogram bin sets an exact latency filter; pressing it again clears it.
    _expect(page.locator(".is-stale")).to_have_count(0)
    table_total = page.locator(".table-panel .panel-meta")
    _expect(table_total).to_have_text(re.compile(r"\d"))
    unfiltered = table_total.inner_text()
    bin_button = page.locator(".histogram .bin").first
    bin_button.click()
    _expect(page).to_have_url(re.compile(r"latency=client\.e2e%3A"))
    _expect(bin_button).to_have_attribute("aria-pressed", "true")
    bin_button.click()
    _expect(page).not_to_have_url(re.compile(r"latency="))
    _expect(table_total).to_have_text(unfiltered)

    # Selecting a row opens it in the inspector, with its timings.
    _expect(page.locator(".is-stale")).to_have_count(0)
    row = page.locator("tbody .row-select").nth(1)
    request_id = row.get_attribute("aria-label").removeprefix("Inspect ")
    page.get_by_role("button", name=f"Inspect {request_id}", exact=True).click()
    _expect(page).to_have_url(re.compile("req=" + re.escape(quote(request_id))))
    inspector = page.get_by_label("Selected request")
    _expect(inspector.locator("p.mono.wrap")).to_have_text(request_id)
    _expect(inspector).to_contain_text("End to end")
    _expect(inspector).to_contain_text("After first token")

    # Replay plays into a completed-by filter; scrubbing to the start pins
    # the selection outside the population instead of replacing it.
    page.get_by_role("button", name="Play replay").click()
    page.get_by_role("button", name="Pause replay").click()
    _expect(page).to_have_url(re.compile(r"completed_by_ms="))
    slider = page.locator('.replay input[type="range"]')
    slider.fill("0")
    slider.dispatch_event("change")
    _expect(inspector).to_contain_text("Pinned outside the selection")
    _expect(inspector.locator("p.mono.wrap")).to_have_text(request_id)
    page.get_by_role("button", name="Clear the replay position").click()
    _expect(page).not_to_have_url(re.compile(r"completed_by_ms="))

    # Export request saves that one original line, byte for byte.
    with page.expect_download() as saving:
        inspector.get_by_role("button", name="Export request").click()
    saved = saving.value
    assert saved.suggested_filename == f"{request_id}.jsonl"
    record = json.loads(Path(saved.path()).read_text(encoding="utf-8"))
    assert record["request_id"] == request_id

    artifact = quote("mixed.jsonl", safe="")
    page.goto(f"{studio['open']}/#/compare?artifact={artifact}")
    _expect(page.get_by_role("heading", name="Case comparison")).to_be_visible()
    page.get_by_label("Reference artifact").select_option("tokens_mixed.jsonl")
    _expect(page.locator(".compare-bar")).to_contain_text("reference tokens_mixed")
    _expect(page.get_by_role("columnheader", name="Δ vs ref")).to_be_visible()

    page.goto(f"{studio['open']}/#/sources?artifact={artifact}")
    _expect(page.get_by_text("Server and GPU evidence")).to_be_visible()
    page.get_by_role("radio", name="Metric catalog").click()
    _expect(page.get_by_text("Every number has a source")).to_be_visible()

    page.goto(f"{studio['open']}/#/export?artifact={artifact}")
    download = page.get_by_role("button", name=re.compile(r"^Download \d+ lines"))
    _expect(download).to_be_disabled()
    page.get_by_role("checkbox").check()
    _expect(download).to_be_enabled()

    # Phones: the view nav becomes a tab bar pinned to the bottom edge.
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{studio['open']}/#/requests?artifact={artifact}")
    nav = page.get_by_role("navigation", name="Views")
    _expect(nav).to_be_visible()
    box = nav.bounding_box()
    assert box is not None
    assert abs(box["y"] + box["height"] - 844) <= 2, box
    nav.get_by_role("link", name="Compare").click()
    _expect(page).to_have_url(re.compile(r"#/compare"))
