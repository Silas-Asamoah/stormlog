// The selected request. It stays pinned while filters, sorting and replay
// change; when it falls outside the selection the server says so
// (`in_selection: false`) and the inspector keeps showing it.

import { html, useEffect, useRef, useState } from "./vendor/preact-htm.js";
import { api, download, ticketUrl } from "./api.js";
import { useResource } from "./hooks.js";
import { buildQuery } from "./router.js";
import {
  fmtCount,
  fmtMs,
  fmtNsTimestamp,
  fmtSeconds,
  reasonText,
  shortHash,
  shortRequestId,
  tokenSourceLabel,
} from "./format.js";
import { Banner, Button, CopyButton, EmptyState, ErrorState, KeyValue, Skeleton, StatusBadge, Value } from "./ui.js";
import { GapBars } from "./charts.js";

function ClientValue({ value }) {
  if (!value) return html`<${Value} text=${null} />`;
  if (value.not_applicable) return html`<span class="value-missing">Not applicable<span class="value-reason">${reasonText(value.reason)}</span></span>`;
  return html`<${Value} text=${fmtMs(value.value_ms)} unit="ms" reason=${value.reason} />`;
}

function TimingBar({ ttft, e2e }) {
  if (!(e2e > 0) || ttft == null) return null;
  const share = Math.min(Math.max(ttft / e2e, 0), 1);
  return html`<div class="timing">
    <div class="timing-bar" role="img" aria-label=${`Time to first token is ${Math.round(share * 100)} percent of end to end`}>
      <span class="timing-ttft" style=${{ width: `${share * 100}%` }}></span>
    </div>
    <div class="timing-legend"><span>Before first content</span><span>Rest of response</span></div>
  </div>`;
}

// Opens one original line in a new tab through a single-use ticket. The tab
function sanitizeFilename(id) {
  const cleaned = String(id || "").replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^\.+/, "");
  return cleaned || "request";
}

// opens first, inside the click, so pop-up blockers allow it.
async function openLine(path, line, sha256) {
  const tab = window.open("about:blank", "_blank");
  if (!tab) {
    throw new Error("Pop-up was blocked by the browser; allow pop-ups for this address to open JSONL in a new tab.");
  }
  try {
    const url = await ticketUrl("artifact/line", { artifact: path, line, sha256 });
    tab.opener = null;
    tab.location.href = url;
  } catch (error) {
    tab.close();
    throw error;
  }
}

// The selected request's original line, byte for byte, as a one-line JSONL
// file. Line and SHA-256 pin it: a changed file fails instead of saving.
function RequestActions({ path, row }) {
  const [error, setError] = useState(null);
  useEffect(() => setError(null), [path, row.line, row.request_id]);
  const run = (action) => () => {
    setError(null);
    action().catch(setError);
  };
  const params = { artifact: path, line: row.line, sha256: row.line_sha256 };
  return html`<div class="inspector-actions">
    <${Button} variant="ghost" icon="external" onClick=${run(() => openLine(path, row.line, row.line_sha256))}>Open JSONL</${Button}>
    <${Button} icon="export" onClick=${run(() => download("artifact/line", params, `${sanitizeFilename(row.request_id)}.jsonl`))}>Export request</${Button}>
    ${error && html`<p class="field-error" role="alert">${error.message}</p>`}
  </div>`;
}

function RawLine({ path, line, sha256, label }) {
  const [state, setState] = useState({ text: null, error: null, loading: false });
  const abortRef = useRef(null);
  useEffect(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setState({ text: null, error: null, loading: false });
    return () => {
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, [path, line]);
  const load = async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setState({ text: null, error: null, loading: true });
    try {
      const text = await api("artifact/line", { artifact: path, line, sha256 }, { text: true, signal: controller.signal });
      if (controller.signal.aborted) return;
      let pretty = text;
      try {
        // Re-indent for reading only; integers past 2^53 keep their digits
        // because the copy and the new-tab view use the original bytes.
        pretty = JSON.stringify(JSON.parse(text.replace(/:\s*(-?\d{16,})/g, ': "$1"')), null, 2);
      } catch {
        pretty = text;
      }
      setState({ text, pretty, error: null, loading: false });
    } catch (error) {
      if (controller.signal.aborted || error?.name === "AbortError") return;
      setState({ text: null, error, loading: false });
    }
  };
  const openTab = () => openLine(path, line, sha256).catch((error) => setState((s) => ({ ...s, error })));
  return html`<div class="raw">
    <div class="raw-actions">
      ${state.text == null
        ? html`<${Button} variant="ghost" icon="file" onClick=${load} disabled=${state.loading}>${state.loading ? "Reading…" : `View ${label}`}</${Button}>`
        : html`<${Button} variant="ghost" icon="close" onClick=${() => setState({ text: null, error: null, loading: false })}>Hide ${label}</${Button}>
            <${CopyButton} text=${state.text} label="Copy original bytes" />`}
      <${Button} variant="ghost" icon="external" onClick=${openTab}>Open in tab</${Button}>
    </div>
    ${state.error && html`<p class="field-error" role="alert">${state.error.message}</p>`}
    ${state.text != null && html`<pre class="raw-text" tabindex="0" aria-label=${`Original ${label}, line ${line}`}>${state.pretty}</pre>`}
  </div>`;
}

function Gaps({ path, row, gaps }) {
  const [all, setAll] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);
  useEffect(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setAll(null);
    setLoading(false);
    setError(null);
    return () => {
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, [path, row.request_id, row.line]);
  const totalGaps = gaps ? (gaps.gap_count ?? gaps.n ?? 0) : 0;
  if (!gaps || !totalGaps) {
    return html`<p class="note">${row.stream ? "No chunk intervals were recorded." : "Non-streaming response: there are no chunk intervals."}</p>`;
  }
  const shown = all || gaps.first || [];
  const loadAll = async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setError(null);
    try {
      const values = [];
      for (let offset = 0; offset < totalGaps; offset += 10000) {
        const page = await api(
          "artifact/request/chunks",
          { artifact: path, request_id: row.request_id, line: row.line, offset, limit: 10000 },
          { signal: controller.signal },
        );
        if (controller.signal.aborted) return;
        values.push(...page.gaps_ms);
        if (!page.gaps_ms.length) break;
      }
      if (!controller.signal.aborted) setAll(values);
    } catch (caught) {
      if (controller.signal.aborted || caught?.name === "AbortError") return;
      setError(caught);
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  };
  // Bounded rendering: the bars draw at most 2,000 values; the list renders up to 20,000.
  const drawn = shown.slice(0, 2000);
  const listLimit = 20000;
  return html`<div class="gaps">
    <${KeyValue}
      rows=${[
        ["p50 / max", html`${fmtMs(gaps.p50) ?? "—"} / ${fmtMs(gaps.max) ?? "—"} ms`],
        ["p95", html`<${Value} text=${fmtMs(gaps.p95)} unit="ms" />`],
        ["Gaps", gaps.n !== totalGaps ? `${fmtCount(totalGaps)} (${fmtCount(gaps.n)} numeric)` : fmtCount(totalGaps)],
      ]}
    />
    <${GapBars} gaps=${drawn} />
    <p class="note">
      ${shown.length < totalGaps ? `First ${fmtCount(shown.length)} of ${fmtCount(totalGaps)} gaps drawn; the statistics cover all numeric gaps. ` : ""}
      ${drawn.length < shown.length ? `Bars show the first ${fmtCount(drawn.length)}. ` : ""}
      A chunk can carry several tokens, so these gaps are not inter-token latency.
    </p>
    ${shown.length < totalGaps &&
    html`<${Button} variant="ghost" onClick=${loadAll} disabled=${loading}>${loading ? "Loading gaps…" : `Load all ${fmtCount(totalGaps)} gaps`}</${Button}>`}
    ${error && html`<p class="field-error" role="alert">${error.message}</p>`}
    <details class="gap-list">
      <summary>${shown.length > listLimit ? `Show first ${fmtCount(listLimit)} of ${fmtCount(shown.length)} gap values` : `Show all ${fmtCount(shown.length)} gap values`}</summary>
      <ol class="mono">${shown.slice(0, listLimit).map((value) => html`<li>${value == null ? "not a number" : fmtMs(value)}</li>`)}</ol>
    </details>
  </div>`;
}

export function Inspector({ path, gen, filters, selected, origin }) {
  const params = selected
    ? { artifact: path, request_id: selected.requestId, line: selected.line || null, ...filters }
    : null;
  const doc = useResource(selected && gen ? `request:${gen}:${buildQuery(params)}` : null, "artifact/request", params, { scope: path });

  if (!selected) {
    return html`<aside class="inspector" aria-label="Selected request">
      <${EmptyState} title="No request selected">Pick a row, a plotted point or a failure to inspect its timings, tokens and original record.</${EmptyState}>
    </aside>`;
  }
  if (doc.error) {
    const ambiguous = doc.error.code === "request_ambiguous";
    return html`<aside class="inspector" aria-label="Selected request">
      <${ErrorState}
        error=${doc.error}
        title=${ambiguous ? "This request ID appears on several lines" : "The selected request could not be read"}
        onRetry=${doc.reload}
      />
    </aside>`;
  }
  if (!doc.data) {
    return html`<aside class="inspector" aria-label="Selected request"><${Skeleton} lines=${12} /></aside>`;
  }

  const { row, record, in_selection: inSelection, elapsed_ms: elapsedMs, gaps, links, non_finite_fields: nonFinite } = doc.data;
  const client = row.client;
  const failed = row.status !== "ok";
  return html`<aside class=${`inspector ${doc.stale ? "is-stale" : ""}`} aria-label="Selected request" aria-live="polite">
    <header class="inspector-head">
      <div class="inspector-title">
        <h2 class="mono">${shortRequestId(row.request_id)}</h2>
        <${StatusBadge} status=${row.status} />
      </div>
      <p class="mono wrap">${row.request_id}</p>
      <p class="subtle">
        ${row.stream ? "Streaming" : "Non-streaming"} · ${row.phase} · ${row.case_id}
        ${record?.concurrency != null ? ` · concurrency ${record.concurrency}` : ""}
        ${row.http_status != null ? ` · HTTP ${row.http_status}` : ""}
      </p>
      <${RequestActions} path=${path} row=${row} />
      ${!inSelection &&
      html`<${Banner} tone="warn" icon="pin" title="Pinned outside the selection">The current filters or replay position leave this request out. It stays here until you pick another.</${Banner}>`}
    </header>

    ${failed &&
    html`<section class="error-box" aria-label="Failure">
      <strong>${row.error_type || "Unknown error"}</strong>
      <p>${record?.error_message || "No error message was recorded."}</p>
      <p class="mono subtle">Elapsed before failing: ${fmtMs(elapsedMs) ?? "unknown"} ms</p>
    </section>`}

    <section class="inspector-section">
      <h3>Client timings <span class="subtle">milliseconds</span></h3>
      <${KeyValue}
        rows=${[
          ["End to end", html`<${ClientValue} value=${client["client.e2e"]} />`, "strong"],
          ["Time to first token", html`<${ClientValue} value=${client["client.ttft"]} />`, "accent"],
          ["After first token", html`<${Value} text=${client["client.e2e"]?.value_ms != null && client["client.ttft"]?.value_ms != null ? fmtMs(client["client.e2e"].value_ms - client["client.ttft"].value_ms) : null} unit="ms" reason=${row.stream ? null : "no_streamed_responses"} />`],
          ["First response chunk", html`<${Value} text=${fmtMs(row.first_chunk_latency_ms)} unit="ms" reason=${row.stream ? null : "no_streamed_responses"} />`],
          ["Time per output token", html`<${ClientValue} value=${client["client.tpot"]} />`],
          ["E2E from intended", html`<${ClientValue} value=${client["client.e2e_from_intended"]} />`],
          ["Start offset", html`<${Value} text=${fmtSeconds(row.start_ms, 3)} unit="s" />`],
        ]}
      />
      <${TimingBar} ttft=${client["client.ttft"]?.value_ms} e2e=${client["client.e2e"]?.value_ms} />
      <p class="note">
        ${row.stream
          ? "First content defines TTFT; the first chunk may carry only role metadata. "
          : "TTFT is unavailable for a non-streaming response. "}
        ${"These are client durations, not server phase attribution."}
      </p>
    </section>

    <section class="inspector-section">
      <h3>Tokens and provenance</h3>
      <${KeyValue}
        rows=${[
          ["Prompt / target", html`${fmtCount(row.prompt_tokens) ?? "—"} / ${fmtCount(record?.target_input_tokens) ?? "—"}`],
          ["Prompt count source", tokenSourceLabel(row.prompt_token_source), row.prompt_token_source === "server_usage" ? null : "warn"],
          ["Output / target", html`${fmtCount(row.output_tokens) ?? "—"} / ${fmtCount(record?.target_output_tokens) ?? "—"}`],
          ["Total tokens", fmtCount(record?.total_tokens) ?? "—"],
          ["Output count source", tokenSourceLabel(row.output_token_source), row.output_token_source === "server_usage" ? null : "warn"],
          ["Exact output flag", row.output_token_exact == null ? "Unavailable" : String(row.output_token_exact)],
          ["Chunks", fmtCount(row.chunk_count) ?? "—"],
          ["Finish reason", row.finish_reason || "—"],
        ]}
      />
      <p class="note">“Exact” is the flag the writer stored, not an independent check. Server usage comes from the endpoint; estimates stay labelled.</p>
    </section>

    <section class="inspector-section">
      <h3>Chunk arrival gaps</h3>
      <${Gaps} path=${path} row=${row} gaps=${gaps} />
    </section>

    <section class="inspector-section">
      <h3>Evidence</h3>
      <${KeyValue}
        rows=${[
          ["Line", html`<span class="mono">${row.line}</span>`],
          ["Line SHA-256", html`<span class="mono" title=${row.line_sha256}>${shortHash(row.line_sha256)}</span>`],
          ["Record", html`<span class="mono wrap">${row.record_id || "—"}</span>`],
          ["Started", html`<span class="mono" title=${row.started_at_ns}>${fmtNsTimestamp(row.started_at_ns) ?? "—"}</span>`],
          ["Dispatch line", links?.dispatch ? html`<span class="mono">${links.dispatch.line}</span>` : "Not recorded"],
          ["First content line", links?.first_content ? html`<span class="mono">${links.first_content.line}</span>` : "Not recorded"],
        ]}
      />
      ${nonFinite?.length > 0 &&
      html`<p class="note tone-warn-text">Non-finite values were nulled for display: ${nonFinite.join(", ")}.</p>`}
      <${RawLine} path=${path} line=${row.line} sha256=${row.line_sha256} label="raw record" />
      ${links?.dispatch && html`<${RawLine} path=${path} line=${links.dispatch.line} sha256=${links.dispatch.sha256} label="dispatch line" />`}
    </section>
    <p class="note subtle">Session ${row.session_id.slice(0, 8)} · origin ${origin ?? "—"} ns</p>
  </aside>`;
}
