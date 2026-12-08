// Requests: the investigation workspace. Filters live in the route and go
// to every route unchanged, so the summary, plots, table and export always
// describe the same population (the server's `selection` block proves it).

import { html, useEffect, useMemo, useRef, useState } from "./vendor/preact-htm.js";
import { indexKey, useArtifact, useDebounced, useInterval, useResource } from "./hooks.js";
import { buildQuery, navigate, withChanges } from "./router.js";
import {
  activeFilterCount,
  clearedFilters,
  filterParams,
  parseLatency,
  parseWindowMs,
  windowFromSeconds,
} from "./filters.js";
import {
  METRIC_LABELS,
  STATUSES,
  TOKEN_SOURCES,
  fmtCount,
  fmtMs,
  fmtNumber,
  fmtPercent,
  fmtRate,
  fmtSeconds,
  nsDeltaMs,
  plural,
  shortRequestId,
  statusLabel,
  statusTone,
  tokenSourceLabel,
} from "./format.js";
import {
  Banner,
  Button,
  Chip,
  EmptyState,
  ErrorState,
  Field,
  Icon,
  Metric,
  Panel,
  Segmented,
  Select,
  Skeleton,
  StatusBadge,
  Value,
} from "./ui.js";
import { Histogram, histogramEdges, LatencyScatter } from "./charts.js";
import { Inspector } from "./inspector.js";

const PAGE_SIZE = 25;

const Y_METRICS = [
  { value: "client.e2e", label: "E2E" },
  { value: "client.ttft", label: "TTFT" },
  { value: "first_chunk", label: "First chunk" },
];

const SORTS = {
  request_id: "Request / case",
  status: "Status",
  started_at: "Start, s",
  "client.ttft": "TTFT, ms",
  "client.e2e": "E2E, ms",
  first_chunk: "First chunk, ms",
  output_tokens: "Output, tok",
};

// The table's Sort menu: the orders people reach for most.
const SORT_MENU = [
  { value: "client.e2e:desc", label: "E2E ↓" },
  { value: "client.ttft:desc", label: "TTFT ↓" },
  { value: "started_at:asc", label: "Started ↑" },
  { value: "output_tokens:desc", label: "Output tokens ↓" },
];

export function selectionKey(requestId, line) {
  return requestId ? `${requestId}@${line ?? ""}` : null;
}

function useCatalog() {
  const catalog = useResource("catalog", "catalog/metrics", {});
  return useMemo(() => {
    const map = {};
    for (const metric of catalog.data?.metrics || []) map[metric.key] = metric;
    return map;
  }, [catalog.data]);
}

function traceTitle(catalog, key) {
  const metric = catalog[key];
  if (!metric) return null;
  return `${metric.label}\nSource: ${metric.sources.join(", ")}\nFormula: ${metric.formula || "—"}\nMissing: ${metric.missing_rule || "—"}`;
}

// ---------- filter toolbar ----------

function Toolbar({ query, cases, statusesSeen, update }) {
  const [text, setText] = useState(query.get("q") || "");
  const debounced = useDebounced(text, 300);
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    if ((query.get("q") || "") !== debounced) update({ q: debounced || null }, { resetSelection: false });
  }, [debounced]);
  useEffect(() => setText(query.get("q") || ""), [query.get("q")]);

  const statuses = query.getAll("status");
  const toggleStatus = (status) => {
    const next = statuses.includes(status) ? statuses.filter((s) => s !== status) : [...statuses, status];
    update({ status: next.length ? next : null });
  };
  const failureStatuses = STATUSES.filter((s) => s !== "ok");
  const allFailures = failureStatuses.filter((s) => statusesSeen.has(s));
  const failedOnly = allFailures.length > 0 && allFailures.every((s) => statuses.includes(s)) && !statuses.includes("ok");

  return html`<div class="toolbar" role="search" aria-label="Filter requests">
    <${Field} label="Find request or error" class="field-search">
      <span class="input-icon">
        <${Icon} name="search" />
        <input type="search" value=${text} placeholder="Request ID, error type…" maxlength="256" autocomplete="off" spellcheck="false" onInput=${(e) => setText(e.currentTarget.value)} />
      </span>
    </${Field}>
    <${Field} label="Case">
      <${Select}
        value=${query.get("case") || ""}
        onChange=${(value) => update({ case: value || null })}
        options=${[{ value: "", label: "All cases" }, ...cases.map((c) => ({ value: c.case_id, label: `${c.case_id}${c.observed ? "" : " (not run)"}` }))]}
      />
    </${Field}>
    <${Field} label="Phase">
      <${Segmented}
        label="Phase"
        value=${query.get("phase") || "measured"}
        onChange=${(value) => update({ phase: value === "measured" ? null : value })}
        options=${[
          { value: "measured", label: "Measured" },
          { value: "warmup", label: "Warmup" },
          { value: "all", label: "All" },
        ]}
      />
    </${Field}>
    <${Field} label="Stream">
      <${Select}
        value=${query.get("stream") || ""}
        onChange=${(value) => update({ stream: value || null })}
        options=${[
          { value: "", label: "Both" },
          { value: "true", label: "Streaming" },
          { value: "false", label: "Non-streaming" },
        ]}
      />
    </${Field}>
    <${Field} label="Output count source">
      <${Select}
        value=${query.get("token_source") || ""}
        onChange=${(value) => update({ token_source: value || null })}
        options=${[{ value: "", label: "All sources" }, ...TOKEN_SOURCES.map((s) => ({ value: s, label: tokenSourceLabel(s) }))]}
      />
    </${Field}>
    <div class="field field-status">
      <span class="field-label" id="status-label">Status</span>
      <div class="chips" role="group" aria-labelledby="status-label">
        <${Chip} tone="ok" pressed=${statuses.includes("ok")} onClick=${() => toggleStatus("ok")}>Success</${Chip}>
        ${allFailures.length > 1 &&
        html`<${Chip} tone="bad" pressed=${failedOnly} onClick=${() => update({ status: failedOnly ? null : allFailures })}>Any failure</${Chip}>`}
        ${allFailures.map(
          (status) => html`<${Chip} tone=${statusTone(status)} pressed=${statuses.includes(status)} onClick=${() => toggleStatus(status)}>${statusLabel(status)}</${Chip}>`,
        )}
      </div>
    </div>
  </div>`;
}

// ---------- scope line ----------

function ScopeLine({ query, selection, counts, recorded, update }) {
  const windowValue = parseWindowMs(query.get("window_ms"));
  const latency = parseLatency(query.get("latency"));
  const completedBy = query.get("completed_by_ms");
  const filtered = activeFilterCount(query);
  const phase = selection?.filter?.phase || query.get("phase") || "measured";
  return html`<div class="scope-line" aria-live="polite">
    <p>
      ${selection
        ? html`<strong>${fmtCount(selection.size)}</strong>${recorded != null ? ` of ${fmtCount(recorded)} recorded requests` : ` ${selection.size === 1 ? "request" : "requests"} in selection`}`
        : html`<span class="subtle">Counting…</span>`}
      <span class="sep" aria-hidden="true">·</span>${phase === "all" ? "all phases" : phase}
      ${counts && html`<span class="sep" aria-hidden="true">·</span><span class=${counts.failed > 0 ? "tone-bad-text" : ""}>${fmtCount(counts.failed)} failed</span>`}
      ${selection && selection.pooled_cases > 1 && html`<span class="sep" aria-hidden="true">·</span>${plural(selection.pooled_cases, "case")} pooled`}
    </p>
    <div class="scope-chips">
      ${windowValue &&
      html`<button type="button" class="scope-chip" onClick=${() => update({ window_ms: null, window_membership: null })} aria-label="Clear the time window">
        Window ${fmtSeconds(windowValue.startMs)}–${windowValue.endMs == null ? "end" : fmtSeconds(windowValue.endMs)} s <${Icon} name="close" />
      </button>`}
      ${latency &&
      html`<button type="button" class="scope-chip" onClick=${() => update({ latency: null })} aria-label="Clear the latency range">
        ${METRIC_LABELS[latency.metric] || latency.metric} ${fmtMs(latency.minMs)}–${latency.maxMs == null ? "∞" : fmtMs(latency.maxMs)} ms <${Icon} name="close" />
      </button>`}
      ${completedBy &&
      html`<button type="button" class="scope-chip" onClick=${() => update({ completed_by_ms: null })} aria-label="Clear the replay position">
        Completed by ${fmtSeconds(Number(completedBy), 1)} s <${Icon} name="close" />
      </button>`}
      ${filtered > 0 &&
      html`<${Button} variant="ghost" onClick=${() => update(clearedFilters())}>Reset filters</${Button}>`}
    </div>
    <p class="scope-note">Latency and token summaries use successful requests only · output rate is client-side, not per-GPU throughput</p>
  </div>`;
}

// ---------- metric strip ----------

function quantileDetail(estimate, extraLabel, extra) {
  if (!estimate) return null;
  const parts = [];
  if (extra && extra.value_ms != null) parts.push(`${extraLabel} ${fmtMs(extra.value_ms)}`);
  parts.push(`n=${fmtCount(estimate.n)}`);
  if (estimate.value_ms != null && !estimate.sufficient) parts.push(`low n, needs ${fmtCount(estimate.n_min)}`);
  return parts.join(" · ");
}

function quantileReason(estimate) {
  if (!estimate) return null;
  if (estimate.penalized) return "falls_among_failures";
  return estimate.reason;
}

function Metrics({ summary, catalog }) {
  if (!summary) {
    return html`<dl class="metrics" aria-busy="true">${Array.from({ length: 6 }, () => html`<div class="metric"><${Skeleton} lines=${2} /></div>`)}</dl>`;
  }
  const { counts, failure, latency, tokens, throughput, selection } = summary;
  const ttft = latency.metrics["client.ttft"]?.successful;
  const e2e = latency.metrics["client.e2e"]?.successful;
  const out = tokens.output;
  const sources = Object.entries(out.by_source || {})
    .map(([source, n]) => `${tokenSourceLabel(source)} ${fmtCount(n)}`)
    .join(" · ");
  return html`<dl class="metrics" aria-label="Selection summary">
    <${Metric}
      label="Requests"
      text=${fmtCount(counts.offered)}
      detail=${`${fmtCount(counts.successful)} successful · ${fmtCount(counts.failed)} failed${counts.timed_out ? ` · ${fmtCount(counts.timed_out)} timed out` : ""}`}
      title=${traceTitle(catalog, "counts.offered")}
    />
    <${Metric}
      label="Failure rate"
      text=${fmtPercent(failure.share)}
      unit="%"
      reason=${failure.reason}
      tone=${failure.numerator > 0 ? "bad" : null}
      detail=${failure.share != null ? `${fmtCount(failure.numerator)} / ${fmtCount(failure.denominator)} requests` : null}
      title=${traceTitle(catalog, "failure.share")}
    />
    <${Metric}
      label="TTFT p95"
      text=${fmtMs(ttft?.p95?.value_ms)}
      unit="ms"
      reason=${quantileReason(ttft?.p95)}
      detail=${quantileDetail(ttft?.p95, "p50", ttft?.p50)}
      tone=${ttft?.p95?.value_ms != null && !ttft.p95.sufficient ? "low-n" : null}
      title=${traceTitle(catalog, "client.ttft")}
    />
    <${Metric}
      label="E2E p95"
      text=${fmtMs(e2e?.p95?.value_ms)}
      unit="ms"
      reason=${quantileReason(e2e?.p95)}
      detail=${quantileDetail(e2e?.p95, "p99", e2e?.p99)}
      tone=${e2e?.p95?.value_ms != null && !e2e.p95.sufficient ? "low-n" : null}
      title=${traceTitle(catalog, "client.e2e")}
    />
    <${Metric}
      label="Reported output rate"
      text=${out.known > 0 ? fmtRate(throughput?.output_tokens_per_second) : null}
      unit="tok/s"
      reason=${out.known === 0 ? "no_output_tokens" : throughput ? (throughput.output_tokens_per_second == null ? "no_rate_interval" : null) : selection.rate.reason}
      detail=${out.known > 0 && throughput && throughput.interval_seconds != null
        ? `${fmtCount(out.known)}/${fmtCount(out.eligible)} counts · ${fmtNumber(throughput.interval_seconds, 1)} s`
        : null}
      title=${[traceTitle(catalog, "throughput.output_tokens_per_second"), "Seen from the client over the request span: not per-GPU throughput. Missing counts make it partial."].filter(Boolean).join("\n")}
    />
    <${Metric}
      label="Exact output counts"
      text=${out.eligible ? `${fmtCount(out.exact)}` : null}
      unit=${out.eligible ? `/ ${fmtCount(out.eligible)}` : null}
      reason=${out.eligible ? null : "no_successful_requests"}
      detail=${out.eligible ? `Source flag · ${fmtCount(out.eligible - out.known)} missing` : null}
      tone=${out.partial ? "warn" : null}
      title=${[traceTitle(catalog, "tokens.output.exact"), sources].filter(Boolean).join("\n")}
    />
  </dl>`;
}

// The failed-case state: every request in the selection failed, so the
// successful summaries are unavailable, but the failures and their elapsed
// times stay in view.
function AllFailed({ summary }) {
  const unsuccessful = Object.entries(summary.latency.unsuccessful || {});
  return html`<div class="all-failed" role="status">
    <div>
      <h2><${Icon} name="alert" /> Every request in this selection failed</h2>
      <p>Successful latency, token and rate summaries are unavailable, not zero. Each failure stays listed below with its original elapsed time.</p>
    </div>
    <table class="mini-table">
      <thead><tr><th scope="col">Status</th><th scope="col" class="num">Count</th><th scope="col" class="num">Elapsed min</th><th scope="col" class="num">p50</th><th scope="col" class="num">max, ms</th></tr></thead>
      <tbody>
        ${unsuccessful.map(
          ([status, block]) => html`<tr>
            <td><${StatusBadge} status=${status} /></td>
            <td class="num">${fmtCount(block.count)}</td>
            <td class="num"><${Value} text=${fmtMs(block.elapsed_ms?.min)} inline /></td>
            <td class="num"><${Value} text=${fmtMs(block.elapsed_ms?.p50)} inline /></td>
            <td class="num"><${Value} text=${fmtMs(block.elapsed_ms?.max)} inline /></td>
          </tr>`,
        )}
      </tbody>
    </table>
  </div>`;
}

// ---------- plots ----------

function TimeWindowControls({ query, update }) {
  const current = parseWindowMs(query.get("window_ms"));
  const [start, setStart] = useState(current ? String(current.startMs / 1000) : "");
  const [end, setEnd] = useState(current && current.endMs != null ? String(current.endMs / 1000) : "");
  const [error, setError] = useState(null);
  useEffect(() => {
    setStart(current ? String(current.startMs / 1000) : "");
    setEnd(current && current.endMs != null ? String(current.endMs / 1000) : "");
  }, [query.get("window_ms")]);
  const apply = () => {
    if (start === "" && end === "") {
      setError(null);
      update({ window_ms: null, window_membership: null });
      return;
    }
    const value = windowFromSeconds(start, end);
    if (!value) {
      setError("Use a start of 0 or more and an end after it.");
      return;
    }
    setError(null);
    update({ window_ms: value });
  };
  const onKeyDown = (event) => {
    if (event.key === "Enter") apply();
  };
  return html`<div class="window-controls">
    <label class="inline-field">Start <input type="number" min="0" step="any" inputmode="decimal" value=${start} placeholder="0" onInput=${(e) => setStart(e.currentTarget.value)} onKeyDown=${onKeyDown} /> s</label>
    <label class="inline-field">End <input type="number" min="0" step="any" inputmode="decimal" value=${end} placeholder="end" onInput=${(e) => setEnd(e.currentTarget.value)} onKeyDown=${onKeyDown} /> s</label>
    <label class="inline-field">
      Membership
      <${Select}
        value=${query.get("window_membership") || "arrival"}
        onChange=${(value) => update({ window_membership: value === "arrival" ? null : value })}
        options=${[
          { value: "arrival", label: "Started inside" },
          { value: "overlap", label: "Overlaps" },
        ]}
        disabled=${!query.get("window_ms")}
      />
    </label>
    <${Button} onClick=${apply}>Apply window</${Button}>
    ${error && html`<span class="field-error" role="alert">${error}</span>`}
  </div>`;
}

function Plots({ path, gen, query, filters, selected, spanMs, playheadMs, update, onSelectPoint }) {
  const y = query.get("y") || "client.e2e";
  const distMetric = y.startsWith("client.") ? y : "client.e2e";
  const keep = selected?.requestId || null;
  const pointsParams = { artifact: path, ...filters, y, max_points: 2000, keep };
  const points = useResource(gen ? `points:${gen}:${buildQuery(pointsParams)}` : null, "artifact/points", pointsParams, { scope: path });
  const distFilters = { ...filters };
  delete distFilters.latency;
  // One bin first, for the range; then round edges over it (0–250, 250–500, …).
  const rangeParams = { artifact: path, ...distFilters, metric: distMetric, bins: 1 };
  const range = useResource(gen ? `range:${gen}:${buildQuery(rangeParams)}` : null, "artifact/distribution", rangeParams, { scope: path });
  const rangeBin = range.data?.bins?.[0];
  // Edges from a stale range or a different metric/artifact would fetch the wrong bins.
  const edgeScope = `${path}:${distMetric}`;
  const lastEdges = useRef({ scope: null, value: null });
  if (lastEdges.current.scope !== edgeScope) lastEdges.current = { scope: edgeScope, value: null };
  if (range.data && !range.stale) lastEdges.current = { scope: edgeScope, value: histogramEdges(rangeBin?.upper_ms ?? 0).join(",") };
  const edges = lastEdges.current.value;
  const distParams = { artifact: path, ...distFilters, metric: distMetric, edges };
  const dist = useResource(gen && edges ? `dist:${gen}:${buildQuery(distParams)}` : null, "artifact/distribution", distParams, { scope: path });
  const latency = parseLatency(query.get("latency"));
  const doc = points.data;
  const label = Y_METRICS.find((m) => m.value === y)?.label || y;

  return html`<div class="plots">
    <${Panel}
      title="Latency over time"
      meta=${doc ? `${fmtCount(doc.drawn)} of ${fmtCount(doc.total)} drawn${doc.method === "bucket_extremes" ? " · bucket extremes" : ""}${doc.without_value ? ` · ${fmtCount(doc.without_value)} without a value` : ""}` : null}
      actions=${html`
        <span class="legend"><span class="dot tone-ok" aria-hidden="true"></span>Success</span>
        <span class="legend"><span class="dot tone-bad" aria-hidden="true"></span>Failure</span>
        <${Segmented} label="Plotted value" value=${y} onChange=${(value) => update({ y: value === "client.e2e" ? null : value }, { resetSelection: false })} options=${Y_METRICS} />`}
    >
      <div class=${`panel-body ${points.stale ? "is-stale" : ""}`}>
        ${points.error
          ? html`<${ErrorState} error=${points.error} onRetry=${points.reload} />`
          : doc
            ? doc.points.length
              ? html`<${LatencyScatter}
                  points=${doc.points}
                  yLabel=${label}
                  yUnit=${y === "output_tokens" ? "tok" : "ms"}
                  xMaxMs=${spanMs}
                  selectedKey=${selected ? selectionKey(selected.requestId, selected.line) : null}
                  playheadMs=${playheadMs}
                  window=${parseWindowMs(query.get("window_ms"))}
                  onSelect=${onSelectPoint}
                  description=${`${label} against request start offset: ${doc.total} requests, ${doc.drawn} drawn. Click a point to inspect it; the request table below lists every request for keyboard use.`}
                />`
              : html`<${EmptyState} title="Nothing to plot">No request in this selection has a ${label} value.</${EmptyState}>`
            : html`<${Skeleton} lines=${5} class="chart-skeleton" />`}
        <${TimeWindowControls} query=${query} update=${update} />
      </div>
    </${Panel}>
    <${Panel}
      title=${`${METRIC_LABELS[distMetric]} distribution`}
      meta=${dist.data ? `${fmtCount(dist.data.denominator.with_value)} before latency filter · ms` : null}
    >
      <div class=${`panel-body ${dist.stale || range.stale ? "is-stale" : ""}`}>
        ${dist.error || range.error
          ? html`<${ErrorState} error=${dist.error || range.error} onRetry=${dist.error ? dist.reload : range.reload} />`
          : dist.data
            ? dist.data.denominator.with_value
              ? html`<${Histogram}
                  bins=${dist.data.bins}
                  above=${dist.data.above}
                  metric=${distMetric}
                  activeLatency=${latency ? query.get("latency") : null}
                  onPick=${(value) => update({ latency: value })}
                />
                <p class="chart-note">Click a bin to filter requests. Includes errors. Bins are half-open; click again to clear.${dist.data.denominator.without_value ? ` ${fmtCount(dist.data.denominator.without_value)} requests have no value.` : ""}</p>`
              : html`<${EmptyState} title="No values">No request in this selection has a ${METRIC_LABELS[distMetric]} value.</${EmptyState}>`
            : html`<${Skeleton} lines=${5} class="chart-skeleton" />`}
      </div>
    </${Panel}>
  </div>`;
}

// ---------- replay ----------

const SPEEDS = [
  { value: "1", label: "1×" },
  { value: "4", label: "4×" },
  { value: "12", label: "12×" },
  { value: "24", label: "24×" },
];

// Replay moves `completed_by_ms`: the server keeps requests that ended by
// the playhead, so every view shows the run as it stood at that moment.
// It plays saved records; it does not control a server job.
function parseCompletedBy(raw) {
  if (raw == null || !raw.trim()) return null;
  const n = Number(raw);
  return Number.isFinite(n) && n >= 0 ? n : null;
}

function Replay({ path, query, spanMs, playheadMs, setPlayheadMs, update }) {
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState("4");
  const routeMs = parseCompletedBy(query.get("completed_by_ms"));
  const position = playheadMs ?? (routeMs != null ? routeMs : spanMs);
  const lastPush = useRef(0);

  useEffect(() => {
    setPlaying(false);
    setPlayheadMs(null);
  }, [path]);

  useInterval(
    () => {
      const next = Math.min((playheadMs ?? 0) + 250 * Number(speed), spanMs);
      setPlayheadMs(next);
      const now = performance.now();
      if (next >= spanMs) {
        setPlaying(false);
        setPlayheadMs(null);
        update({ completed_by_ms: null }, { resetSelection: false });
        return;
      }
      if (now - lastPush.current > 450) {
        lastPush.current = now;
        update({ completed_by_ms: String(Math.round(next)) }, { resetSelection: false });
      }
    },
    playing && spanMs > 0 ? 250 : null,
  );

  const toggle = () => {
    if (playing) {
      setPlaying(false);
      if (playheadMs != null) update({ completed_by_ms: String(Math.round(playheadMs)) }, { resetSelection: false });
      setPlayheadMs(null);
      return;
    }
    if (position >= spanMs || routeMs == null) setPlayheadMs(0);
    else setPlayheadMs(position);
    setPlaying(true);
  };

  const onScrub = (event) => {
    setPlaying(false);
    const value = Number(event.currentTarget.value);
    setPlayheadMs(value >= spanMs ? null : value);
  };
  const onCommit = (event) => {
    const value = Number(event.currentTarget.value);
    update({ completed_by_ms: value >= spanMs ? null : String(Math.round(value)) }, { resetSelection: false });
    setPlayheadMs(null);
  };

  if (!(spanMs > 0)) return null;
  return html`<div class="replay" role="group" aria-label="Artifact replay">
    <${Button} variant="ghost" icon=${playing ? "pause" : "play"} onClick=${toggle} aria-label=${playing ? "Pause replay" : "Play replay"}>${playing ? "Pause" : "Replay"}</${Button}>
    <label class="replay-track">
      <span class="sr-only">Replay position, seconds</span>
      <input
        type="range"
        min="0"
        max=${Math.ceil(spanMs)}
        step=${Math.max(spanMs / 1000, 1)}
        value=${Math.min(position, spanMs)}
        onInput=${onScrub}
        onChange=${onCommit}
      />
    </label>
    <output class="replay-time mono">${fmtSeconds(Math.min(position, spanMs), 2)} / ${fmtSeconds(spanMs, 2)} s</output>
    <${Select} aria-label="Replay speed" value=${speed} onChange=${setSpeed} options=${SPEEDS} />
    <span class="replay-note">Plays saved records that completed by the playhead</span>
  </div>`;
}

// ---------- request table ----------

function SortHeader({ column, sort, order, onSort, num = false }) {
  const active = sort === column;
  return html`<th scope="col" class=${num ? "num" : ""} aria-sort=${active ? (order === "desc" ? "descending" : "ascending") : null}>
    <button type="button" class=${`sort ${active ? "is-active" : ""}`} onClick=${() => onSort(column)}>
      ${SORTS[column]}${active && html`<${Icon} name=${order === "desc" ? "sortDesc" : "sortAsc"} />`}
    </button>
  </th>`;
}

function RequestTable({ path, gen, filters, query, selected, onSelect, update }) {
  const sort = query.get("sort") || "client.e2e";
  const order = query.get("order") || (query.get("sort") ? "asc" : "desc");
  const base = { artifact: path, ...filters, sort, order, limit: PAGE_SIZE };
  const baseKey = `${gen}:${buildQuery(base)}`;
  const [paging, setPaging] = useState({ baseKey, cursors: [null] });
  const [notice, setNotice] = useState(null);
  const cursors = paging.baseKey === baseKey ? paging.cursors : [null];
  const setCursors = (updater) =>
    setPaging((previous) => {
      const current = previous.baseKey === baseKey ? previous.cursors : [null];
      const next = typeof updater === "function" ? updater(current) : updater;
      return { baseKey, cursors: next };
    });
  const cursor = cursors[cursors.length - 1];
  const params = { ...base, cursor };
  const page = useResource(gen ? `requests:${baseKey}:${cursor || ""}` : null, "artifact/requests", params, { scope: path });
  const tbody = useRef(null);

  useEffect(() => {
    setNotice(null);
  }, [baseKey]);

  useEffect(() => {
    if (page.error?.code === "cursor_mismatch") {
      setNotice("The index changed while you paged, so the table went back to its first page.");
      setCursors([null]);
    }
  }, [page.error]);

  const onSort = (column) => {
    const nextOrder = sort === column ? (order === "asc" ? "desc" : "asc") : column.startsWith("client.") || column === "first_chunk" || column === "output_tokens" ? "desc" : "asc";
    update({ sort: column, order: nextOrder }, { resetSelection: false });
  };

  const rows = page.data?.rows || [];
  const total = page.data?.total ?? 0;
  const startIndex = (cursors.length - 1) * PAGE_SIZE;
  const selectedKey = selected ? selectionKey(selected.requestId, selected.line) : null;

  // Auto-select the first row once, so the inspector opens on the slowest
  // request by default; never replaces a selection the user made.
  useEffect(() => {
    if (!selected && !page.stale && !page.loading && rows.length && cursors.length === 1) onSelect(rows[0]);
  }, [rows, selected]);

  const onKeyDown = (event) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    const buttons = [...(tbody.current?.querySelectorAll("button.row-select") || [])];
    const index = buttons.indexOf(document.activeElement);
    if (index < 0) return;
    event.preventDefault();
    const next = buttons[index + (event.key === "ArrowDown" ? 1 : -1)];
    if (next) {
      next.focus();
      next.click();
    }
  };

  const menuValue = `${sort}:${order}`;
  const menu = SORT_MENU.some((o) => o.value === menuValue) ? SORT_MENU : [...SORT_MENU, { value: menuValue, label: `${SORTS[sort] || sort} ${order === "desc" ? "↓" : "↑"}` }];
  return html`<${Panel}
    title="Requests"
    meta=${page.data ? `/ ${fmtCount(total)}` : null}
    class="table-panel"
    actions=${html`
      ${page.data?.generation_moved && html`<span class="badge tone-info">Index moved on</span>`}
      <label class="inline-field"><span>Sort</span>
        <${Select}
          aria-label="Sort requests"
          value=${menuValue}
          onChange=${(value) => {
            const [column, direction] = value.split(":");
            update({ sort: column, order: direction }, { resetSelection: false });
          }}
          options=${menu}
        />
      </label>`}
  >
    ${notice && html`<${Banner} tone="warn">${notice}</${Banner}>`}
    ${page.error && page.error.code !== "cursor_mismatch"
      ? html`<${ErrorState} error=${page.error} onRetry=${page.reload} />`
      : html`<div class=${`table-scroll ${page.stale ? "is-stale" : ""}`} role="region" aria-label="Request measurements" tabindex="0">
          <table class="data-table">
            <caption class="sr-only">Requests in the selection, ${SORTS[sort]} ${order === "desc" ? "descending" : "ascending"}. Use the arrow keys to move the selection.</caption>
            <thead>
              <tr>
                <${SortHeader} column="request_id" sort=${sort} order=${order} onSort=${onSort} />
                <${SortHeader} column="status" sort=${sort} order=${order} onSort=${onSort} />
                <${SortHeader} column="started_at" sort=${sort} order=${order} onSort=${onSort} num />
                <${SortHeader} column="client.ttft" sort=${sort} order=${order} onSort=${onSort} num />
                <${SortHeader} column="client.e2e" sort=${sort} order=${order} onSort=${onSort} num />
                <${SortHeader} column="output_tokens" sort=${sort} order=${order} onSort=${onSort} num />
                <th scope="col">Count source</th>
              </tr>
            </thead>
            <tbody ref=${tbody} onKeyDown=${onKeyDown}>
              ${!page.data &&
              Array.from({ length: 8 }, () => html`<tr class="skeleton-row"><td colspan="7"><${Skeleton} lines=${1} /></td></tr>`)}
              ${rows.map((row) => {
                const key = selectionKey(row.request_id, row.line);
                const isSelected = key === selectedKey;
                const ttft = row.client["client.ttft"];
                const e2e = row.client["client.e2e"];
                return html`<tr class=${isSelected ? "is-selected" : ""} key=${key}>
                  <td>
                    <button type="button" class="row-select" aria-pressed=${isSelected ? "true" : "false"} aria-label=${`Inspect ${row.request_id}`} onClick=${() => onSelect(row)}>
                      <span class="mono">${shortRequestId(row.request_id)}</span>
                      <span class="row-sub mono">${row.case_id}${row.phase !== "measured" ? ` · ${row.phase}` : ""}</span>
                    </button>
                  </td>
                  <td><${StatusBadge} status=${row.status} />${row.http_status && row.status !== "ok" ? html`<span class="row-sub mono">HTTP ${row.http_status}</span>` : null}</td>
                  <td class="num mono">${fmtSeconds(row.start_ms, 3) ?? "—"}</td>
                  <td class="num mono"><${Value} text=${fmtMs(ttft?.value_ms)} missing="—" inline /></td>
                  <td class="num mono"><${Value} text=${fmtMs(e2e?.value_ms)} missing="—" inline /></td>
                  <td class="num mono"><${Value} text=${fmtCount(row.output_tokens)} missing="—" inline /></td>
                  <td class=${row.output_token_source === "server_usage" ? "" : row.output_token_source === "unknown" || !row.output_token_source ? "subtle" : "tone-warn-text"}>${tokenSourceLabel(row.output_token_source)}</td>
                </tr>`;
              })}
            </tbody>
          </table>
          ${page.data && !rows.length &&
          html`<${EmptyState} title="No requests match these filters" action=${html`<${Button} onClick=${() => update(clearedFilters())}>Reset filters</${Button}>`}>
            Clear a filter, widen the window, or move the replay later.
          </${EmptyState}>`}
        </div>`}
    <footer class="pager">
      <span class="subtle">${total ? `${fmtCount(startIndex + 1)}–${fmtCount(startIndex + rows.length)} of ${fmtCount(total)} · ${PAGE_SIZE} per page` : "0 requests"}</span>
      <div class="pager-buttons">
        <${Button} icon="chevronLeft" disabled=${cursors.length <= 1} onClick=${() => setCursors((c) => c.slice(0, -1))}>Previous</${Button}>
        <${Button} iconEnd="chevronRight" disabled=${!page.data?.next_cursor} onClick=${() => setCursors((c) => [...c, page.data.next_cursor])}>Next</${Button}>
      </div>
    </footer>
  </${Panel}>`;
}

// ---------- view ----------

export function RequestsView({ route }) {
  const { query } = route;
  const { path, doc } = useArtifact();
  const artifactDoc = doc.data;
  const gen = indexKey(artifactDoc);
  const indexFailed = artifactDoc?.artifact?.status === "failed";
  const filters = filterParams(query);
  const filterKey = buildQuery(filters);
  const catalog = useCatalog();
  const [playheadMs, setPlayheadMs] = useState(null);

  const selected = query.get("req") ? { requestId: query.get("req"), line: query.get("line") } : null;

  const update = (changes, { resetSelection = false } = {}) => {
    const next = withChanges(query, changes);
    if (resetSelection) {
      next.delete("req");
      next.delete("line");
    }
    navigate("requests", next, { replace: true });
  };

  const summaryParams = { artifact: path, ...filters };
  const summary = useResource(gen ? `summary:${gen}:${filterKey}` : null, "artifact/summary", summaryParams, { scope: path });

  const origin = artifactDoc?.artifact?.origin_ns;
  const session = artifactDoc?.session;
  const spanMs = useMemo(() => {
    // The later of the two: a session end can be recorded as its start.
    return Math.max(nsDeltaMs(session?.ended_at_ns, origin) || 0, nsDeltaMs(summary.data?.freshness?.last_record_ns, origin) || 0);
  }, [session?.ended_at_ns, summary.data?.freshness?.last_record_ns, origin]);

  const cases = artifactDoc?.cases || [];
  const summaryStatuses = summary.data?.counts?.by_status;
  const statusesSeen = useMemo(() => {
    const seen = new Set(["ok"]);
    for (const c of cases) for (const status of Object.keys(c.by_status || {})) seen.add(status);
    for (const status of Object.keys(summaryStatuses || {})) seen.add(status);
    for (const status of query.getAll("status")) seen.add(status);
    return seen;
  }, [cases, summaryStatuses, query.getAll("status").join(",")]);

  const select = (row) => navigate("requests", withChanges(query, { req: row.request_id, line: row.line }), { replace: true });

  const s = summary.data;
  const allFailed = s && s.counts.offered > 0 && s.counts.successful === 0;
  const unsupported = indexFailed || (summary.error && summary.error.httpStatus === 422);

  return html`<div class="page page-requests">
    <header class="page-head">
      <div>
        <h1 tabindex="-1">Requests</h1>
        <p class="page-sub"><span class="mono">${path}</span>${[
          session?.config?.model,
          cases.length ? plural(cases.length, "case") : null,
          spanMs ? `${fmtNumber(spanMs / 1000, 1)} s artifact span` : null,
          session?.session_id,
        ]
          .filter(Boolean)
          .map((part) => html`<span class="sep" aria-hidden="true">·</span><span>${part}</span>`)}</p>
      </div>
      ${s?.selection?.whole_case && html`<span class="badge tone-neutral">Whole case: ${s.selection.whole_case}</span>`}
    </header>
    ${!unsupported && html`<${Toolbar} query=${query} cases=${cases} statusesSeen=${statusesSeen} update=${update} />
      <${ScopeLine} query=${query} selection=${s?.selection} counts=${s?.counts} recorded=${artifactDoc?.index?.requests ?? null} update=${update} />`}
    ${unsupported
      ? html`<${EmptyState} icon="alert" title="Nothing to investigate in this artifact">
          The banner above says why Studio cannot index it. <a href=${`#/sources?artifact=${encodeURIComponent(path)}`}>Sources</a> still lists what it holds.
        </${EmptyState}>`
      : html`
          ${summary.error && html`<${ErrorState} error=${summary.error} onRetry=${summary.reload} />`}
          <div class=${summary.stale ? "is-stale" : ""}><${Metrics} summary=${s} catalog=${catalog} /></div>
          ${allFailed && html`<${AllFailed} summary=${s} />`}
          ${gen &&
          html`<${Plots}
            path=${path}
            gen=${gen}
            query=${query}
            filters=${filters}
            selected=${selected}
            spanMs=${spanMs}
            playheadMs=${playheadMs ?? parseCompletedBy(query.get("completed_by_ms"))}
            update=${update}
            onSelectPoint=${(point) => select(point)}
          />`}
          <${Replay} path=${path} query=${query} spanMs=${spanMs} playheadMs=${playheadMs} setPlayheadMs=${setPlayheadMs} update=${update} />
          <div class="investigation">
            ${gen &&
            html`<${RequestTable} path=${path} gen=${gen} filters=${filters} query=${query} selected=${selected} onSelect=${select} update=${update} />`}
            <${Inspector} path=${path} gen=${gen} filters=${filters} selected=${selected} origin=${origin} />
          </div>
        `}
  </div>`;
}
