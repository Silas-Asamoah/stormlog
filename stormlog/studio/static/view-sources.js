// Sources and availability: where every number comes from (the metric
// catalog), which panels this artifact can fill and why the others cannot,
// what records it holds, and the out-of-process analyzer's status.

import { html, useMemo, useState } from "./vendor/preact-htm.js";
import { indexKey, useArtifact, useResource } from "./hooks.js";
import { buildQuery, navigate, withChanges } from "./router.js";
import { fmtBytes, fmtCount, fmtMs, fmtNumber, fmtPercent, fmtRate, reasonText } from "./format.js";
import { filterParams } from "./filters.js";
import {
  Badge,
  CopyButton,
  EmptyState,
  ErrorState,
  Field,
  Icon,
  KeyValue,
  Loading,
  Panel,
  PanelStateBadge,
  Segmented,
  Skeleton,
} from "./ui.js";
import { SampleBand } from "./charts.js";

const TABS = [
  { value: "panels", label: "Availability" },
  { value: "catalog", label: "Metric catalog" },
  { value: "records", label: "Records" },
  { value: "analysis", label: "Analysis" },
];

const PANEL_INFO = {
  requests: { label: "Request table", group: "client" },
  latency: { label: "Client latency", group: "client" },
  failures: { label: "Failures", group: "client" },
  streaming: { label: "Streaming chunk gaps", group: "client" },
  tokens: { label: "Token counts", group: "client" },
  rates: { label: "Rates and throughput", group: "client" },
  cases: { label: "Case comparison", group: "client" },
  client_memory: { label: "Client-host memory", group: "client" },
  server_evidence: { label: "Server queue, prefill and decode", group: "server", issues: [214, 215] },
  vllm_metrics: { label: "vLLM metrics (KV cache, waiting)", group: "server", issues: [215, 222, 223] },
  trace: { label: "Operator and GPU kernel timeline", group: "server", issues: [216] },
  execution: { label: "Request → batch → GPU attribution", group: "server", issues: [211, 217] },
  server_probe: { label: "Server probe", group: "server", issues: [214] },
  manifest: { label: "Server manifest", group: "server", issues: [211] },
  analysis: { label: "Analyzer report", group: "analysis" },
};

function IssueLinks({ issues }) {
  if (!issues?.length) return null;
  return html`<span class="issue-links">${issues.map(
    (n) => html`<a href=${`https://github.com/Silas-Asamoah/stormlog/issues/${n}`} target="_blank" rel="noreferrer">#${n}</a>`,
  )}</span>`;
}

function detailText(detail) {
  if (!detail || typeof detail !== "object") return null;
  return Object.entries(detail)
    .filter(([, v]) => v != null)
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${Array.isArray(v) ? v.join(", ") : typeof v === "number" ? fmtCount(v) : String(v)}`)
    .join(" · ");
}

function PanelTable({ panels, group }) {
  const entries = Object.entries(panels).filter(([id]) => (PANEL_INFO[id]?.group || "client") === group);
  return html`<div class="table-scroll" role="region" aria-label=${`${group} panels`} tabindex="0">
    <table class="data-table catalog-table">
      <thead><tr><th scope="col">Panel</th><th scope="col">State</th><th scope="col">Why</th><th scope="col">Collector</th>${group === "server" && html`<th scope="col">Roadmap</th>`}</tr></thead>
      <tbody>
        ${entries.map(([id, panel]) => html`<tr key=${id}>
          <th scope="row">${PANEL_INFO[id]?.label || id}<span class="row-sub mono">${id}</span></th>
          <td><${PanelStateBadge} state=${panel.state} /></td>
          <td>${reasonText(panel.reason) || (!detailText(panel.detail) && html`<span class="subtle">—</span>`)}${detailText(panel.detail) && html`<span class="row-sub">${detailText(panel.detail)}</span>`}</td>
          <td>${panel.collector ? html`<code class="collector">${panel.collector}</code>` : html`<span class="subtle">—</span>`}</td>
          ${group === "server" && html`<td><${IssueLinks} issues=${PANEL_INFO[id]?.issues} /></td>`}
        </tr>`)}
      </tbody>
    </table>
  </div>`;
}

function ClientSamples({ path, gen }) {
  const samples = useResource(`samples:${gen}`, "artifact/samples", { artifact: path, max_points: 400 }, { scope: path });
  if (samples.error) return html`<${ErrorState} error=${samples.error} onRetry=${samples.reload} />`;
  if (!samples.data) return html`<${Skeleton} lines=${4} />`;
  if (!samples.data.series.length) return null;
  return html`<${Panel} title="Client-host samples" meta=${`${fmtCount(samples.data.total)} samples · observed on the profiler's host`}>
    <div class="panel-body samples-grid">
      ${samples.data.series.map(
        (series) => html`<div class="sample-series">
          <p class="mono subtle">${series.sampler}${series.device_id != null ? ` · device ${series.device_id}` : ""} · ${fmtCount(series.samples)} samples${series.gaps?.length ? ` · ${fmtCount(series.gaps.length)} gaps` : ""}</p>
          ${Object.entries(series.fields).map(([field, data]) => html`<${SampleBand} field=${field} data=${data} />`)}
        </div>`,
      )}
      <p class="note">psutil observes the profiler’s own process (client RSS). A local device sample does not establish which device served the endpoint.</p>
    </div>
  </${Panel}>`;
}

function Availability({ path, gen, capabilities }) {
  const panels = capabilities.panels;
  return html`
    <${Panel} title="Client evidence" meta="indexed from infer.request and infer.system_sample">
      <${PanelTable} panels=${panels} group="client" />
    </${Panel}>
    ${(panels.client_memory?.state === "available" || panels.client_memory?.state === "partial") && html`<${ClientSamples} path=${path} gen=${gen} />`}
    <${Panel} title="Server and GPU evidence" meta="collector required">
      <${PanelTable} panels=${panels} group="server" />
      <p class="note panel-note">Studio never infers queue time from TTFT, treats chunk gaps as token gaps, or gives every request a shared kernel’s full duration. These panels stay unavailable until their collector’s records exist.</p>
    </${Panel}>
  `;
}

// The selection's value for a catalog key. Keys name summary paths; latency
// keys live under latency.metrics. Per-request and per-sample measurements
// have no single selection value, so they return null.
export function currentValue(summary, entry) {
  if (!summary || entry.status !== "indexed") return null;
  const latency = summary.latency?.metrics?.[entry.key]?.successful;
  if (latency) {
    const p50 = latency.p50?.value_ms;
    const p95 = latency.p95?.value_ms;
    if (p50 == null && p95 == null) return { text: null, sub: reasonText(latency.p95?.reason) || "no successful requests" };
    return { text: `${fmtMs(p50) ?? "—"} / ${fmtMs(p95) ?? "—"} ms`, sub: `p50 / p95 · n=${fmtCount(latency.p95?.n ?? latency.p50?.n)}` };
  }
  let value = summary;
  for (const part of entry.key.split(".")) value = value?.[part];
  if (value != null && typeof value === "object") value = value.value ?? value.count ?? null;
  if (typeof value !== "number") return null;
  const text =
    entry.unit === "ratio" ? `${fmtPercent(value)} %`
    : entry.unit === "bytes" ? fmtBytes(value)
    : entry.unit === "ms" ? `${fmtMs(value)} ms`
    : entry.unit?.includes("/s") ? `${fmtRate(value)} ${entry.unit}`
    : `${fmtNumber(value, Number.isInteger(value) ? 0 : 2)}${entry.unit && entry.unit !== "requests" ? ` ${entry.unit}` : ""}`;
  return { text, sub: null };
}

function Catalog({ catalog, summary, summaryUnavailable, filtered }) {
  const [text, setText] = useState("");
  const metrics = useMemo(() => {
    const needle = text.trim().toLowerCase();
    return (catalog?.metrics || []).filter(
      (m) => !needle || `${m.key} ${m.label} ${m.sources.join(" ")} ${m.formula || ""}`.toLowerCase().includes(needle),
    );
  }, [catalog, text]);
  if (!catalog) return html`<${Skeleton} lines=${8} />`;
  return html`<${Panel} title="Every number has a source" meta=${`${fmtCount(catalog.metrics.length)} measurements`}>
    <div class="panel-body">
      <${Field} label="Find a measurement" class="field-search catalog-search">
        <span class="input-icon"><${Icon} name="search" /><input type="search" value=${text} onInput=${(e) => setText(e.currentTarget.value)} placeholder="ttft, output_tokens, rate…" /></span>
      </${Field}>
    </div>
    <div class="table-scroll tall" role="region" aria-label="Metric catalog" tabindex="0">
      <table class="data-table catalog-table">
        <thead><tr><th scope="col">Measurement</th><th scope="col" class="num">${filtered ? "Current filter" : "This artifact"}</th><th scope="col">Unit · scope</th><th scope="col">Source fields</th><th scope="col">Formula</th><th scope="col">When missing</th><th scope="col">Status</th></tr></thead>
        <tbody>
          ${metrics.map((m) => html`<tr key=${m.key}>
            <th scope="row"><span class="mono">${m.key}</span><span class="row-sub">${m.label}</span></th>
            <td class="num mono">${(() => {
              if (!summary) return html`<span class="subtle">${summaryUnavailable ? "—" : "…"}</span>`;
              const current = currentValue(summary, m);
              if (!current) return html`<span class="subtle" title="Per request or per sample: see Requests or Records">—</span>`;
              return html`${current.text ?? html`<span class="value-missing">Unavailable</span>`}${current.sub && html`<span class="row-sub">${current.sub}</span>`}`;
            })()}</td>
            <td>${m.unit || "—"}<span class="row-sub">${m.scope}</span></td>
            <td><span class="mono formula">${m.sources.join(", ")}</span></td>
            <td><span class="formula">${m.formula || "—"}</span><span class="row-sub">${m.aggregation_window}</span></td>
            <td>${m.missing_rule || "—"}${m.notes.map((note) => html`<span class="row-sub">${note}</span>`)}</td>
            <td>${m.status === "indexed" ? html`<${Badge} tone="ok">Indexed</${Badge}>` : html`<${Badge} tone="neutral" title=${m.collector || ""}>Not indexed</${Badge}>`}</td>
          </tr>`)}
        </tbody>
      </table>
      ${!metrics.length && html`<${EmptyState} title="No measurement matches">Try a field name such as ttft_ms.</${EmptyState}>`}
    </div>
  </${Panel}>`;
}

function Records({ sources, artifactDoc }) {
  const problems = artifactDoc?.problems;
  return html`
    <div class="two-col">
      <${Panel} title="Inventory" meta="event types and schema versions">
        <table class="data-table compact">
          <thead><tr><th scope="col">Event type</th><th scope="col" class="num">Records</th><th scope="col">By version</th></tr></thead>
          <tbody>${(sources.inventory || []).map((row) => html`<tr>
            <td class="mono">${row.event_type}</td>
            <td class="num mono">${fmtCount(row.total)}</td>
            <td class="mono subtle">${Object.entries(row.by_version || {}).map(([v, n]) => `v${v}: ${fmtCount(n)}`).join(" · ")}</td>
          </tr>`)}</tbody>
        </table>
      </${Panel}>
      <${Panel} title="Problem lines" meta=${problems ? fmtCount(problems.count) : null}>
        <div class="panel-body">
          ${!problems || problems.count === 0
            ? html`<p class="note">Every line parsed as a known record.</p>`
            : html`<${KeyValue} rows=${Object.entries(problems.by_code).map(([code, n]) => [code.replace(/_/g, " "), fmtCount(n)])} />
                <p class="note">Problem lines are left out of every number. The first ones are listed with their line numbers in the API's artifact document.</p>`}
        </div>
      </${Panel}>
    </div>
    <${Panel} title="Run records kept whole" meta="small records Studio keeps for context">
      <div class="panel-body kept">
        ${(sources.kept || []).map(
          (group) => html`<details class="kept-group">
            <summary>
              <span class="mono">${group.event_type}</span>
              <span class=${group.kept < group.written ? "tone-warn-text" : "subtle"}>${fmtCount(group.kept)} of ${fmtCount(group.written)} kept</span>
            </summary>
            <pre class="raw-text" tabindex="0">${JSON.stringify(group.records, null, 2)}</pre>
          </details>`,
        )}
        <p class="note">A record over the 64 KiB keep limit is counted in “written” but not kept, and is never silently dropped from the count.</p>
      </div>
    </${Panel}>
  `;
}

function Analysis({ path, gen }) {
  const analysis = useResource(`analysis:${gen}`, "artifact/analysis", { artifact: path }, { scope: path });
  const doc = analysis.data || analysis.pending;
  if (analysis.error) return html`<${ErrorState} error=${analysis.error} onRetry=${analysis.reload} />`;
  if (!doc) return html`<${Loading} label="Asking the analyzer" />`;
  const report = doc.report;
  const observers = report?.observers?.observers;
  return html`<${Panel} title="infer analyze, out of process" meta=${doc.status}>
    <div class="panel-body">
      ${doc.status === "pending" || doc.status === "running"
        ? html`<${Loading} label=${doc.status === "running" ? "The analyzer is running" : "The analysis is queued"} />`
        : null}
      <${KeyValue}
        rows=${[
          ["Status", html`<${Badge} tone=${doc.status === "ready" ? "ok" : doc.status === "failed" ? "bad" : "neutral"}>${doc.status}</${Badge}>`],
          doc.reason && ["Reason", reasonText(doc.reason)],
          doc.input && ["Input", `${doc.input.kind.replace(/_/g, " ")} · ${fmtBytes(doc.input.analysed_bytes)} of ${fmtBytes(doc.input.file_size)}`],
          doc.elapsed_s != null && ["Elapsed", `${fmtNumber(doc.elapsed_s, 1)} s`],
          doc.exit_code != null && ["Exit code", String(doc.exit_code)],
          report && ["Analysis version", String(report.analysis_version)],
        ]}
      />
      ${observers &&
      html`<h3 class="section-title">Observers</h3>
        <table class="data-table compact">
          <thead><tr><th scope="col">Observer</th><th scope="col">State</th></tr></thead>
          <tbody>${Object.entries(observers).map(
            ([name, value]) => html`<tr><td class="mono">${name}</td><td class="mono subtle">${typeof value === "object" && value ? Object.entries(value).filter(([, v]) => typeof v !== "object").map(([k, v]) => `${k}: ${v}`).join(" · ") || "—" : String(value)}</td></tr>`,
          )}</tbody>
        </table>`}
      ${report &&
      html`<details class="kept-group">
        <summary>Full analyzer report <span class="subtle">JSON</span></summary>
        <div class="raw-actions"><${CopyButton} text=${JSON.stringify(report, null, 2)} label="Copy report" /></div>
        <pre class="raw-text" tabindex="0">${JSON.stringify(report, null, 2)}</pre>
      </details>`}
      <p class="note">Studio runs <code>stormlog infer analyze</code> in a separate process on a copy of the artifact, so the report matches the CLI’s numbers exactly.</p>
    </div>
  </${Panel}>`;
}

export function SourcesView({ route }) {
  const { query } = route;
  const tab = query.get("tab") || "panels";
  const { path, doc } = useArtifact();
  const gen = indexKey(doc.data, { anyState: true });
  const capabilities = useResource(gen ? `caps:${gen}` : null, "artifact/capabilities", { artifact: path }, {
    scope: path,
    pollMs: (d) => (d?.panels?.analysis?.state === "pending" ? 3000 : null),
  });
  const sources = useResource(gen && tab === "records" ? `sources:${gen}` : null, "artifact/sources", { artifact: path }, { scope: path });
  const catalog = useResource(tab === "catalog" ? "catalog" : null, "catalog/metrics", {});
  const filters = filterParams(query);
  const summaryParams = { artifact: path, ...filters };
  const summary = useResource(tab === "catalog" && indexKey(doc.data) ? `summary:${indexKey(doc.data)}:${buildQuery(filters)}` : null, "artifact/summary", summaryParams, { scope: path });

  const summaryUnavailable = doc.data?.artifact?.status === "failed" || Boolean(doc.error) || Boolean(summary.error);
  let body;
  if (tab === "catalog") body = catalog.error ? html`<${ErrorState} error=${catalog.error} onRetry=${catalog.reload} />` : html`<${Catalog} catalog=${catalog.data} summary=${summary.data} summaryUnavailable=${summaryUnavailable} filtered=${Object.keys(filters).length > 0} />`;
  else if (tab === "records")
    body = sources.error ? html`<${ErrorState} error=${sources.error} onRetry=${sources.reload} />` : sources.data ? html`<${Records} sources=${sources.data} artifactDoc=${doc.data} />` : html`<${Skeleton} lines=${8} />`;
  else if (tab === "analysis") body = gen ? html`<${Analysis} path=${path} gen=${gen} />` : html`<${Skeleton} lines=${4} />`;
  else
    body = capabilities.error
      ? html`<${ErrorState} error=${capabilities.error} onRetry=${capabilities.reload} />`
      : capabilities.data
        ? html`<${Availability} path=${path} gen=${gen} capabilities=${capabilities.data} />`
        : html`<${Skeleton} lines=${10} />`;

  return html`<div class="page page-sources">
    <header class="page-head">
      <div>
        <h1 tabindex="-1">Sources and availability</h1>
        <p class="page-sub">Field names, formulas and scopes are inspectable. Missing telemetry stays unavailable, with the collector that would provide it. No language model computes or labels anything here.</p>
      </div>
    </header>
    <div class="tabs-row">
      <${Segmented} label="Sources section" value=${tab} onChange=${(value) => navigate("sources", withChanges(query, { tab: value === "panels" ? null : value }), { replace: true })} options=${TABS} />
    </div>
    ${body}
  </div>`;
}
