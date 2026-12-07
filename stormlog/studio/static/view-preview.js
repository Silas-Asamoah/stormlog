// Previews of the Operate surfaces (#227 slices 2 and 3). Studio's API has
// no job, live-stream, recorder or adapter routes yet (/capabilities says
// jobs are unavailable), so these screens show their layout on labelled
// synthetic data. The Configure form is real: it validates, saves locally
// and builds the equivalent `stormlog infer profile` command to run today.

import { html, useMemo, useState } from "./vendor/preact-htm.js";
import { useResource } from "./hooks.js";
import { reasonText } from "./format.js";
import { Badge, Banner, Button, CopyButton, Field, Icon, Metric, Panel, Segmented, Select } from "./ui.js";
import { LatencyScatter } from "./charts.js";
import {
  ADAPTERS,
  ARRIVALS,
  COLLECTORS,
  DEFAULT_CONFIG,
  ENGINES,
  LIVE_STATUS,
  RECORDER_HISTORY,
  RECORDER_LIMITS,
  SIGNALS,
  liveSeries,
} from "./preview-data.js";

const SAVED_KEY = "stormlog.studio.saved_configs";

function PreviewBanner({ what }) {
  const caps = useResource("capabilities", "capabilities", {});
  const jobs = caps.data?.jobs;
  return html`<${Banner} tone="info" icon="info" title="Preview · synthetic data">
    ${what} No Studio route serves this yet${jobs ? html` (jobs: <code>${jobs.state}</code>, ${reasonText(jobs.reason)?.toLowerCase()})` : ""}. Nothing on this screen was measured.
  </${Banner}>`;
}

// ---------- configure ----------

const LIST = /^\s*\d+(\s*,\s*\d+)*\s*$/;
const DECIMALS = /^\s*\d+(\.\d+)?(\s*,\s*\d+(\.\d+)?)*\s*$/;

export function validateConfig(config) {
  const errors = {};
  try {
    const url = new URL(config.baseUrl);
    if (!/^https?:$/.test(url.protocol)) errors.baseUrl = "Use an http or https URL.";
    if (url.username || url.password) errors.baseUrl = "Keep credentials out of the URL; the service holds them.";
  } catch {
    errors.baseUrl = "Enter the server's OpenAI-compatible /v1 base URL.";
  }
  if (!config.model.trim()) errors.model = "Name the model the server serves.";
  if (config.arrival === "closed" && !LIST.test(config.concurrency)) errors.concurrency = "Comma-separated whole numbers, such as 1,4,8.";
  if (config.arrival !== "closed" && config.arrival !== "burst" && !DECIMALS.test(config.rate)) errors.rate = "Requests per second, comma-separated.";
  if (!LIST.test(config.inputTokens)) errors.inputTokens = "Comma-separated token targets.";
  if (!LIST.test(config.outputTokens)) errors.outputTokens = "Comma-separated token caps.";
  if (!/^\d+$/.test(config.requests) || Number(config.requests) < 1) errors.requests = "At least 1 measured request per case.";
  if (!/^\d+$/.test(config.warmup)) errors.warmup = "0 or more.";
  for (const key of ["sloTtft", "sloE2e"]) {
    if (config[key] !== "" && !(Number(config[key]) > 0)) errors[key] = "A positive number of milliseconds, or blank.";
  }
  if (!config.output.trim().endsWith(".jsonl")) errors.output = "Write to a .jsonl file under Studio's root.";
  return errors;
}

const compact = (value) => value.replace(/\s+/g, "");

export function profileCommand(config) {
  const parts = ["stormlog infer profile", `--base-url ${config.baseUrl}`, `--engine ${config.engine}`, `--model ${config.model || "MODEL"}`];
  parts.push(`--arrival ${config.arrival}`);
  if (config.arrival === "closed") parts.push(`--concurrency ${compact(config.concurrency)}`);
  else if (config.rate) parts.push(`--rate ${compact(config.rate)}`);
  parts.push(`--input-tokens ${compact(config.inputTokens)}`, `--output-tokens ${compact(config.outputTokens)}`);
  parts.push(`--requests ${config.requests}`, `--warmup-requests ${config.warmup}`);
  parts.push(`--tokenizer ${config.tokenizer}`, `--system-sampler ${config.sampler}`, `--cache-state ${config.cacheState}`);
  if (!config.stream) parts.push("--no-stream");
  if (config.sloTtft) parts.push(`--slo ttft:${config.sloTtft}`);
  if (config.sloE2e) parts.push(`--slo e2e:${config.sloE2e}`);
  parts.push(`--output ${config.output}`);
  return parts.join(" \\\n  ");
}

function readSaved() {
  try {
    const list = JSON.parse(localStorage.getItem(SAVED_KEY) || "[]");
    return Array.isArray(list) ? list : [];
  } catch {
    return [];
  }
}

function Configure() {
  const [config, setConfig] = useState(DEFAULT_CONFIG);
  const [touched, setTouched] = useState(false);
  const [saved, setSaved] = useState(readSaved);
  const errors = useMemo(() => validateConfig(config), [config]);
  const valid = Object.keys(errors).length === 0;
  const set = (key) => (value) => setConfig((c) => ({ ...c, [key]: value }));
  const input = (key, props = {}) => html`<input
    value=${config[key]}
    aria-invalid=${touched && errors[key] ? "true" : "false"}
    onInput=${(e) => set(key)(e.currentTarget.value)}
    onBlur=${() => setTouched(true)}
    autocomplete="off"
    spellcheck="false"
    ...${props}
  />`;
  const err = (key) => (touched ? errors[key] : null);

  const save = () => {
    setTouched(true);
    if (!valid) return;
    const name = config.name.trim() || `${config.engine} · ${config.model} · ${new Date().toISOString().slice(0, 16).replace("T", " ")}`;
    const next = [{ ...config, name }, ...saved.filter((s) => s.name !== name)].slice(0, 20);
    setSaved(next);
    try {
      localStorage.setItem(SAVED_KEY, JSON.stringify(next));
    } catch {
      // Saving is best effort.
    }
  };
  const remove = (name) => {
    const next = saved.filter((s) => s.name !== name);
    setSaved(next);
    try {
      localStorage.setItem(SAVED_KEY, JSON.stringify(next));
    } catch {
      // Best effort.
    }
  };

  const manifest = {
    engine: config.engine,
    endpoint: config.baseUrl,
    model: config.model || null,
    tokenizer: config.tokenizer,
    arrival: config.arrival === "closed" ? { mode: "closed", concurrency: compact(config.concurrency).split(",").map(Number) } : { mode: config.arrival, rate_per_second: compact(config.rate).split(",").filter(Boolean).map(Number) },
    cases: { input_tokens: compact(config.inputTokens).split(",").map(Number), output_tokens: compact(config.outputTokens).split(",").map(Number) },
    requests_per_case: Number(config.requests),
    warmup_requests: Number(config.warmup),
    cache_state: config.cacheState,
    stream: config.stream,
    slo: [config.sloTtft && { metric: "ttft", boundary: "client", max_ms: Number(config.sloTtft) }, config.sloE2e && { metric: "e2e", boundary: "client", max_ms: Number(config.sloE2e) }].filter(Boolean),
    resolved_at_start: ["engine version", "model revision", "tokenizer version", "GPU identity"],
  };

  return html`<div class="configure">
    <form class="config-form" onSubmit=${(e) => e.preventDefault()} novalidate>
      <${Panel} title="Endpoint">
        <div class="panel-body form-grid">
          <${Field} label="Engine"><${Select} value=${config.engine} options=${ENGINES} onChange=${set("engine")} /></${Field}>
          <${Field} label="Base URL" error=${err("baseUrl")} hint="OpenAI-compatible /v1 base">${input("baseUrl", { type: "url", inputmode: "url" })}</${Field}>
          <${Field} label="Model" error=${err("model")}>${input("model", { placeholder: "meta-llama/Llama-3.1-8B-Instruct" })}</${Field}>
          <${Field} label="Tokenizer"><${Select} value=${config.tokenizer} onChange=${set("tokenizer")} options=${["auto", "none", "tiktoken", "transformers"].map((v) => ({ value: v, label: v }))} /></${Field}>
          <p class="note span-2"><${Icon} name="lock" /> No API key field: engine credentials stay with the service, out of the browser, URLs, logs and exports.</p>
        </div>
      </${Panel}>
      <${Panel} title="Workload">
        <div class="panel-body form-grid">
          <${Field} label="Arrival"><${Select} value=${config.arrival} options=${ARRIVALS} onChange=${set("arrival")} /></${Field}>
          ${config.arrival === "closed"
            ? html`<${Field} label="Concurrency" error=${err("concurrency")} hint="One case per level">${input("concurrency", { inputmode: "numeric" })}</${Field}>`
            : html`<${Field} label="Rate, req/s" error=${err("rate")}>${input("rate", { inputmode: "decimal", placeholder: "2,4,8" })}</${Field}>`}
          <${Field} label="Input tokens" error=${err("inputTokens")}>${input("inputTokens", { inputmode: "numeric" })}</${Field}>
          <${Field} label="Output tokens" error=${err("outputTokens")}>${input("outputTokens", { inputmode: "numeric" })}</${Field}>
          <${Field} label="Measured requests per case" error=${err("requests")}>${input("requests", { inputmode: "numeric" })}</${Field}>
          <${Field} label="Warmup requests per case" error=${err("warmup")}>${input("warmup", { inputmode: "numeric" })}</${Field}>
          <${Field} label="Cache state"><${Select} value=${config.cacheState} onChange=${set("cacheState")} options=${[{ value: "unspecified", label: "Unspecified" }, { value: "cold", label: "Cold (recorded, not verified)" }]} /></${Field}>
          <${Field} label="Responses"><${Segmented} label="Responses" value=${config.stream ? "stream" : "full"} onChange=${(v) => set("stream")(v === "stream")} options=${[{ value: "stream", label: "Streaming" }, { value: "full", label: "Non-streaming" }]} /></${Field}>
        </div>
      </${Panel}>
      <${Panel} title="Evidence and objectives">
        <div class="panel-body form-grid">
          <${Field} label="System sampler" hint="psutil observes this client, not the server"><${Select} value=${config.sampler} onChange=${set("sampler")} options=${["auto", "none", "psutil", "nvidia-smi"].map((v) => ({ value: v, label: v }))} /></${Field}>
          <${Field} label="Output artifact" error=${err("output")}>${input("output")}</${Field}>
          <${Field} label="SLO · client TTFT, ms" error=${err("sloTtft")}>${input("sloTtft", { inputmode: "decimal", placeholder: "500" })}</${Field}>
          <${Field} label="SLO · client E2E, ms" error=${err("sloE2e")}>${input("sloE2e", { inputmode: "decimal", placeholder: "2000" })}</${Field}>
          <${Field} label="Name this configuration" class="span-2">${input("name", { placeholder: "Optional" })}</${Field}>
        </div>
      </${Panel}>
    </form>
    <div class="config-side">
      <${Panel} title="Run it today" meta="equivalent CLI">
        <div class="panel-body">
          <pre class="command"><code>${profileCommand(config)}</code></pre>
          <div class="row-actions">
            <${CopyButton} text=${profileCommand(config).replace(/ \\\n {2}/g, " ")} label="Copy command" />
            <${Button} icon="check" onClick=${save}>Save configuration</${Button}>
          </div>
          <div class="start-gate">
            <${Button} variant="primary" icon="play" disabled>Start run</${Button}>
            <p class="note">${valid ? "Ready to start, but Studio cannot launch jobs yet. Run the command, then open its artifact here." : Object.values(errors)[0]}</p>
          </div>
        </div>
      </${Panel}>
      <${Panel} title="Resolved manifest" meta="saved with the run">
        <pre class="raw-text" tabindex="0">${JSON.stringify(manifest, null, 2)}</pre>
      </${Panel}>
      <${Panel} title="Saved configurations" meta=${String(saved.length)}>
        <div class="panel-body">
          ${saved.length
            ? html`<ul class="saved-list">${saved.map(
                (s) => html`<li>
                  <span class="mono">${s.name}</span>
                  <span class="row-actions">
                    <${Button} variant="ghost" onClick=${() => setConfig({ ...DEFAULT_CONFIG, ...s })}>Load</${Button}>
                    <${Button} variant="ghost" icon="close" aria-label=${`Delete ${s.name}`} onClick=${() => remove(s.name)} />
                  </span>
                </li>`,
              )}</ul>`
            : html`<p class="note">Saved here, in this browser only. Nothing is sent to Studio.</p>`}
        </div>
      </${Panel}>
    </div>
  </div>`;
}

// ---------- live run ----------

function Live() {
  const points = useMemo(liveSeries, []);
  const [paused, setPaused] = useState(false);
  const s = LIVE_STATUS;
  return html`
    <div class="live-head">
      <div class="live-state"><span class="pulse" aria-hidden="true"></span><strong>Running</strong> · ${s.phase} · <span class="mono">${s.caseId}</span></div>
      <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax=${s.plannedS} aria-valuenow=${s.elapsedS} aria-label="Run progress">
        <span style=${{ width: `${(s.elapsedS / s.plannedS) * 100}%` }}></span>
      </div>
      <span class="mono subtle">${s.elapsedS} / ${s.plannedS} s</span>
      <${Button} variant="ghost" icon=${paused ? "play" : "pause"} onClick=${() => setPaused(!paused)}>${paused ? "Resume view" : "Pause view"}</${Button}>
      <${Button} disabled>Stop and save</${Button}>
    </div>
    <p class="note">Pausing the view freezes this page only; the run keeps going on the server. Closing the tab never stops a job.</p>
    <dl class="metrics">
      <${Metric} label="Sent" text=${String(s.sent)} detail=${`${s.inFlight} in flight`} />
      <${Metric} label="Completed" text=${String(s.completed)} detail=${`${s.failed} failed`} />
      <${Metric} label="Failure share" text=${((s.failed / s.completed) * 100).toFixed(1)} unit="%" tone="bad" detail="of completed requests" />
      <${Metric} label="E2E p95" text=${null} reason="samples arrive with the live stream" />
      <${Metric} label="Output rate" text=${null} reason="needs a rate interval" />
      <${Metric} label="Freshness" text="0.4" unit="s ago" detail="last client record" />
    </dl>
    <div class="plots">
      <${Panel} title="Latency over time" meta="synthetic">
        <div class="panel-body"><${LatencyScatter} points=${points} yLabel="E2E" xMaxMs=${90000} description="Synthetic latency preview" /></div>
      </${Panel}>
      <${Panel} title="Collector health" meta="loss and freshness">
        <ul class="collectors">${COLLECTORS.map(
          (c) => html`<li>
            <span class=${`status tone-${c.state === "healthy" ? "ok" : c.state === "stale" ? "warn" : "neutral"}`}><span class="dot" aria-hidden="true"></span>${c.state}</span>
            <span><strong>${c.name}</strong><span class="row-sub">${c.detail}</span></span>
            <span class="mono subtle">${c.freshness || "—"}</span>
          </li>`,
        )}</ul>
      </${Panel}>
    </div>
  `;
}

// ---------- recorder ----------

function Recorder() {
  return html`<div class="two-col">
    <${Panel} title="Bounds" meta="enforced by the recorder (#219)">
      <table class="data-table compact">
        <thead><tr><th scope="col">Limit</th><th scope="col">Setting</th><th scope="col">At the bound</th></tr></thead>
        <tbody>${RECORDER_LIMITS.map((l) => html`<tr><th scope="row">${l.key}</th><td class="mono">${l.value}</td><td>${l.rule}</td></tr>`)}</tbody>
      </table>
    </${Panel}>
    <${Panel} title="Capture history" meta="lost records and skipped triggers stay visible">
      <div class="table-scroll">
        <table class="data-table compact">
          <thead><tr><th scope="col">At</th><th scope="col">Trigger</th><th scope="col">State</th><th scope="col" class="num">Lost</th><th scope="col" class="num">Size</th><th scope="col">Overhead</th></tr></thead>
          <tbody>${RECORDER_HISTORY.map(
            (h) => html`<tr>
              <td class="mono">${h.at}</td>
              <td>${h.trigger}${h.note && html`<span class="row-sub">${h.note}</span>`}</td>
              <td><${Badge} tone=${h.state === "complete" ? "ok" : h.state === "partial" ? "warn" : "neutral"}>${h.state}</${Badge}></td>
              <td class=${`num mono ${h.lost ? "tone-warn-text" : ""}`}>${h.lost}</td>
              <td class="num mono">${h.size}</td>
              <td class="subtle">${h.overhead}</td>
            </tr>`,
          )}</tbody>
        </table>
      </div>
      <p class="note panel-note">Overhead is “unknown” until it is measured with the qualification protocol (#221). There is no “production-safe” badge without a measurement.</p>
    </${Panel}>
  </div>`;
}

// ---------- adapters ----------

const SIGNAL_TONES = { available: "ok", partial: "warn", planned: "info", not_applicable: "neutral" };
const SIGNAL_LABELS = { available: "Available", partial: "Partial", planned: "Planned", not_applicable: "n/a" };

function Adapters() {
  return html`<${Panel} title="Engine capabilities" meta="what each adapter can observe">
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr><th scope="col">Engine</th><th scope="col">Version</th>${SIGNALS.map((s) => html`<th scope="col">${s}</th>`)}<th scope="col">Issues</th></tr></thead>
        <tbody>${ADAPTERS.map(
          (a) => html`<tr>
            <th scope="row">${a.engine}</th>
            <td class="mono subtle">${a.version}</td>
            ${a.signals.map((state) => html`<td><${Badge} tone=${SIGNAL_TONES[state]}>${SIGNAL_LABELS[state]}</${Badge}></td>`)}
            <td>${a.issues.map((n) => html`<a href=${`https://github.com/Silas-Asamoah/stormlog/issues/${n}`} target="_blank" rel="noreferrer">#${n} </a>`)}</td>
          </tr>`,
        )}</tbody>
      </table>
    </div>
    <p class="note panel-note">A partial adapter stays usable for the signals it supports. TensorRT core uses generic inference stages without token metrics. Unavailable panels name the missing signal instead of hiding.</p>
  </${Panel}>`;
}

const SURFACES = {
  configure: { title: "Configure a run", blurb: "Validate inputs, save configurations and see the resolved manifest.", Body: Configure, what: "Studio cannot launch jobs yet." },
  live: { title: "Live run", blurb: "Status, plots and collector health while a job runs.", Body: Live, what: "Live job telemetry streams arrive with the job API." },
  recorder: { title: "Flight recorder", blurb: "Bounded capture: limits, history, loss and overhead.", Body: Recorder, what: "The bounded recorder is tracked in #219." },
  adapters: { title: "Adapter capabilities", blurb: "Version-aware signals per inference engine.", Body: Adapters, what: "Adapter discovery comes with #214–#217 and #222–#224." },
};

export function PreviewView({ route }) {
  const surface = SURFACES[route.sub] || SURFACES.configure;
  const { Body } = surface;
  return html`<div class="page page-preview">
    <header class="page-head">
      <div>
        <h1 tabindex="-1">${surface.title} <${Badge} tone="info">Preview</${Badge}></h1>
        <p class="page-sub">${surface.blurb}</p>
      </div>
    </header>
    <${PreviewBanner} what=${surface.what} />
    <${Body} />
  </div>`;
}
