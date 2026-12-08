// Previews of the Operate surfaces (#227 slices 2 and 3). Studio's API has
// no job, live-stream, recorder or adapter routes yet (/capabilities says
// jobs are unavailable), so these screens show their layout on labelled
// synthetic data. The Configure form is real: it validates, saves locally
// and builds the equivalent `stormlog infer profile` command to run today.

import { html, useId, useMemo, useState } from "./vendor/preact-htm.js";
import { useResource } from "./hooks.js";
import { reasonText } from "./format.js";
import { Badge, Banner, Button, CopyButton, Field, Icon, Segmented, Select } from "./ui.js";
import { LatencyScatter, SampleBand } from "./charts.js";
import {
  ADAPTERS,
  ARRIVALS,
  CLIENT_MONITOR,
  COLLECTORS,
  DEFAULT_CONFIG,
  ENGINES,
  LIVE_STATUS,
  RECORDER_HISTORY,
  RECORDER_LIMITS,
  SIGNALS,
  liveSeries,
  rssBuckets,
} from "./preview-data.js";

const SAVED_KEY = "stormlog.studio.saved_configs";

function PreviewBanner({ what }) {
  const caps = useResource("capabilities", "capabilities", {});
  const jobs = caps.data?.jobs;
  return html`<${Banner} tone="info" icon="info" title="Preview · synthetic data">
    ${what} No Studio route serves this yet${jobs ? html` (jobs: <code>${jobs.state}</code>, ${reasonText(jobs.reason)?.toLowerCase()})` : ""}. Nothing on this screen was measured.
  </${Banner}>`;
}

// ---------- shared pieces ----------

// A section with an icon tile, a title and a one-line purpose.
function Card({ icon, tone = "accent", title, subtitle = null, badge = null, actions = null, children, class: extra = "" }) {
  const id = `card-${useId()}`;
  return html`<section class=${`card ${extra}`} aria-labelledby=${id}>
    <header class="card-head">
      <span class=${`card-icon card-icon-${tone}`} aria-hidden="true"><${Icon} name=${icon} /></span>
      <div class="card-title">
        <h2 id=${id}>${title}${badge && html`<span class="card-badge">${badge}</span>`}</h2>
        ${subtitle && html`<p>${subtitle}</p>`}
      </div>
      ${actions && html`<div class="card-actions">${actions}</div>`}
    </header>
    <div class="card-body">${children}</div>
  </section>`;
}

function QuickGuide({ steps }) {
  return html`<ol class="quick-guide">${steps.map((step, i) => html`<li><span class="step-n" aria-hidden="true">${i + 1}</span><span>${step}</span></li>`)}</ol>`;
}

// One value as a labelled bar. The text carries the value; the bar repeats it.
function Meter({ label, icon, value, share, tone = "ok" }) {
  return html`<div class="meter">
    <div class="meter-top"><span><${Icon} name=${icon} /> ${label}</span><strong class="mono">${value}</strong></div>
    <div class="meter-bar" aria-hidden="true"><span class=${`tone-${tone}`} style=${{ width: `${Math.min(Math.max(share, 0), 1) * 100}%` }}></span></div>
  </div>`;
}

// What an unconfigured collector would draw, and how to turn it on.
function NotConfigured({ title, children }) {
  return html`<div class="not-configured">
    <div class="ghost-chart" aria-hidden="true"></div>
    <div class="not-configured-text"><${Icon} name="live" /><strong>${title}</strong><p>${children}</p></div>
  </div>`;
}

const plainList = (value) => compact(value).split(",").filter(Boolean);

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
  if (config.arrival === "burst") {
    if (!/^\s*\d+\s*$/.test(config.burstSize || "") || Number(config.burstSize) < 1) errors.burstSize = "Positive whole number of requests per burst.";
    if (!(Number(config.burstInterval) > 0)) errors.burstInterval = "Positive number of seconds between bursts.";
  } else if (config.arrival !== "closed" && !DECIMALS.test(config.rate)) {
    errors.rate = "Requests per second, comma-separated.";
  }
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
const shellQuote = (value) => (/^[\w./:@%+=,-]+$/.test(value) ? value : `'${String(value).replace(/'/g, "'\\''")}'`);

export function profileCommand(config) {
  const parts = ["stormlog infer profile", `--base-url ${shellQuote(config.baseUrl)}`, `--engine ${config.engine}`, `--model ${shellQuote(config.model || "MODEL")}`];
  parts.push(`--arrival ${config.arrival}`);
  if (config.arrival === "closed") parts.push(`--concurrency ${compact(config.concurrency)}`);
  else if (config.arrival === "burst") parts.push(`--burst-size ${compact(config.burstSize || "1")}`, `--burst-interval ${compact(config.burstInterval || "1")}`);
  else if (config.rate) parts.push(`--rate ${compact(config.rate)}`);
  parts.push(`--input-tokens ${compact(config.inputTokens)}`, `--output-tokens ${compact(config.outputTokens)}`);
  parts.push(`--requests ${config.requests}`, `--warmup-requests ${config.warmup}`);
  parts.push(`--tokenizer ${config.tokenizer}`, `--system-sampler ${config.sampler}`, `--cache-state ${config.cacheState}`);
  if (!config.stream) parts.push("--no-stream");
  if (config.sloTtft) parts.push(`--slo ttft:${config.sloTtft}`);
  if (config.sloE2e) parts.push(`--slo e2e:${config.sloE2e}`);
  parts.push(`--output ${shellQuote(config.output)}`);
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
    arrival:
      config.arrival === "closed"
        ? { mode: "closed", concurrency: compact(config.concurrency).split(",").map(Number) }
        : config.arrival === "burst"
          ? { mode: "burst", burst_size: Number(config.burstSize), burst_interval_seconds: Number(config.burstInterval) }
          : { mode: config.arrival, rate_per_second: compact(config.rate).split(",").filter(Boolean).map(Number) },
    cases: { input_tokens: compact(config.inputTokens).split(",").map(Number), output_tokens: compact(config.outputTokens).split(",").map(Number) },
    requests_per_case: Number(config.requests),
    warmup_requests: Number(config.warmup),
    cache_state: config.cacheState,
    stream: config.stream,
    slo: [config.sloTtft && { metric: "ttft", boundary: "client", max_ms: Number(config.sloTtft) }, config.sloE2e && { metric: "e2e", boundary: "client", max_ms: Number(config.sloE2e) }].filter(Boolean),
    resolved_at_start: ["engine version", "model revision", "tokenizer version", "GPU identity"],
  };

  const arrivalCount = config.arrival === "closed" ? plainList(config.concurrency).length : config.arrival === "burst" ? 1 : plainList(config.rate).length;
  const caseCount = arrivalCount * plainList(config.inputTokens).length * plainList(config.outputTokens).length;
  const perCase = (Number(config.requests) || 0) + (Number(config.warmup) || 0);
  const reset = () => {
    setConfig(DEFAULT_CONFIG);
    setTouched(false);
  };

  return html`<div class="configure">
    <${Card} icon="configure" title="Endpoint" subtitle="The engine, address and model under test" badge="OpenAI-compatible">
      <div class="form-row">
        <${Field} label="Engine"><${Select} value=${config.engine} options=${ENGINES} onChange=${set("engine")} /></${Field}>
        <${Field} label="Base URL" error=${err("baseUrl")} hint="OpenAI-compatible /v1 base">${input("baseUrl", { type: "url", inputmode: "url" })}</${Field}>
        <${Field} label="Model" error=${err("model")}>${input("model", { placeholder: "meta-llama/Llama-3.1-8B-Instruct" })}</${Field}>
        <${Field} label="Tokenizer"><${Select} value=${config.tokenizer} onChange=${set("tokenizer")} options=${["auto", "none", "tiktoken", "transformers"].map((v) => ({ value: v, label: v }))} /></${Field}>
      </div>
      <p class="note"><${Icon} name="lock" /> No API key field: engine credentials stay with the service, out of the browser, URLs, logs and exports.</p>
    </${Card}>

    <form class="card-row card-row-3" onSubmit=${(e) => e.preventDefault()} novalidate>
      <${Card} icon="requests" tone="info" title="Workload" subtitle="Arrival pattern and request shapes">
        <div class="form-grid">
          <${Field} label="Arrival"><${Select} value=${config.arrival} options=${ARRIVALS} onChange=${set("arrival")} /></${Field}>
          ${config.arrival === "closed"
            ? html`<${Field} label="Concurrency" error=${err("concurrency")} hint="One case per level">${input("concurrency", { inputmode: "numeric" })}</${Field}>`
            : config.arrival === "burst"
              ? html`<${Field} label="Burst size" error=${err("burstSize")}>${input("burstSize", { inputmode: "numeric", placeholder: "4" })}</${Field}>
                <${Field} label="Burst interval, s" error=${err("burstInterval")}>${input("burstInterval", { inputmode: "decimal", placeholder: "2" })}</${Field}>`
              : html`<${Field} label="Rate, req/s" error=${err("rate")}>${input("rate", { inputmode: "decimal", placeholder: "2,4,8" })}</${Field}>`}
          <${Field} label="Input tokens" error=${err("inputTokens")}>${input("inputTokens", { inputmode: "numeric" })}</${Field}>
          <${Field} label="Output tokens" error=${err("outputTokens")}>${input("outputTokens", { inputmode: "numeric" })}</${Field}>
          <${Field} label="Responses" class="span-2"><${Segmented} label="Responses" value=${config.stream ? "stream" : "full"} onChange=${(v) => set("stream")(v === "stream")} options=${[{ value: "stream", label: "Streaming" }, { value: "full", label: "Non-streaming" }]} /></${Field}>
        </div>
        <details class="advanced">
          <summary><${Icon} name="chevronDown" /> Advanced</summary>
          <div class="form-grid">
            <${Field} label="Warmup requests per case" error=${err("warmup")}>${input("warmup", { inputmode: "numeric" })}</${Field}>
            <${Field} label="Cache state"><${Select} value=${config.cacheState} onChange=${set("cacheState")} options=${[{ value: "unspecified", label: "Unspecified" }, { value: "cold", label: "Cold (recorded, not verified)" }]} /></${Field}>
          </div>
        </details>
      </${Card}>

      <${Card} icon="sources" tone="warn" title="Parameters" subtitle="Sample size, evidence and objectives">
        <div class="slider-field">
          <div class="slider-top">
            <label for="requests-number">Measured requests per case</label>
            ${input("requests", { id: "requests-number", type: "number", min: "1", inputmode: "numeric", class: "slider-number" })}
          </div>
          <input type="range" min="10" max="1000" step="10" aria-label="Measured requests per case" value=${Math.min(Math.max(Number(config.requests) || 10, 10), 1000)} onInput=${(e) => set("requests")(e.currentTarget.value)} />
          ${err("requests") ? html`<span class="field-error" role="alert">${err("requests")}</span>` : html`<span class="field-hint">Sent after warmup. More requests tighten the p95 and p99 estimates.</span>`}
        </div>
        <div class="form-grid">
          <${Field} label="SLO · client TTFT, ms" error=${err("sloTtft")}>${input("sloTtft", { inputmode: "decimal", placeholder: "500" })}</${Field}>
          <${Field} label="SLO · client E2E, ms" error=${err("sloE2e")}>${input("sloE2e", { inputmode: "decimal", placeholder: "2000" })}</${Field}>
          <${Field} label="System sampler" hint="psutil observes this client, not the server"><${Select} value=${config.sampler} onChange=${set("sampler")} options=${["auto", "none", "psutil", "nvidia-smi"].map((v) => ({ value: v, label: v }))} /></${Field}>
          <${Field} label="Output artifact" error=${err("output")}>${input("output")}</${Field}>
        </div>
      </${Card}>

      <${Card} icon="play" title="Run" subtitle="Start, save or reproduce this run">
        <dl class="run-plan">
          <div><dt>Cases</dt><dd class="mono">${caseCount || "—"}</dd></div>
          <div><dt>Requests per case</dt><dd class="mono">${perCase || "—"}</dd></div>
          <div><dt>Total requests</dt><dd class="mono">${caseCount && perCase ? (caseCount * perCase).toLocaleString() : "—"}</dd></div>
        </dl>
        <${Button} variant="primary" icon="play" class="btn-block" disabled>Start run</${Button}>
        <p class="note">${valid ? "Ready to start, but Studio cannot launch jobs yet. Run the command below, then open its artifact here." : Object.values(errors)[0]}</p>
        <p class="field-label">Run configuration</p>
        <div class="button-row">
          <${CopyButton} text=${profileCommand(config).replace(/ \\\n {2}/g, " ")} label="Copy command" />
          <${Button} icon="check" onClick=${save}>Save</${Button}>
          <${Button} icon="refresh" onClick=${reset}>Reset</${Button}>
        </div>
        <${Field} label="Name this configuration">${input("name", { placeholder: "Optional" })}</${Field}>
      </${Card}>
    </form>

    <div class="card-row card-row-2">
      <div class="card-stack">
        <${Card} icon="file" tone="neutral" title="Run it today" subtitle="The equivalent stormlog infer profile command">
          <pre class="command"><code>${profileCommand(config)}</code></pre>
        </${Card}>
        <${Card} icon="sources" tone="neutral" title="Resolved manifest" subtitle="Saved with the run; versions resolve at start">
          <pre class="raw-text" tabindex="0">${JSON.stringify(manifest, null, 2)}</pre>
        </${Card}>
      </div>
      <div class="card-stack">
        <${Card} icon="guide" tone="info" title="Quick guide">
          <${QuickGuide} steps=${[
            "Point Studio at an OpenAI-compatible endpoint and name the model",
            "Choose the arrival pattern and the input and output token cases",
            "Set the sample size and any client SLOs you report against",
            "Copy the command and run it where the profiler should live",
            "Open the artifact in Requests to investigate and compare",
          ]} />
        </${Card}>
        <${Card} icon="check" tone="neutral" title="Saved configurations" badge=${String(saved.length)}>
          ${saved.length
            ? html`<ul class="saved-list">${saved.map(
                (c) => html`<li>
                  <span class="mono">${c.name}</span>
                  <span class="row-actions">
                    <${Button} variant="ghost" onClick=${() => setConfig({ ...DEFAULT_CONFIG, ...c })}>Load</${Button}>
                    <${Button} variant="ghost" icon="close" aria-label=${`Delete ${c.name}`} onClick=${() => remove(c.name)} />
                  </span>
                </li>`,
              )}</ul>`
            : html`<p class="note">Saved in this browser only. Nothing is sent to Studio.</p>`}
        </${Card}>
      </div>
    </div>
  </div>`;
}

// ---------- live run ----------

function duration(seconds) {
  const m = Math.floor(seconds / 60);
  return m ? `${m}m ${String(Math.round(seconds % 60)).padStart(2, "0")}s` : `${Math.round(seconds)}s`;
}

function Live() {
  const points = useMemo(liveSeries, []);
  const rss = useMemo(rssBuckets, []);
  const [paused, setPaused] = useState(false);
  const s = LIVE_STATUS;
  const share = s.completed / s.planned;
  const rate = s.completed / s.elapsedS;
  return html`
    <${Card}
      icon="live"
      class="progress-card"
      title="Run progress"
      subtitle=${`Measuring ${s.caseId}, case ${s.caseIndex} of ${s.cases}`}
      actions=${html`
        <${Button} variant="ghost" icon=${paused ? "play" : "pause"} onClick=${() => setPaused(!paused)}>${paused ? "Resume view" : "Pause view"}</${Button}>
        <${Button} class="btn-danger" icon="stop" disabled>Stop and save</${Button}>`}
    >
      <div class="progress-split">
        <div class="progress-main">
          <div class="pill-row">
            <span class="pill pill-live"><span class="pulse" aria-hidden="true"></span>${paused ? "View paused" : "Running"}</span>
            <span class="subtle">${s.phase} phase</span>
            <span class="pill">${Math.round(share * 100)}% complete</span>
          </div>
          <div class="progress-line"><span>Requests ${s.completed} / ${s.planned}</span><span class="mono">${Math.round(share * 100)}%</span></div>
          <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax=${s.planned} aria-valuenow=${s.completed} aria-label="Completed requests">
            <span style=${{ width: `${share * 100}%` }}></span>
          </div>
          <dl class="run-stats">
            <div><dt>Sent</dt><dd class="mono">${s.sent}</dd></div>
            <div><dt>In flight</dt><dd class="mono">${s.inFlight}</dd></div>
            <div><dt>Failed</dt><dd class="mono tone-bad-text">${s.failed}</dd></div>
            <div><dt>Model</dt><dd class="mono ellipsis" title=${s.model}>${s.model}</dd></div>
            <div><dt>Engine</dt><dd>${s.engine}</dd></div>
          </dl>
          <p class="run-foot mono">
            <span>Elapsed ${duration(s.elapsedS)}</span>
            <span>Planned ${duration(s.plannedS)}</span>
            <span>${rate.toFixed(1)} req/s completed</span>
            <span>${s.outputTokens.toLocaleString()} output tokens</span>
          </p>
        </div>
        <div class="monitor">
          <div class="monitor-head"><span>Client host monitor</span><span class="subtle">${paused ? "paused" : "live"}</span></div>
          <div class="meters">${CLIENT_MONITOR.map((m) => html`<${Meter} ...${m} />`)}</div>
          <p class="note">This machine only. It does not show which device served the endpoint.</p>
        </div>
      </div>
    </${Card}>
    <p class="note">Pausing the view freezes this page only; the run keeps going on the server. Closing the tab never stops a job.</p>
    <div class="chart-grid">
      <${Card} icon="requests" title="Latency over time" subtitle="E2E per request, client side">
        <${LatencyScatter} points=${points} yLabel="E2E" xMaxMs=${90000} description="Synthetic latency preview" />
      </${Card}>
      <${Card} icon="recorder" tone="info" title="Client process RSS" subtitle="psutil, min and max per bucket with the last value">
        <${SampleBand} field="process_rss_bytes" data=${rss} />
      </${Card}>
      <${Card} icon="refresh" tone="warn" title="Collector health" subtitle="Loss and freshness per source">
        <ul class="collectors">${COLLECTORS.map(
          (c) => html`<li>
            <span class=${`status tone-${c.state === "healthy" ? "ok" : c.state === "stale" ? "warn" : "neutral"}`}><span class="dot" aria-hidden="true"></span>${c.state}</span>
            <span><strong>${c.name}</strong><span class="row-sub">${c.detail}</span></span>
            <span class="mono subtle">${c.freshness || "—"}</span>
          </li>`,
        )}</ul>
      </${Card}>
      <${Card} icon="cpu" tone="neutral" title="Server queue, prefill and decode" subtitle="vLLM spans">
        <${NotConfigured} title="Collector not configured">
          Start vLLM with OTLP tracing and pass <code>--vllm-spans-listen</code> to track queue, prefill and decode for each request.
        </${NotConfigured}>
      </${Card}>
    </div>
  `;
}

// ---------- recorder ----------

function Recorder() {
  return html`<div class="card-row card-row-2">
    <div class="card-stack">
      <${Card} icon="recorder" title="Bounds" subtitle="Every capture stays inside these limits (#219)">
        <table class="data-table compact">
          <thead><tr><th scope="col">Limit</th><th scope="col">Setting</th><th scope="col">At the bound</th></tr></thead>
          <tbody>${RECORDER_LIMITS.map((l) => html`<tr><th scope="row">${l.key}</th><td class="mono">${l.value}</td><td>${l.rule}</td></tr>`)}</tbody>
        </table>
      </${Card}>
      <${Card} icon="guide" tone="info" title="Quick guide">
        <${QuickGuide} steps=${[
          "Set the history window the ring buffer keeps",
          "Bound each capture's duration and the storage budget",
          "Add cooldown and concurrency so triggers cannot pile up",
          "Read lost records and skipped triggers in the history",
          "Trust overhead only once it is measured (#221)",
        ]} />
      </${Card}>
    </div>
    <${Card} icon="live" tone="warn" title="Capture history" subtitle="Lost records and skipped triggers stay visible">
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
      <p class="note">Overhead is “unknown” until it is measured with the qualification protocol (#221). There is no “production-safe” badge without a measurement.</p>
    </${Card}>
  </div>`;
}

// ---------- adapters ----------

const SIGNAL_TONES = { available: "ok", partial: "warn", planned: "info", not_applicable: "neutral" };
const SIGNAL_LABELS = { available: "Available", partial: "Partial", planned: "Planned", not_applicable: "n/a" };

function Adapters() {
  return html`<${Card} icon="adapters" title="Engine capabilities" subtitle="What each adapter can observe, by version">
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
    <p class="note">A partial adapter stays usable for the signals it supports. TensorRT core uses generic inference stages without token metrics. Unavailable panels name the missing signal instead of hiding.</p>
  </${Card}>`;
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
