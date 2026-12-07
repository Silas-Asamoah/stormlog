// Workspace: the files Studio found under its root. Opening an inference
// artifact goes to Requests; other kinds are listed for context.

import { html, useEffect, useState } from "./vendor/preact-htm.js";
import { api } from "./api.js";
import { useDebounced, useResource } from "./hooks.js";
import { buildHash, buildQuery, navigate, withChanges } from "./router.js";
import { fmtBytes, fmtCount, fmtMtime } from "./format.js";
import { Badge, Banner, Button, EmptyState, ErrorState, Field, Icon, Select, Skeleton } from "./ui.js";

const KINDS = [
  { value: "", label: "All kinds" },
  { value: "inference_artifact", label: "Inference artifacts" },
  { value: "audio_artifact", label: "Audio artifacts" },
  { value: "report", label: "Reports" },
  { value: "run_envelope", label: "Run envelopes" },
];

const KIND_LABELS = {
  inference_artifact: "Inference",
  audio_artifact: "Audio",
  report: "Report",
  run_envelope: "Run envelope",
};

function ScanState({ workspace, onScan, scanning }) {
  const scan = workspace?.scan;
  const counts = Object.entries(workspace?.counts || {}).filter(([kind, n]) => kind !== "total" && n > 0);
  return html`<div class="scan-state">
    <p>
      ${scan?.running ? "Scanning the root…" : scan?.finished_at_utc ? `Last scan ${new Date(scan.finished_at_utc).toLocaleString()} · ${fmtCount(scan.files_read)} files read` : "Not scanned yet"}
      ${counts.map(([kind, n]) => html`<span class="sep" aria-hidden="true">·</span>${fmtCount(n)} ${(KIND_LABELS[kind] || kind).toLowerCase()}`)}
    </p>
    <${Button} icon="refresh" onClick=${onScan} disabled=${scanning || scan?.running}>${scan?.running ? "Scanning" : "Rescan"}</${Button}>
  </div>`;
}

export function WorkspaceView({ route }) {
  const { query } = route;
  const kind = query.get("kind") || "";
  const [text, setText] = useState(query.get("q") || "");
  const q = useDebounced(text, 250);
  const [pages, setPages] = useState([]);
  const [cursor, setCursor] = useState(null);
  const [scanning, setScanning] = useState(false);
  const [scanError, setScanError] = useState(null);
  const [scanTick, setScanTick] = useState(0);

  const server = useResource("server", "server", {});
  const workspace = useResource(`workspace:${scanTick}`, "workspace", {}, {
    pollMs: (doc) => (doc?.scan?.running ? 1000 : null),
  });
  const params = { kind: kind || null, q: q || null, limit: 100, cursor };
  const scanVersion = `${workspace.data?.scan?.scans ?? ""}:${workspace.data?.scan?.finished_at_utc ?? ""}`;
  const items = useResource(`items:${buildQuery(params)}:${scanVersion}`, "workspace/items", params);

  useEffect(() => {
    setPages([]);
    setCursor(null);
  }, [kind, q, scanVersion]);
  useEffect(() => {
    if (items.data) setPages((previous) => (cursor ? [...previous, ...items.data.items] : items.data.items));
  }, [items.data]);
  useEffect(() => {
    if ((query.get("q") || "") !== q) navigate("workspace", withChanges(query, { q: q || null }), { replace: true });
  }, [q]);

  const rescan = async () => {
    setScanning(true);
    setScanError(null);
    try {
      await api("workspace/scan", {}, { body: {} });
      setScanTick((n) => n + 1);
    } catch (error) {
      setScanError(error);
    } finally {
      setScanning(false);
    }
  };

  const list = pages;
  return html`<div class="page page-workspace">
    <header class="page-head">
      <div>
        <h1 tabindex="-1">Workspace</h1>
        <p class="page-sub mono">${server.data?.root || " "}</p>
      </div>
      <${ScanState} workspace=${workspace.data} onScan=${rescan} scanning=${scanning} />
    </header>
    ${scanError && html`<${Banner} tone=${scanError.code === "busy" ? "warn" : "bad"}>${scanError.code === "busy" ? "A scan is already running." : scanError.message}</${Banner}>`}
    <div class="toolbar toolbar-compact" role="search" aria-label="Filter workspace files">
      <${Field} label="Find by path" class="field-search">
        <span class="input-icon"><${Icon} name="search" />
          <input type="search" value=${text} maxlength="256" placeholder="runs/042, latency…" autocomplete="off" spellcheck="false" onInput=${(e) => setText(e.currentTarget.value)} />
        </span>
      </${Field}>
      <${Field} label="Kind">
        <${Select} value=${kind} options=${KINDS} onChange=${(value) => navigate("workspace", withChanges(query, { kind: value || null }), { replace: true })} />
      </${Field}>
    </div>
    ${items.error
      ? html`<${ErrorState} error=${items.error} onRetry=${items.reload} />`
      : html`<div class="table-scroll workspace-table" role="region" aria-label="Workspace files" tabindex="0">
          <table class="data-table">
            <thead>
              <tr>
                <th scope="col">Path</th>
                <th scope="col">Kind</th>
                <th scope="col">Session</th>
                <th scope="col" class="num">Size</th>
                <th scope="col">Modified</th>
              </tr>
            </thead>
            <tbody>
              ${!items.data && !list.length && Array.from({ length: 6 }, () => html`<tr class="skeleton-row"><td colspan="5"><${Skeleton} lines=${1} /></td></tr>`)}
              ${list.map((item) => {
                const openable = item.kind === "inference_artifact";
                return html`<tr key=${item.path}>
                  <td>
                    ${openable
                      ? html`<a class="path-link mono" href=${buildHash("requests", { artifact: item.path })}>${item.path}</a>`
                      : html`<span class="mono subtle">${item.path}</span>`}
                  </td>
                  <td><${Badge} tone=${openable ? "accent" : "neutral"}>${KIND_LABELS[item.kind] || item.kind}</${Badge}>${item.report_kind ? html` <span class="subtle">${item.report_kind}</span>` : null}</td>
                  <td>${item.status ? html`<span class=${`session-state is-${item.status}`}>${item.status}</span>` : html`<span class="subtle">—</span>`}${item.verdict ? html` <${Badge}>${item.verdict}</${Badge}>` : null}</td>
                  <td class="num mono">${fmtBytes(item.size) ?? "—"}</td>
                  <td class="mono subtle">${fmtMtime(item.mtime_ns) ?? "—"}</td>
                </tr>`;
              })}
            </tbody>
          </table>
          ${items.data && !list.length &&
          html`<${EmptyState} title=${q || kind ? "Nothing matches" : "No artifacts under this root"} icon="file">
            ${q || kind
              ? "Clear the search or pick another kind."
              : html`Record a run with <code>stormlog infer profile --output runs/run.jsonl</code>, then rescan.`}
          </${EmptyState}>`}
        </div>
        <footer class="pager">
          <span class="subtle">${items.data ? `${fmtCount(list.length)} of ${fmtCount(items.data.total)}` : ""}</span>
          ${items.data?.next_cursor && html`<${Button} variant="ghost" onClick=${() => setCursor(items.data.next_cursor)}>Load more</${Button}>`}
        </footer>`}
  </div>`;
}
