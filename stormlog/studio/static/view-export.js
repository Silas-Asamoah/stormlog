// Export review: what the download will contain, before it starts. The
// export copies the selected request lines byte for byte; it is not a
// redaction, so the fields that may be sensitive are listed and the user
// confirms they reviewed them.

import { html, useEffect, useState } from "./vendor/preact-htm.js";
import { download } from "./api.js";
import { indexKey, useArtifact, useResource } from "./hooks.js";
import { buildHash, buildQuery } from "./router.js";
import { filterParams } from "./filters.js";
import { fmtBytes, fmtCount, shortHash } from "./format.js";
import { Badge, Banner, Button, EmptyState, ErrorState, KeyValue, Panel, Skeleton } from "./ui.js";

export function ExportView({ route }) {
  const { query } = route;
  const { path, doc } = useArtifact();
  const gen = indexKey(doc.data);
  const indexFailed = doc.data?.artifact?.status === "failed" || Boolean(doc.error);
  const filters = filterParams(query);
  const params = { artifact: path, ...filters };
  const exportKey = `${gen || ""}:${buildQuery(params)}`;
  const preview = useResource(gen ? `export:${exportKey}` : null, "artifact/export/preview", params, { scope: path });
  const [reviewed, setReviewed] = useState(false);
  const [state, setState] = useState({ busy: false, error: null, done: false });

  useEffect(() => {
    setReviewed(false);
    setState({ busy: false, error: null, done: false });
  }, [exportKey]);

  const start = async () => {
    setState({ busy: true, error: null, done: false });
    try {
      await download("artifact/export", params);
      setState({ busy: false, error: null, done: true });
    } catch (error) {
      setState({ busy: false, error, done: false });
    }
  };

  const back = buildHash("requests", query);
  const p = preview.data;
  return html`<div class="page page-export">
    <header class="page-head">
      <div>
        <h1 tabindex="-1">Export review</h1>
        <p class="page-sub">The selection’s original request lines, in file order, exactly as written. Change the selection in <a href=${back}>Requests</a>.</p>
      </div>
    </header>
    ${indexFailed
      ? html`<${EmptyState} icon="alert" title="Nothing to export from this artifact">
          The banner above says why Studio cannot index it. <a href=${`#/sources?artifact=${encodeURIComponent(path)}`}>Sources</a> still lists what it holds.
        </${EmptyState}>`
      : preview.error
      ? html`<${ErrorState} error=${preview.error} onRetry=${preview.reload} />`
      : !p
        ? html`<${Skeleton} lines=${10} />`
        : html`
          <div class="export-grid">
            <${Panel} title="What will be downloaded">
              <div class="panel-body">
                <div class="export-figures">
                  <div><span class="export-figure">${fmtCount(p.count)}</span><span class="subtle">request lines</span></div>
                  <div><span class="export-figure">${fmtBytes(p.bytes)}</span><span class="subtle">${p.content.event_types.join(", ")} · ${p.content.order} order</span></div>
                </div>
                <${KeyValue}
                  rows=${[
                    ["File", html`<span class="mono">${p.download.filename}</span>`],
                    ["Selection", html`<span class="mono wrap">${p.selection.params || "every measured request"}</span>`],
                    ["Fingerprint", html`<span class="mono" title=${p.selection.fingerprint}>${shortHash(p.selection.fingerprint, 16)}</span>`],
                    ["Source", html`<span class="mono wrap">${p.source.path}</span>`],
                    ["Source SHA-256", p.source.sha256 ? html`<span class="mono" title=${p.source.sha256}>${shortHash(p.source.sha256, 16)}</span>` : html`<span class="tone-warn-text">not final: the file is not fully read</span>`],
                    ["Source records", `${fmtCount(p.source.client_requests)} requests of ${fmtCount(p.source.records)} records`],
                    ["Stormlog", html`<span class="mono">${p.stormlog_version}</span>`],
                    ["Profile", html`<span class="mono">${p.profile}</span>`],
                  ]}
                />
              </div>
            </${Panel}>
            <${Panel} title="Fields to review" meta="exported as written">
              <div class="table-scroll">
                <table class="data-table compact">
                  <thead><tr><th scope="col">Field</th><th scope="col" class="num">Lines</th><th scope="col" class="num">Distinct</th><th scope="col">Why it matters</th></tr></thead>
                  <tbody>${p.sensitive_fields.map(
                    (f) => html`<tr>
                      <td class="mono">${f.field}</td>
                      <td class=${`num mono ${f.count > 0 ? "tone-warn-text" : ""}`}>${f.reason === "not_resident" ? "unknown" : fmtCount(f.count)}</td>
                      <td class="num mono">${f.reason === "not_resident" ? "—" : fmtCount(f.distinct)}</td>
                      <td>${f.description}${f.reason === "not_resident" && html`<span class="row-sub">Not counted: these values were over the index's memory budget.</span>`}</td>
                    </tr>`,
                  )}</tbody>
                </table>
              </div>
            </${Panel}>
          </div>
          <div class="limitations">
            ${p.limitations.map(
              (l) => html`<${Banner} tone=${l.code === "not_a_redaction" ? "warn" : "info"} title=${l.code.replace(/_/g, " ")}>${l.message}</${Banner}>`,
            )}
          </div>
          <div class="export-confirm">
            <label class="checkbox">
              <input type="checkbox" checked=${reviewed} onChange=${(e) => setReviewed(e.currentTarget.checked)} />
              <span>I reviewed the fields above and can share these ${fmtCount(p.count)} lines as they are.</span>
            </label>
            <div class="export-actions">
              <a class="btn btn-ghost" href=${back}><span>Back to requests</span></a>
              <${Button} variant="primary" icon="export" disabled=${!reviewed || state.busy || p.count === 0} onClick=${start}>
                ${state.busy ? "Starting download…" : `Download ${fmtCount(p.count)} lines`}
              </${Button}>
            </div>
            ${p.count === 0 && html`<p class="note">The selection is empty, so there is nothing to export.</p>`}
            ${state.error && html`<p class="field-error" role="alert">${state.error.message}</p>`}
            ${state.done &&
            html`<p class="note tone-ok-text" role="status">Download started. If the file changes while it streams, the download fails rather than saving a mixed file. <${Badge} tone="neutral">single-use link, 30 s</${Badge}></p>`}
          </div>
        `}
  </div>`;
}
