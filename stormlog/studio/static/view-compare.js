// Case comparison: one row per measured case, each summarized over the
// whole case by the server, independent of the request filters. Failed and
// planned-but-unrun cases stay in the table. Deltas against a chosen
// baseline are labelled arithmetic, never a significance claim.

import { html } from "./vendor/preact-htm.js";
import { indexKey, useArtifact, useResource } from "./hooks.js";
import { buildHash, navigate, withChanges } from "./router.js";
import { fmtCount, fmtMs, fmtPercent, fmtRate, fmtSignedPercent, reasonText } from "./format.js";
import { Badge, EmptyState, ErrorState, Icon, Skeleton } from "./ui.js";

function Quantile({ estimate }) {
  if (!estimate) return html`<span class="value-missing">—</span>`;
  if (estimate.value_ms == null) {
    return html`<span class="value-missing" title=${reasonText(estimate.penalized ? "falls_among_failures" : estimate.reason) || ""}>—</span>`;
  }
  return html`<span class=${estimate.sufficient ? "" : "is-low-n"} title=${estimate.sufficient ? `n=${estimate.n}` : `n=${estimate.n}; needs ${estimate.n_min} for a sufficient estimate`}>
    ${fmtMs(estimate.value_ms)}${!estimate.sufficient && html`<sup aria-label="low sample count">†</sup>`}
  </span>`;
}

function delta(value, base) {
  if (value == null || base == null || base === 0) return null;
  return (value / base - 1) * 100;
}

function Delta({ value, base, worseWhenHigher = true }) {
  const d = delta(value, base);
  if (d == null) return html`<span class="value-missing">—</span>`;
  const worse = worseWhenHigher ? d > 0.05 : d < -0.05;
  const better = worseWhenHigher ? d < -0.05 : d > 0.05;
  return html`<span class=${worse ? "tone-warn-text" : better ? "tone-ok-text" : "subtle"}>${fmtSignedPercent(d)}%</span>`;
}

export function CompareView({ route }) {
  const { query } = route;
  const { path, doc } = useArtifact();
  const gen = indexKey(doc.data);
  const cases = useResource(gen ? `cases:${path}:${gen}` : null, "artifact/cases", { artifact: path }, { scope: path });
  const baselineId = query.get("baseline");

  const head = html`<header class="page-head">
    <div>
      <h1 tabindex="-1">Case comparison</h1>
      <p class="page-sub">Full measured cases, independent of the request filters. Percentiles are the analyzer’s, over successful requests. Failed cases stay visible.</p>
    </div>
  </header>`;

  if (cases.error) {
    const tooMany = cases.error.code === "limit_exceeded";
    return html`<div class="page">${head}
      <${ErrorState}
        error=${cases.error}
        title=${tooMany ? `This artifact has ${fmtCount(cases.error.details.count)} cases, more than ${fmtCount(cases.error.details.limit)}` : "Studio could not compare the cases"}
        onRetry=${tooMany ? null : cases.reload}
      />
      ${tooMany && html`<p class="note">Filter Requests to one case at a time; each case’s summary is still available there.</p>`}
    </div>`;
  }
  if (!cases.data) return html`<div class="page">${head}<${Skeleton} lines=${8} /></div>`;

  const rows = cases.data.cases;
  if (!rows.length) {
    return html`<div class="page">${head}<${EmptyState} title="No measured cases">This artifact has no measured phase to compare.</${EmptyState}></div>`;
  }
  const baseline = rows.find((row) => row.case_id === baselineId) || null;
  const metric = (row, key, q) => row.summary.latency.metrics[key]?.successful?.[q];
  const setBaseline = (id) => navigate("compare", withChanges(query, { baseline: id === baselineId ? null : id }), { replace: true });

  return html`<div class="page page-compare">
    ${head}
    <div class="compare-bar">
      <p>
        <strong>${fmtCount(rows.length)}</strong> cases · scope <span class="mono">${cases.data.comparison_scope}</span>
        ${baseline ? html` · baseline <span class="mono">${baseline.case_id}</span>` : " · pick a baseline to show differences"}
      </p>
    </div>
    <div class="table-scroll" role="region" aria-label="Case comparison" tabindex="0">
      <table class="data-table compare-table">
        <caption class="sr-only">Measured cases with request counts, failure share, latency percentiles in milliseconds, output rate and token coverage${baseline ? `, with differences from ${baseline.case_id}` : ""}.</caption>
        <thead>
          <tr>
            <th scope="col">Baseline</th>
            <th scope="col">Case</th>
            <th scope="col" class="num">Requests</th>
            <th scope="col" class="num">Failed</th>
            <th scope="col" class="num">Failure %</th>
            <th scope="col" class="num">TTFT p50</th>
            <th scope="col" class="num">TTFT p95</th>
            <th scope="col" class="num">E2E p95</th>
            <th scope="col" class="num">E2E p99</th>
            <th scope="col" class="num">Output tok/s</th>
            <th scope="col" class="num">Known counts</th>
            ${baseline && html`<th scope="col" class="num">Δ TTFT p95</th><th scope="col" class="num">Δ E2E p95</th><th scope="col" class="num">Δ tok/s</th>`}
          </tr>
        </thead>
        <tbody>
          ${rows.map((row) => {
            const s = row.summary;
            const isBase = baseline && row.case_id === baseline.case_id;
            const tps = s.throughput?.output_tokens_per_second ?? null;
            const out = s.tokens.output;
            return html`<tr class=${isBase ? "is-selected" : ""} key=${row.case_id}>
              <td>
                <input type="radio" name="baseline" class="radio" checked=${isBase} aria-label=${`Use ${row.case_id} as the baseline`} onClick=${() => setBaseline(row.case_id)} />
              </td>
              <th scope="row">
                <a class="path-link mono" href=${buildHash("requests", { artifact: path, case: row.case_id })}>${row.case_id}</a>
                <span class="row-sub">${row.observed ? (s.counts.successful === 0 && s.counts.offered > 0 ? "all failed" : "measured") : "planned, not run"}</span>
              </th>
              <td class="num mono">${fmtCount(s.counts.offered)}</td>
              <td class=${`num mono ${s.counts.failed > 0 ? "tone-bad-text" : ""}`}>${fmtCount(s.counts.failed)}</td>
              <td class="num mono">${fmtPercent(s.failure.share) ?? html`<span class="value-missing">—</span>`}</td>
              <td class="num mono"><${Quantile} estimate=${metric(row, "client.ttft", "p50")} /></td>
              <td class="num mono"><${Quantile} estimate=${metric(row, "client.ttft", "p95")} /></td>
              <td class="num mono"><${Quantile} estimate=${metric(row, "client.e2e", "p95")} /></td>
              <td class="num mono"><${Quantile} estimate=${metric(row, "client.e2e", "p99")} /></td>
              <td class="num mono" title=${s.throughput ? "" : reasonText(s.selection.rate.reason) || ""}>${fmtRate(tps) ?? html`<span class="value-missing">—</span>`}</td>
              <td class=${`num mono ${out.partial ? "tone-warn-text" : ""}`}>${out.eligible ? `${fmtCount(out.known)} / ${fmtCount(out.eligible)}` : "—"}</td>
              ${baseline &&
              html`<td class="num mono"><${Delta} value=${metric(row, "client.ttft", "p95")?.value_ms} base=${metric(baseline, "client.ttft", "p95")?.value_ms} /></td>
                <td class="num mono"><${Delta} value=${metric(row, "client.e2e", "p95")?.value_ms} base=${metric(baseline, "client.e2e", "p95")?.value_ms} /></td>
                <td class="num mono"><${Delta} value=${tps} base=${baseline.summary.throughput?.output_tokens_per_second} worseWhenHigher=${false} /></td>`}
            </tr>`;
          })}
        </tbody>
      </table>
    </div>
    <div class="footnotes">
      <p>Latency in milliseconds. <sup>†</sup> marks an estimate below the sample count its order-statistic interval needs. — means unavailable: hover a cell for the reason. Failure % counts every offered request.</p>
      ${baseline && html`<p>Δ = (case ÷ baseline − 1) × 100, plain arithmetic on two point estimates. It is not a significance test and does not establish a cause.</p>`}
      <h2 class="footnote-title"><${Icon} name="info" /> Before making a performance claim</h2>
      <p>Cases in one artifact share a session, not a controlled experiment. Repeats, matched manifests, uncertainty intervals and overhead budgets belong to scientific baseline comparison (<a href="https://github.com/Silas-Asamoah/stormlog/issues/213" target="_blank" rel="noreferrer">#213</a>). Use <code>stormlog infer compare</code> for that.</p>
      <p><${Badge} tone="neutral">All-failed cases</${Badge}> keep their row with no successful latency or token rate.</p>
    </div>
  </div>`;
}
