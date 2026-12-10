// SVG charts. They draw what the server sent (points, bins, gaps, sample
// buckets) and compute only pixel positions. Each chart has a keyboard and
// screen-reader alternative: the request table, real bin buttons, or a
// visually hidden data table.

import { html, useMemo } from "./vendor/preact-htm.js";
import { useWidth } from "./hooks.js";
import { fmtBytes, fmtCount, fmtMs, fmtNumber, fmtSeconds, statusLabel } from "./format.js";

// Round tick values covering [0, max]: steps of 1, 2 or 5 times a power of 10.
export function niceTicks(max, count = 4) {
  if (!(max > 0) || !Number.isFinite(max)) return [0];
  const raw = max / count;
  if (!(raw > 0) || !Number.isFinite(raw)) return [0, max];
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw) || raw;
  if (!(step > 0) || !Number.isFinite(step)) return [0, max];
  const ticks = [];
  const cap = Math.max(count * 4, 32);
  for (let value = 0; value <= max + step * 1e-9 && ticks.length < cap; value += step) {
    ticks.push(Number(value.toPrecision(12)));
  }
  if (ticks[ticks.length - 1] < max) ticks.push(Number((ticks[ticks.length - 1] + step).toPrecision(12)));
  return ticks;
}

const PAD = { top: 10, right: 12, bottom: 24, left: 64 };

function pointKey(point) {
  return `${point.request_id}@${point.line}`;
}

export function LatencyScatter({
  points,
  yLabel,
  yUnit = "ms",
  xMaxMs,
  selectedKey = null,
  playheadMs = null,
  window = null,
  onSelect,
  height = 196,
  description,
}) {
  const [ref, width] = useWidth(720);
  const plotW = Math.max(width - PAD.left - PAD.right, 50);
  const plotH = height - PAD.top - PAD.bottom;
  const yValues = points.map((point) => point.y).filter((y) => typeof y === "number");
  const yTicks = niceTicks(Math.max(...yValues, 1));
  const yMax = yTicks[yTicks.length - 1] || 1;
  const xMax = Math.max(xMaxMs || 0, ...points.map((point) => point.x_ms), 1);
  // Under 2 s the axis reads in ms, so short runs keep distinct tick labels.
  const xScale = xMax < 2000 ? 1 : 1000;
  const xSuffix = xScale === 1 ? "ms" : "s";
  const xTicks = niceTicks(xMax / xScale, 5).filter((t) => t * xScale <= xMax * 1.0001);
  const sx = (ms) => PAD.left + (Math.max(0, Math.min(ms, xMax)) / xMax) * plotW;
  const sy = (value) => PAD.top + plotH - (Math.max(0, Math.min(value, yMax)) / yMax) * plotH;
  const hasPlayhead = typeof playheadMs === "number" && Number.isFinite(playheadMs);
  const bandStart = window ? Math.max(0, Math.min(window.startMs, xMax)) : null;
  const bandEnd = window ? Math.max(0, Math.min(window.endMs ?? xMax, xMax)) : null;
  const showBand = window && bandStart != null && bandEnd != null && window.startMs <= xMax && (window.endMs == null || window.endMs >= 0);

  // Draw failures last so they stay visible over dense successes, and the
  // selection over everything.
  const ordered = useMemo(() => {
    const ok = [];
    const bad = [];
    let selected = null;
    for (const point of points) {
      if (typeof point.y !== "number") continue;
      if (selectedKey && pointKey(point) === selectedKey) selected = point;
      else (point.status === "ok" ? ok : bad).push(point);
    }
    return { ok, bad, selected };
  }, [points, selectedKey]);

  const circle = (point, cls) => html`<circle
    class=${cls}
    cx=${sx(point.x_ms)}
    cy=${sy(point.y)}
    r=${cls.includes("selected") ? 5 : 2.6}
    data-key=${pointKey(point)}
  ><title>${point.request_id} · ${fmtMs(point.y)} ${yUnit} · ${statusLabel(point.status)} · ${fmtSeconds(point.x_ms)} s</title></circle>`;

  const onClick = (event) => {
    const key = event.target?.dataset?.key;
    if (!key) return;
    const point = points.find((candidate) => pointKey(candidate) === key);
    if (point) onSelect?.(point);
  };

  return html`<div class="chart" ref=${ref}>
    <svg width=${width} height=${height} role="img" aria-label=${description} onClick=${onClick}>
      ${yTicks.map(
        (tick) => html`<g class="grid">
          <line x1=${PAD.left} x2=${PAD.left + plotW} y1=${sy(tick)} y2=${sy(tick)} />
          <text x=${PAD.left - 8} y=${sy(tick) + 3} text-anchor="end">${fmtNumber(tick, tick < 10 && tick % 1 ? 1 : 0)}</text>
        </g>`,
      )}
      ${xTicks.map(
        (tick) => html`<text class="axis" x=${sx(tick * xScale)} y=${height - 6} text-anchor="middle">${fmtNumber(tick, tick % 1 ? 1 : 0)}${xSuffix}</text>`,
      )}
      <text class="axis-title" x=${PAD.left} y=${PAD.top - 1} text-anchor="start">${yLabel}, ${yUnit}</text>
      ${showBand &&
      html`<rect class="window-band" x=${sx(bandStart)} width=${Math.max(sx(bandEnd) - sx(bandStart), 1)} y=${PAD.top} height=${plotH} />`}
      <g class="points">
        ${ordered.ok.map((point) => circle(point, "pt ok"))}
        ${ordered.bad.map((point) => circle(point, "pt bad"))}
        ${ordered.selected && circle(ordered.selected, `pt selected ${ordered.selected.status === "ok" ? "ok" : "bad"}`)}
      </g>
      ${hasPlayhead &&
      html`<g class="playhead"><line x1=${sx(playheadMs)} x2=${sx(playheadMs)} y1=${PAD.top} y2=${PAD.top + plotH} /></g>`}
    </svg>
  </div>`;
}

// Bins as real buttons: each sets the API's `latency` filter to the bin's
// exact edges. Pressing the active bin clears it.
// Round histogram edges from 0 up to below `maxMs`, so bins read as
// 0–200, 200–400, ... The top tick is dropped: values past the last edge
// land in the open tail bin the server counts as `above`, which then always
// holds the slowest requests instead of sitting empty.
export function histogramEdges(maxMs, count = 7) {
  if (!(maxMs > 0)) return [0, 1];
  const ticks = niceTicks(maxMs, count);
  if (ticks.length < 2) return [0, ticks[0] || 1];
  return ticks.length > 3 && ticks[ticks.length - 1] >= maxMs ? ticks.slice(0, -1) : ticks;
}

function edgeText(ms) {
  return Number.isInteger(ms) ? fmtNumber(ms, 0).replace(/,/g, "") : fmtMs(ms);
}

// Bins from the distribution route plus the open tail (`above`), each a
// button that sets its exact latency filter. Counts sit above the bars and
// each bin's range below it.
export function Histogram({ bins, above = 0, metric, activeLatency = null, onPick, unit = "ms", height = 150 }) {
  const last = bins[bins.length - 1];
  const all = last
    ? [...bins, { lower_ms: last.upper_ms, upper_ms: null, count: above, latency: `${metric}:${last.upper_ms}:` }]
    : bins;
  const max = Math.max(...all.map((bin) => bin.count), 1);
  return html`<div class="histogram" style=${{ "--hist-h": `${height}px` }}>
    <div class="bins" role="group" aria-label="Latency bins">
      ${all.map((bin) => {
        const pressed = activeLatency === bin.latency;
        const range = bin.upper_ms == null ? `${edgeText(bin.lower_ms)}+` : `${edgeText(bin.lower_ms)}–${edgeText(bin.upper_ms)}`;
        const label = `${bin.upper_ms == null ? `${edgeText(bin.lower_ms)} ${unit} and above` : `${range} ${unit}`}: ${fmtCount(bin.count)} requests`;
        return html`<button
          type="button"
          class="bin"
          aria-pressed=${pressed ? "true" : "false"}
          aria-label=${`Filter ${label}`}
          title=${label}
          onClick=${() => onPick(pressed ? null : bin.latency)}
        >
          <span class="bin-count">${fmtCount(bin.count)}</span>
          <span class="bar-track"><span class="bar" style=${{ height: `${(bin.count / max) * 100}%` }}></span></span>
          <span class="bin-label">${range}</span>
        </button>`;
      })}
    </div>
  </div>`;
}

// Chunk interarrival gaps in written order. Not inter-token latency.
export function GapBars({ gaps, height = 48 }) {
  const [ref, width] = useWidth(300);
  const values = gaps.map((gap) => (typeof gap === "number" ? gap : null));
  const max = Math.max(...values.filter((v) => v != null), 1);
  const step = width / Math.max(values.length, 1);
  const barW = Math.max(step - 1, 1);
  return html`<div class="gap-bars" ref=${ref}>
    <svg width=${width} height=${height} role="img" aria-label=${`${values.length} chunk gaps in recorded order; the values are listed below`}>
      ${values.map((value, index) =>
        value == null
          ? html`<rect class="gap-missing" x=${index * step} y=${height - 2} width=${barW} height="2"><title>Gap ${index + 1}: not a number</title></rect>`
          : html`<rect x=${index * step} y=${height - Math.max((value / max) * height, 1.5)} width=${barW} height=${Math.max((value / max) * height, 1.5)}><title>Gap ${index + 1}: ${fmtMs(value)} ms</title></rect>`,
      )}
    </svg>
  </div>`;
}

const SAMPLE_FIELDS = {
  process_rss_bytes: { label: "Client process RSS", format: fmtBytes },
  device_used_bytes: { label: "Local device memory used", format: fmtBytes },
  device_total_bytes: { label: "Local device memory total", format: fmtBytes },
  gpu_utilization_percent: { label: "Local GPU utilization", format: (v) => (v == null ? null : `${fmtNumber(v, 0)}%`) },
};

// One sampled field as a min–max band with its last value per bucket. The
// band shows the spread the bucketing hides; gaps break the line.
export function SampleBand({ field, data, height = 120 }) {
  const [ref, width] = useWidth(400);
  const meta = SAMPLE_FIELDS[field] || { label: field, format: (v) => fmtNumber(v, 0) };
  const buckets =
    data?.method === "all"
      ? (data.points || []).map((p) => ({ start_ms: p.t_ms ?? 0, min: p.value, max: p.value, last: p.value }))
      : data?.buckets || [];
  if (!buckets.length) return null;
  const xs = buckets.map((bucket) => bucket.start_ms ?? 0);
  const xMax = Math.max(...xs, 1);
  const top = Math.max(...buckets.map((b) => b.max ?? b.value ?? 0), 1);
  const yTicks = niceTicks(top, 3);
  const yMax = yTicks[yTicks.length - 1] || 1;
  const plotW = Math.max(width - PAD.left - PAD.right, 40);
  const plotH = height - PAD.top - PAD.bottom;
  const sx = (ms) => PAD.left + (Math.max(0, Math.min(ms, xMax)) / xMax) * plotW;
  const sy = (v) => PAD.top + plotH - (Math.max(0, Math.min(v, yMax)) / yMax) * plotH;
  const band = buckets
    .map((b) => `${sx(b.start_ms ?? 0)},${sy(b.max ?? b.value ?? 0)}`)
    .concat([...buckets].reverse().map((b) => `${sx(b.start_ms ?? 0)},${sy(b.min ?? b.value ?? 0)}`))
    .join(" ");
  const line = buckets.map((b) => `${sx(b.start_ms ?? 0)},${sy(b.last ?? b.value ?? 0)}`).join(" ");
  return html`<figure class="sample-band" ref=${ref}>
    <figcaption>${meta.label}</figcaption>
    <svg width=${width} height=${height} role="img" aria-label=${`${meta.label} over time; the bucket values are listed in the table that follows`}>
      ${yTicks.map(
        (tick) => html`<g class="grid"><line x1=${PAD.left} x2=${PAD.left + plotW} y1=${sy(tick)} y2=${sy(tick)} />
          <text x=${PAD.left - 8} y=${sy(tick) + 3} text-anchor="end">${meta.format(tick)}</text></g>`,
      )}
      ${buckets.length > 1
        ? html`<polygon class="band" points=${band} /><polyline class="band-line" points=${line} />`
        : html`<circle class="band-point" cx=${sx(xs[0])} cy=${sy(buckets[0].last ?? buckets[0].value ?? 0)} r="3.5" />`}
    </svg>
    <table class="sr-only">
      <caption>${meta.label}, per bucket</caption>
      <thead><tr><th>Start, s</th><th>Min</th><th>Max</th><th>Last</th></tr></thead>
      <tbody>
        ${buckets.slice(0, 200).map(
          (b) => html`<tr><td>${fmtSeconds(b.start_ms) ?? "—"}</td><td>${meta.format(b.min ?? b.value)}</td><td>${meta.format(b.max ?? b.value)}</td><td>${meta.format(b.last ?? b.value)}</td></tr>`,
        )}
      </tbody>
    </table>
  </figure>`;
}
