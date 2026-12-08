// Shared components. Every view builds from these, so a control looks and
// behaves the same everywhere. Values that are missing render through
// <Value> as "Unavailable" with their reason, never as zero.

import { html, useState, useId } from "./vendor/preact-htm.js";
import { reasonText, statusLabel, statusTone } from "./format.js";

// One stroke icon set, drawn on a 16-unit grid at 1.5 stroke.
const ICONS = {
  workspace: "M2.5 4.5h4l1.5 1.5h5.5v6.5h-11z",
  requests: "M3 4h10M3 8h10M3 12h6",
  compare: "M5 3v10M11 3v10M2.5 6h5M8.5 10h5",
  sources: "M8 2.5c3 0 5 .9 5 2s-2 2-5 2-5-.9-5-2 2-2 5-2zM3 4.5v7c0 1.1 2 2 5 2s5-.9 5-2v-7M3 8c0 1.1 2 2 5 2s5-.9 5-2",
  export: "M8 2.5v7M5 6.5l3 3 3-3M3 11v2.5h10V11",
  configure: "M3 4.5h6M12 4.5h1M3 11.5h1M7 11.5h6M10.5 3v3M5.5 10v3",
  live: "M2 8h2.5l1.5-4 3 8 1.5-4H14",
  recorder: "M8 3.5a4.5 4.5 0 1 1 0 9 4.5 4.5 0 0 1 0-9zM8 6.5a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3z",
  adapters: "M6 2.5v3M10 2.5v3M4.5 5.5h7v2a3.5 3.5 0 0 1-7 0zM8 11v2.5",
  play: "M5 3.5l7 4.5-7 4.5z",
  pause: "M5.5 3.5v9M10.5 3.5v9",
  refresh: "M13 8a5 5 0 1 1-1.5-3.5M13 3v2.5h-2.5",
  search: "M7 3a4 4 0 1 1 0 8 4 4 0 0 1 0-8zM10 10l3 3",
  close: "M4 4l8 8M12 4l-8 8",
  external: "M9 3h4v4M13 3L7.5 8.5M11 9.5V13H3V5h3.5",
  chevronLeft: "M10 3.5L5.5 8 10 12.5",
  chevronRight: "M6 3.5L10.5 8 6 12.5",
  chevronDown: "M3.5 6L8 10.5 12.5 6",
  sortAsc: "M8 12.5V3.5M4.5 7L8 3.5 11.5 7",
  sortDesc: "M8 3.5v9M4.5 9L8 12.5 11.5 9",
  alert: "M8 2.5l6 11H2zM8 6.5v3M8 11.5v.5",
  info: "M8 2.5a5.5 5.5 0 1 1 0 11 5.5 5.5 0 0 1 0-11zM8 7v4M8 5v.5",
  check: "M3.5 8.5l3 3 6-7",
  copy: "M5.5 5.5h7v7h-7zM3.5 10.5v-7h7",
  lock: "M4.5 7.5h7v5.5h-7zM6 7.5V5.5a2 2 0 0 1 4 0v2",
  file: "M4 2.5h5l3 3v8H4zM9 2.5v3h3",
  link: "M7 9l2-2M6 5.5l1-1a2.5 2.5 0 0 1 3.5 3.5l-1 1M10 10.5l-1 1A2.5 2.5 0 0 1 5.5 8l1-1",
  pin: "M6 2.5h4l-.5 4 2 2H4.5l2-2zM8 8.5v5",
  dot: "M8 6.5a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3z",
  cpu: "M5 5h6v6H5zM6.5 2.5v2.5M9.5 2.5v2.5M6.5 11v2.5M9.5 11v2.5M2.5 6.5H5M2.5 9.5H5M11 6.5h2.5M11 9.5h2.5",
  stop: "M4.5 4.5h7v7h-7z",
  guide: "M3.5 3h6l3 3v7h-9zM5.5 7.5h5M5.5 10h3",
};

export function Icon({ name, label = null, size = 16 }) {
  const path = ICONS[name];
  if (!path) return null;
  return html`<svg
    class="icon"
    width=${size}
    height=${size}
    viewBox="0 0 16 16"
    fill="none"
    stroke="currentColor"
    stroke-width="1.5"
    stroke-linecap="round"
    stroke-linejoin="round"
    role=${label ? "img" : null}
    aria-label=${label}
    aria-hidden=${label ? null : "true"}
    focusable="false"
  ><path d=${path} /></svg>`;
}

export function Button({ variant = "default", icon = null, iconEnd = null, children, class: extra = "", ...props }) {
  return html`<button type="button" class=${`btn btn-${variant} ${extra}`} ...${props}>
    ${icon && html`<${Icon} name=${icon} />`}
    ${children != null && children !== false && html`<span>${children}</span>`}
    ${iconEnd && html`<${Icon} name=${iconEnd} />`}
  </button>`;
}

export function Field({ label, hint = null, error = null, children, class: extra = "" }) {
  return html`<label class=${`field ${extra}`}>
    <span class="field-label">${label}</span>
    ${children}
    ${error ? html`<span class="field-error" role="alert">${error}</span>` : hint && html`<span class="field-hint">${hint}</span>`}
  </label>`;
}

export function Select({ value, onChange, options, ...props }) {
  return html`<span class="select">
    <select value=${value} onChange=${(event) => onChange(event.currentTarget.value)} ...${props}>
      ${options.map((option) => html`<option value=${option.value} disabled=${option.disabled}>${option.label}</option>`)}
    </select>
    <${Icon} name="chevronDown" />
  </span>`;
}

// A radio group drawn as joined buttons; arrow keys move within it.
export function Segmented({ label, value, onChange, options }) {
  const activeIndex = options.findIndex((option) => option.value === value);
  const focusIndex = activeIndex >= 0 ? activeIndex : 0;
  const onKeyDown = (event) => {
    if (!options.length) return;
    const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const group = event.currentTarget;
    const next = options[(focusIndex + step + options.length) % options.length];
    onChange(next.value);
    requestAnimationFrame(() => group.querySelector('[aria-checked="true"]')?.focus());
  };
  return html`<div class="segmented" role="radiogroup" aria-label=${label} onKeyDown=${onKeyDown}>
    ${options.map(
      (option, index) => html`<button
        type="button"
        role="radio"
        aria-checked=${option.value === value ? "true" : "false"}
        tabindex=${index === focusIndex ? 0 : -1}
        onClick=${() => onChange(option.value)}
      >${option.label}</button>`,
    )}
  </div>`;
}

export function Chip({ pressed, onClick, children, tone = null, count = null }) {
  return html`<button type="button" class=${`chip ${tone ? `tone-${tone}` : ""}`} aria-pressed=${pressed ? "true" : "false"} onClick=${onClick}>
    ${tone && html`<span class="dot" aria-hidden="true"></span>`}
    <span>${children}</span>
    ${count != null && html`<span class="chip-count">${count}</span>`}
  </button>`;
}

export function StatusBadge({ status }) {
  return html`<span class=${`status tone-${statusTone(status)}`}><span class="dot" aria-hidden="true"></span>${statusLabel(status)}</span>`;
}

export function Badge({ tone = "neutral", children, title = null }) {
  return html`<span class=${`badge tone-${tone}`} title=${title}>${children}</span>`;
}

// A measured value with its unit, or "Unavailable" with the reason. The
// reason is visible text, not only a tooltip.
export function Value({ text, unit = null, reason = null, missing = "Unavailable", inline = false }) {
  if (text == null) {
    const why = reasonText(reason);
    return html`<span class="value-missing">${missing}${why && !inline ? html`<span class="value-reason">${why}</span>` : null}</span>`;
  }
  return html`<span class="value">${text}${unit && html`<span class="unit">${unit}</span>`}</span>`;
}

export function Metric({ label, text, unit = null, reason = null, detail = null, tone = null, title = null }) {
  return html`<div class=${`metric ${tone ? `tone-${tone}` : ""}`} title=${title}>
    <dt>${label}</dt>
    <dd>
      <${Value} text=${text} unit=${unit} reason=${reason} />
      ${detail && html`<span class="metric-detail">${detail}</span>`}
    </dd>
  </div>`;
}

export function Panel({ title, meta = null, actions = null, children, class: extra = "", id = null, labelledBy = null }) {
  const generated = useId();
  const headingId = labelledBy || `panel-${generated}`;
  return html`<section class=${`panel ${extra}`} aria-labelledby=${headingId} id=${id}>
    <header class="panel-head">
      <h2 id=${headingId}>${title}${meta != null && html`<span class="panel-meta">${meta}</span>`}</h2>
      ${actions && html`<div class="panel-actions">${actions}</div>`}
    </header>
    ${children}
  </section>`;
}

export function KeyValue({ rows }) {
  return html`<dl class="kv">
    ${rows.filter(Boolean).map(
      ([key, value, tone]) => html`<div class=${tone ? `tone-${tone}` : ""}><dt>${key}</dt><dd>${value}</dd></div>`,
    )}
  </dl>`;
}

export function Skeleton({ lines = 3, class: extra = "" }) {
  return html`<div class=${`skeleton ${extra}`} aria-hidden="true">
    ${Array.from({ length: lines }, (_, index) => html`<span class="skeleton-line" data-i=${index % 4}></span>`)}
  </div>`;
}

export function Loading({ label = "Loading" }) {
  return html`<div class="loading" role="status"><span class="spinner" aria-hidden="true"></span>${label}</div>`;
}

export function EmptyState({ title, children = null, action = null, icon = "info" }) {
  return html`<div class="empty-state">
    <${Icon} name=${icon} size=${20} />
    <h3>${title}</h3>
    ${children && html`<p>${children}</p>`}
    ${action}
  </div>`;
}

export function ErrorState({ error, onRetry = null, title = "Studio could not answer this view" }) {
  const code = error?.code || "error";
  return html`<div class="error-state" role="alert">
    <${Icon} name="alert" size=${20} />
    <h3>${title}</h3>
    <p>${error?.message || String(error)}</p>
    <p class="mono subtle">${code}${error?.httpStatus ? ` · HTTP ${error.httpStatus}` : ""}${error?.reason ? ` · ${error.reason}` : ""}</p>
    ${onRetry && html`<${Button} icon="refresh" onClick=${onRetry}>Try again</${Button}>`}
  </div>`;
}

export function Banner({ tone = "info", title = null, children, actions = null, icon = null }) {
  return html`<div class=${`banner tone-${tone}`} role=${tone === "bad" ? "alert" : "status"}>
    <${Icon} name=${icon || (tone === "info" ? "info" : "alert")} />
    <div class="banner-body">
      ${title && html`<strong>${title}</strong>`}
      <span>${children}</span>
    </div>
    ${actions && html`<div class="banner-actions">${actions}</div>`}
  </div>`;
}

// One panel's availability: the state, the reason in words, and the
// command that would collect the missing signal.
const PANEL_TONES = {
  available: "ok",
  empty: "neutral",
  pending: "info",
  partial: "warn",
  unavailable: "neutral",
  not_indexed: "neutral",
  in_artifact_panel_later: "info",
  unsupported: "bad",
};

export const PANEL_STATE_LABELS = {
  available: "Available",
  empty: "Empty",
  pending: "Pending",
  partial: "Partial",
  unavailable: "Unavailable",
  not_indexed: "Not indexed",
  in_artifact_panel_later: "Recorded, panel later",
  unsupported: "Unsupported",
};

export function PanelStateBadge({ state }) {
  return html`<${Badge} tone=${PANEL_TONES[state] || "neutral"}>${PANEL_STATE_LABELS[state] || state}</${Badge}>`;
}

export function CopyButton({ text, label = "Copy" }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch {
      setCopied(false);
    }
  };
  return html`<${Button} variant="ghost" icon=${copied ? "check" : "copy"} onClick=${copy} aria-live="polite">${copied ? "Copied" : label}</${Button}>`;
}

export function VisuallyHidden({ children }) {
  return html`<span class="sr-only">${children}</span>`;
}
