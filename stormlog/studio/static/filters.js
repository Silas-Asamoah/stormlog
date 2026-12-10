// The selection filters, named exactly as the API's query parameters, so a
// page's route query and its API calls share one vocabulary.

export const FILTER_KEYS = [
  "phase",
  "case",
  "status",
  "stream",
  "token_source",
  "q",
  "window_ms",
  "window_membership",
  "completed_by_ms",
  "latency",
];

const REPEATABLE = new Set(["case", "status", "token_source"]);

// The filter params of a route query, as an object for api(): repeatable
// keys are arrays, the others a single string. Empty values are dropped.
export function filterParams(query, { omit = [] } = {}) {
  const params = {};
  for (const key of FILTER_KEYS) {
    if (omit.includes(key)) continue;
    const values = query.getAll(key).filter((value) => value !== "");
    if (!values.length) continue;
    params[key] = REPEATABLE.has(key) ? values : values[values.length - 1];
  }
  // The API rejects window_membership without a window; drop an orphan one.
  if (!params.window_ms) delete params.window_membership;
  return params;
}

// Filters that narrow the population beyond the default measured phase.
export function activeFilterCount(query) {
  let count = 0;
  for (const key of FILTER_KEYS) {
    if (key === "window_membership") continue;
    const values = query.getAll(key).filter((value) => value !== "");
    if (!values.length) continue;
    if (key === "phase" && values[values.length - 1] === "measured") continue;
    count += 1;
  }
  return count;
}

// The route changes that clear every filter but keep the artifact and the
// selected request (a reset never silently replaces the selection).
export function clearedFilters() {
  return Object.fromEntries(FILTER_KEYS.map((key) => [key, null]));
}

// "START,END" in ms from origin_ns, as the API's window_ms takes it. Null
// when the input is not a nonnegative, ordered pair; END may be blank.
export function windowFromSeconds(startText, endText) {
  const start = startText === "" || startText == null ? 0 : Number(startText);
  const hasEnd = !(endText === "" || endText == null);
  const end = hasEnd ? Number(endText) : null;
  if (!Number.isFinite(start) || start < 0) return null;
  if (hasEnd && (!Number.isFinite(end) || end <= start)) return null;
  const ms = (value) => String(Math.round(value * 1e6) / 1e3);
  // The API has no unbounded window end; a far bound keeps the half-open rule.
  return `${ms(start)},${hasEnd ? ms(end) : String(1e12)}`;
}

export function parseWindowMs(value) {
  if (typeof value !== "string") return null;
  const parts = value.split(",");
  if (parts.length !== 2 || !parts[0].trim() || !parts[1].trim()) return null;
  const start = Number(parts[0]);
  const end = Number(parts[1]);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) return null;
  return { startMs: start, endMs: end >= 1e12 ? null : end };
}

// "METRIC:MIN:MAX" as the API's latency takes it; MAX may be empty.
export function parseLatency(value) {
  if (typeof value !== "string") return null;
  const parts = value.split(":");
  if (parts.length !== 3) return null;
  const [metric, min, max] = parts;
  if (!metric || !min.trim()) return null;
  const minMs = Number(min);
  const maxMs = max === "" ? null : Number(max);
  if (!Number.isFinite(minMs) || minMs < 0) return null;
  if (maxMs !== null && (!Number.isFinite(maxMs) || maxMs < minMs)) return null;
  return { metric, minMs, maxMs };
}
