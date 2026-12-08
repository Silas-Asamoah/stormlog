// Formatting only: the server computes every number, this module prints it.
// A null stays null so callers render it as unavailable, never as zero.

const LOCALE = undefined;

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

export function fmtNumber(value, digits = 0) {
  if (!finite(value)) return null;
  return value.toLocaleString(LOCALE, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function fmtCount(value) {
  return fmtNumber(value, 0);
}

// Latency: two decimals under 10 ms, one under 1 s, none above.
export function fmtMs(value) {
  if (!finite(value)) return null;
  const abs = Math.abs(value);
  return fmtNumber(value, abs < 10 ? 2 : abs < 1000 ? 1 : 0);
}

export function fmtSeconds(ms, digits = 2) {
  if (!finite(ms)) return null;
  return fmtNumber(ms / 1000, digits);
}

export function fmtPercent(share, digits = 1) {
  if (!finite(share)) return null;
  return fmtNumber(share * 100, digits);
}

export function fmtRate(value) {
  if (!finite(value)) return null;
  const abs = Math.abs(value);
  return fmtNumber(value, abs < 10 ? 2 : abs < 1000 ? 1 : 0);
}

const BYTE_UNITS = ["B", "KiB", "MiB", "GiB", "TiB"];

export function fmtBytes(value) {
  if (!finite(value)) return null;
  let n = value;
  let unit = 0;
  while (Math.abs(n) >= 1024 && unit < BYTE_UNITS.length - 1) {
    n /= 1024;
    unit += 1;
  }
  return `${fmtNumber(n, unit === 0 ? 0 : Math.abs(n) < 10 ? 2 : 1)} ${BYTE_UNITS[unit]}`;
}

// Signed arithmetic difference in percent, for labelled comparisons only.
export function fmtSignedPercent(value, digits = 1) {
  if (!finite(value)) return null;
  const text = fmtNumber(Math.abs(value), digits);
  if (Math.abs(value) < 0.5 * 10 ** -digits) return `±${text}`;
  return `${value > 0 ? "+" : "−"}${text}`;
}

// ns values arrive as decimal strings. Offsets need BigInt, never Number(ns).
export function nsDeltaMs(ns, originNs) {
  if (typeof ns !== "string" || typeof originNs !== "string" || !ns.trim() || !originNs.trim()) return null;
  try {
    const delta = BigInt(ns) - BigInt(originNs);
    return Number(delta / 1000n) / 1000;
  } catch {
    return null;
  }
}

export function fmtNsTimestamp(ns) {
  if (typeof ns !== "string" || !ns.trim()) return null;
  try {
    const ms = Number(BigInt(ns) / 1000000n);
    return new Date(ms).toISOString().replace("T", " ").replace("Z", " UTC");
  } catch {
    return null;
  }
}

export function fmtMtime(ns) {
  if (typeof ns !== "string" || !ns.trim()) return null;
  try {
    const date = new Date(Number(BigInt(ns) / 1000000n));
    if (Number.isNaN(date.getTime())) return null;
    return date.toLocaleString(LOCALE, {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return null;
  }
}

export function shortHash(hex, length = 12) {
  if (typeof hex !== "string") return null;
  return hex.replace(/^sha256:/, "").slice(0, length);
}

// The last two "_" segments name a request inside its case.
export function shortRequestId(id) {
  if (typeof id !== "string") return "";
  const parts = id.split("_");
  return parts.length > 2 ? parts.slice(-2).join("_") : id;
}

export const STATUS_LABELS = {
  ok: "Success",
  error: "Error",
  timeout: "Timeout",
  rejected: "Rejected",
  dropped: "Dropped",
  cancelled: "Cancelled",
  unreachable: "Unreachable",
  delivery_unknown: "Delivery unknown",
};

export const STATUSES = Object.keys(STATUS_LABELS);

export function statusLabel(status) {
  return STATUS_LABELS[status] || String(status ?? "Unknown");
}

export function statusTone(status) {
  if (status === "ok") return "ok";
  if (status === "timeout" || status === "cancelled" || status === "delivery_unknown")
    return "warn";
  return "bad";
}

export const TOKEN_SOURCE_LABELS = {
  server_usage: "Server usage",
  tiktoken: "tiktoken estimate",
  transformers: "Tokenizer estimate",
  estimated: "Estimated",
  unknown: "Unknown",
};

export const TOKEN_SOURCES = Object.keys(TOKEN_SOURCE_LABELS);

export function tokenSourceLabel(source) {
  return TOKEN_SOURCE_LABELS[source] || String(source ?? "Unknown");
}

export const METRIC_LABELS = {
  "client.e2e": "E2E",
  "client.ttft": "TTFT",
  "client.e2e_from_intended": "E2E from intended",
  "client.ttft_from_intended": "TTFT from intended",
  "client.tpot": "TPOT",
  first_chunk: "First chunk",
  output_tokens: "Output tokens",
  chunk_count: "Chunk count",
};

// Reason codes the server sends with a missing value, in plain words.
export const REASONS = {
  // per-request client values
  no_client_ttft: "No first content was received",
  no_client_e2e: "No end time was recorded",
  no_dispatch_lag: "Dispatch lag was not recorded",
  no_intended_or_end_time: "Intended or end time missing",
  output_tokens_not_server_reported: "Output count is not server-reported",
  no_output_tokens: "No output token count",
  at_most_one_output_token: "Needs more than one output token",
  no_client_ttft_or_e2e: "TTFT or E2E missing",
  // quantiles and shares
  successful_values_missing: "Successful requests carry no value",
  no_values: "No values in this selection",
  empty_selection: "No requests in this selection",
  falls_among_failures: "This quantile falls among failed requests",
  // rate eligibility
  not_measured_phase: "Rates need the measured phase",
  outcome_filter: "Rates are undefined once outcomes are filtered",
  multiple_cases: "Rates need a single case",
  overlap_membership: "Rates need arrival membership",
  window_outside_case: "The window lies outside the case",
  arrival_outside_interval: "Arrivals fall outside the rate interval",
  kept_record_over_limit: "A run record was too large to keep",
  phase_window_missing: "The phase window was not recorded",
  phase_window_incomplete: "The phase window is incomplete",
  endpoint_undeclared: "The endpoint was not declared",
  no_phase_window: "No phase window in this artifact",
  no_rate_interval: "No rate interval for these cases",
  not_a_cohort: "Not an arrival cohort",
  // panels
  no_client_requests: "No client requests were recorded",
  no_successful_requests: "No request succeeded",
  no_failed_requests: "No request failed",
  gaps_not_resident: "Chunk gaps exceeded the memory budget",
  no_streamed_responses: "No streamed responses",
  no_measured_cases: "No measured cases",
  no_system_samples: "No system sampler ran",
  index_budget: "The index stopped at its budget",
  growing: "The artifact is still growing",
  no_server_evidence: "No server evidence was collected",
  server_evidence: "Server evidence is not indexed yet",
  no_vllm_metrics: "No vLLM metrics were scraped",
  no_trace: "No trace was imported",
  no_execution: "No execution records were imported",
  no_server_probe: "The server was not probed",
  no_manifest: "No manifest was attached",
  panel_later: "Recorded; its panel ships later",
  analysis_pending: "Analysis is queued",
  analysis_running: "Analysis is running",
  index_building: "The index is building",
  audio_artifact: "Audio artifacts are not supported yet",
  index_failed: "The index failed",
  over_size_cap: "Larger than the analyzer's size cap",
  changed: "The file changed during analysis",
  empty: "The artifact is empty",
  timeout: "The analyzer timed out",
  nonzero_exit: "The analyzer exited with an error",
  bad_output: "The analyzer wrote unreadable output",
  output_too_large: "The analyzer's report was too large",
  internal: "An internal error stopped the analysis",
  queued: "Queued",
  not_yet_supported: "Not supported by this Studio release",
  multiple_sessions: "The artifact holds more than one session",
  audio: "Audio artifacts are not supported yet",
  not_an_inference_artifact: "Not a Stormlog inference artifact",
  unreadable: "The file could not be read",
};

export function reasonText(reason) {
  if (reason == null) return null;
  return REASONS[reason] || String(reason).replace(/_/g, " ");
}

export function plural(count, one, many = `${one}s`) {
  return `${fmtCount(count) ?? count} ${count === 1 ? one : many}`;
}
