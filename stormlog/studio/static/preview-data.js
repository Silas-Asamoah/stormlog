// Synthetic data for the preview screens. Nothing here was measured: it
// exists to show the layout of surfaces whose backends (#211, #219 and the
// engine adapters) are not built yet. Every screen that uses it says so.

export const ENGINES = [
  { value: "vllm", label: "vLLM" },
  { value: "generic", label: "OpenAI-compatible (generic)" },
  { value: "mlx-lm", label: "MLX-LM" },
  { value: "omlx", label: "oMLX" },
];

export const ARRIVALS = [
  { value: "closed", label: "Closed loop" },
  { value: "fixed-rate", label: "Fixed rate" },
  { value: "poisson", label: "Poisson" },
  { value: "burst", label: "Burst" },
];

export const DEFAULT_CONFIG = {
  name: "",
  engine: "vllm",
  baseUrl: "http://127.0.0.1:8000/v1",
  model: "",
  tokenizer: "auto",
  arrival: "closed",
  concurrency: "1,4,8",
  rate: "",
  burstSize: "4",
  burstInterval: "2",
  inputTokens: "512,4096",
  outputTokens: "128",
  requests: "120",
  warmup: "8",
  cacheState: "unspecified",
  sampler: "auto",
  stream: true,
  sloTtft: "",
  sloE2e: "",
  output: "runs/run.jsonl",
};

// A deterministic pseudo-random sequence so the preview never changes
// between loads (and never looks like a live measurement).
function seeded(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export function liveSeries() {
  const random = seeded(42);
  const points = [];
  for (let i = 0; i < 360; i += 1) {
    const t = i * 250;
    const burst = i > 180 && i < 220 ? 2.4 : 1;
    const ok = random() > (burst > 1 ? 0.08 : 0.015);
    points.push({
      line: i,
      request_id: `preview_${i}`,
      status: ok ? "ok" : "error",
      x_ms: t + random() * 200,
      x_ns: "0",
      y: ok ? (180 + random() * 120) * burst : 4 + random() * 30,
    });
  }
  return points;
}

export const LIVE_STATUS = {
  phase: "measured",
  caseId: "c8_in4096_out128",
  caseIndex: 4,
  cases: 6,
  model: "meta-llama/Llama-3.1-8B-Instruct",
  engine: "vLLM",
  elapsedS: 90,
  plannedS: 240,
  planned: 768,
  sent: 312,
  completed: 296,
  failed: 9,
  inFlight: 8,
  outputTokens: 37888,
};

// Client-host meters only: psutil sees the profiler's machine, not the server.
export const CLIENT_MONITOR = [
  { label: "Client CPU", icon: "cpu", value: "38%", share: 0.38, tone: "ok" },
  { label: "Process RSS", icon: "recorder", value: "1.21 / 16 GiB", share: 1.21 / 16, tone: "ok" },
  { label: "Records dropped", icon: "alert", value: "0 of 296", share: 0, tone: "ok" },
  { label: "Metrics scrape", icon: "refresh", value: "12.1 s old", share: 0.81, tone: "warn" },
];

// Client process RSS as min/max/last buckets, the shape /artifact/samples sends.
export function rssBuckets() {
  const random = seeded(7);
  const buckets = [];
  let level = 1.02e9;
  for (let i = 0; i < 45; i += 1) {
    level += (random() - 0.35) * 1.4e7;
    const spread = 2e7 + random() * 3e7;
    buckets.push({ start_ms: i * 2000, min: level - spread, max: level + spread, last: level + (random() - 0.5) * spread });
  }
  return { method: "bucket_min_max_last", buckets };
}

export const COLLECTORS = [
  { name: "Client request log", state: "healthy", detail: "296 records, 0 dropped", freshness: "0.4 s ago" },
  { name: "System sampler (psutil)", state: "healthy", detail: "client RSS only", freshness: "0.8 s ago" },
  { name: "vLLM metrics scrape", state: "stale", detail: "last scrape timed out", freshness: "12.1 s ago" },
  { name: "vLLM spans listener", state: "unavailable", detail: "not configured for this run", freshness: null },
];

export const RECORDER_LIMITS = [
  { key: "History", value: "15 min ring", rule: "oldest records leave first; losses are counted" },
  { key: "Trace duration", value: "10 s per capture", rule: "a capture stops at the bound, marked partial" },
  { key: "Storage", value: "2 GiB", rule: "a trigger past the budget is skipped and recorded" },
  { key: "Retention", value: "7 days", rule: "expired captures are removed with their index entries" },
  { key: "Cooldown", value: "120 s", rule: "triggers inside the cooldown are skipped and counted" },
  { key: "Concurrency", value: "1 capture", rule: "a second trigger waits or is skipped, never overlaps" },
];

export const RECORDER_HISTORY = [
  { at: "14:02:11", trigger: "E2E p95 > 900 ms for 30 s", state: "complete", duration: "10.0 s", lost: 0, size: "182 MiB", overhead: "unknown" },
  { at: "13:41:47", trigger: "Failure share > 5%", state: "partial", duration: "6.2 s", lost: 412, size: "96 MiB", overhead: "unknown" },
  { at: "13:39:02", trigger: "Failure share > 5%", state: "skipped", duration: "—", lost: 0, size: "—", overhead: "—", note: "cooldown" },
  { at: "11:15:30", trigger: "Manual", state: "complete", duration: "10.0 s", lost: 0, size: "201 MiB", overhead: "unknown" },
];

export const SIGNALS = ["Client timing", "Token usage", "Queue / prefill / decode", "KV cache", "Batch membership", "Kernel timeline"];

export const ADAPTERS = [
  {
    engine: "vLLM",
    version: "0.11+",
    signals: ["available", "available", "partial", "available", "partial", "partial"],
    issues: [215, 216, 217],
  },
  { engine: "SGLang", version: "—", signals: ["available", "available", "planned", "planned", "planned", "planned"], issues: [222] },
  { engine: "TensorRT-LLM", version: "—", signals: ["available", "available", "planned", "planned", "planned", "planned"], issues: [223] },
  { engine: "TensorRT core", version: "—", signals: ["available", "not_applicable", "planned", "not_applicable", "planned", "planned"], issues: [224] },
  { engine: "PyTorch", version: "2.x", signals: ["available", "partial", "not_applicable", "not_applicable", "planned", "available"], issues: [216] },
];
