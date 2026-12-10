// Unit tests for the frontend's pure modules: node --test tests/studio/web
import assert from "node:assert/strict";
import test from "node:test";

const STATIC = "../../../stormlog/studio/static";
const format = await import(`${STATIC}/format.js`);
const filters = await import(`${STATIC}/filters.js`);
const router = await import(`${STATIC}/router.js`);
const api = await import(`${STATIC}/api.js`);
const charts = await import(`${STATIC}/charts.js`);
const preview = await import(`${STATIC}/view-preview.js`);
const auth = await import(`${STATIC}/auth.js`);

test("missing values stay null, never zero", () => {
  for (const fn of [format.fmtMs, format.fmtCount, format.fmtPercent, format.fmtRate, format.fmtBytes]) {
    assert.equal(fn(null), null);
    assert.equal(fn(undefined), null);
    assert.equal(fn(Number.NaN), null);
  }
  assert.equal(format.fmtMs(0), "0.00");
});

test("latency precision follows magnitude", () => {
  assert.equal(format.fmtMs(3.14159), "3.14");
  assert.equal(format.fmtMs(616.44), "616.4");
  assert.equal(format.fmtMs(1234.5).replace(/\D/g, ""), "1235");
});

test("bytes use binary units", () => {
  assert.equal(format.fmtBytes(512), "512 B");
  assert.equal(format.fmtBytes(1536), "1.50 KiB");
  assert.equal(format.fmtBytes(3 * 1024 ** 3), "3.00 GiB");
});

test("signed deltas show their sign and a true zero", () => {
  assert.equal(format.fmtSignedPercent(4.71), "+4.7");
  assert.equal(format.fmtSignedPercent(-2.5), "−2.5");
  assert.equal(format.fmtSignedPercent(0.01), "±0.0");
});

test("ns strings never pass through a float", () => {
  assert.equal(format.nsDeltaMs("1790000012341349999", "1790000000000000000"), 12341.349);
  assert.equal(format.nsDeltaMs(null, "1"), null);
  assert.equal(format.nsDeltaMs("", "1"), null);
  assert.equal(format.nsDeltaMs("   ", "1"), null);
  assert.equal(format.nsDeltaMs("x", "1"), null);
  assert.equal(format.fmtNsTimestamp(""), null);
  assert.equal(format.fmtMtime(""), null);
  assert.equal(format.fmtMtime("99999999999999999999999999"), null);
  assert.equal(format.fmtBytes(-500 * 1024), "-500.0 KiB");
});

test("labels and reasons are readable", () => {
  assert.equal(format.statusLabel("delivery_unknown"), "Delivery unknown");
  assert.equal(format.statusTone("ok"), "ok");
  assert.equal(format.statusTone("error"), "bad");
  assert.equal(format.tokenSourceLabel("server_usage"), "Server usage");
  assert.equal(format.reasonText("no_client_ttft"), "No first content was received");
  assert.equal(format.reasonText("some_new_code"), "some new code");
  assert.equal(format.shortRequestId("c8_in128_out64_measured_5_469"), "5_469");
});

test("filter params repeat repeatable keys and keep the last single value", () => {
  const query = new URLSearchParams("artifact=a&status=ok&status=error&case=c1&phase=warmup&phase=all&req=r1&q=&window_membership=overlap");
  assert.deepEqual(filters.filterParams(query), { phase: "all", case: ["c1"], status: ["ok", "error"] });
  assert.deepEqual(filters.filterParams(query, { omit: ["status"] }), { phase: "all", case: ["c1"] });
  const withWindow = new URLSearchParams("window_ms=0,1000&window_membership=overlap");
  assert.deepEqual(filters.filterParams(withWindow), { window_ms: "0,1000", window_membership: "overlap" });
});

test("the default measured phase is not an active filter", () => {
  assert.equal(filters.activeFilterCount(new URLSearchParams("phase=measured&artifact=a")), 0);
  assert.equal(filters.activeFilterCount(new URLSearchParams("phase=all&latency=client.e2e:1:2")), 2);
});

test("time windows convert seconds to the API's ms pair", () => {
  assert.equal(filters.windowFromSeconds("1.5", "3"), "1500,3000");
  assert.equal(filters.windowFromSeconds("", "2"), "0,2000");
  assert.equal(filters.windowFromSeconds("2", ""), "2000,1000000000000");
  assert.equal(filters.windowFromSeconds("3", "1"), null);
  assert.equal(filters.windowFromSeconds("-1", "1"), null);
  assert.deepEqual(filters.parseWindowMs("2000,1000000000000"), { startMs: 2000, endMs: null });
  assert.equal(filters.parseWindowMs(","), null);
  assert.equal(filters.parseWindowMs("500,"), null);
  assert.equal(filters.parseWindowMs("500,200"), null);
  assert.equal(filters.parseWindowMs("-1,200"), null);
  assert.deepEqual(filters.parseLatency("client.e2e:3.5:"), { metric: "client.e2e", minMs: 3.5, maxMs: null });
  assert.equal(filters.parseLatency("client.e2e:abc:def"), null);
  assert.equal(filters.parseLatency("client.e2e::"), null);
  assert.equal(filters.parseLatency("client.e2e:10:5"), null);
});

test("routes round-trip and server routes map to views", () => {
  const parsed = router.parseHash("#/requests?artifact=runs%2F042.jsonl&status=ok&status=error");
  assert.equal(parsed.view, "requests");
  assert.deepEqual(parsed.query.getAll("status"), ["ok", "error"]);
  assert.equal(router.parseHash("#/preview/live").sub, "live");
  assert.equal(router.buildHash("requests", { artifact: "a b", case: null, status: ["ok", "error"] }), "#/requests?artifact=a+b&status=ok&status=error");
  assert.equal(router.hashForServerRoute("/requests?artifact=runs%2F042.jsonl"), "#/requests?artifact=runs%2F042.jsonl");
  assert.equal(router.hashForServerRoute("/cases?artifact=x"), "#/compare?artifact=x");
  assert.equal(router.hashForServerRoute("/preview/live"), "#/preview/live");
  assert.equal(router.hashForServerRoute("/preview/live?artifact=x"), "#/preview/live?artifact=x");
  assert.equal(router.hashForServerRoute("/nowhere"), "#/workspace");
  assert.equal(router.hashForServerRoute(null), "#/workspace");
  const changed = router.withChanges(new URLSearchParams("a=1&b=2&b=3"), { b: null, c: ["x", "y"] });
  assert.equal(changed.toString(), "a=1&c=x&c=y");
});

test("error documents become StudioErrors with their code and details", async () => {
  const body = { format: "stormlog.studio.error", schema_version: 1, error: { code: "cursor_mismatch", message: "m", http_status: 409, field: "cursor", details: { reason: "index_rebuilt" } } };
  const error = await api.errorFromResponse(new Response(JSON.stringify(body), { status: 409 }));
  assert.equal(error.code, "cursor_mismatch");
  assert.equal(error.reason, "index_rebuilt");
  assert.equal(error.httpStatus, 409);
  const plain = await api.errorFromResponse(new Response("spent", { status: 401 }));
  assert.equal(plain.code, "unauthorized");
});

test("api() sends the bearer header, repeats params and polls a 202", async () => {
  const calls = [];
  const replies = [
    new Response(JSON.stringify({ status: "running" }), { status: 202, headers: { "Retry-After": "0" } }),
    new Response(JSON.stringify({ status: "ready" }), { status: 200 }),
  ];
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    return replies.shift();
  };
  api.setSessionToken("tok");
  const pending = [];
  const doc = await api.api("artifact/analysis", { artifact: "a.jsonl", status: ["ok", "error"], q: null }, { onPending: (d) => pending.push(d.status) });
  assert.equal(doc.status, "ready");
  assert.deepEqual(pending, ["running"]);
  assert.equal(calls[0].url, "/api/v1/artifact/analysis?artifact=a.jsonl&status=ok&status=error");
  assert.equal(calls[0].init.headers.Authorization, "Bearer tok");
  assert.equal(calls[0].init.credentials, "omit");
});

test("api() rejects immediately if aborted during 202 onPending", async () => {
  const controller = new AbortController();
  globalThis.fetch = async () =>
    new Response(JSON.stringify({ status: "running" }), { status: 202, headers: { "Retry-After": "10" } });
  const started = Date.now();
  await assert.rejects(
    api.api("artifact/analysis", { artifact: "a.jsonl" }, {
      signal: controller.signal,
      onPending: () => controller.abort(),
    }),
    (err) => err?.name === "AbortError",
  );
  assert.ok(Date.now() - started < 500, "should not wait for Retry-After when already aborted");
});

test("nice ticks cover the range with round steps", () => {
  assert.deepEqual(charts.niceTicks(880), [0, 500, 1000]);
  assert.deepEqual(charts.niceTicks(1.56), [0, 0.5, 1, 1.5, 2]);
  assert.deepEqual(charts.niceTicks(0), [0]);
  // Subnormal nextafter(0, inf) from all-zero selections must terminate cleanly.
  assert.deepEqual(charts.niceTicks(Number.MIN_VALUE, 7), [0, Number.MIN_VALUE]);
  assert.deepEqual(charts.histogramEdges(Number.MIN_VALUE, 7), [0, Number.MIN_VALUE]);
});

test("the configure preview validates and builds a real CLI command", () => {
  const base = { engine: "vllm", baseUrl: "http://127.0.0.1:8000/v1", model: "m", tokenizer: "auto", arrival: "closed", concurrency: "1, 4", rate: "", inputTokens: "512", outputTokens: "128", requests: "10", warmup: "2", cacheState: "unspecified", sampler: "auto", stream: false, sloTtft: "500", sloE2e: "", output: "runs/r.jsonl", name: "" };
  assert.deepEqual(preview.validateConfig(base), {});
  assert.ok(preview.validateConfig({ ...base, baseUrl: "http://u:p@host/v1" }).baseUrl);
  assert.ok(preview.validateConfig({ ...base, model: " " }).model);
  assert.ok(preview.validateConfig({ ...base, concurrency: "1,x" }).concurrency);
  const command = preview.profileCommand(base).replace(/ \\\n {2}/g, " ");
  assert.match(command, /--concurrency 1,4 /);
  assert.match(command, /--no-stream/);
  assert.match(command, /--slo ttft:500/);
  assert.doesNotMatch(command, /--slo e2e/);
  const burst = { ...base, arrival: "burst", burstSize: "8", burstInterval: "1.5", model: "my model", output: "runs/my run.jsonl" };
  assert.deepEqual(preview.validateConfig(burst), {});
  const burstCmd = preview.profileCommand(burst).replace(/ \\\n {2}/g, " ");
  assert.match(burstCmd, /--arrival burst --burst-size 8 --burst-interval 1\.5/);
  assert.doesNotMatch(burstCmd, /--rate/);
  assert.match(burstCmd, /--model 'my model'/);
  assert.match(burstCmd, /--output 'runs\/my run\.jsonl'/);
  assert.ok(preview.validateConfig({ ...burst, burstSize: "0" }).burstSize);
});

test("the catalog's current value reads the summary at the metric's key", async () => {
  const { currentValue } = await import(`${STATIC}/view-sources.js`);
  const summary = {
    counts: { offered: 120 },
    failure: { share: 0.0417 },
    throughput: { output_tokens_per_second: 1534.2 },
    latency: { metrics: { "client.ttft": { successful: { p50: { value_ms: 410.2, n: 115 }, p95: { value_ms: 616.4, n: 115 } } } } },
  };
  assert.equal(currentValue(summary, { key: "counts.offered", unit: "requests", status: "indexed" }).text, "120");
  assert.equal(currentValue(summary, { key: "failure.share", unit: "ratio", status: "indexed" }).text, "4.2 %");
  assert.equal(currentValue(summary, { key: "throughput.output_tokens_per_second", unit: "tokens/s", status: "indexed" }).text, "1,534 tokens/s");
  const ttft = currentValue(summary, { key: "client.ttft", unit: "ms", status: "indexed" });
  assert.equal(ttft.text, "410.2 / 616.4 ms");
  assert.match(ttft.sub, /n=115/);
  assert.equal(currentValue(summary, { key: "server.ttft", unit: "ms", status: "not_indexed" }), null);
  assert.equal(currentValue(summary, { key: "request.gaps", unit: "ms", status: "indexed" }), null);
});

test("formatCode uppercases, drops separators and adds the dash", () => {
  assert.equal(auth.formatCode("k7qm4xd2"), "K7QM-4XD2");
  assert.equal(auth.formatCode(" k7 qm-4x d2 extra"), "K7QM-4XD2");
  assert.equal(auth.formatCode("k7q"), "K7Q");
  assert.equal(auth.formatCode("k7qm"), "K7QM");
  assert.equal(auth.formatCode(""), "");
});

test("histogramEdges are round, start at zero and leave the slowest to the tail", () => {
  assert.deepEqual(charts.histogramEdges(901.9), [0, 200, 400, 600, 800]);
  const edges = charts.histogramEdges(1347);
  assert.equal(edges[0], 0);
  assert.ok(edges[edges.length - 1] < 1347, "the maximum lands in the open tail bin");
  assert.deepEqual(charts.histogramEdges(0), [0, 1]);
  assert.deepEqual(charts.histogramEdges(null), [0, 1]);
});
