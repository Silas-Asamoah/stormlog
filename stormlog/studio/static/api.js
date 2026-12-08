// The one place that talks to Studio's API. Every call sends the session
// token as a bearer header (never in a URL), and every failure comes back
// as a StudioError built from the server's stormlog.studio.error document.

import { buildQuery } from "./router.js";

export const API_BASE = "/api/v1";

let sessionToken = null;
const listeners = new Set();

export function setSessionToken(token) {
  sessionToken = token;
}

// "unauthorized" (the token died) and "disconnected" (no answer) events,
// so the shell can show one sign-in or reconnect state for the whole page.
export function onApiEvent(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function emit(type, detail) {
  for (const listener of listeners) listener(type, detail);
}

export class StudioError extends Error {
  constructor({ code, message, httpStatus = 0, field = null, details = null }) {
    super(message || code);
    this.name = "StudioError";
    this.code = code;
    this.httpStatus = httpStatus;
    this.field = field;
    this.details = details || {};
  }

  get reason() {
    return this.details.reason || null;
  }
}

// Turns any non-2xx response into a StudioError. A body that is not an
// error document (a proxy page, a plain-text ticket refusal) keeps the
// HTTP status and a generic message.
export async function errorFromResponse(response) {
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  const error = body && body.format === "stormlog.studio.error" ? body.error : null;
  if (error) {
    return new StudioError({
      code: error.code,
      message: error.message,
      httpStatus: error.http_status || response.status,
      field: error.field,
      details: error.details,
    });
  }
  return new StudioError({
    code: response.status === 401 ? "unauthorized" : "http_error",
    message: `Studio answered HTTP ${response.status}.`,
    httpStatus: response.status,
  });
}

function sleep(ms, signal) {
  if (signal?.aborted) return Promise.reject(new DOMException("Aborted", "AbortError"));
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

// GET (or POST with `body`) one API route. `params` is an object whose
// array values repeat the key. A 202 (the analysis route while it runs) is
// polled after Retry-After until the document settles, unless `poll` is
// false; `onPending` sees each 202 document.
export async function api(route, params = {}, options = {}) {
  const { signal, body, text = false, poll = true, onPending } = options;
  const query = buildQuery(params);
  const url = `${API_BASE}/${route}${query ? `?${query}` : ""}`;
  const headers = { Accept: text ? "text/plain" : "application/json" };
  if (sessionToken) headers.Authorization = `Bearer ${sessionToken}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";

  for (;;) {
    let response;
    try {
      response = await fetch(url, {
        method: body === undefined ? "GET" : "POST",
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        signal,
        cache: "no-store",
        credentials: "omit",
      });
    } catch (cause) {
      if (cause?.name === "AbortError") throw cause;
      emit("disconnected");
      throw new StudioError({
        code: "disconnected",
        message: "Studio did not answer. Is `stormlog studio` still running?",
      });
    }
    if (response.status === 401) {
      const error = await errorFromResponse(response);
      if (route !== "session") emit("unauthorized", error);
      throw error;
    }
    if (!response.ok) throw await errorFromResponse(response);
    emit("connected");
    if (text) return response.text();
    const document = await response.json();
    if (response.status !== 202 || !poll) return document;
    onPending?.(document);
    const retry = Number(response.headers.get("Retry-After")) || 2;
    await sleep(Math.min(Math.max(retry, 1), 10) * 1000, signal);
  }
}

// A single-use URL for the two routes a navigation must open (downloads
// and raw lines), which cannot carry the bearer header.
export async function ticketUrl(route, params = {}) {
  const document = await api("tickets", {}, {
    body: { route: `${API_BASE}/${route}`, query: buildQuery(params) },
  });
  return document.url;
}

// Starts a ticketed download without leaving the page.
export async function download(route, params = {}, filename = "") {
  const url = await ticketUrl(route, params);
  const link = document.createElement("a");
  link.href = url;
  link.rel = "noopener";
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
}
