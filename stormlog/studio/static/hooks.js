// Small state hooks shared by the views.

import { createContext, useCallback, useContext, useEffect, useRef, useState } from "./vendor/preact-htm.js";
import { api } from "./api.js";
import { parseHash } from "./router.js";

export function useRoute() {
  const [route, setRoute] = useState(() => parseHash(location.hash));
  useEffect(() => {
    const update = () => setRoute(parseHash(location.hash));
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return route;
}

// Fetches `route` with `params` whenever `key` changes. `key` null skips
// the fetch. While the next document loads, the previous one stays visible
// (`stale` is true) so filters never flash the page empty, but only within
// one `scope` (an artifact path): data never leaks across artifacts.
// `pollMs(data)` returning a number refetches after that delay.
export function useResource(key, route, params, { pollMs, onPending, scope = null } = {}) {
  const [state, setState] = useState({ data: null, error: null, loading: key != null, key: null, scope });
  const [tick, setTick] = useState(0);
  const paramsRef = useRef(params);
  paramsRef.current = params;
  const pollRef = useRef(pollMs);
  pollRef.current = pollMs;
  const pendingRef = useRef(onPending);
  pendingRef.current = onPending;

  useEffect(() => {
    if (key == null) {
      setState({ data: null, error: null, loading: false, key: null, scope });
      return undefined;
    }
    const controller = new AbortController();
    let timer = null;
    setState((previous) => (previous.scope === scope ? { ...previous, loading: true, pending: null } : { data: null, error: null, loading: true, key: null, scope }));
    api(route, paramsRef.current, {
      signal: controller.signal,
      onPending: (document) => {
        if (controller.signal.aborted) return;
        pendingRef.current?.(document);
        setState((previous) => ({ ...previous, pending: document, scope }));
      },
    })
      .then((data) => {
        if (controller.signal.aborted) return;
        setState({ data, error: null, loading: false, pending: null, key, scope });
        const delay = pollRef.current?.(data);
        if (typeof delay === "number") timer = setTimeout(() => setTick((n) => n + 1), delay);
      })
      .catch((error) => {
        if (controller.signal.aborted || error?.name === "AbortError") return;
        setState((previous) => ({ data: previous.key === key ? previous.data : null, error, loading: false, pending: null, key, scope }));
        if (pollRef.current && (error?.code === "busy" || error?.code === "disconnected")) {
          timer = setTimeout(() => setTick((n) => n + 1), 3000);
        }
      });
    return () => {
      controller.abort();
      if (timer) clearTimeout(timer);
    };
  }, [key, route, tick]);

  const reload = useCallback(() => setTick((n) => n + 1), []);
  const sameScope = state.scope === scope;
  return {
    data: sameScope ? state.data : null,
    error: sameScope ? state.error : null,
    loading: state.loading,
    pending: sameScope ? state.pending || null : null,
    // Data from another key is stale too: the effect that starts loading runs
    // after the first render with the new key.
    stale: sameScope && state.data != null && (state.loading || state.key !== key),
    reload,
  };
}

export function useDebounced(value, delay) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return debounced;
}

// Width of an element, for charts drawn in pixels. Uses a callback ref so
// ResizeObserver attaches even when a chart renders null on its first mount.
export function useWidth(fallback = 600) {
  const [node, setNode] = useState(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    if (!node) return undefined;
    const observer = new ResizeObserver(([entry]) => {
      const next = Math.round(entry.contentRect.width);
      if (next > 0) setWidth(next);
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [node]);
  return [setNode, width];
}

export function useInterval(callback, delay) {
  const saved = useRef(callback);
  saved.current = callback;
  useEffect(() => {
    if (delay == null) return undefined;
    const id = setInterval(() => saved.current(), delay);
    return () => clearInterval(id);
  }, [delay]);
}

// The open artifact's document, shared by every artifact view. It is
// re-read every 2 s while the index builds or the file grows, and its
// `generation` keys the views' fetches so they refresh with the index.
export const ArtifactContext = createContext(null);

export function useArtifact() {
  return useContext(ArtifactContext);
}

// The key that refreshes an artifact view's fetches: it changes with the
// index and its generation. Null while the artifact document is loading,
// and, unless `anyState`, for a failed index: only the artifact,
// capabilities, sources, analysis, line and evidence routes serve one.
export function indexKey(artifactDoc, { anyState = false } = {}) {
  const artifact = artifactDoc?.artifact;
  if (!artifact) return null;
  if (artifact.status === "failed" && !anyState) return null;
  return `${artifact.index_id}:${artifact.generation}:${artifact.status}`;
}
