// Hash routes. The server serves index.html only at "/", so every page is
// "#/<view>?<query>", and the query is the view's whole state: a copied URL
// reopens the same artifact, filters, selection and window.

export const VIEWS = ["workspace", "requests", "compare", "sources", "export", "preview"];

export function parseHash(hash) {
  const raw = (hash || "").replace(/^#/, "");
  const [pathPart, queryPart = ""] = raw.split(/\?(.*)/s);
  const segments = pathPart.split("/").filter(Boolean);
  return {
    view: segments[0] || "",
    sub: segments[1] || "",
    query: new URLSearchParams(queryPart),
  };
}

// Entries with null, undefined or "" are left out; arrays repeat the key.
export function buildQuery(params) {
  const query = new URLSearchParams();
  const entries = params instanceof URLSearchParams ? [...params] : Object.entries(params || {});
  for (const [key, value] of entries) {
    const values = Array.isArray(value) ? value : [value];
    for (const item of values) {
      if (item === null || item === undefined || item === "") continue;
      query.append(key, String(item));
    }
  }
  return query.toString();
}

export function buildHash(view, params, sub = "") {
  const query = buildQuery(params);
  const path = sub ? `#/${view}/${sub}` : `#/${view}`;
  return query ? `${path}?${query}` : path;
}

// A server route such as "/requests?artifact=x" (from `stormlog studio FILE`
// or `stormlog studio url ROUTE`) becomes this page's hash.
export function hashForServerRoute(route) {
  if (typeof route !== "string" || !route.startsWith("/")) return "#/workspace";
  const [path, query = ""] = route.split(/\?(.*)/s);
  const segments = path.replace(/^\/+|\/+$/g, "").split("/").filter(Boolean);
  const name = segments[0] || "";
  const sub = segments[1] || "";
  const aliases = { cases: "compare", comparison: "compare", "": "workspace" };
  const view = aliases[name] ?? name;
  if (!VIEWS.includes(view)) return "#/workspace";
  const base = sub ? `#/${view}/${sub}` : `#/${view}`;
  return query ? `${base}?${query}` : base;
}

// Copies `query` with `changes` applied: null removes a key, an array
// replaces every value of it.
export function withChanges(query, changes) {
  const next = new URLSearchParams(query);
  for (const [key, value] of Object.entries(changes)) {
    next.delete(key);
    const values = Array.isArray(value) ? value : [value];
    for (const item of values) {
      if (item === null || item === undefined || item === "") continue;
      next.append(key, String(item));
    }
  }
  return next;
}

export function navigate(view, params, { replace = false, sub = "" } = {}) {
  const hash = buildHash(view, params, sub);
  if (hash === location.hash) return;
  if (replace) {
    history.replaceState(null, "", hash);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  } else {
    location.hash = hash;
  }
}
