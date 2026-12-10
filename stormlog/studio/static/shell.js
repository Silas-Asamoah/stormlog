// The app frame: navigation, the open artifact, its status banners, and the
// connection state. Views render inside <main>.

import { html, useEffect, useMemo, useRef } from "./vendor/preact-htm.js";
import { ArtifactContext, useResource } from "./hooks.js";
import { buildHash, navigate } from "./router.js";
import { fmtBytes, fmtCount, fmtPercent, reasonText } from "./format.js";
import { Banner, Button, Icon, Select } from "./ui.js";

const INVESTIGATE = [
  { view: "requests", label: "Requests", icon: "requests" },
  { view: "compare", label: "Compare", icon: "compare" },
  { view: "sources", label: "Sources", icon: "sources" },
  { view: "export", label: "Export", icon: "export" },
];

const OPERATE = [
  { sub: "configure", label: "Configure run", icon: "configure" },
  { sub: "live", label: "Live run", icon: "live" },
  { sub: "recorder", label: "Recorder", icon: "recorder" },
  { sub: "adapters", label: "Adapters", icon: "adapters" },
];

// The artifact document, re-read every 2 s while the index builds or the
// file grows, so status, cases and generation stay current.
function useArtifactDocument(path) {
  return useResource(path ? `artifact:${path}` : null, "artifact", { artifact: path }, {
    scope: path,
    pollMs: (doc) => {
      const artifact = doc?.artifact;
      if (!artifact) return null;
      if (artifact.status === "building" || artifact.growing || !artifact.terminal) return 2000;
      return null;
    },
  });
}

function NavLink({ href, active, icon, children, badge = null }) {
  const label = typeof children === "string" ? children : null;
  return html`<a class="nav-link" href=${href} aria-current=${active ? "page" : null} aria-label=${label} title=${label}>
    <${Icon} name=${icon} />
    <span>${children}</span>
    ${badge && html`<span class="nav-badge">${badge}</span>`}
  </a>`;
}

function ArtifactPicker({ path }) {
  const items = useResource("picker", "workspace/items", { kind: "inference_artifact", limit: 200 });
  const options = useMemo(() => {
    const list = (items.data?.items || []).map((item) => ({ value: item.path, label: item.path }));
    if (path && !list.some((option) => option.value === path)) list.unshift({ value: path, label: path });
    return [{ value: "", label: list.length ? "Choose an artifact…" : "No artifacts found", disabled: true }, ...list];
  }, [items.data, path]);
  return html`<div class="artifact-picker">
    <${Icon} name="file" />
    <${Select}
      aria-label="Open artifact"
      value=${path || ""}
      options=${options}
      onChange=${(value) => navigate("requests", { artifact: value })}
    />
  </div>`;
}

function IndexBanner({ artifactDoc }) {
  const { data, error } = artifactDoc;
  if (error) {
    return html`<${Banner}
      tone="bad"
      title="This artifact cannot be opened"
      action=${html`<${Button} variant="ghost" onClick=${artifactDoc.reload}>Retry</${Button}>`}
    >${error.message}</${Banner}>`;
  }
  if (!data) return null;
  const { artifact, index, warnings } = data;
  const banners = [];
  if (artifact.status === "building") {
    const share = index?.progress;
    banners.push(html`<${Banner} tone="info" icon="refresh" title="Indexing">
      ${share == null ? `${fmtBytes(index?.bytes_read || 0)} read` : `${fmtPercent(share, 0)}% of ${fmtBytes(index.size)} read`}.
      Views fill in as soon as the index is ready.
    </${Banner}>`);
  }
  if (artifact.status === "failed") {
    const failure = index?.failure;
    banners.push(html`<${Banner} tone="bad" title="Studio cannot serve this artifact">
      ${failure === "internal" ? "Indexing stopped on an internal error; the server log has the details." : reasonText(failure) || "The index failed."}
    </${Banner}>`);
  }
  for (const warning of warnings || []) {
    banners.push(html`<${Banner} tone="warn" title=${warning.code.replace(/_/g, " ")}>${warning.message}</${Banner}>`);
  }
  if (!banners.length) return null;
  return html`<div class="banners">${banners}</div>`;
}

function ConnectionBadge({ connection }) {
  const label = connection === "connected" ? "Connected" : connection === "reconnecting" ? "Reconnecting" : "Disconnected";
  return html`<span class=${`connection is-${connection}`} role="status" aria-live="polite">
    <span class="dot" aria-hidden="true"></span>${label}
  </span>`;
}

export function Shell({ route, server, connection, children }) {
  const path = route.query.get("artifact") || "";
  const artifactDoc = useArtifactDocument(path);
  const mainRef = useRef(null);

  // Move focus to the page heading on view change, for keyboard and screen
  // reader users; filters and selection inside a view do not move it.
  const viewKey = `${route.view}/${route.sub}`;
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    mainRef.current?.querySelector("h1")?.focus({ preventScroll: false });
  }, [viewKey]);

  // The phone Operate menu is a <details>: close it on an outside tap or Escape.
  useEffect(() => {
    const close = (event) => {
      const open = document.querySelector(".nav-more[open]");
      if (!open) return;
      if (event.type === "keydown" ? event.key === "Escape" : !open.contains(event.target)) {
        open.removeAttribute("open");
        if (event.type === "keydown") open.querySelector("summary")?.focus();
      }
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, []);

  const carry = new URLSearchParams(route.query);
  carry.delete("baseline");
  carry.delete("tab");
  const hrefFor = (view) => buildHash(view, path ? carry : {});
  const session = artifactDoc.data?.session;
  const status = artifactDoc.data?.artifact?.status;

  const skipToMain = (event) => {
    event.preventDefault();
    mainRef.current?.focus();
  };

  return html`<${ArtifactContext.Provider} value=${{ path, doc: artifactDoc }}>
    <a class="skip-link" href="#main" onClick=${skipToMain}>Skip to content</a>
    <div class="app">
      <aside class="sidebar" aria-label="Studio">
        <a class="brand" href="#/workspace" aria-label="Stormlog Studio, workspace">
          <img class="brand-mark" src="/static/logo.png" alt="" width="22" height="22" />
          <span class="brand-name">Stormlog</span>
          <span class="brand-product">Studio</span>
        </a>
        <nav class="nav" aria-label="Views">
          <${NavLink} href="#/workspace" active=${route.view === "workspace"} icon="workspace">Workspace</${NavLink}>
          <p class="nav-group">Investigate</p>
          ${INVESTIGATE.map(
            (item) => html`<${NavLink} href=${hrefFor(item.view)} active=${route.view === item.view} icon=${item.icon}>${item.label}</${NavLink}>`,
          )}
          <p class="nav-group">Operate <span class="nav-group-note">preview</span></p>
          ${OPERATE.map(
            (item) => html`<${NavLink}
              href=${buildHash("preview", path ? { artifact: path } : {}, item.sub)}
              active=${route.view === "preview" && route.sub === item.sub}
              icon=${item.icon}
            >${item.label}</${NavLink}>`,
          )}
          <details class="nav-more" key=${`more:${route.view}:${route.sub || ""}`}>
            <summary class=${`nav-link ${route.view === "preview" ? "is-active" : ""}`} aria-label="Operate previews">
              <${Icon} name="configure" />
              <span>Operate</span>
            </summary>
            <div class="nav-more-sheet">
              <p class="nav-group">Operate <span class="nav-group-note">preview</span></p>
              ${OPERATE.map(
                (item) => html`<${NavLink}
                  href=${buildHash("preview", path ? { artifact: path } : {}, item.sub)}
                  active=${route.view === "preview" && route.sub === item.sub}
                  icon=${item.icon}
                >${item.label}</${NavLink}>`,
              )}
            </div>
          </details>
        </nav>
        <div class="sidebar-foot">
          <${ConnectionBadge} connection=${connection} />
          <span class="mono subtle">${server ? `v${server.version} · API ${server.api_version}` : ""}</span>
        </div>
      </aside>
      <div class="frame">
        <header class="topbar">
          <a class="topbar-mark" href="#/workspace" aria-label="Stormlog Studio, workspace"><img src="/static/logo.png" alt="" width="24" height="24" /></a>
          <${ArtifactPicker} path=${path} />
          ${session &&
          html`<p class="topbar-meta">
            <span class="mono">${session.session_id?.slice(0, 8)}</span>
            <span>${session.status || "status unknown"}</span>
            ${artifactDoc.data?.cases && html`<span>${fmtCount(artifactDoc.data.cases.length)} cases</span>`}
            ${status && status !== "ready" && html`<span class=${`index-state is-${status}`}>${status}</span>`}
          </p>`}
          <div class="topbar-actions">
            ${path && status !== "failed" && route.view !== "export" &&
            html`<${Button} variant="primary" icon="export" aria-label="Export filtered requests" title="Export filtered requests" onClick=${() => navigate("export", carry)}>Export filtered requests</${Button}>`}
          </div>
        </header>
        ${connection !== "connected" &&
        html`<div class="banners"><${Banner} tone="bad" title="Studio is not answering">
          Views keep their last data. Studio reconnects on its own when the server is back; a stopped server needs
          <code>stormlog studio</code> again.
        </${Banner}></div>`}
        ${path && route.view !== "workspace" && route.view !== "preview" && html`<${IndexBanner} artifactDoc=${artifactDoc} />`}
        <main id="main" ref=${mainRef} tabindex="-1">
          ${children}
          <footer class="app-footer">
            <span>Stormlog · client timings retain their original scope</span>
            <a href="https://github.com/Silas-Asamoah/stormlog/issues/227" target="_blank" rel="noreferrer">Implementation issue #227</a>
          </footer>
        </main>
      </div>
    </div>
  </${ArtifactContext.Provider}>`;
}

export function NoArtifact({ what }) {
  return html`<div class="page">
    <header class="page-head"><h1 tabindex="-1">${what}</h1></header>
    <div class="empty-state wide">
      <${Icon} name="file" size=${20} />
      <h3>Open an artifact to start</h3>
      <p>Choose a Stormlog inference artifact from the workspace or the picker above. Studio reads it locally; nothing is uploaded.</p>
      <a class="btn btn-default" href="#/workspace"><span>Browse the workspace</span></a>
    </div>
  </div>`;
}
