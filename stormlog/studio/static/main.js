// Entry point: sign in, then route between views.

import { html, render, useEffect, useState } from "./vendor/preact-htm.js";
import { onApiEvent } from "./api.js";
import { currentInstance, forgetSession, signIn, SIGNED_OUT_MESSAGES } from "./auth.js";
import { useInterval, useResource, useRoute } from "./hooks.js";
import { navigate } from "./router.js";
import { NoArtifact, Shell } from "./shell.js";
import { Loading } from "./ui.js";
import { WorkspaceView } from "./view-workspace.js";
import { RequestsView } from "./view-requests.js";
import { CompareView } from "./view-compare.js";
import { SourcesView } from "./view-sources.js";
import { ExportView } from "./view-export.js";
import { PreviewView } from "./view-preview.js";

function SignedOut({ reason }) {
  return html`<div class="signed-out">
    <div class="signed-out-card">
      <span class="brand-lockup">
        <svg class="brand-mark" viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path d="M11.5 1.5 4 11h5l-1.5 7.5L15 9h-5z" /></svg>
        Stormlog <span class="brand-product">Studio</span>
      </span>
      <h1>Sign in with a fresh link</h1>
      <p>${SIGNED_OUT_MESSAGES[reason] || SIGNED_OUT_MESSAGES.unexpected}</p>
      <p>Run this where Studio is running, then open the URL it prints:</p>
      <pre class="command"><code>stormlog studio url</code></pre>
      <p class="subtle">Sign-in links carry a one-time token in the part after <code>#</code>, which the browser never sends to a server or a log.</p>
    </div>
  </div>`;
}

function Router({ route }) {
  const hasArtifact = Boolean(route.query.get("artifact"));
  switch (route.view) {
    case "requests":
      return hasArtifact ? html`<${RequestsView} route=${route} />` : html`<${NoArtifact} what="Requests" />`;
    case "compare":
      return hasArtifact ? html`<${CompareView} route=${route} />` : html`<${NoArtifact} what="Case comparison" />`;
    case "sources":
      return hasArtifact ? html`<${SourcesView} route=${route} />` : html`<${NoArtifact} what="Sources and availability" />`;
    case "export":
      return hasArtifact ? html`<${ExportView} route=${route} />` : html`<${NoArtifact} what="Export review" />`;
    case "preview":
      return html`<${PreviewView} route=${route} />`;
    default:
      return html`<${WorkspaceView} route=${route} />`;
  }
}

function SignedIn({ instanceId, onSignedOut }) {
  const route = useRoute();
  const server = useResource("server", "server", {});
  const [connection, setConnection] = useState("connected");

  useEffect(
    () =>
      onApiEvent((type) => {
        if (type === "unauthorized") onSignedOut("unauthorized");
        if (type === "disconnected") setConnection("disconnected");
        if (type === "connected") setConnection("connected");
      }),
    [],
  );

  // A health check every 5 s while disconnected (15 s otherwise) finds a
  // restarted Studio, whose new instance ID means this session is dead.
  useInterval(
    async () => {
      try {
        const id = await currentInstance();
        if (id !== instanceId) onSignedOut("restarted");
        else setConnection("connected");
      } catch {
        setConnection((current) => (current === "connected" ? "disconnected" : "reconnecting"));
      }
    },
    connection === "connected" ? 15000 : 5000,
  );

  useEffect(() => {
    if (!route.view) navigate("workspace", {}, { replace: true });
  }, [route.view]);

  return html`<${Shell} route=${route} server=${server.data} connection=${connection}>
    <${Router} route=${route} />
  </${Shell}>`;
}

function App() {
  const [auth, setAuth] = useState({ state: "pending" });
  useEffect(() => {
    signIn().then(setAuth);
  }, []);
  const signOut = (reason) => {
    forgetSession();
    setAuth({ state: "signed_out", reason });
  };
  if (auth.state === "pending") {
    return html`<div class="boot"><${Loading} label="Signing in to Studio" /></div>`;
  }
  if (auth.state === "signed_out") return html`<${SignedOut} reason=${auth.reason} />`;
  return html`<${SignedIn} instanceId=${auth.instanceId} onSignedOut=${signOut} />`;
}

render(html`<${App} />`, document.getElementById("app"));
