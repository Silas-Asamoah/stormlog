// Entry point: sign in, then route between views.

import { html, render, useEffect, useState } from "./vendor/preact-htm.js";
import { onApiEvent } from "./api.js";
import { currentInstance, forgetSession, formatCode, signIn, signInWithCode, SIGNED_OUT_MESSAGES } from "./auth.js";
import { useInterval, useResource, useRoute } from "./hooks.js";
import { navigate, parseHash } from "./router.js";
import { NoArtifact, Shell } from "./shell.js";
import { Button, Loading } from "./ui.js";
import { WorkspaceView } from "./view-workspace.js";
import { RequestsView } from "./view-requests.js";
import { CompareView } from "./view-compare.js";
import { SourcesView } from "./view-sources.js";
import { ExportView } from "./view-export.js";
import { PreviewView } from "./view-preview.js";

function SignedOut({ reason, onSignedIn }) {
  const [code, setCode] = useState("");
  const [state, setState] = useState({ busy: false, error: null, locked: reason === "code_locked" });
  const submit = async (event) => {
    event.preventDefault();
    if (code.replace("-", "").length !== 8) {
      setState({ ...state, error: "The code has 8 characters, like K7QM-4XD2." });
      return;
    }
    setState({ ...state, busy: true, error: null });
    try {
      onSignedIn(await signInWithCode(code));
    } catch (error) {
      const locked = error?.code === "code_locked";
      const left = error?.details?.attempts_left;
      setCode("");
      setState({
        busy: false,
        locked,
        error: locked
          ? null
          : error?.code === "code_invalid"
            ? `That code is wrong, used or expired. ${left} ${left === 1 ? "try" : "tries"} left before every code is voided.`
            : error?.message || "Signing in failed.",
      });
    }
  };
  return html`<div class="signed-out">
    <div class="signed-out-card">
      <span class="brand-lockup">
        <img class="brand-mark" src="/static/logo.png" alt="" width="22" height="22" />
        Stormlog <span class="brand-product">Studio</span>
      </span>
      <h1>Sign in to Studio</h1>
      <p>${SIGNED_OUT_MESSAGES[state.locked ? "code_locked" : reason] || SIGNED_OUT_MESSAGES.unexpected}</p>
      ${!state.locked &&
      html`<form class="code-form" onSubmit=${submit} noValidate>
        <label class="field-label" for="signin-code">Sign-in code</label>
        <div class="code-row">
          <input
            id="signin-code"
            class="input code-input"
            value=${code}
            onInput=${(e) => setCode(formatCode(e.currentTarget.value))}
            autocomplete="one-time-code"
            autocapitalize="characters"
            spellcheck="false"
            inputmode="text"
            placeholder="XXXX-XXXX"
            aria-describedby="signin-help${state.error ? " signin-error" : ""}"
            aria-invalid=${state.error ? "true" : null}
            autofocus
          />
          <${Button} variant="primary" type="submit" disabled=${state.busy}>${state.busy ? "Signing in…" : "Sign in"}</${Button}>
        </div>
        ${state.error && html`<p id="signin-error" class="field-error" role="alert">${state.error}</p>`}
        <p id="signin-help" class="subtle">It is on the <code>Code</code> line Studio printed, and works once, for 10 minutes.</p>
      </form>`}
      <p>${state.locked ? "Run this where Studio is running for a new code:" : "No code, or it expired? Run this where Studio is running:"}</p>
      <pre class="command"><code>stormlog studio url</code></pre>
      <p class="subtle">It prints a new link to open and a new code. Sign-in links carry a one-time token in the part after <code>#</code>, which the browser never sends to a server or a log.</p>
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
    let active = true;
    const run = () => {
      signIn().then((next) => {
        if (active) setAuth(next);
      });
    };
    run();
    // Pasting a new `#/auth?t=...` launch URL into an open tab fires hashchange
    // without reloading; re-run signIn() so the token is traded and stripped.
    const onHashChange = () => {
      if (parseHash(location.hash).view === "auth") {
        setAuth({ state: "pending" });
        run();
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => {
      active = false;
      window.removeEventListener("hashchange", onHashChange);
    };
  }, []);
  const signOut = (reason) => {
    forgetSession();
    setAuth({ state: "signed_out", reason });
  };
  if (auth.state === "pending") {
    return html`<div class="boot"><${Loading} label="Signing in to Studio" /></div>`;
  }
  if (auth.state === "signed_out") return html`<${SignedOut} reason=${auth.reason} onSignedIn=${setAuth} />`;
  return html`<${SignedIn} instanceId=${auth.instanceId} onSignedOut=${signOut} />`;
}

render(html`<${App} />`, document.getElementById("app"));
