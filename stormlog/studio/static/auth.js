// Sign-in. The launch URL carries a one-time bootstrap token in its
// fragment (#/auth?t=...). The page trades it once for a session token,
// removes it from the address bar and keeps the session token in
// localStorage for this Studio instance, so new tabs and deep links work.

import { api, setSessionToken, StudioError } from "./api.js";
import { hashForServerRoute, parseHash } from "./router.js";

const STORAGE_PREFIX = "stormlog.studio.session:";

function storageKey() {
  return `${STORAGE_PREFIX}${location.host}`;
}

function readStored() {
  try {
    const value = JSON.parse(localStorage.getItem(storageKey()) || "null");
    if (value && typeof value.token === "string" && typeof value.instanceId === "string")
      return value;
  } catch {
    // A corrupt entry is the same as none.
  }
  return null;
}

function store(token, instanceId) {
  try {
    localStorage.setItem(storageKey(), JSON.stringify({ token, instanceId }));
  } catch {
    // Storage may be off (private mode): this tab still works.
  }
}

export function forgetSession() {
  setSessionToken(null);
  try {
    localStorage.removeItem(storageKey());
  } catch {
    // Nothing stored.
  }
}

export async function currentInstance() {
  const health = await api("health");
  return health.instance_id;
}

// Resolves to {state: "signed_in", instanceId} or {state: "signed_out",
// reason}. Never throws for an expected failure.
export async function signIn() {
  const { view, query } = parseHash(location.hash);
  if (view === "auth") {
    const bootstrap = query.get("t");
    const target = hashForServerRoute(query.get("route") || "/workspace");
    // Drop the token from the address bar and history before anything else.
    history.replaceState(null, "", target);
    if (!bootstrap) return { state: "signed_out", reason: "missing_bootstrap" };
    try {
      const session = await api("session", {}, { body: { bootstrap } });
      setSessionToken(session.session_token);
      store(session.session_token, session.instance_id);
      return { state: "signed_in", instanceId: session.instance_id };
    } catch (error) {
      return { state: "signed_out", reason: errorReason(error) };
    }
  }

  const stored = readStored();
  if (!stored) return { state: "signed_out", reason: "no_session" };
  try {
    const instanceId = await currentInstance();
    if (instanceId !== stored.instanceId) {
      forgetSession();
      return { state: "signed_out", reason: "restarted" };
    }
    setSessionToken(stored.token);
    return { state: "signed_in", instanceId };
  } catch (error) {
    return { state: "signed_out", reason: errorReason(error) };
  }
}

// Signs in with the short code Studio prints beside the plain address.
// Resolves to {state: "signed_in", instanceId} or throws the StudioError
// (code_invalid with details.attempts_left, or code_locked).
export async function signInWithCode(code) {
  const session = await api("session", {}, { body: { code } });
  setSessionToken(session.session_token);
  store(session.session_token, session.instance_id);
  return { state: "signed_in", instanceId: session.instance_id };
}

// Formats typed input as XXXX-XXXX: uppercase, dash after four.
export function formatCode(text) {
  const kept = text.toUpperCase().replace(/[^0-9A-Z]/g, "").slice(0, 8);
  return kept.length > 4 ? `${kept.slice(0, 4)}-${kept.slice(4)}` : kept;
}

function errorReason(error) {
  if (error instanceof StudioError) return error.code;
  return "unexpected";
}

export const SIGNED_OUT_MESSAGES = {
  missing_bootstrap: "This sign-in link has no token.",
  bootstrap_invalid: "This sign-in link was already used or has expired. Links work once, for 10 minutes.",
  code_locked: "Too many wrong codes, so every code was voided.",
  no_session: "Type the code Studio printed when it started.",
  restarted: "Studio restarted, so the saved session ended.",
  unauthorized: "The session ended. Sessions expire after 12 hours without a request.",
  disconnected: "Studio is not answering at this address.",
  unexpected: "Signing in failed unexpectedly.",
};
