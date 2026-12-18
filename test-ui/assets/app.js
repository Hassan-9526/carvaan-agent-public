"use strict";

// Carvaan agent test & demo UI. Mirrors what the Flutter app should do with the
// /ai/agent/* contract (docs/carvaan_agent_api.md): chat bubbles, tappable
// suggestion chips (last reply only), a draft card while details are missing, a
// Confirm card with the code-built summary and warnings, 👍/👎 per reply, and a
// Retry that resends the same message_id. Text from the model or from trip data
// is only ever set with textContent (never innerHTML): trip names can carry
// prompt-injection text.

const $ = (selector) => document.querySelector(selector);

const STORE = {
  session: "carvaan.session",
  token: "carvaan.token",
  mode: "carvaan.mode",
  location: "carvaan.location",
  lat: "carvaan.lat",
  lng: "carvaan.lng",
  time: "carvaan.time",
};

const EXAMPLES = [
  "Plan a ride from Islamabad to Murree this Saturday at 7am",
  "Plan a Murree ride this Sunday at 8am with Ali",
  "kal subha 7 baje islamabad se murree jana hai",
  "plan a ride from islamabad to skardu this saturday at 5am",
  "show my trips",
  "remove the bookmark from the Naran ride",
  "Change my Naran Weekend Ride to start at 8am",
  "What should I pack for a winter ride to Murree?",
];

const FEEDBACK_REASONS = [
  ["", "Why? (optional)"],
  ["wrong_info", "Wrong info"],
  ["unsafe", "Unsafe"],
  ["didnt_understand", "Didn't understand"],
  ["wrong_language", "Wrong language"],
  ["too_slow", "Too slow"],
  ["other", "Other"],
];

const MISSING_LABELS = {
  name: "trip name",
  start_location_cordinates: "start place",
  end_location_cordinates: "destination",
  trip_start_date: "date",
  trip_start_time: "start time",
};

const ACTION_LABELS = {
  create_trip: "Create trip",
  edit_trip: "Update trip",
  join_trip: "Join trip",
  bookmark_trip: "Bookmark",
};

const state = {
  sessionId: localStorage.getItem(STORE.session),
  busy: false,
  config: {},
};

// --- Small helpers ------------------------------------------------------------------

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "text") node.textContent = value;
    else if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of [].concat(children)) {
    if (child === undefined || child === null || child === false || child === "") continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function newId() {
  const id = window.crypto && crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  return id.replace(/[^A-Za-z0-9._:-]/g, "");
}

function scrollDown() {
  const box = $("#messages");
  box.scrollTop = box.scrollHeight;
}

function errorMessage(result) {
  const data = result.data || {};
  if (data.errors && data.errors.error) return data.errors.error;
  if (typeof data.message === "string" && data.message) return data.message;
  if (typeof data.detail === "string") return data.detail;
  return result.status ? `Request failed (HTTP ${result.status}).` : "Network error.";
}

// --- HTTP -------------------------------------------------------------------------------

async function call(method, path, body, debug = false) {
  const requestId = `ui-${newId()}`;
  const headers = { "X-Request-ID": requestId };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const token = $("#token").value.trim();
  if (token) headers.Authorization = `Bearer ${token}`;
  const started = performance.now();
  let response;
  try {
    response = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  } catch (error) {
    const result = { ok: false, status: 0, data: { message: `Network error: ${error.message}` }, ms: 0, requestId };
    if (debug) showDebug(method, path, body, result);
    return result;
  }
  const raw = await response.text();
  let data = null;
  try {
    data = raw ? JSON.parse(raw) : null;
  } catch {
    data = { raw };
  }
  const result = {
    ok: response.ok,
    status: response.status,
    data,
    ms: Math.round(performance.now() - started),
    requestId: response.headers.get("X-Request-ID") || requestId,
    retryAfter: Number(response.headers.get("Retry-After")) || null,
  };
  if (debug) showDebug(method, path, body, result);
  return result;
}

const agent = (method, path, body, debug = false) => call(method, `/api/ai/agent/${path}`, body, debug);

function showDebug(method, path, body, result) {
  $("#debugOut").textContent = [
    `${method} ${path}`,
    `status ${result.status} · ${result.ms} ms · request id ${result.requestId}`,
    "",
    "Request:",
    body === undefined ? "(none)" : JSON.stringify(body, null, 2),
    "",
    "Response:",
    JSON.stringify(result.data, null, 2),
  ].join("\n");
}

// --- Settings -------------------------------------------------------------------------

function currentLocation() {
  const preset = $("#locationPreset").value;
  if (preset === "none") return null;
  if (preset === "custom") {
    const lat = parseFloat($("#lat").value);
    const lng = parseFloat($("#lng").value);
    return Number.isFinite(lat) && Number.isFinite(lng) ? [lat, lng] : null;
  }
  return preset.split(",").map(Number);
}

function requestContext() {
  const context = {};
  const location = currentLocation();
  if (location) {
    context.latitude = location[0];
    context.longitude = location[1];
  }
  const time = $("#timeOverride").value;
  // No timezone: the backend reads it as Pakistan time (UTC+5).
  if (time) context.current_time = time.length === 16 ? `${time}:00` : time;
  return context;
}

function restoreSettings() {
  $("#token").value = localStorage.getItem(STORE.token) || "";
  $("#mode").value = localStorage.getItem(STORE.mode) || "auto";
  $("#locationPreset").value = localStorage.getItem(STORE.location) || "33.6844,73.0479";
  $("#lat").value = localStorage.getItem(STORE.lat) || "";
  $("#lng").value = localStorage.getItem(STORE.lng) || "";
  $("#timeOverride").value = localStorage.getItem(STORE.time) || "";
  $("#customLocation").hidden = $("#locationPreset").value !== "custom";
}

function saveSettings() {
  localStorage.setItem(STORE.token, $("#token").value.trim());
  localStorage.setItem(STORE.mode, $("#mode").value);
  localStorage.setItem(STORE.location, $("#locationPreset").value);
  localStorage.setItem(STORE.lat, $("#lat").value);
  localStorage.setItem(STORE.lng, $("#lng").value);
  localStorage.setItem(STORE.time, $("#timeOverride").value);
  $("#customLocation").hidden = $("#locationPreset").value !== "custom";
}

// --- Chat rendering ---------------------------------------------------------------------

function setSession(sessionId) {
  state.sessionId = sessionId || null;
  if (state.sessionId) localStorage.setItem(STORE.session, state.sessionId);
  else localStorage.removeItem(STORE.session);
  $("#sessionMeta").textContent = state.sessionId ? `session ${state.sessionId}` : "";
}

function addUserBubble(text) {
  $("#messages").append(el("div", { class: "msg user-msg" }, [el("div", { class: "bubble user", text })]));
  scrollDown();
}

function addNote(text) {
  $("#messages").append(el("p", { class: "note", text }));
  scrollDown();
}

function addTyping() {
  const started = Date.now();
  const label = el("span", { text: "Thinking… 0 s" });
  const node = el("div", { class: "msg assistant-msg" }, [el("div", { class: "bubble assistant typing" }, [label])]);
  $("#messages").append(node);
  scrollDown();
  const timer = setInterval(() => {
    label.textContent = `Thinking… ${Math.round((Date.now() - started) / 1000)} s`;
  }, 500);
  return {
    stop() {
      clearInterval(timer);
      node.remove();
    },
  };
}

function clearChips() {
  document.querySelectorAll("#messages .chips").forEach((node) => node.remove());
}

function chips(suggestions) {
  return el(
    "div",
    { class: "chips" },
    suggestions.map((text) => el("button", { type: "button", class: "chip", text, onclick: () => send(text) })),
  );
}

function warningsList(warnings) {
  if (!warnings || !warnings.length) return null;
  return el(
    "ul",
    { class: "warnings" },
    warnings.map((w) =>
      el("li", { class: `warning ${w.severity}` }, [
        el("span", { class: "warning-icon", text: w.severity === "high" ? "⚠" : "ℹ" }),
        el("span", { text: w.message }),
      ]),
    ),
  );
}

function rows(pairs) {
  const present = pairs.filter(([, value]) => value !== undefined && value !== null && value !== "");
  if (!present.length) return null;
  return el(
    "dl",
    { class: "fields" },
    present.flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: String(value) })]),
  );
}

function stopLabels(stops) {
  return (stops || []).map((stop) => (typeof stop === "string" ? stop : stop.cordinates)).join(", ");
}

function draftCard(pa) {
  const d = pa.draft || {};
  const missing = (d.missing || []).map((field) => MISSING_LABELS[field] || field);
  const title = pa.type === "edit_trip" ? `Editing trip #${d.trip_id}` : "Trip draft";
  return el("div", { class: "card draft" }, [
    el("div", { class: "card-title" }, [el("span", { text: title }), el("span", { class: "tag", text: "not saved yet" })]),
    rows([
      ["Name", d.name],
      ["From", d.start_location_cordinates],
      ["To", d.end_location_cordinates],
      ["Via", stopLabels(d.stops)],
      ["Date", d.trip_start_date],
      ["Start", d.trip_start_time],
      ["Distance", d.total_distance],
      ["Riding", d.total_time],
      ["Weather", d.weather],
      ["Riders", (d.users || []).join(", ")],
      ["Vibes", (d.conditions || []).join(", ")],
      ["Gear", (d.gear || []).join(", ")],
    ]),
    missing.length ? el("p", { class: "missing", text: `Still needed: ${missing.join(", ")}` }) : null,
    warningsList(pa.warnings),
  ]);
}

function pastProposalCard(pa) {
  return el("div", { class: "card past" }, [
    el("div", { class: "card-title" }, [
      el("span", { text: "Proposed" }),
      el("span", { class: "tag", text: ACTION_LABELS[pa.type] || pa.type }),
    ]),
    el("p", { class: "summary", text: pa.summary }),
    warningsList(pa.warnings),
  ]);
}

function confirmCard(pa, sessionId) {
  const confirmBtn = el("button", { type: "button", text: "Confirm" });
  const cancelBtn = el("button", { type: "button", class: "secondary", text: "Cancel" });
  const status = el("p", { class: "muted small" });
  const card = el("div", { class: "card confirm" }, [
    el("div", { class: "card-title" }, [
      el("span", { text: "Confirm in Carvaan" }),
      el("span", { class: "tag", text: ACTION_LABELS[pa.type] || pa.type }),
    ]),
    el("p", { class: "summary", text: pa.summary || "(no summary)" }),
    warningsList(pa.warnings),
    el("details", {}, [
      el("summary", { text: "Exact request that will be sent to Laravel" }),
      el("pre", { class: "mono small", text: JSON.stringify(pa.draft, null, 2) }),
    ]),
    el("div", { class: "actions" }, [confirmBtn, cancelBtn]),
    status,
  ]);

  async function decide(approved) {
    confirmBtn.disabled = true;
    cancelBtn.disabled = true;
    status.textContent = approved ? "Sending to Carvaan…" : "Cancelling…";
    const result = await agent(
      "POST",
      "confirm",
      { session_id: sessionId, confirm_token: pa.confirm_token, approved },
      true,
    );
    if (result.ok && result.data && result.data.data) {
      status.textContent = approved ? "Confirmed." : "Cancelled.";
      card.classList.add("done");
      renderAssistant(result.data.data, result);
    } else {
      status.textContent = errorMessage(result);
      card.classList.add("failed");
      // Nothing was written on these: let the rider try again.
      if ([0, 401, 429].includes(result.status)) {
        confirmBtn.disabled = false;
        cancelBtn.disabled = false;
        card.classList.remove("failed");
      }
    }
    refreshSidePanels();
  }

  confirmBtn.addEventListener("click", () => decide(true));
  cancelBtn.addEventListener("click", () => decide(false));
  return card;
}

function pendingCard(pa, sessionId) {
  if (pa.confirm_token) return confirmCard(pa, sessionId);
  if (pa.summary) return pastProposalCard(pa);
  return draftCard(pa);
}

function resultLine(data) {
  const parts = [];
  if (data.result && data.result.trip_id) parts.push(el("span", { class: "tag ok", text: `Saved · trip #${data.result.trip_id}` }));
  for (const action of data.ui_actions || []) {
    const label = action.trip_id ? `${action.type} #${action.trip_id}` : action.type;
    parts.push(el("span", { class: "tag", title: "What the app would do next", text: `app: ${label}` }));
  }
  return parts.length ? el("div", { class: "result" }, parts) : null;
}

function citationsList(citations) {
  if (!citations || !citations.length) return null;
  return el(
    "ul",
    { class: "citations" },
    citations.map((c) => el("li", { title: c.snippet, text: `Source: ${c.title}` })),
  );
}

function feedbackControls(turnId) {
  let current = null;
  const up = el("button", { type: "button", class: "icon", title: "Good reply", text: "👍" });
  const down = el("button", { type: "button", class: "icon", title: "Bad reply", text: "👎" });
  const reason = el(
    "select",
    { class: "reason", hidden: true, "aria-label": "Why was this reply bad?" },
    FEEDBACK_REASONS.map(([value, label]) => el("option", { value, text: label })),
  );
  const note = el("span", { class: "muted small" });

  async function submit(rating) {
    const body = { turn_id: turnId, rating };
    if (rating === "down" && reason.value) body.reason = reason.value;
    const result = await agent("POST", "feedback", body);
    if (!result.ok) {
      note.textContent = errorMessage(result);
      return false;
    }
    note.textContent = rating === "none" ? "" : "Thanks";
    return true;
  }

  async function rate(rating) {
    const next = current === rating ? "none" : rating;
    if (!(await submit(next))) return;
    current = next === "none" ? null : next;
    up.classList.toggle("active", current === "up");
    down.classList.toggle("active", current === "down");
    reason.hidden = current !== "down";
  }

  up.addEventListener("click", () => rate("up"));
  down.addEventListener("click", () => rate("down"));
  reason.addEventListener("change", () => {
    if (current === "down") submit("down");
  });
  return el("span", { class: "feedback" }, [up, down, reason, note]);
}

function metaLine(data, meta = {}) {
  const parts = [];
  if (data.finish_reason) {
    parts.push(el("span", { class: `badge ${data.finish_reason}`, text: data.finish_reason.replaceAll("_", " ") }));
  }
  if (meta.ms) parts.push(el("span", { class: "muted small", text: `${(meta.ms / 1000).toFixed(1)} s` }));
  if (data.turn_id) {
    parts.push(el("span", { class: "muted small mono", title: `turn_id ${data.turn_id}`, text: `turn ${data.turn_id.slice(0, 8)}` }));
  }
  if (meta.requestId) {
    parts.push(el("span", { class: "muted small mono", title: `X-Request-ID ${meta.requestId}`, text: `req ${meta.requestId.slice(0, 11)}` }));
  }
  if (data.turn_id && data.finish_reason !== "error") parts.push(feedbackControls(data.turn_id));
  return el("div", { class: "meta" }, parts);
}

function renderAssistant(data, meta = {}) {
  clearChips();
  const node = el("div", { class: "msg assistant-msg" }, [
    el("div", { class: "bubble assistant", text: data.reply || "" }),
    metaLine(data, meta),
    resultLine(data),
    data.pending_action ? pendingCard(data.pending_action, state.sessionId) : null,
    citationsList(data.citations),
    data.suggestions && data.suggestions.length ? chips(data.suggestions) : null,
  ]);
  $("#messages").append(node);
  scrollDown();
}

function countdown(button, seconds) {
  let left = Math.ceil(seconds);
  button.disabled = true;
  button.textContent = `Retry in ${left} s`;
  const timer = setInterval(() => {
    left -= 1;
    if (left <= 0) {
      clearInterval(timer);
      button.disabled = false;
      button.textContent = "Retry";
    } else {
      button.textContent = `Retry in ${left} s`;
    }
  }, 1000);
}

function addErrorBubble(result, onRetry) {
  const envelope = result.data || {};
  const data = envelope.data || {};
  const hints = {
    0: "Is the test UI server running?",
    401: "Set a valid bearer token (demo world: use the demo-world token).",
    503: "Is the backend running, and configured (LARAVEL_BASE_URL in production)?",
  };
  const node = el("div", { class: "msg assistant-msg" }, [
    el("div", { class: "bubble error" }, [
      el("div", { text: errorMessage(result) }),
      hints[result.status] ? el("div", { class: "muted small", text: hints[result.status] }) : null,
    ]),
    metaLine({ finish_reason: "error", turn_id: data.turn_id }, result),
  ]);
  const retryable = data.retryable === true || (data.retryable === undefined && [0, 409, 429, 502, 503, 504].includes(result.status));
  if (retryable && onRetry) {
    const retry = el("button", { type: "button", class: "small", text: "Retry" });
    retry.addEventListener("click", () => onRetry(node));
    const wait = data.retry_after_seconds || result.retryAfter;
    if (wait) countdown(retry, wait);
    node.append(retry);
  }
  $("#messages").append(node);
  scrollDown();
  return node;
}

// --- Sending ----------------------------------------------------------------------------

function setBusy(busy) {
  state.busy = busy;
  $("#sendBtn").disabled = busy;
  $("#sendBtn").textContent = busy ? "…" : "Send";
}

async function send(rawText, { messageId = newId(), retryNode = null } = {}) {
  const text = (rawText || "").trim();
  if (!text || state.busy) return;
  $("#examples").hidden = true;
  if (retryNode) retryNode.remove();
  else addUserBubble(text);
  const typing = addTyping();
  setBusy(true);
  const result = await agent(
    "POST",
    "chat",
    {
      session_id: state.sessionId,
      message: text,
      // The same id on a retry: the backend replays the original reply instead of running twice.
      message_id: messageId,
      mode: $("#mode").value,
      context: requestContext(),
    },
    true,
  );
  typing.stop();
  setBusy(false);
  const data = result.data && result.data.data;
  if (result.ok && data) {
    setSession(data.session_id);
    renderAssistant(data, result);
  } else {
    if (data && data.session_id) setSession(data.session_id);
    addErrorBubble(result, (node) => send(text, { messageId, retryNode: node }));
  }
  refreshSidePanels();
}

// --- Chats ------------------------------------------------------------------------------

function showExamples() {
  const box = $("#examples");
  box.replaceChildren(
    el("p", { class: "muted small", text: "Try:" }),
    ...EXAMPLES.map((text) => el("button", { type: "button", class: "chip", text, onclick: () => send(text) })),
  );
  box.hidden = false;
}

function newChat() {
  setSession(null);
  $("#messages").replaceChildren();
  $("#chatTitle").textContent = "New chat";
  showExamples();
  loadSessions();
}

async function openSession(sessionId) {
  if (state.busy) return;
  const result = await agent("GET", `sessions/${encodeURIComponent(sessionId)}?limit=200`);
  if (!result.ok || !result.data || !result.data.data) {
    newChat();
    if (result.status !== 404) addNote(`Couldn't open the chat: ${errorMessage(result)}`);
    return;
  }
  const session = result.data.data;
  setSession(session.session_id);
  $("#messages").replaceChildren();
  $("#examples").hidden = true;
  $("#chatTitle").textContent = session.title || "Untitled chat";
  for (const message of session.messages) {
    if (message.role === "user") {
      if (message.kind === "confirmation") addNote(`Rider tapped ${message.content}`);
      else addUserBubble(message.content);
    } else {
      renderAssistant({
        reply: message.content,
        finish_reason: message.finish_reason,
        suggestions: message.suggestions,
        pending_action: message.pending_action,
        citations: message.citations,
        ui_actions: message.ui_actions,
        result: message.result,
        turn_id: message.turn_id,
      });
    }
  }
  const active = session.active_pending_action;
  if (active) {
    const minutes = Math.max(1, Math.round((active.expires_in_seconds || 0) / 60));
    $("#messages").append(
      el("div", { class: "msg assistant-msg" }, [
        confirmCard(active, session.session_id),
        el("p", { class: "muted small", text: `Still waiting for Confirm · expires in about ${minutes} min` }),
      ]),
    );
  }
  if (!session.messages.length) showExamples();
  scrollDown();
  loadSessions();
}

async function deleteSession(sessionId) {
  if (!window.confirm("Delete this chat?")) return;
  const result = await agent("DELETE", `sessions/${encodeURIComponent(sessionId)}`);
  if (!result.ok) {
    addNote(`Couldn't delete the chat: ${errorMessage(result)}`);
    return;
  }
  if (sessionId === state.sessionId) newChat();
  else loadSessions();
}

async function loadSessions() {
  const list = $("#sessionList");
  const result = await agent("GET", "sessions?limit=30");
  list.replaceChildren();
  if (!result.ok || !result.data || !result.data.data) {
    list.append(el("li", { class: "muted small", text: errorMessage(result) }));
    return;
  }
  const sessions = result.data.data.sessions || [];
  if (!sessions.length) list.append(el("li", { class: "muted small", text: "No chats yet." }));
  for (const session of sessions) {
    const isCurrent = session.session_id === state.sessionId;
    if (isCurrent && session.title) $("#chatTitle").textContent = session.title;
    list.append(
      el("li", { class: isCurrent ? "active" : "" }, [
        el("button", { type: "button", class: "session", onclick: () => openSession(session.session_id) }, [
          el("span", { class: "title", text: session.title || "Untitled chat" }),
          el("span", { class: "muted small", text: `${session.message_count} messages · ${session.updated_at}` }),
        ]),
        el("button", {
          type: "button",
          class: "icon",
          title: "Delete chat",
          text: "×",
          onclick: () => deleteSession(session.session_id),
        }),
      ]),
    );
  }
}

// --- Side panels ---------------------------------------------------------------------

async function loadMemory() {
  const list = $("#memoryList");
  const result = await agent("GET", "memory");
  list.replaceChildren();
  if (!result.ok || !result.data || !result.data.data) {
    list.append(el("li", { class: "muted small", text: errorMessage(result) }));
    return;
  }
  const { facts, patterns } = result.data.data;
  if (!facts.length) list.append(el("li", { class: "muted small", text: "Nothing remembered yet." }));
  for (const fact of facts) {
    list.append(
      el("li", {}, [
        el("span", { text: fact.fact }),
        el("span", { class: "tag", text: fact.category }),
        el("button", {
          type: "button",
          class: "icon",
          title: "Forget this",
          text: "×",
          onclick: async () => {
            await agent("DELETE", `memory/${fact.id}`);
            loadMemory();
          },
        }),
      ]),
    );
  }
  $("#patterns").textContent =
    patterns && Object.keys(patterns).length ? JSON.stringify(patterns, null, 2) : "No confirmed trips yet.";
}

async function loadUsage() {
  const result = await agent("GET", "usage");
  const usage = result.ok && result.data && result.data.data;
  $("#usage").textContent = usage
    ? `Last 24 h: ${usage.messages_last_24h}/${usage.messages_limit_24h} messages · ` +
      `${usage.tokens_last_24h.toLocaleString()}/${usage.tokens_limit_24h.toLocaleString()} tokens`
    : "";
}

async function loadDemoWrites() {
  const list = $("#demoWrites");
  const result = await call("GET", "/fake-laravel/writes");
  list.replaceChildren();
  const writes = (result.ok && result.data && result.data.writes) || [];
  if (!writes.length) list.append(el("li", { class: "muted small", text: "No writes yet." }));
  for (const write of [...writes].reverse()) {
    list.append(
      el("li", {}, [
        el("details", {}, [
          el("summary", {}, [
            el("span", { class: `tag ${write.status === 200 ? "ok" : "bad"}`, text: String(write.status) }),
            ` POST ${write.path}`,
          ]),
          el("pre", { class: "mono small", text: JSON.stringify(write.body, null, 2) }),
        ]),
      ]),
    );
  }
}

function refreshSidePanels() {
  loadSessions();
  loadMemory();
  loadUsage();
  loadDemoWrites();
}

async function checkHealth() {
  const pill = $("#healthPill");
  const result = await call("GET", "/api/health");
  pill.textContent = result.ok ? "backend ok" : "backend down";
  pill.className = `pill ${result.ok ? "ok" : "bad"}`;
  pill.title = result.ok ? "" : errorMessage(result);
}

async function loadConfig() {
  const result = await call("GET", "/api/config");
  state.config = (result.ok && result.data) || {};
  $("#backendTarget").textContent = state.config.backendUrl ? `Backend: ${state.config.backendUrl}` : "";
  $("#demoUrl").textContent = state.config.demoLaravelUrl || "";
}

// --- Wiring -----------------------------------------------------------------------------

function wire() {
  $("#composer").addEventListener("submit", (event) => {
    event.preventDefault();
    const text = $("#input").value;
    $("#input").value = "";
    send(text);
  });
  $("#input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      $("#composer").requestSubmit();
    }
  });
  for (const id of ["#token", "#mode", "#locationPreset", "#lat", "#lng", "#timeOverride"]) {
    $(id).addEventListener("change", saveSettings);
  }
  $("#token").addEventListener("change", refreshSidePanels);
  $("#useDemoToken").addEventListener("click", () => {
    $("#token").value = state.config.demoToken || "eval-token";
    saveSettings();
    refreshSidePanels();
  });
  $("#geoBtn").addEventListener("click", () => {
    if (!navigator.geolocation) return addNote("This browser can't share its location.");
    navigator.geolocation.getCurrentPosition(
      (position) => {
        $("#locationPreset").value = "custom";
        $("#lat").value = position.coords.latitude.toFixed(5);
        $("#lng").value = position.coords.longitude.toFixed(5);
        saveSettings();
      },
      (error) => addNote(`Location unavailable: ${error.message}`),
    );
  });
  $("#newChatBtn").addEventListener("click", newChat);
  $("#refreshMemoryBtn").addEventListener("click", loadMemory);
  $("#clearMemoryBtn").addEventListener("click", async () => {
    if (!window.confirm("Forget everything the agent remembers about this rider?")) return;
    await agent("DELETE", "memory");
    loadMemory();
  });
  $("#resetDemoBtn").addEventListener("click", async () => {
    await call("POST", "/fake-laravel/reset");
    loadDemoWrites();
    addNote("Demo world reset: trips, bookmarks and writes are back to the start.");
  });
  $("#toggleSidebar").addEventListener("click", () => $("#app").classList.toggle("sidebar-open"));
}

async function start() {
  restoreSettings();
  wire();
  await loadConfig();
  checkHealth();
  if (state.sessionId) await openSession(state.sessionId);
  else newChat();
  loadMemory();
  loadUsage();
  loadDemoWrites();
}

start();
