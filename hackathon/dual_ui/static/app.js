import { bindOptions } from "/static/binding.js";

const FRAME_INTERVAL_MS = 150;
const STATE_INTERVAL_MS = 400;
const BAND_INTERVAL_MS = 250;
const LOG_LIMIT = 400;
const LOG_PREVIEW_CHARS = 180;
const JOG_SPEED_RADIANS_PER_SECOND = 0.6;
const DISABLE_CONFIRM_MS = 4000;
const DEGREES = 180 / Math.PI;
const GLYPHS = { left: "←", right: "→", up: "↑", down: "↓", center: "◉" };

const $ = (selector, root = document) => root.querySelector(selector);
const store = {
  get: (key, fallback = "") => localStorage.getItem(`table-console:${key}`) ?? fallback,
  set: (key, value) => localStorage.setItem(`table-console:${key}`, value),
};

function clock(ms = Date.now()) {
  return new Date(ms).toLocaleTimeString([], { hour12: false });
}

function element(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

async function post(url, body = {}) {
  const headers = { "Content-Type": "application/json", "X-Dual-UI": "1" };
  const key = $("#api-key").value.trim();
  if (key) headers["X-Model-Api-Key"] = key;
  const response = await fetch(url, { method: "POST", headers, body: JSON.stringify(body) });
  const payload = await response.json().catch(() => ({}));
  return { ok: response.ok, status: response.status, payload };
}

function describeAnswer({ ok, payload }) {
  if (payload?.status === "refused") return { good: false, text: `Refused: ${payload.detail ?? payload.reason}` };
  if (payload?.status === "accepted") return { good: true, text: "Accepted." };
  if (!ok) return { good: false, text: payload?.detail ?? "Request failed." };
  return { good: true, text: "Done." };
}

/* ── Cameras ─────────────────────────────────────────── */
function cameraLoop(img, url, onFrame) {
  const frame = img.closest(".frame");
  const next = (delay) => setTimeout(() => { img.src = `${url}?t=${Date.now()}`; }, delay);
  img.onload = () => { frame.classList.add("live"); onFrame?.(); next(FRAME_INTERVAL_MS); };
  img.onerror = () => { frame.classList.remove("live"); next(1000); };
  next(0);
}

/* ── Agent settings ─────────────────────────────────── */
async function setupAgentSettings(config) {
  const effort = $("#effort");
  const options = element("div", { class: "options" });
  const savedEffort = store.get("effort", "medium");
  for (const level of config.reasoning_efforts) {
    const input = element("input", { type: "radio", name: "effort", value: level });
    input.checked = level === savedEffort;
    input.addEventListener("change", () => store.set("effort", level));
    options.append(element("label", {}, input, element("span", { text: level })));
  }
  effort.append(options);

  const mode = $("#inference-mode");
  for (const value of config.inference_modes) mode.append(element("option", { value, text: value }));
  mode.value = store.get("inference-mode", "standard");
  mode.addEventListener("change", () => store.set("inference-mode", mode.value));

  const key = $("#api-key");
  key.value = store.get("api-key");
  key.addEventListener("change", () => store.set("api-key", key.value.trim()));

  const providers = await (await fetch("/api/providers")).json().catch(() => []);
  const providerSelect = $("#provider");
  const modelSelect = $("#model");
  for (const p of providers) providerSelect.append(element("option", { value: p.provider, text: p.label ?? p.provider }));
  providerSelect.value = store.get("provider", providers[0]?.provider ?? "");
  const fillModels = () => {
    modelSelect.replaceChildren();
    const chosen = providers.find((p) => p.provider === providerSelect.value);
    for (const m of chosen?.models ?? []) modelSelect.append(element("option", { value: m.id, text: m.label ?? m.id }));
    const saved = store.get("model");
    if ([...modelSelect.options].some((o) => o.value === saved)) modelSelect.value = saved;
  };
  providerSelect.addEventListener("change", () => { store.set("provider", providerSelect.value); fillModels(); });
  modelSelect.addEventListener("change", () => store.set("model", modelSelect.value));
  fillModels();
}

function agentSettings() {
  return {
    provider: $("#provider").value,
    model: $("#model").value,
    reasoningEffort: $("#effort input:checked")?.value ?? "medium",
    inferenceMode: $("#inference-mode").value,
  };
}

/* ── Arm cards ──────────────────────────────────────── */
function createArm(name, info) {
  const card = $("#arm-template").content.firstElementChild.cloneNode(true);
  card.dataset.arm = name;
  $(".side-tag", card).textContent = info.side;
  $(".arm-name", card).textContent = info.label;
  $(".arm-detail", card).textContent = info.detail;
  $(".viewer-link", card).href = info.viewer;
  $(".arm-note", card).textContent = info.note;
  $(".frame-wrist img", card).alt = `${info.label} wrist camera`;
  const [low, high] = info.volts;
  $(".volts-min", card).textContent = `${low.toFixed(1)} V`;
  $(".volts-max", card).textContent = `${high.toFixed(1)} V`;
  $("#arms").append(card);

  const arm = { name, info, card, snapshot: null, runId: null, runLines: 0, runSource: null, seenRecords: new Set(), lastMode: null };
  cameraLoop($(".frame-wrist img", card), `/camera/${name}-wrist`);
  wireArmControls(arm);
  followStationEvents(arm);
  pollArm(arm);
  return arm;
}

function log(arm, source, text, kind = "") {
  const list = $(".log", arm.card);
  const atBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 24;
  const long = text.length > LOG_PREVIEW_CHARS;
  const body = element("span", { text: long ? `${text.slice(0, LOG_PREVIEW_CHARS)}…` : text });
  if (long) {
    body.classList.add("expandable");
    body.title = "Click to show the full line";
    body.addEventListener("click", () => {
      const open = body.classList.toggle("open");
      body.textContent = open ? text : `${text.slice(0, LOG_PREVIEW_CHARS)}…`;
    });
  }
  list.append(element("li", { class: `src-${source} k-${kind}` }, element("time", { text: clock() }), body));
  while (list.children.length > LOG_LIMIT) list.firstElementChild.remove();
  if (atBottom) list.scrollTop = list.scrollHeight;
}

function showResult(arm, result) {
  const box = $(".result", arm.card);
  box.textContent = result.text;
  box.className = `result ${result.good ? "ok" : "bad"}`;
}

async function sendCommand(arm, command) {
  const answer = await post(`/api/arm/${arm.name}/command`, command);
  const result = describeAnswer(answer);
  showResult(arm, result);
  log(arm, "console", `${command.kind} → ${result.text}`, result.good ? "" : "error");
  return answer;
}

function wireArmControls(arm) {
  const { card } = arm;
  for (const button of card.querySelectorAll("[data-command]")) {
    button.addEventListener("click", () => sendCommand(arm, { kind: button.dataset.command }));
  }

  $(".lease-btn", card).addEventListener("click", async () => {
    const take = !arm.snapshot?.console_holds_lease;
    const answer = await post(`/api/arm/${arm.name}/lease`, { take });
    const result = answer.ok
      ? { good: true, text: take ? "You have manual control." : "Control handed back." }
      : { good: false, text: answer.payload?.detail ?? answer.payload?.message ?? "The station refused the lease." };
    showResult(arm, result);
    log(arm, "console", take ? `take control → ${result.text}` : "released control", result.good ? "" : "error");
  });

  const disable = $('[data-action="disable"]', card);
  let confirmTimer = null;
  disable.addEventListener("click", async () => {
    if (!disable.classList.contains("armed")) {
      disable.classList.add("armed");
      disable.textContent = "Arm supported? Confirm";
      confirmTimer = setTimeout(() => { disable.classList.remove("armed"); disable.textContent = "Disable…"; }, DISABLE_CONFIRM_MS);
      return;
    }
    clearTimeout(confirmTimer);
    disable.classList.remove("armed");
    disable.textContent = "Disable…";
    await sendCommand(arm, { kind: "disable" });
  });

  const slider = $(".gripper", card);
  const output = $(".gripper-out", card);
  slider.addEventListener("input", () => { slider.dataset.touched = "1"; output.textContent = `${slider.value}%`; });
  for (const button of card.querySelectorAll("[data-gripper]")) {
    button.addEventListener("click", () => {
      const value = button.dataset.gripper === "set" ? Number(slider.value) : Number(button.dataset.gripper);
      slider.value = value;
      delete slider.dataset.touched;
      output.textContent = `${value}%`;
      sendCommand(arm, { kind: "set_gripper", opening: value / 100, max_joint_speed: JOG_SPEED_RADIANS_PER_SECOND });
    });
  }

  $(".start", card).addEventListener("click", async () => {
    const textarea = $("textarea", card);
    const task = textarea.value.trim();
    if (!task) { showResult(arm, { good: false, text: "Write a task first." }); return; }
    const answer = await post(`/api/arm/${arm.name}/run`, { task, ...agentSettings() });
    const result = answer.ok ? { good: true, text: "Task started." } : { good: false, text: answer.payload?.detail ?? "Not started." };
    showResult(arm, result);
    log(arm, "console", `task "${task}" → ${result.text}`, result.good ? "" : "error");
  });
  $(".stop-run", card).addEventListener("click", async () => {
    await post(`/api/arm/${arm.name}/stop`);
    log(arm, "console", "stop task + stop arm");
  });

  for (const chip of card.querySelectorAll("[data-filter]")) {
    chip.addEventListener("click", () => {
      for (const other of card.querySelectorAll("[data-filter]")) other.classList.toggle("on", other === chip);
      $(".log", card).dataset.filter = chip.dataset.filter;
    });
  }
}

function jog(arm, index, sign) {
  const joints = arm.snapshot?.arm?.measured_joints;
  if (!joints) return;
  const step = Number($(".jog-step", arm.card).value) / DEGREES;
  const target = joints.map((value, i) => (i === index ? value + sign * step : value));
  sendCommand(arm, { kind: "move_to_joints", joints: target, max_joint_speed: JOG_SPEED_RADIANS_PER_SECOND });
}

function renderJoints(arm, names, joints) {
  const body = $(".joints tbody", arm.card);
  if (body.children.length !== names.length) {
    body.replaceChildren(...names.map((jointName, index) => {
      const minus = element("button", { type: "button", class: "btn", "aria-label": `${jointName} minus`, text: "−" });
      const plus = element("button", { type: "button", class: "btn", "aria-label": `${jointName} plus`, text: "+" });
      minus.addEventListener("click", () => jog(arm, index, -1));
      plus.addEventListener("click", () => jog(arm, index, 1));
      return element("tr", {}, element("td", { text: jointName.replaceAll("_", " ") }), element("td", { class: "angle", text: "—" }), element("td", {}, element("span", { class: "jog" }, minus, plus)));
    }));
  }
  [...body.children].forEach((row, i) => {
    $(".angle", row).textContent = joints ? `${(joints[i] * DEGREES).toFixed(1)}°` : "—";
  });
}

function renderVoltage(arm, volts) {
  const gauge = $(".gauge.volts", arm.card);
  const [low, high] = arm.info.volts;
  const span = high - low;
  const min = low - span * 0.5;
  const max = high + span * 0.5;
  const at = (value) => `${Math.min(100, Math.max(0, ((value - min) / (max - min)) * 100))}%`;
  $(".gauge-band", gauge).style.left = at(low);
  $(".gauge-band", gauge).style.width = `calc(${at(high)} - ${at(low)})`;
  gauge.classList.toggle("has-value", volts != null);
  gauge.classList.remove("warn", "bad");
  if (volts == null) {
    $(".volts-value", gauge).textContent = arm.snapshot?.arm?.mode === "disabled" ? "— (disabled)" : "—";
    return;
  }
  $(".gauge-needle", gauge).style.left = at(volts);
  $(".volts-value", gauge).textContent = `${volts.toFixed(1)} V`;
  const margin = span * 0.1;
  if (volts < low || volts > high) gauge.classList.add("bad");
  else if (volts < low + margin || volts > high - margin) gauge.classList.add("warn");
}

function renderArm(arm) {
  const snap = arm.snapshot;
  const { card } = arm;
  const state = snap?.arm;
  const mode = snap?.reachable ? (state?.mode ?? "unknown") : "unreachable";
  const modeBadge = $(".badge.mode", card);
  modeBadge.dataset.mode = mode;
  modeBadge.textContent = state?.fault ? `faulted` : mode;

  const leaseBadge = $(".badge.lease", card);
  const lease = snap?.lease;
  leaseBadge.className = "badge lease";
  if (snap?.console_holds_lease) { leaseBadge.textContent = "You control"; leaseBadge.classList.add("mine"); }
  else if (lease?.holder === "agent") { leaseBadge.textContent = "Agent controls"; leaseBadge.classList.add("agent"); }
  else if (lease) { leaseBadge.textContent = `Held: ${lease.label}`; }
  else { leaseBadge.textContent = "No one controls"; }

  const leaseButton = $(".lease-btn", card);
  leaseButton.textContent = snap?.console_holds_lease ? "Release control" : "Take control";
  leaseButton.classList.toggle("holding", Boolean(snap?.console_holds_lease));
  const manual = Boolean(snap?.console_holds_lease);
  for (const button of card.querySelectorAll('[data-command]:not([data-command="stop"]), [data-action="disable"], [data-gripper], .jog .btn')) {
    button.disabled = !manual;
  }
  $('[data-command="clear_fault"]', card).hidden = !state?.fault;
  $('[data-command="approve_recovery"]', card).hidden = !state?.recovery_issue;

  renderJoints(arm, snap?.joint_names ?? [], state?.measured_joints);
  const volts = snap?.telemetry?.voltages;
  renderVoltage(arm, Array.isArray(volts) && volts.length ? Math.min(...volts) : null);
  const temps = snap?.telemetry?.temperatures;
  $(".temp", card).textContent = Array.isArray(temps) && temps.length ? `${Math.max(...temps).toFixed(0)} °C` : "—";
  const opening = state?.gripper_opening;
  $(".gripper-value", card).textContent = opening != null ? `${Math.round(opening * 100)}%` : "—";
  const slider = $(".gripper", card);
  if (opening != null && !slider.dataset.touched) {
    slider.value = Math.round(opening * 100);
    $(".gripper-out", card).textContent = `${slider.value}%`;
  }

  const run = snap?.run;
  const phase = run?.phase?.state;
  $(".agent-state", card).textContent = phase === "ended" ? (run.phase.outcome?.kind ?? "ended") : (phase ?? "idle");
  const active = phase === "running" || phase === "stopping";
  $(".start", card).disabled = active;
  $(".stop-run", card).disabled = !active;

  if (mode !== arm.lastMode) {
    if (arm.lastMode !== null) log(arm, "station", `mode: ${arm.lastMode} → ${mode}`);
    arm.lastMode = mode;
  }
  if (run?.id && run.id !== arm.runId) followRun(arm, run);
}

async function pollArm(arm) {
  try {
    arm.snapshot = await (await fetch(`/api/arm/${arm.name}/state`)).json();
  } catch {
    arm.snapshot = { reachable: false };
  }
  renderArm(arm);
  setTimeout(() => pollArm(arm), STATE_INTERVAL_MS);
}

/* ── Live logs ──────────────────────────────────────── */
function stationEventText(event) {
  if (event.kind === "record") {
    const phase = event.phase?.kind ?? "?";
    const detail = event.phase?.outcome?.kind ?? event.phase?.detail ?? event.phase?.reason ?? "";
    return `${event.label}: ${phase}${detail ? ` (${typeof detail === "string" ? detail : JSON.stringify(detail)})` : ""}`;
  }
  if (event.kind === "controller_unavailable") return `controller unavailable: ${event.reason ?? ""}`;
  if (event.kind === "controller_available") return "controller available";
  if (event.kind === "fault") return `FAULT: ${JSON.stringify(event).slice(0, 200)}`;
  return null;
}

function logStationEvent(arm, event) {
  if (event.kind === "record") {
    const key = `${event.command_id}:${event.phase?.kind}`;
    if (arm.seenRecords.has(key)) return;
    arm.seenRecords.add(key);
  }
  const text = stationEventText(event);
  if (text) log(arm, "station", text, event.kind === "fault" ? "error" : "");
}

function followStationEvents(arm) {
  const source = new EventSource(`/api/arm/${arm.name}/events`);
  source.onmessage = (message) => {
    const data = JSON.parse(message.data);
    for (const item of data.items ?? []) {
      const event = item.frame?.event;
      if (!event) continue;
      if (event.kind === "snapshot") {
        for (const entry of (event.log ?? []).slice(-8)) logStationEvent(arm, entry.event);
      } else {
        logStationEvent(arm, event);
      }
    }
  };
  source.onerror = () => log(arm, "station", "event stream reconnecting…", "error");
}

function followRun(arm, run) {
  arm.runSource?.close();
  arm.runId = run.id;
  arm.runLines = 0;
  log(arm, "agent", `task: "${run.request?.task ?? ""}" (${run.request?.settings?.model ?? "?"}, effort ${run.request?.settings?.reasoningEffort ?? "?"})`);
  const source = new EventSource(`/api/arm/${arm.name}/runs/${run.id}/events`);
  arm.runSource = source;
  source.onmessage = (message) => {
    const data = JSON.parse(message.data);
    const lines = data.run?.output ?? (data.line != null ? null : undefined);
    if (Array.isArray(lines)) {
      for (const line of lines.slice(arm.runLines)) log(arm, "agent", line);
      arm.runLines = lines.length;
    } else if (data.line != null) {
      log(arm, "agent", data.line);
      arm.runLines += 1;
    } else if (data.type === "phase" && data.phase) {
      const p = data.phase;
      log(arm, "agent", `run ${p.state}${p.outcome ? `: ${p.outcome.kind}${p.outcome.detail ? ` — ${p.outcome.detail}` : ""}` : ""}${p.response ? ` — ${p.response}` : ""}`);
      if (p.state === "ended") source.close();
    }
    if (data.run?.phase?.state === "ended") source.close();
  };
}

/* ── BCI band ───────────────────────────────────────── */
let bandAfter = 0;
let lastSignal = null;

function renderBciLive() {
  const line = $("#bci-live");
  if (!lastSignal) { line.textContent = "BCI: no signal yet"; line.className = "bci-live"; return; }
  const m = lastSignal.message;
  const age = Math.max(0, Date.now() / 1000 - lastSignal.at);
  const confidence = m.confidence != null ? ` ${Math.round(m.confidence * 100)}%` : " (no confidence)";
  line.textContent = `BCI now: ${[m.type, m.direction, m.choice_id && `choice ${m.choice_id}`].filter(Boolean).join(" · ")}${confidence} · ${age.toFixed(1)} s ago`;
  line.className = `bci-live${age < 2 ? " fresh" : ""}`;
}
setInterval(renderBciLive, 250);

function bandText(entry) {
  if (entry.kind === "signal") {
    const m = entry.message;
    const parts = [m.type, m.direction, m.confidence != null ? `${Math.round(m.confidence * 100)}%` : null, m.choice_id ? `choice ${m.choice_id}` : null];
    return parts.filter(Boolean).join(" · ");
  }
  if (entry.kind === "rejected") return `rejected: ${entry.error}`;
  if (entry.kind === "cue") return `cue sent → ${entry.message.choice_id}`;
  if (entry.kind === "stop") return `STOP BOTH: ${entry.reason}`;
  if (entry.kind === "connected") return `band connected ${entry.peer}`;
  if (entry.kind === "disconnected") return `band disconnected ${entry.peer}`;
  return JSON.stringify(entry);
}

function showSignal(message) {
  const box = $("#signal-now");
  box.dataset.type = message.type;
  $("#signal-glyph").textContent = GLYPHS[message.direction] ?? { double_blink: "◠◠", clench: "✊", tilt: "⤢", gaze: "◉" }[message.type] ?? "·";
  $("#signal-type").textContent = message.type.replaceAll("_", " ");
  $("#signal-meta").textContent = [message.direction, message.source, message.choice_id && `choice ${message.choice_id}`].filter(Boolean).join(" · ") || "—";
  $("#confidence-fill").style.width = `${Math.round((message.confidence ?? 0) * 100)}%`;
  box.classList.add("flash");
  setTimeout(() => box.classList.remove("flash"), 180);
}

function renderBand(status) {
  const feed = $("#band-feed");
  for (const entry of status.entries) {
    bandAfter = Math.max(bandAfter, entry.seq);
    feed.prepend(element("li", { class: `k-${entry.kind}` }, element("time", { text: clock(entry.at * 1000) }), element("span", { text: bandText(entry) })));
    if (entry.kind === "signal") { showSignal(entry.message); lastSignal = { message: entry.message, at: entry.at }; }
  }
  while (feed.children.length > 120) feed.lastElementChild.remove();

  const silence = status.silence_seconds;
  const limit = status.timeout_seconds;
  const fill = $("#heartbeat-fill");
  const pill = $("#band-pill");
  if (silence == null) {
    $("#heartbeat-age").textContent = "never connected";
    fill.style.width = "0";
    pill.dataset.state = "waiting";
    $("#band-pill-text").textContent = "Band: waiting";
    return;
  }
  $("#heartbeat-age").textContent = status.last_heartbeat == null
    ? `connected — no heartbeat yet (${silence.toFixed(1)} s)`
    : `${silence.toFixed(1)} s ago`;
  fill.style.width = `${Math.min(100, (silence / (limit * 1.5)) * 100)}%`;
  fill.className = `meter-fill${silence > limit ? " dead" : silence > limit / 2 ? " late" : ""}`;
  const live = status.connected > 0 && silence <= limit;
  pill.dataset.state = live ? "live" : "silent";
  $("#band-pill-text").textContent = live
    ? `Band: live (${status.connected})`
    : status.connected > 0 && status.last_heartbeat == null
      ? "Band: connected, no heartbeat — arms stopped"
      : "Band: silent — arms stopped";
}

async function pollBand() {
  try {
    renderBand(await (await fetch(`/api/band?after=${bandAfter}`)).json());
  } catch { /* WHY: the next poll retries; the server owns the stop rule, not the page. */ }
  setTimeout(pollBand, BAND_INTERVAL_MS);
}

function setupBand(config) {
  $("#band-endpoint").textContent = (config.lan_ips?.length ? config.lan_ips : ["<mac-ip>"]).map((ip) => `ws://${ip}:${config.band.port}${config.band.path}`).join("  ·  ");
  $("#heartbeat-hint").textContent = `Both arms stop if the band goes silent for over ${config.band.timeout_seconds} s after connecting.`;
  $("#cue-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const answer = await post("/api/band/cue", { choice_id: $("#cue-choice").value.trim() });
    if (!answer.ok) $("#band-feed").prepend(element("li", { class: "k-rejected" }, element("time", { text: clock() }), element("span", { text: answer.payload?.detail ?? "Cue not sent." })));
  });
  pollBand();
}

/* ── Detections and decision ───────────────────────── */
const DECISION_INTERVAL_MS = 400;
const LABEL_COLORS = { "wooden block": "#f2c36b", "wooden log": "#e8955a", "red crate": "#ff6b6b" };
let lastScene = 0;
const vision = { detections: null, decision: null, hover: null, binding: {}, bindingSession: null, latencyMs: null };
const VISION_INTERVAL_MS = 30;
const FALLBACK_FRAME_MS = 150;

function drawBoxes() {
  const canvas = $("#scene-boxes");
  const frame = canvas.parentElement;
  const ratio = window.devicePixelRatio || 1;
  const width = frame.clientWidth;
  const height = frame.clientHeight;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const snap = vision.detections;
  if (!snap?.width) return;
  const scale = Math.min(width / snap.width, height / snap.height);
  const ox = (width - snap.width * scale) / 2;
  const oy = (height - snap.height * scale) / 2;
  const rect = ([x1, y1, x2, y2]) => [ox + x1 * scale, oy + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale];
  const session = vision.decision;
  // WHY: Keyed by choice: every model-drawn option shares detection_id -1.
  if (vision.bindingSession !== session?.id) {
    vision.binding = {};
    vision.bindingSession = session?.id ?? null;
  }
  const raw = session?.status === "asking" || session?.status === "chosen" ? session.options : [];
  const bound = bindOptions(raw, snap.detections, vision.binding, snap.frame_at);
  vision.binding = bound.memory;
  const options = bound.drawn;
  const optionDetections = new Set(options.map((o) => o.trackId).filter((id) => id != null));
  ctx.font = "600 11px ui-monospace, Menlo, monospace";
  for (const d of snap.detections) {
    if (optionDetections.has(d.id)) continue;
    const [x, y, w, h] = rect(d.box);
    ctx.strokeStyle = LABEL_COLORS[d.label] ?? "#9fb3c8";
    ctx.globalAlpha = session?.status === "asking" ? 0.35 : 0.9;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x, y, w, h);
    const text = `${d.label} #${d.id} ${(d.confidence * 100).toFixed(0)}%`;
    ctx.fillStyle = "rgba(0,0,0,0.6)";
    ctx.fillRect(x, y - 15, ctx.measureText(text).width + 8, 15);
    ctx.fillStyle = LABEL_COLORS[d.label] ?? "#9fb3c8";
    ctx.fillText(text, x + 4, y - 4);
  }
  ctx.globalAlpha = 1;
  for (const option of options) {
    // WHY: Options follow their tracked object; a lost or untracked one is dashed.
    const [x, y, w, h] = rect(option.box);
    const chosen = session.status === "chosen" && session.chosen === option.choice_id;
    const lit = chosen || vision.hover === option.choice_id;
    const color = chosen ? "#4ade80" : lit ? "#7dd3fc" : "#60a5fa";
    ctx.globalAlpha = session.status === "chosen" && !chosen ? 0.35 : 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = chosen ? 4 : lit ? 3.5 : 2.5;
    ctx.setLineDash(option.state === "live" ? [] : [7, 5]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    if (option.state !== "live") {
      const note = option.state === "lost" ? `last seen ${Math.max(0, snap.frame_at - option.lastSeen).toFixed(1)} s ago` : "not tracked";
      ctx.font = "600 11px ui-monospace, Menlo, monospace";
      ctx.fillStyle = "rgba(0,0,0,0.65)";
      ctx.fillRect(x + 24, y, ctx.measureText(note).width + 8, 16);
      ctx.fillStyle = color;
      ctx.fillText(note, x + 28, y + 12);
    }
    ctx.fillStyle = color;
    ctx.fillRect(x, y, 22, 22);
    ctx.fillStyle = "#0b1220";
    ctx.font = "800 14px ui-monospace, Menlo, monospace";
    ctx.fillText(String(option.number), x + 7, y + 16);
    if (chosen) {
      ctx.font = "700 12px system-ui, sans-serif";
      const text = `CHOSEN · ${option.label}`;
      ctx.fillStyle = "rgba(0,0,0,0.7)";
      ctx.fillRect(x, y + h + 2, ctx.measureText(text).width + 10, 18);
      ctx.fillStyle = color;
      ctx.fillText(text, x + 5, y + h + 15);
    }
  }
  ctx.globalAlpha = 1;
}

let shownUrl = null;
let lastFallback = 0;

async function showFrame(url, snap) {
  // WHY: The frame and its boxes go on screen in the same step, so boxes never sit on another frame.
  const blob = await (await fetch(url)).blob();
  const objectUrl = URL.createObjectURL(blob);
  const img = $("#scene-img");
  await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = reject; img.src = objectUrl; });
  img.closest(".frame").classList.add("live");
  if (shownUrl) URL.revokeObjectURL(shownUrl);
  shownUrl = objectUrl;
  vision.detections = snap;
  lastScene = Date.now();
  drawBoxes();
  if (snap) vision.latencyMs = Date.now() - snap.frame_at * 1000;
}

async function visionLoop() {
  try {
    const response = await fetch("/api/detections");
    if (!response.ok) throw new Error("detector offline");
    const snap = await response.json();
    if (snap.seq && snap.seq !== vision.detections?.seq) {
      await showFrame(`/api/detections/frame?seq=${snap.seq}`, snap);
    }
    $("#detector-status").textContent = `${snap.detections.length} objects · ${snap.fps} fps · ${vision.latencyMs != null ? Math.round(vision.latencyMs) : "—"} ms`;
  } catch {
    $("#detector-status").textContent = "detector offline";
    if (Date.now() - lastFallback > FALLBACK_FRAME_MS) {
      lastFallback = Date.now();
      await showFrame(`/camera/scene?t=${Date.now()}`, null).catch(() => {});
    }
  }
  setTimeout(visionLoop, VISION_INTERVAL_MS);
}

function chooserLabel(chosenBy) {
  if (!chosenBy) return "";
  const confidence = chosenBy.confidence != null ? `, ${Math.round(chosenBy.confidence * 100)}%` : "";
  return `Chosen by BCI (gaze${confidence})`;
}

function renderDecision() {
  const session = vision.decision;
  const card = $(".decision");
  card.dataset.status = session?.status ?? "idle";
  $("#decision-status").textContent = !session ? "idle" : { asking: "waiting for BCI…", thinking: "asking the model…", chosen: "chosen by BCI" }[session.status] ?? session.status;
  $("#decision-question").textContent = session?.question ?? "";
  const list = $("#decision-options");
  if (list.dataset.session !== session?.id) {
    list.dataset.session = session?.id ?? "";
    list.replaceChildren(...(session?.options ?? []).map((option, index) => {
      const item = element("li", { "data-choice": option.choice_id },
        element("span", { class: "num", text: String(index + 1) }),
        element("span", { class: "label", text: option.label }),
        element("span", { class: "reason", text: option.reason || `box #${option.detection_id}` }));
      item.addEventListener("mouseenter", () => { vision.hover = option.choice_id; drawBoxes(); });
      item.addEventListener("mouseleave", () => { vision.hover = null; drawBoxes(); });
      return item;
    }));
  }
  for (const item of list.children) {
    item.classList.toggle("chosen", session?.chosen === item.dataset.choice);
    item.classList.toggle("dimmed", session?.status === "chosen" && session.chosen !== item.dataset.choice);
  }
  const result = $("#decision-result");
  result.className = "decision-result";
  if (session?.status === "chosen") {
    const option = session.options.find((o) => o.choice_id === session.chosen);
    result.textContent = `${chooserLabel(session.chosen_by)} → ${option?.label ?? session.chosen}`;
  } else if (!result.dataset.error) {
    result.textContent = "";
  }
}

async function pollDecision() {
  try {
    vision.decision = await (await fetch("/api/decision")).json();
  } catch { /* WHY: the next poll retries. */ }
  renderDecision();
  drawBoxes();
  setTimeout(pollDecision, DECISION_INTERVAL_MS);
}

function setupDecision() {
  $("#decision-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = $("#decision-ask");
    const result = $("#decision-result");
    button.disabled = true;
    button.textContent = "Asking…";
    delete result.dataset.error;
    result.textContent = "";
    vision.decision = { status: "thinking" };
    renderDecision();
    drawBoxes();
    const answer = await post("/api/decision/ask", { instruction: $("#decision-instruction").value.trim() });
    button.disabled = false;
    button.textContent = "Ask";
    if (!answer.ok) {
      result.dataset.error = "1";
      result.className = "decision-result bad";
      result.textContent = answer.payload?.detail ?? "The agent could not ask.";
      return;
    }
    vision.decision = answer.payload;
    renderDecision();
    drawBoxes();
  });
  window.addEventListener("resize", drawBoxes);
  visionLoop();
  pollDecision();
}

/* ── Keyboard ───────────────────────────────────────── */
function typing(target) {
  return ["TEXTAREA", "INPUT", "SELECT"].includes(target.tagName) && target.type !== "checkbox" && target.type !== "radio" && target.type !== "range";
}

async function stopAll() {
  const answer = await post("/api/stop-all");
  for (const arm of ARMS) log(arm, "console", answer.ok ? "STOP BOTH sent" : "STOP BOTH failed", "stop");
}

document.addEventListener("keydown", (event) => {
  if (event.code === "Space" && !typing(event.target)) {
    event.preventDefault();
    stopAll();
    return;
  }
});

/* ── Start ──────────────────────────────────────────── */
const ARMS = [];
$("#stop-all").addEventListener("click", stopAll);
const config = await (await fetch("/api/config")).json();
const sceneAge = $("#scene-age");
setInterval(() => { sceneAge.textContent = lastScene ? `live · ${clock(lastScene)}` : "no frame"; }, 500);
await setupAgentSettings(config);
for (const [name, info] of Object.entries(config.arms)) ARMS.push(createArm(name, info));
setupBand(config);
setupDecision();
