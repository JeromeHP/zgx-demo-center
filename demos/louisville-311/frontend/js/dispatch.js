// Dispatch tab: the triage desk. A replayed day streams in; the triage agent
// routes what it can and puts the rest in front of a person. Everything here is
// driven by the session's SSE stream (EventSource: the browser resumes with
// Last-Event-ID after a drop, the server replays what was missed).
import {$, esc, fmt} from "./util.js";
import {activate, onTab} from "./tabs.js";
import {LANE, fitTo, flyTo, pickPoint, setWorkLayers, setWorkMode} from "./map.js";

const LANES = [["review", "Review"], ["routed", "Routed"], ["duplicate", "Duplicates"], ["info", "Info calls"]];
let sid = null, es = null, mode = null, items = new Map(), order = [], lane = "review", score = null;
let types = [], countdowns = new Map(), hl = null, renderQueued = false, firstFit = false, visible = false;
// Other tabs (Plan) listen to the same session stream: one EventSource per session.
const subs = [];
export function subscribe(fn) { subs.push(fn); }
export function sessionId() { return sid; }
export function sessionMode() { return mode; }
let booth = {on: false}, picked = null, plannedTabSwitch = false;
const PLAN_EVENTS = ["plan_started", "plan_draft", "step_started", "step_finished", "thinking", "agent_note",
  "plan_ready", "approval_requested", "plan_decided", "plan_finished", "partners_sent"];

const pri = (p) => p ? `<span class="pri ${p}">${p}</span>` : "";

function laneOf(it) { return it.state === "new" ? "new" : it.state; }

// ---------- rendering ----------
function queue() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => { renderQueued = false; render(); });
}

function render() {
  const counts = Object.fromEntries(LANES.map(([k]) => [k, 0]));
  for (const ref of order) { const k = laneOf(items.get(ref)); if (k in counts) counts[k]++; }
  $("d-lanes").innerHTML = LANES.map(([k, label]) =>
    `<button type="button" data-lane="${k}" class="${k === lane ? "on" : ""}">${label} <span class="n">${counts[k]}</span></button>`).join("");
  const list = order.map((r) => items.get(r)).filter((it) => laneOf(it) === lane).reverse();
  $("cards").innerHTML = list.length ? list.slice(0, 150).map(card).join("")
    : `<div class="empty">${sid ? emptyText() : "Pick a day and press Start. Requests arrive in the order the city logged them; the triage agent classifies each from its description (blind to the type the city filed), sets a priority, checks for duplicates nearby and routes it by the playbook. Anything it is unsure of, or that changes who does the work, comes here for a person."}</div>`;
  renderScore();
  drawMap();
}

function emptyText() {
  return {review: "Nothing waiting for a person.", routed: "Nothing routed yet.", duplicate: "No duplicates found.",
          info: "No info calls yet."}[lane] || "";
}

function card(it) {
  const t = it.triage || {};
  const suggested = t.type && t.type !== it.svc_filed ? t.type : null;
  const head = it.svc_filed
    ? (suggested ? `${esc(it.svc_filed)} <span class="sub">→ agent: <b>${esc(suggested)}</b></span>` : esc(it.svc || it.svc_filed))
    : esc(it.svc || "—");
  const dup = it.duplicate_of && items.get(it.duplicate_of);
  const cd = countdowns.get(it.ref);
  const notes = (t.notes || []).map((n) => `<div class="why sub">${esc(n)}</div>`).join("");
  let acts = "";
  if (it.state === "review") {
    acts = `<div class="acts" data-ref="${esc(it.ref)}">
      ${suggested ? `<button class="btn primary" data-act="accept">Accept ${esc(suggested)}</button><button class="btn" data-act="keep_filed">Keep ${esc(it.svc_filed)}</button>`
                  : `<button class="btn primary" data-act="accept">Accept</button>`}
      ${it.duplicate_of ? `<button class="btn" data-act="merge">Merge</button><button class="btn" data-act="notdup">Not a duplicate</button>` : ""}
      <select data-act="type"><option value="">Change type…</option>${types.map((x) => `<option>${esc(x)}</option>`).join("")}</select>
      <select data-act="pri">${["P1", "P2", "P3", "P4"].map((p) => `<option ${p === it.priority ? "selected" : ""}>${p}</option>`).join("")}</select>
    </div>${cd ? `<div class="cd"><i data-cd="${esc(it.ref)}"></i></div>` : ""}`;
  }
  return `<div class="card ${hl === it.ref ? "hl" : ""}" id="card-${esc(it.ref)}">
    <div class="top"><span class="ttl">${head}</span><span>${pri(it.priority)}</span></div>
    <div class="addr">${esc(it.address || "no address")}${it.district ? ` · district ${esc(it.district)}` : ""} · <span class="by">${esc(it.by || "")}</span>${it.blind ? ` <span class="by">· blind</span>` : ""}</div>
    ${it.desc ? `<div class="desc" data-expand>${esc(it.desc)}</div>` : `<div class="why sub">No description.</div>`}
    ${(it.hazards || []).length ? `<div class="chipz">${it.hazards.map((h) => `<span class="hz">${esc(h.replace(/_/g, " "))}</span>`).join("")}</div>` : ""}
    ${it.reason ? `<div class="why">${esc(it.reason)}</div>` : ""}${notes}
    ${(it.review_reasons || []).length ? `<ul class="rs">${it.review_reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}
    ${dup ? `<div class="dup">Possible duplicate of ${esc(dup.svc || dup.svc_filed || "")} at ${esc(dup.address || "")}, ${esc(dup.requested)}: “${esc((dup.desc || "").slice(0, 140))}”</div>` : ""}
    ${it.state !== "review" && it.program ? `<div class="sub">${esc(it.program.replace(/_/g, " "))} · ${esc(it.mode)} · ${esc(it.owner || "")}${it.due ? ` · due ${esc(it.due)}` : ""}</div>` : ""}
    ${it.note ? noteHtml(it.note) : ""}
    ${acts}</div>`;
}

export function noteHtml(n) {
  return `<div class="note"><b>${esc(n.header || "")} — what the resident is told</b><br>${esc(n.text)}
    <span class="sub">${n.by === "model" ? `rewritten by the model (${esc(n.lang)}), checked: dates, numbers and agencies kept, no "fixed" claims` : "template from the plan's facts"}${n.check ? ` · model rewrite rejected: ${esc(n.check)}` : ""}</span></div>`;
}

function renderScore() {
  const s = score;
  if (!s) { $("d-score").innerHTML = ""; return; }
  const tile = (v, label, title) => `<div title="${esc(title || "")}"><b>${v ?? "—"}</b><span>${label}</span></div>`;
  $("d-score").innerHTML =
    tile(s.type_agree_pct != null ? s.type_agree_pct + "%" : "—", `type agrees with city (n=${s.type_blind_n})`, "Blind requests: the agent's type equals the type the city filed. Agreement, not accuracy: the filed type is one call-taker's choice.") +
    tile(s.type_top2_pct != null ? s.type_top2_pct + "%" : "—", "city's type in agent's top 2") +
    tile(s.routing_agree_pct != null ? s.routing_agree_pct + "%" : "—", `routing agrees (n=${s.routing_n})`, "Where the city recorded an agency: it is an owner of the type the agent routed to.") +
    tile(fmt((s.lanes || {}).review || 0), "waiting for a person") +
    tile(fmt(s.p1), "P1 (act today)") +
    tile(s.llm_seconds_per_request != null ? s.llm_seconds_per_request + " s" : "—", `model time / request (${fmt(s.llm)} by model, ${fmt(s.rules)} by rules)`);
}

function drawMap() {
  if (!visible) return;
  const pts = order.map((r) => items.get(r)).filter((it) => it.lat != null);
  const color = (it) => it.state === "review" ? LANE.review : it.state === "routed" ? LANE.routed : LANE.other;
  const layers = [new deck.ScatterplotLayer({
    id: "work", data: pts, pickable: true, stroked: true, radiusUnits: "pixels",
    getPosition: (it) => [it.lon, it.lat],
    getRadius: (it) => (it.priority === "P1" ? 8 : it.state === "new" ? 3.5 : 5),
    getFillColor: (it) => [...color(it), it.state === "new" ? 120 : 230],
    getLineColor: (it) => (it.priority === "P1" ? [255, 255, 255, 255] : [10, 14, 20, 220]),
    getLineWidth: (it) => (it.priority === "P1" ? 2 : 1), lineWidthUnits: "pixels",
    updateTriggers: {getFillColor: [order.length, Date.now()], getRadius: [Date.now()], getLineColor: [Date.now()]},
    onClick: ({object}) => object && select(object.ref, false),
    workTooltip: (it) => `${esc(it.svc || "incoming")} ${it.priority ? "· " + it.priority : ""}<br><span style="color:#7E8A9A">${esc(it.state)} · ${esc(it.address || "")}</span>`,
  })];
  const sw = (c, l) => `<div class="row"><span class="swatch" style="background:rgb(${c})"></span>${l}</div>`;
  setWorkLayers(layers, `<div class="mode">Today's requests</div>${sw(LANE.review, "Waiting for a person")}${sw(LANE.routed, "Routed")}${sw(LANE.other, "Info call, duplicate, or incoming")}<div class="meta">White ring = P1</div>`);
  if (!firstFit && pts.length >= 8) { firstFit = true; fitTo(pts.map((p) => [p.lon, p.lat])); }
}

function select(ref, fly = true) {
  const it = items.get(ref); if (!it) return;
  hl = ref;
  const k = laneOf(it); if (LANES.some(([x]) => x === k)) lane = k;
  render();
  $("card-" + ref)?.scrollIntoView({block: "nearest", behavior: "smooth"});
  if (fly && it.lat != null) flyTo(it.lon, it.lat);
}

// ---------- session ----------
function upsert(it) {
  if (!items.has(it.ref)) order.push(it.ref);
  items.set(it.ref, it);
}

function reset() {
  es?.close(); es = null; items = new Map(); order = []; score = null; countdowns.clear(); hl = null; firstFit = false;
  setRecorded(null);
}

// A recorded booth cycle (agent/recording.py): banner over the map, every action off.
// Everything in the banner comes from the recording itself -- including the hardware.
function setRecorded(info) {
  document.body.classList.toggle("recorded", !!info);
  const b = $("rec-banner");
  b.hidden = !info;
  if (!info) return;
  const hw = info.hardware || {};
  const where = [hw.device_label, hw.accelerator].filter((x) => x && x !== "unknown").join(" · ") || "hardware not recorded";
  b.innerHTML = `<b>⏺ RECORDED RUN</b> A real booth cycle recorded ${esc((info.recorded_at || "").slice(0, 10))} on ${esc(where)}` +
    `${info.model ? ` with ${esc(info.model)}` : ""}, replayed at its original speed. No model is working on this replay, so nothing here can be changed.`;
}

function attach(id) {
  reset();
  sid = id;
  subs.forEach((f) => f("attached", {id}));
  es = new EventSource(`/api/sessions/${id}/events`);
  const on = (type, fn) => es.addEventListener(type, (m) => {
    const d = JSON.parse(m.data).data;
    fn(d); subs.forEach((f) => f(type, d)); queue();
  });
  for (const t of PLAN_EVENTS) on(t, (d) => {
    // A booth with nobody at the keyboard follows the work: Plan tab once planning starts.
    if (t === "plan_started" && booth.on && !plannedTabSwitch) { plannedTabSwitch = true; activate("plan"); }
  });
  on("session_started", (d) => {
    mode = d.mode;
    setRecorded(d.recording || null);
    plannedTabSwitch = false;
    if (booth.on) activate("dispatch");
    $("d-status").textContent = d.mode === "replay"
      ? `${d.day}: ${fmt(d.arrivals)} of the day's ${fmt(d.day_total)} requests (${fmt(d.blind)} classified blind). ${fmt(d.backlog)} open cases and ${fmt(d.handoff_queue)} recent hand-offs loaded for duplicate checks. Playbooks ${d.playbook_version}.`
      : `Live: ${fmt(d.backlog)} open requests as of ${d.day}. Playbooks ${d.playbook_version}. Plan them in the Plan tab.`;
    $("d-banner").hidden = d.mode !== "replay";
  });
  on("status", (d) => { setControls(d.status); if (d.text) $("d-status").textContent = d.text; });
  on("arrival", (d) => {
    upsert(d.item);
    if (d.k == null) return;   // a visitor's report: not part of the replayed day's clock
    $("d-clock").textContent = d.clock; $("d-progress").textContent = `${d.k} / ${d.n}`; $("d-bar").style.width = `${(100 * d.k) / d.n}%`;
  });
  on("triaged", (d) => upsert(d.item));
  on("triage_batch", (d) => { $("d-status").textContent = `Triage agent reading ${d.n} request${d.n === 1 ? "" : "s"}…`; });
  on("review_requested", (d) => { if (d.countdown_s) countdowns.set(d.ref, {until: Date.now() + d.countdown_s * 1000, total: d.countdown_s * 1000}); });
  on("review_resolved", (d) => { countdowns.delete(d.item.ref); upsert(d.item); });
  on("score", (d) => { score = d.score; });
  on("triage_finished", (d) => { score = d.score; $("d-status").textContent = `Done: ${fmt(d.score.processed)} requests triaged — ${fmt(d.score.llm)} by the model, ${fmt(d.score.rules)} by the playbook rules.`; });
  on("fallback", (d) => { if (!d.pid) $("d-status").textContent = d.reason; });
  on("hands_free", (d) => { $("d-hf").checked = d.on; if (!d.on) countdowns.clear(); });
  on("playbook_changed", (d) => { $("d-status").textContent = `Playbook ${d.service} edited (${d.version}): ${d.note}.`; });
  on("run_error", (d) => { if (!d.pid) $("d-status").textContent = "Error: " + d.error; });
  on("comms_ready", (d) => { const it = items.get(d.note.ref); if (it) it.note = d.note; });
  on("booth_next", (d) => { setTimeout(() => attach(d.id), 300); });
  on("booth_cycle", (d) => { $("d-booth-status").textContent = `Booth loop: day ${d.day} done (cycle ${d.cycle}, ${d.plans} plans approved).`; });
  on("session_finished", () => { setControls("done"); es?.close(); });
}

function setControls(status) {
  const live = ["loading", "running", "paused", "triaged", "planning"].includes(status);
  $("d-start").disabled = ["loading", "running", "paused"].includes(status);
  $("d-pause").disabled = !["running", "paused"].includes(status);
  $("d-pause").textContent = status === "paused" ? "Resume" : "Pause";
  $("d-end").disabled = !live;
}

async function start() {
  const v = $("d-day").value;
  const body = v === "live" ? {mode: "live", replace: true} : {mode: "replay", day: v, sample: $("d-sample").value, hands_free: $("d-hf").checked, replace: true};
  const r = await fetch("/api/sessions", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const d = await r.json();
  if (!r.ok) { $("d-status").textContent = d.detail || r.statusText; return; }
  attach(d.id); lane = "review"; render();
}

const control = (body) => sid && fetch(`/api/sessions/${sid}/control`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});

async function decide(ref, decision) {
  const r = await fetch(`/api/sessions/${sid}/review`, {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({decisions: [{ref, ...decision}]})});
  const d = await r.json().catch(() => ({}));
  const err = (d.results || []).find((x) => x.error);
  if (!r.ok || err) $("d-status").textContent = "Review not applied: " + ((err && err.error) || d.detail || r.statusText);
}

async function ensureSession() {
  if (sid) return sid;
  const r = await fetch("/api/sessions", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({mode: "live", replace: true})});
  const d = await r.json(); attach(d.id);
  for (let i = 0; i < 60; i++) {
    const st = await (await fetch(`/api/sessions/${d.id}/state`)).json();
    if (st.status === "triaged") break;
    await new Promise((res) => setTimeout(res, 500));
  }
  return d.id;
}

async function sendReport() {
  const desc = $("r-desc").value.trim(), addr = $("r-addr").value.trim();
  if (!desc) { $("r-result").innerHTML = `<div class="msg err">Describe the problem first.</div>`; return; }
  if (!addr && !picked) { $("r-result").innerHTML = `<div class="msg err">Give an address or pick the spot on the map.</div>`; return; }
  $("r-send").disabled = true;
  $("r-result").innerHTML = `<div class="meta"><span class="spin"></span>The triage agent is reading your report…</div>`;
  try {
    const id = await ensureSession();
    const body = {description: desc, address: addr || null};
    if (picked) { body.lon = picked[0]; body.lat = picked[1]; }
    const r = await fetch(`/api/sessions/${id}/complaints`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    const d = await r.json();
    if (!r.ok) { $("r-result").innerHTML = `<div class="msg err">${esc(d.detail || r.statusText)}</div>`; return; }
    upsert({...d.item, note: d.note});
    const t = d.item.triage || {};
    $("r-result").innerHTML = `<div class="card"><div class="top"><span class="ttl">${esc(d.item.svc || "Needs a dispatcher")}</span>${pri(d.item.priority)}</div>
      <div class="addr">${esc(d.item.address || "map point")} · located by ${esc(d.located)} · triaged in ${d.seconds}s · ${esc(d.item.owner || "")}</div>
      ${t.priority_reason ? `<div class="why">${esc(t.priority_reason)}</div>` : ""}
      ${d.duplicate ? `<div class="dup">Already reported: ${esc(d.duplicate.rid)} (${esc(d.duplicate.svc || "")}, ${esc(d.duplicate.requested)}) at ${esc(d.duplicate.address || "")}</div>` : ""}
      ${(d.item.review_reasons || []).length ? `<ul class="rs">${d.item.review_reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
      ${noteHtml(d.note)}
      <div class="acts"><button class="btn" id="r-es">En español</button><button class="btn" id="r-pol">Rewrite warmer</button></div></div>`;
    const redo = async (lang, polish) => {
      const rr = await fetch(`/api/sessions/${id}/notes`, {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({refs: [d.item.ref], lang, polish})});
      const nn = (await rr.json()).notes?.[0];
      if (nn) { $("r-result").querySelector(".note").outerHTML = noteHtml(nn); const it = items.get(d.item.ref); if (it) it.note = nn; }
    };
    $("r-es").onclick = () => redo("es", true);
    $("r-pol").onclick = () => redo("en", true);
    if (d.item.lat != null) flyTo(d.item.lon, d.item.lat, 16);
    picked = null; $("r-loc").textContent = "";
  } finally { $("r-send").disabled = false; }
}

async function boothStatus() {
  try {
    booth = await (await fetch("/api/booth")).json();
    $("d-booth").checked = booth.on;
    if (document.activeElement !== $("d-booth-src")) $("d-booth-src").value = booth.source || "auto";
    const src = booth.playing === "recorded" ? "playing a recording" : booth.playing === "live" ? "live" : booth.source;
    if (booth.on) $("d-booth-status").textContent = `Booth loop (${booth.source}: ${src}): ${booth.stage} · ${booth.day} · ${booth.cycles} cycle(s) done${booth.error_count ? ` · ${booth.error_count} error(s)` : ""}${booth.last_cycle_s ? ` · last cycle ${booth.last_cycle_s}s` : ""}${booth.probe && booth.playing === "recorded" ? ` · ${booth.probe}` : ""}`;
    else if (!$("d-booth-status").textContent.startsWith("Booth loop: day")) $("d-booth-status").textContent = "";
  } catch (_) { /* status only */ }
}

export function setupDispatch() {
  onTab("dispatch", {
    show: () => { visible = true; document.body.classList.add("work-on"); setWorkMode(true); render(); },
    hide: () => { visible = false; document.body.classList.remove("work-on"); setWorkMode(false); },
  });
  fetch("/api/replay_days").then((r) => r.json()).then((d) => {
    $("d-day").innerHTML = d.days.map((x) => `<option value="${x.day}">${esc(x.label)} — ${x.day}</option>`).join("") +
      (d.live_as_of ? `<option value="live">Live backlog — open as of ${d.live_as_of}</option>` : "");
  });
  fetch("/api/playbooks").then((r) => r.json()).then((d) => { types = d.types.map((t) => t.service).sort(); });
  $("d-day").onchange = () => { $("d-sample").disabled = $("d-day").value === "live"; };
  $("d-start").onclick = start;
  $("d-pause").onclick = () => control({action: $("d-pause").textContent === "Resume" ? "resume" : "pause"});
  $("d-end").onclick = () => control({action: "end"});
  $("d-hf").onchange = () => control({action: "hands_free", on: $("d-hf").checked});
  $("d-lanes").onclick = (e) => { const b = e.target.closest("button[data-lane]"); if (b) { lane = b.dataset.lane; render(); } };
  $("cards").addEventListener("click", (e) => {
    if (e.target.matches("[data-expand]")) { e.target.classList.toggle("open"); return; }
    const c = e.target.closest(".card"); const acts = e.target.closest(".acts");
    if (acts && e.target.matches("button[data-act]")) {
      const ref = acts.dataset.ref, act = e.target.dataset.act, p = acts.querySelector("select[data-act=pri]").value;
      if (act === "accept" || act === "keep_filed") decide(ref, {action: act, priority: p});
      else if (act === "merge") decide(ref, {action: "accept", priority: p, duplicate: "confirm"});
      else if (act === "notdup") decide(ref, {action: "accept", priority: p, duplicate: "reject"});
      return;
    }
    if (c && !acts) select(c.id.slice(5));
  });
  $("cards").addEventListener("change", (e) => {
    const acts = e.target.closest(".acts"); if (!acts) return;
    if (e.target.matches("select[data-act=type]") && e.target.value) {
      decide(acts.dataset.ref, {action: "set", type: e.target.value, priority: acts.querySelector("select[data-act=pri]").value});
    }
  });
  setInterval(() => {   // hands-free countdown bars
    for (const [ref, c] of countdowns) {
      const el = document.querySelector(`[data-cd="${CSS.escape(ref)}"]`);
      if (el) el.style.width = `${Math.max(0, (100 * (c.until - Date.now())) / c.total)}%`;
    }
  }, 250);
  fetch("/api/sessions/active").then((r) => r.ok ? r.json() : {}).then((d) => { if (d.id) attach(d.id); });
  // citizen side
  let addrTimer = null;
  $("r-addr").addEventListener("input", () => {
    clearTimeout(addrTimer);
    addrTimer = setTimeout(async () => {
      const q = $("r-addr").value.trim(); if (q.length < 3) return;
      const d = await (await fetch("/api/addresses?q=" + encodeURIComponent(q))).json();
      $("r-addrs").innerHTML = d.addresses.map((a) => `<option value="${esc(a)}">`).join("");
    }, 200);
  });
  $("r-pick").onclick = async () => {
    $("r-loc").textContent = "click the map…";
    picked = await pickPoint();
    $("r-loc").textContent = `picked ${picked[1].toFixed(5)}, ${picked[0].toFixed(5)}`;
  };
  $("r-send").onclick = sendReport;
  $("d-booth").onchange = async () => {
    await fetch("/api/booth", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: $("d-booth").checked ? "start" : "stop", sample: +$("d-sample").value || 60, source: $("d-booth-src").value})});
    boothStatus();
    if ($("d-booth").checked) setTimeout(() => fetch("/api/sessions/active").then((r) => r.json()).then((d) => d.id && d.id !== sid && attach(d.id)), 1500);
  };
  $("d-booth-src").onchange = async () => {   // takes effect at the next cycle
    await fetch("/api/booth", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: "source", source: $("d-booth-src").value})});
    boothStatus();
  };
  boothStatus(); setInterval(boothStatus, 5000);
}
