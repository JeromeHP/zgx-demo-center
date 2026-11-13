// Plan tab: one planner agent per work program turns the triaged backlog into
// tomorrow's crew plan; a supervisor approves, overrides or sends it back.
// Crews are SIMULATED (the city publishes none); the requests are real.
import {$, esc, fmt} from "./util.js";
import {onTab} from "./tabs.js";
import {LANE, fitTo, setWorkLayers, setWorkMode} from "./map.js";
import {noteHtml, sessionId, subscribe} from "./dispatch.js";

let visible = false, programs = null, selected = null, plans = new Map(), steps = new Map();
let detail = null, crewSel = null, whatIf = null, countdown = null, renderQueued = false, notes = null, notesLoading = null, detailLoading = null;

const CHIP = {drafting: ["run", "drafting"], planning: ["run", "agent planning"], awaiting_approval: ["wait", "awaiting approval"],
              approved: ["ok", "approved"], failed: ["", "failed"], cancelled: ["", "cancelled"]};

function queue() { if (!renderQueued) { renderQueued = true; requestAnimationFrame(() => { renderQueued = false; render(); }); } }

async function loadPrograms() {
  const sid = sessionId();
  if (!sid) { programs = null; render(); return; }
  const r = await fetch(`/api/sessions/${sid}/programs`);
  if (!r.ok) { programs = null; render(); return; }
  programs = await r.json();
  for (const p of programs.programs) if (p.plan) plans.set(p.plan.id, p.plan);
  render();
}

async function loadDetail(pid) {
  detailLoading = pid;
  const r = await fetch(`/api/sessions/${sessionId()}/plans/${pid}`);
  detailLoading = null;
  if (!r.ok) return;
  const got = await r.json();
  // A slower response for another program must not replace the one on screen.
  if (selected && latestFor(selected)?.id !== got.id) return;
  detail = got;
  if (crewSel && !detail.crews.some((c) => c.crew === crewSel)) crewSel = null;
  render();
  const pts = detail.crews.flatMap((c) => c.stops.map((s) => [s.lon, s.lat]));
  if (pts.length) fitTo(pts, 80);
}

function latestFor(program) {
  let best = null;
  for (const p of plans.values()) if (p.program === program) best = p;
  return best;
}

// ---------- left pane ----------
function render() {
  $("p-all").disabled = !programs;
  if (!programs) {
    $("p-lede").textContent = "Start a session in Dispatch first (a replayed day or the live backlog), then plan its work here.";
    $("p-programs").innerHTML = ""; renderPanel(); return;
  }
  $("p-lede").innerHTML = `Plans for <b>${esc(programs.plan_date)}</b>. A solver drafts each program's routes; the planner agent handles the exceptions — hotspot sweeps, P1s, overtime, deferrals with reasons — then briefs each crew. A supervisor approves.`;
  const rows = programs.programs.map((p) => {
    const plan = latestFor(p.program);
    const [cls, label] = plan ? CHIP[plan.status] || ["", plan.status] : ["", ""];
    const m = plan?.metrics;
    return `<div class="prog ${selected === p.program ? "sel" : ""}" data-prog="${esc(p.program)}">
      <span class="nm">${esc(p.name)}${plan ? ` <span class="chipst ${cls}">${esc(label)}</span>` : ""}${plan?.by === "fixed pipeline" ? ` <span class="chipst fp">fixed pipeline</span>` : ""}</span>
      <button class="btn" data-plan="${esc(p.program)}" ${plan && ["drafting", "planning"].includes(plan.status) ? "disabled" : ""}>${plan ? "Re-plan" : "Plan"}</button>
      <span class="st">${fmt(p.open)} open · ${fmt(p.p1)} P1 · ${fmt(p.due)} due · ${p.crews} ${esc(p.crew_label)}s${p.unlocated ? ` · ${fmt(p.unlocated)} need a location` : ""}
        ${m ? `<br>Plan: ${fmt(m.served)} served, P1 ${m.p1_served}/${m.p1_total}, ${m.travel_per_request} min driving per request` : ""}</span></div>`;
  }).join("");
  const partners = programs.partners.reduce((a, p) => a + p.requests, 0);
  $("p-programs").innerHTML = rows + `<div class="prog ${selected === "partners" ? "sel" : ""}" data-prog="partners">
      <span class="nm">Partner agencies &amp; outreach</span><span></span>
      <span class="st">${fmt(partners)} requests for ${programs.partners.length} partners · ${fmt(programs.outreach_total)} outreach cases for a person</span></div>`;
  const tl = selected && latestFor(selected) ? steps.get(latestFor(selected).id) || [] : [];
  $("p-tl-h").hidden = !tl.length;
  $("timeline-cards").innerHTML = tl.map((st) => `<div class="step ${st.kind === "agent" ? "agent" : ""} ${st.status === "warn" ? "warn" : ""}">
      <div class="t">${esc(st.title)}${st.elapsed != null ? ` <span class="sub">${st.elapsed}s</span>` : ""}</div>
      ${st.summary ? `<div class="s">${esc(st.summary)}</div>` : `<div class="s sub"><span class="spin"></span>working…</div>`}
      ${st.note ? `<div class="s">${esc(st.note)}</div>` : ""}${st.think ? `<div class="think">${esc(st.think.slice(-300))}</div>` : ""}</div>`).join("");
  renderPanel();
  drawRoutes();
}

// ---------- right panel ----------
function cmpRow(label, a, b, c, better) {
  // Compare the leading numbers ("75/140" -> 75, "3.2" -> 3.2); rows with no better direction get no highlight.
  const win = (x, y) => {
    if (!better || x == null || y == null) return "";
    const nx = parseFloat(x), ny = parseFloat(y);
    return (better === "high" ? nx > ny : nx < ny) ? "win" : "";
  };
  return `<tr><td>${label}</td><td class="${win(a, b)}">${a ?? "—"}</td><td>${b ?? "—"}</td>${whatIf ? `<td>${c ?? "—"}</td>` : ""}</tr>`;
}

function renderPanel() {
  const el = $("plan-panel");
  document.body.classList.toggle("plan-on", visible && !!selected);
  if (!visible || !selected) { el.innerHTML = ""; return; }
  if (selected === "partners") { el.innerHTML = partnersHtml(); return; }
  const plan = latestFor(selected);
  if (!plan) { el.innerHTML = `<div class="empty">Not planned yet. Press <b>Plan</b> to have the agent build ${esc(selected.replace(/_/g, " "))}'s plan.</div>`; return; }
  const d = detail && detail.id === plan.id ? detail : null;
  if (!d && detailLoading !== plan.id && plan.metrics) loadDetail(plan.id);
  const m = plan.metrics || {}, b = plan.baseline || {}, w = whatIf?.what_if || {};
  const cd = countdown && countdown.pid === plan.id ? `<div class="cd" style="height:3px;background:var(--bg-3);margin-top:6px"><i id="p-cd" style="display:block;height:100%;background:#f2c46d;width:100%"></i></div>` : "";
  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:baseline"><b style="font-size:14px">${esc(programs?.programs.find((x) => x.program === selected)?.name || selected)}</b>
      <span class="chipst ${(CHIP[plan.status] || [""])[0]}">${esc((CHIP[plan.status] || ["", plan.status])[1])}</span></div>
    <div class="meta">${esc(plan.plan_date)} · ${plan.by === "agent" ? "planned by the agent" : "fixed pipeline: " + esc(plan.fallback)}${plan.seconds ? ` in ${plan.seconds}s` : ""} · playbooks pinned</div>
    ${plan.summary ? `<p class="lede" style="margin-top:8px">${esc(plan.summary)}</p>` : ""}
    <table class="cmp"><thead><tr><th></th><th>This plan</th><th>First come, first served</th>${whatIf ? `<th>What-if</th>` : ""}</tr></thead><tbody>
      ${cmpRow("P1 served", m.p1_total != null ? `${m.p1_served}/${m.p1_total}` : null, b.p1_total != null ? `${b.p1_served}/${b.p1_total}` : null, w.p1_total != null ? `${w.p1_served}/${w.p1_total}` : null, "high")}
      ${cmpRow("Requests served", m.served, b.served, w.served, "high")}
      ${cmpRow("Due requests left (SLA)", m.breaches_left, b.breaches_left, w.breaches_left, "low")}
      ${cmpRow("Driving per request (min)", m.travel_per_request, b.travel_per_request, w.travel_per_request, "low")}
      ${cmpRow("Crew time used", m.utilization != null ? Math.round(m.utilization * 100) + "%" : null, b.utilization != null ? Math.round(b.utilization * 100) + "%" : null, w.utilization != null ? Math.round(w.utilization * 100) + "%" : null)}
    </tbody></table>
    <div class="meta">Same SIMULATED crews and travel model on both sides. "First come, first served" takes the oldest requests first with no sweeps, priorities or deferrals.</div>
    <div class="h3">What if</div>
    <div class="wi">Crews <input type="number" id="w-crews" value="${whatIf?.extra_crews ?? 1}" min="-5" max="5"> · shift minutes <input type="number" id="w-min" value="${whatIf?.extra_minutes ?? 0}" step="30" min="-120" max="120">
      <button class="btn" id="w-go">Try it</button>${whatIf ? `<button class="btn" id="w-replan">Re-plan with these crews</button>` : ""}</div>
    ${whatIf ? `<div class="meta">${whatIf.what_if_crews} crews instead of ${whatIf.current_crews}${whatIf.extra_minutes ? `, ${whatIf.extra_minutes > 0 ? "+" : ""}${whatIf.extra_minutes} min per shift` : ""}; the agent's decisions held fixed; solved in ${whatIf.seconds}s.</div>` : ""}
    ${plan.status === "awaiting_approval" ? `<div class="h3">Supervisor</div><div class="wi">
      <button class="btn primary" id="a-ok">Approve</button><button class="btn" id="a-back">Send back</button>
      <input id="a-note" placeholder="note for the agent…" style="flex:1;min-width:120px;width:auto"></div>${cd}` : ""}
    ${plan.status === "approved" ? `<div class="msg ok">Approved: ${fmt(m.served)} requests are scheduled on the crews below.</div>
      <div class="h3">Citizen updates <span class="sub">(the 311 data's status notes are empty; these are written from the plan)</span></div>
      <div id="p-notes">${notes && notes.pid === plan.id ? notes.list.map(noteHtml).join("") : `<div class="meta"><span class="spin"></span>writing…</div>`}</div>
      <div class="wi"><button class="btn" id="n-es">En español</button><button class="btn" id="n-pol">Rewrite warmer</button><span class="meta" id="n-msg"></span></div>` : ""}
    ${d ? planDetailHtml(d) : `<div class="meta"><span class="spin"></span>loading the plan…</div>`}`;
  bindPanel(plan);
}

function planDetailHtml(d) {
  const crews = d.crews.map((c) => `<div class="crew ${crewSel === c.crew ? "sel" : ""}" data-crew="${esc(c.crew)}">
      <div class="h"><span>${esc(c.crew)} · ${esc(c.label)}</span><span class="sub">${c.stops.length} stops · back ${esc(c.end)}${c.overtime_min ? ` · +${c.overtime_min} min OT` : ""}</span></div>
      <div class="b">${esc(c.briefing || "")}</div>
      ${crewSel === c.crew ? `<div class="b">${c.stops.map((s) => `${s.n}. ${esc(s.arrive)} ${esc(s.type)}${s.sweep ? ` (sweep of ${s.refs.length})` : ""} ${s.priority === "P1" ? "<b>P1</b>" : ""} — ${esc(s.address || "")}`).join("<br>")}</div>` : ""}
    </div>`).join("");
  const rules = (d.defer_rules || []).map((r) => `<li>${esc([r.type, r.priority].filter(Boolean).join(" ") || "any")}: ${esc(r.reason)}</li>`).join("");
  const esc_ = (d.escalations || []).map((e) => `<li>${esc(e.ref)} → ${esc(e.to)}: ${esc(e.reason)}</li>`).join("");
  return `<div class="h3">Crews (SIMULATED) — click one</div>${crews}
    ${rules ? `<div class="h3">Deferred, with reasons</div><ul class="hist">${rules}</ul>` : ""}
    ${esc_ ? `<div class="h3">Escalated</div><ul class="hist">${esc_}</ul>` : ""}
    <div class="h3">Also</div><div class="meta">${fmt(d.unassigned_total)} jobs not on today's routes · ${fmt(d.follow_ups)} follow-up inspections booked ·
      ${fmt(d.booked_later)} appointments booked for later days · ${fmt(d.hotspots)} hotspots (${fmt(d.swept)} swept) · ${fmt(d.unlocated)} requests need a location</div>`;
}

function partnersHtml() {
  const rows = programs.partners.map((p) => `<tr><td>${esc(p.partner)}</td><td>${fmt(p.requests)}</td><td>${fmt(p.p1)}</td><td>${fmt(p.overdue)}</td><td>${fmt(p.sent)}</td></tr>`).join("");
  const out = programs.outreach.slice(0, 12).map((o) => `<li>${esc(o.svc)} · ${esc(o.address || "no address")} · ${esc(o.requested)}</li>`).join("");
  return `<b style="font-size:14px">Partner agencies &amp; outreach</b>
    <p class="lede" style="margin-top:6px">Work another agency does: no city crew is scheduled. Each partner gets a packet, and the SLA is tracked here.</p>
    <table class="cmp"><thead><tr><th>Partner</th><th>Requests</th><th>P1</th><th>Overdue</th><th>Sent</th></tr></thead><tbody>${rows}</tbody></table>
    <button class="btn primary" id="pk-send">Send packets</button>
    <div class="h3">Street outreach — a person decides (${fmt(programs.outreach_total)})</div><ul class="hist">${out || "<li class='sub'>None.</li>"}</ul>`;
}

async function loadNotes(plan) {
  const r = await fetch(`/api/sessions/${sessionId()}/plans/${plan.id}/notes?limit=6`);
  if (r.ok) { notes = {pid: plan.id, list: (await r.json()).notes}; render(); }
}

async function rewriteNotes(lang, polish) {
  if (!notes) return;
  $("n-msg").innerHTML = `<span class="spin"></span>the model is rewriting ${notes.list.length} notes…`;
  const r = await fetch(`/api/sessions/${sessionId()}/notes`, {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({refs: notes.list.map((n) => n.ref), lang, polish})});
  if (r.ok) { const out = (await r.json()).notes; notes = {pid: notes.pid, list: out};
    const kept = out.filter((n) => n.by === "model").length; render();
    $("n-msg").textContent = `${kept} of ${out.length} rewrites passed the checks`; }
}

function bindPanel(plan) {
  const sid = sessionId();
  if (plan && plan.status === "approved" && !(notes && notes.pid === plan.id) && notesLoading !== plan.id) {
    notesLoading = plan.id; loadNotes(plan);
  }
  if ($("n-es")) $("n-es").onclick = () => rewriteNotes("es", true);
  if ($("n-pol")) $("n-pol").onclick = () => rewriteNotes("en", true);
  const post = (path, body) => fetch(`/api/sessions/${sid}${path}`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if ($("pk-send")) $("pk-send").onclick = async () => { await post("/partners/send", {}); loadPrograms(); };
  if (!plan) return;
  if ($("w-go")) $("w-go").onclick = async () => {
    const r = await post(`/plans/${plan.id}/whatif`, {extra_crews: +$("w-crews").value, extra_minutes: +$("w-min").value});
    whatIf = r.ok ? await r.json() : null; render();
  };
  if ($("w-replan")) $("w-replan").onclick = async () => {
    await post("/plans", {program: plan.program, extra_crews: whatIf.replan_extra_crews, extra_minutes: whatIf.replan_extra_minutes});
    whatIf = null;
  };
  if ($("a-ok")) $("a-ok").onclick = () => post(`/plans/${plan.id}/decision`, {action: "approve"});
  if ($("a-back")) $("a-back").onclick = () => post(`/plans/${plan.id}/decision`, {action: "send_back", note: $("a-note").value || "Try again."});
  document.querySelectorAll("#plan-panel .crew").forEach((el) => el.onclick = () => { crewSel = crewSel === el.dataset.crew ? null : el.dataset.crew; render(); });
}

// ---------- map ----------
function drawRoutes() {
  if (!visible) return;
  const d = detail && selected && latestFor(selected)?.id === detail.id ? detail : null;
  if (!d) { setWorkLayers([], `<div class="mode">Crew routes</div><div class="meta">Pick a planned program.</div>`); return; }
  const paths = d.crews.filter((c) => c.stops.length).map((c) => ({crew: c.crew, sel: c.crew === crewSel,
    path: [[c.depot.lon, c.depot.lat], ...c.stops.map((s) => [s.lon, s.lat]), [c.depot.lon, c.depot.lat]]}));
  const stops = d.crews.flatMap((c) => c.stops.map((s) => ({...s, crew: c.crew, sel: c.crew === crewSel})));
  const depots = Object.values(Object.fromEntries(d.crews.map((c) => [c.depot.id, c.depot])));
  const sel = stops.filter((s) => s.sel);
  const layers = [
    new deck.PathLayer({id: "routes", data: paths, getPath: (p) => p.path, widthUnits: "pixels",
      getWidth: (p) => (p.sel ? 4 : 2), getColor: (p) => (p.sel ? [...LANE.review, 255] : [...LANE.routed, crewSel ? 70 : 170]),
      updateTriggers: {getWidth: [crewSel], getColor: [crewSel]}}),
    new deck.ScatterplotLayer({id: "stops", data: stops, pickable: true, stroked: true, radiusUnits: "pixels",
      getPosition: (s) => [s.lon, s.lat], getRadius: (s) => (s.sweep ? 7 : s.priority === "P1" ? 6 : 4),
      getFillColor: (s) => (s.sel ? [...LANE.review, 255] : [...LANE.routed, crewSel ? 90 : 230]),
      getLineColor: (s) => (s.priority === "P1" ? [255, 255, 255, 255] : [10, 14, 20, 220]),
      getLineWidth: (s) => (s.priority === "P1" ? 2 : 1), lineWidthUnits: "pixels", updateTriggers: {getFillColor: [crewSel]},
      onClick: ({object}) => { if (object) { crewSel = object.crew; render(); } },
      workTooltip: (s) => `${esc(s.crew)} stop ${s.n} · ${esc(s.arrive)}<br>${esc(s.type)}${s.sweep ? ` (sweep of ${s.refs.length})` : ""} · ${esc(s.priority)}<br><span style="color:#7E8A9A">${esc(s.address || "")}</span>`}),
    new deck.TextLayer({id: "stop-n", data: sel, getPosition: (s) => [s.lon, s.lat], getText: (s) => String(s.n), getSize: 12,
      getColor: [255, 255, 255, 255], getPixelOffset: [0, -14], fontWeight: 700, outlineWidth: 2, outlineColor: [10, 14, 20, 255],
      fontSettings: {sdf: true}}),
    new deck.ScatterplotLayer({id: "depots", data: depots, radiusUnits: "pixels", getPosition: (x) => [x.lon, x.lat], getRadius: 7,
      getFillColor: [242, 244, 247, 255], stroked: true, getLineColor: [10, 14, 20, 255], lineWidthUnits: "pixels", getLineWidth: 2}),
    new deck.TextLayer({id: "depot-n", data: depots, getPosition: (x) => [x.lon, x.lat], getText: (x) => x.name, getSize: 11,
      getColor: [242, 196, 109, 255], getPixelOffset: [0, 16], outlineWidth: 2, outlineColor: [10, 14, 20, 255], fontSettings: {sdf: true}}),
  ];
  const sw = (c, l) => `<div class="row"><span class="swatch" style="background:rgb(${c})"></span>${l}</div>`;
  setWorkLayers(layers, `<div class="mode">Crew routes · ${esc(d.plan_date)}</div>${sw(LANE.routed, "Route and stop")}${sw(LANE.review, "Selected crew")}
    ${sw([242, 244, 247], "Depot (SIMULATED)")}<div class="meta">White ring = P1 · large dot = hotspot sweep</div>`);
}

// ---------- events ----------
function onEvent(type, d) {
  if (type === "attached") { plans.clear(); steps.clear(); detail = null; selected = null; whatIf = null; setTimeout(loadPrograms, 400); return; }
  if (type === "triage_finished" || type === "partners_sent") { loadPrograms(); return; }
  if (!d || !d.pid) return;
  const list = steps.get(d.pid) || []; steps.set(d.pid, list);
  if (type === "plan_started") {
    plans.set(d.pid, {id: d.pid, program: d.program, status: "drafting", plan_date: d.plan_date});
    if (!selected || (!d.queued && selected !== d.program)) selected = d.program;
  } else if (type === "plan_draft" || type === "plan_ready" || type === "plan_decided") {
    plans.set(d.pid, d.summary);
    if (selected === d.summary.program) loadDetail(d.pid);
    if (type === "plan_decided") { countdown = null; loadPrograms(); }
  } else if (type === "step_started") {
    list.push({sid: d.sid, title: d.kind === "agent" ? `Planner reasoning · turn ${d.turn}` : d.title + (d.args && Object.keys(d.args).length ? " " + JSON.stringify(d.args).slice(0, 90) : ""), kind: d.kind});
  } else if (type === "step_finished") {
    const st = list.find((x) => x.sid === d.sid); if (st) { st.summary = d.summary; st.status = d.status; st.elapsed = d.elapsed_s; }
  } else if (type === "thinking") {
    const st = list.find((x) => x.sid === d.sid); if (st) st.think = (st.think || "") + d.text;
  } else if (type === "agent_note") {
    const st = list.find((x) => x.sid === d.sid); if (st) st.note = d.text;
  } else if (type === "fallback") {
    list.push({sid: "fb" + list.length, title: "Fixed pipeline", summary: d.reason, status: "warn", kind: "system"});
  } else if (type === "approval_requested") {
    if (d.countdown_s) countdown = {pid: d.pid, until: Date.now() + d.countdown_s * 1000, total: d.countdown_s * 1000};
  }
  queue();
}

export function setupPlan() {
  subscribe(onEvent);
  onTab("plan", {
    show: () => { visible = true; document.body.classList.add("work-on"); setWorkMode(true); loadPrograms(); if (selected && latestFor(selected)) loadDetail(latestFor(selected).id); },
    hide: () => { visible = false; document.body.classList.remove("work-on", "plan-on"); setWorkMode(false); },
  });
  $("p-programs").addEventListener("click", async (e) => {
    const b = e.target.closest("button[data-plan]");
    if (b) {
      const r = await fetch(`/api/sessions/${sessionId()}/plans`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({program: b.dataset.plan})});
      if (!r.ok) $("p-status").textContent = (await r.json().catch(() => ({}))).detail || r.statusText;
      selected = b.dataset.plan; whatIf = null; crewSel = null; detail = null; render(); return;
    }
    const row = e.target.closest(".prog");
    if (row) { selected = row.dataset.prog; whatIf = null; crewSel = null; const p = latestFor(selected); detail = null; render(); if (p) loadDetail(p.id); }
  });
  $("p-all").onclick = async () => {
    const r = await fetch(`/api/sessions/${sessionId()}/plans`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({program: "all"})});
    $("p-status").textContent = r.ok ? "Planning every program, most urgent first…" : ((await r.json().catch(() => ({}))).detail || r.statusText);
  };
  setInterval(() => {
    if (!countdown) return;
    const el = $("p-cd"); if (el) el.style.width = `${Math.max(0, (100 * (countdown.until - Date.now())) / countdown.total)}%`;
  }, 250);
}
