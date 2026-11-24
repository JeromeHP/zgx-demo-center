// Playbooks tab: every request type's handling rules, editable by a supervisor.
// Edits are validated server-side, saved to runtime/ (never the committed YAML),
// and take effect on the next agent run.
import {$, esc, fmt} from "./util.js";
import {onTab, wide} from "./tabs.js";

const MODES = {
  route: "A field crew visits; the day is routed.",
  inspection: "An inspector visits; a follow-up visit is booked.",
  appointment: "The resident gets a slot; slots fill by zone and day.",
  sweep: "Hotspots: nearby reports become one stop.",
  transfer: "A partner agency does the work; we track the SLA.",
  outreach: "People, not property: always a human decision.",
  info: "A question answered on the call: no work order.",
};
let data = null, selected = null, filter = {q: "", program: "", mode: ""};

async function load() {
  const r = await fetch("/api/playbooks");
  data = await r.json();
  $("pb-note").innerHTML = `<b>${esc(data.note)}</b> Version <code>${esc(data.version)}</code>.` +
    (data.editing_enabled ? "" : " Editing is off: the runtime folder is not writable.");
  $("pb-modes").innerHTML = Object.entries(MODES).map(([k, v]) => `<dt><span class="mode">${k}</span></dt><dd>${esc(v)}</dd>`).join("");
  $("pb-history").innerHTML = data.history.length
    ? data.history.map((h) => `<li><b>${esc(h.service)}</b> · ${esc(h.fields.join(", "))} · ${esc(h.version)}<br><span class="sub">${esc(h.at.replace("T", " ").slice(0, 16))} UTC · ${esc(h.by)}</span></li>`).join("")
    : `<li class="sub">No edits yet: every type is on its default.</li>`;
  render();
}

function historyCell(h) {
  if (h.p50_days != null) return `${fmt(h.p50_days)} / ${fmt(h.p80_days)} d<div class="sub">median / 80th, closed cases</div>`;
  if (h.same_day_share != null) return `<span class="sub" title="${esc(h.note)}">hand-off · ${Math.round(h.same_day_share * 100)}% same day</span>`;
  return `<span class="sub">${esc(h.note || "—")}</span>`;
}

function render() {
  const programs = [...new Set(data.types.map((t) => t.program_name))].sort();
  const rows = data.types.filter((t) =>
    (!filter.q || (t.service + " " + t.desc + " " + t.owner.join(" ")).toLowerCase().includes(filter.q)) &&
    (!filter.program || t.program_name === filter.program) && (!filter.mode || t.mode === filter.mode));
  $("wide-main").innerHTML = `
    <div class="toolbar">
      <input id="pb-q" placeholder="Search types, owners…" value="${esc(filter.q)}" style="flex:1;min-width:180px">
      <select id="pb-prog"><option value="">All programs</option>${programs.map((p) => `<option ${p === filter.program ? "selected" : ""}>${esc(p)}</option>`).join("")}</select>
      <select id="pb-mode"><option value="">All modes</option>${Object.keys(MODES).map((m) => `<option ${m === filter.mode ? "selected" : ""}>${m}</option>`).join("")}</select>
      <span class="sub">${rows.length} of ${data.types.length} types</span>
    </div>
    <table class="pb"><thead><tr><th>Request type</th><th>Program</th><th>Mode</th><th>Owner</th><th>Default</th>
      <th>SLA days<div class="sub">P1/P2/P3/P4</div></th><th class="num">On site</th><th>History</th><th class="num">Open now</th></tr></thead>
    <tbody>${rows.map((t) => `<tr class="row ${t.service === selected ? "sel" : ""}" data-svc="${esc(t.service)}">
      <td><b>${esc(t.service)}</b> ${t.edited ? `<span class="edited">● edited</span>` : ""}${t.review_always ? ` <span class="sub">· always reviewed</span>` : ""}<div class="sub clamp" title="${esc(t.desc)}">${esc(t.desc)}</div></td>
      <td>${esc(t.program_name)}</td><td><span class="mode">${esc(t.mode)}</span></td>
      <td class="owner">${esc(t.owner[0] || "—")}${t.owner.length > 1 ? `<div class="sub">+${t.owner.length - 1} more</div>` : ""}${t.owner_source === "inferred" ? `<div class="sub">inferred</div>` : ""}</td>
      <td><span class="pri ${t.default_priority}">${t.default_priority}</span></td>
      <td>${["P1", "P2", "P3", "P4"].map((p) => t.sla_days[p]).join(" / ")}</td>
      <td class="num">${t.service_min ? t.service_min + " min" : "—"}</td>
      <td>${historyCell(t.history)}</td><td class="num">${fmt(t.history.open)}</td></tr>`).join("")}</tbody></table>`;
  $("pb-q").oninput = (e) => { filter.q = e.target.value.toLowerCase(); const pos = e.target.selectionStart; render(); const q = $("pb-q"); q.focus(); q.setSelectionRange(pos, pos); };
  $("pb-prog").onchange = (e) => { filter.program = e.target.value; render(); };
  $("pb-mode").onchange = (e) => { filter.mode = e.target.value; render(); };
  $("wide-main").querySelector("tbody").onclick = (e) => {
    const tr = e.target.closest("tr[data-svc]"); if (!tr) return;
    selected = tr.dataset.svc; render(); drawer(data.types.find((t) => t.service === selected));
  };
}

function drawer(t) {
  const d = $("wide-drawer"); d.hidden = false;
  const off = !data.editing_enabled;
  d.innerHTML = `<h2 style="margin:0 0 6px;font-size:15px;letter-spacing:0;text-transform:none;color:var(--text-0)">${esc(t.service)}</h2>
    <p class="lede">${esc(t.desc)}</p>
    <dl class="kv"><dt>Program</dt><dd>${esc(t.program_name)}</dd><dt>Mode</dt><dd><span class="mode">${esc(t.mode)}</span> ${esc(MODES[t.mode])}</dd>
      <dt>Owner</dt><dd>${esc(t.owner.join(", "))}${t.owner_source === "inferred" ? " <span class='sub'>(inferred: the city rarely records it)</span>" : ""}</dd>
      <dt>"Closed" means</dt><dd>${esc({handoff: "handed to the department (fix time not in the data)", resolution: "the case was resolved", appointment: "the appointment was done", info: "never closed"}[t.close])}</dd></dl>
    <div class="field"><label>Default priority</label><select id="e-pri" ${off ? "disabled" : ""}>${["P1", "P2", "P3", "P4"].map((p) => `<option ${p === t.default_priority ? "selected" : ""}>${p}</option>`).join("")}</select></div>
    <div class="field"><label>SLA, days from request</label><div class="sla-grid">${["P1", "P2", "P3", "P4"].map((p) => `<div><span>${p}</span><input type="number" min="0" max="365" id="e-sla-${p}" value="${t.sla_days[p]}" ${off ? "disabled" : ""}></div>`).join("")}</div></div>
    <div class="field"><label>On-site minutes</label><input type="number" min="0" max="480" id="e-min" value="${t.service_min}" ${off ? "disabled" : ""}></div>
    ${t.mode === "inspection" ? `<div class="field"><label>Follow-up visit after (days)</label><input type="number" min="1" max="90" id="e-fu" value="${t.follow_up_days ?? ""}" ${off ? "disabled" : ""}></div>` : ""}
    <div class="field"><label>Raise to P1 when the description says (one phrase per line)</label><textarea id="e-p1" ${off ? "disabled" : ""}>${esc((t.cues.P1 || []).join("\n"))}</textarea></div>
    <div class="field"><label>Raise to P2 when it says</label><textarea id="e-p2" ${off ? "disabled" : ""}>${esc((t.cues.P2 || []).join("\n"))}</textarea></div>
    <div class="field"><label><input type="checkbox" id="e-rev" ${t.review_always ? "checked" : ""} ${off ? "disabled" : ""} style="width:auto"> Always send to a person for review</label></div>
    <div style="display:flex;gap:8px"><button class="btn primary" id="e-save" ${off ? "disabled" : ""}>Save</button>
      ${t.edited ? `<button class="btn" id="e-reset">Reset to default</button>` : ""}<button class="btn" id="e-close">Close</button></div>
    <div class="msg" id="e-msg"></div>`;
  $("e-close").onclick = () => { d.hidden = true; selected = null; render(); };
  if (off) return;
  const lines = (id) => $(id).value.split("\n").map((x) => x.trim()).filter(Boolean);
  $("e-save").onclick = async () => {
    const fields = {default_priority: $("e-pri").value, service_min: +$("e-min").value, review_always: $("e-rev").checked,
      sla_days: Object.fromEntries(["P1", "P2", "P3", "P4"].map((p) => [p, +$("e-sla-" + p).value])),
      cues: Object.fromEntries([["P1", lines("e-p1")], ["P2", lines("e-p2")]].filter(([, v]) => v.length))};
    if ($("e-fu")) fields.follow_up_days = $("e-fu").value ? +$("e-fu").value : null;
    const r = await fetch("/api/playbooks/" + encodeURIComponent(t.service), {method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify({fields})});
    const body = await r.json().catch(() => ({}));
    if (!r.ok) { $("e-msg").className = "msg err"; $("e-msg").textContent = body.detail || r.statusText; return; }
    await load(); drawer(data.types.find((x) => x.service === t.service));
    $("e-msg").className = "msg ok"; $("e-msg").textContent = `Saved as ${body.version}. Agents use it from their next run.`;
  };
  if ($("e-reset")) $("e-reset").onclick = async () => {
    await fetch("/api/playbooks/" + encodeURIComponent(t.service) + "/override", {method: "DELETE"});
    await load(); drawer(data.types.find((x) => x.service === t.service));
  };
}

export function setupPlaybooks() {
  onTab("playbooks", {show: () => { wide(true); load(); }, hide: () => {}});
}
