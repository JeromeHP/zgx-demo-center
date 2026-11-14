// Boot and filter wiring. Map, timeline and research live in their own
// modules; this one owns the filters and the refresh cycle that ties them.
import {$, esc, fmt, fmtSpan} from "./util.js";
import {makeBuckets, rangeDates, state} from "./state.js";
import {initMap, notice, scheduleMap} from "./map.js";
import {drawHist, loadTimeline, resetRange, setupTimeline} from "./timeline.js";
import {setupResearch} from "./research.js";
import {setupTabs} from "./tabs.js";
import {setupPlaybooks} from "./playbooks.js";
import {setupDispatch} from "./dispatch.js";
import {setupPlan} from "./plan.js";
import {setupInsights} from "./insights.js";

function refresh() { loadTimeline(); drawHist(); scheduleMap(); }

function updateStats({total, open, ms, unmapped}) {
  const [a, b] = rangeDates();
  $("st-span").textContent = fmtSpan(a, b);
  $("st-count").textContent = fmt(total) + " requests";
  const parts = ["in view"];
  if (open != null) parts.push(`· ${fmt(open)} open`);
  if (ms != null) parts.push(`· DuckDB ${ms.toFixed(0)} ms`);
  let meta = parts.join(" ");
  // Honesty line: the map cannot draw requests with no usable location
  // (every info call, and requests logged without an address).
  if (unmapped) meta += `<br>+ ${fmt(unmapped)} matching with no map location`;
  $("st-meta").innerHTML = meta;
}

function setupFilters(s) {
  const fill = (id, items) => { for (const [v, label] of items) $(id).insertAdjacentHTML("beforeend", `<option value="${esc(v)}">${esc(label)}</option>`); };
  fill("f-group", s.groups.filter((g) => s.services.some((x) => x.group === g)).map((g) => [g, g]));
  const fillServices = () => {
    $("f-service").innerHTML = `<option value="">All request types</option>`;
    fill("f-service", s.services.filter((x) => !state.group || x.group === state.group).map((x) => [x.name, `${x.name} (${fmt(x.n)})`]));
  };
  fillServices();
  fill("f-district", s.districts.map((d) => [d, `Council district ${d}`]));

  $("f-group").onchange = (e) => { state.group = e.target.value; state.service = ""; fillServices(); refresh(); };
  $("f-service").onchange = (e) => { state.service = e.target.value; refresh(); };
  $("f-district").onchange = (e) => { state.district = e.target.value; refresh(); };
  $("f-status").onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    state.status = b.dataset.v;
    $("f-status").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    refresh();
  };
  $("f-reset").onclick = () => { resetFilters(); fillServices(); refresh(); };
  $("where-clear").onclick = () => { setWhere(""); refresh(); };
}

function resetFilters() {
  state.group = state.service = state.district = state.status = "";
  $("f-group").value = $("f-service").value = $("f-district").value = "";
  $("f-status").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.v === ""));
  resetRange();
}

function setWhere(w) {
  state.where = w || "";
  $("where-chip").style.display = state.where ? "block" : "none";
  $("where-text").textContent = state.where;
}

(async function boot() {
  let s, src;
  try {
    [s, src] = await Promise.all([fetch("/api/summary").then((r) => r.ok ? r.json() : Promise.reject(r)),
                                  fetch("/api/sources").then((r) => r.json())]);
  } catch (e) {
    initMap(false, updateStats);
    notice("311 data is not installed. Run Install for this demo from the Demo Center.");
    return;
  }
  state.summary = s;
  state.buckets = makeBuckets(s.date_min, s.date_max, s.bucket);
  setupFilters(s);
  setupTimeline(scheduleMap);
  setupResearch((mapWhere) => { resetFilters(); setWhere(mapWhere); refresh(); });
  setupTabs();
  setupPlaybooks();
  setupDispatch();
  setupPlan();
  setupInsights();
  $("provenance").textContent =
    `Louisville Metro 311 · ${fmt(s.requests)} requests · ${fmtSpan(s.date_min, s.date_max)} · historical record, not live data`;
  initMap(!!src.basemap, updateStats);
  loadTimeline();
})();
