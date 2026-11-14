// Insights tab: three questions a 311 director asks, answered by SQL
// (backend/insights.py). No model computes these numbers; every figure shows
// the query behind it. The model's one part is the director's briefing, whose
// numbers are checked against these results like deep research's are.
//
//  Backlog      -> wide view: age buckets, year filed, the types that go stale
//  Rising       -> the map: cells that rose beyond chance (corrected for how many
//                  were compared) as numbered hexes, a ranked list here
//  Response     -> wide view: a dot plot of type-adjusted district scores
import {$, esc, fmt} from "./util.js";
import {onTab, wide} from "./tabs.js";
import {fitTo, flyTo, setWorkLayers, setWorkMode} from "./map.js";
import {chartEl, SERIES} from "./chart.js";
import {postSSE} from "./sse.js";

const RISE = [217, 89, 38];            // categorical slot 2 (dark) -- the map's "open" orange
const SLOWER = SERIES[1], FASTER = SERIES[0], SAME = "#7E8A9A";
let visible = false, current = "aging", data = {}, group = "", briefing = false;

async function get(name) {
  const key = name === "hotspots" ? `hotspots:${group}` : name;
  if (!data[key]) {
    const url = name === "hotspots" ? `/api/insights/hotspots${group ? "?group=" + encodeURIComponent(group) : ""}` : `/api/insights/${name}`;
    const r = await fetch(url);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    data[key] = await r.json();
  }
  return data[key];
}

const sqlBlock = (sql) => `<details class="sql"><summary>The SQL behind these figures</summary>${Object.entries(sql).map(([k, v]) =>
  `<div class="meta">${esc(k)}</div><pre>${esc(v)}</pre>`).join("")}</details>`;
const caveats = (list) => `<ul class="caveats">${list.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>`;
const stat = (v, label) => `<div class="stat"><b>${v}</b><span>${label}</span></div>`;
const days = (d) => d == null ? "—" : `${fmt(Math.round(d))} days`;

async function cards() {
  const [a, h, e] = await Promise.all([get("aging"), get("hotspots"), get("equity")]);
  const slow = e.districts.filter((d) => d.verdict === "slower").length, fast = e.districts.filter((d) => d.verdict === "faster").length;
  const top = h.cells[0];
  $("i-cards").innerHTML = `
    <button type="button" class="icard" data-k="aging"><div class="t">Open backlog</div>
      <div class="v">${fmt(a.headline.live_backlog)}</div><div class="s">live backlog, as in Dispatch · ${fmt(a.headline.older_still_open)} filed ${a.headline.older_from}–${a.headline.older_to} still open in the records</div></button>
    <button type="button" class="icard" data-k="hotspots"><div class="t">Where requests are rising</div>
      <div class="v">${h.cells.length} area${h.cells.length === 1 ? "" : "s"}</div><div class="s">${top ? `rose beyond chance, of ${fmt(h.cells_compared)} compared · top: +${fmt(top.change)} near ${esc(top.busiest_address || "—")}` : `none of ${fmt(h.cells_compared)} rose beyond chance`}</div></button>
    <button type="button" class="icard" data-k="equity"><div class="t">District response, fairly compared</div>
      <div class="v">${slow} slower · ${fast} faster</div><div class="s">than the city for the same kinds of requests</div></button>`;
  $("i-cards").querySelectorAll(".icard").forEach((b) => (b.onclick = () => select(b.dataset.k)));
}

async function select(k) {
  current = k;
  $("i-cards").querySelectorAll(".icard").forEach((b) => b.classList.toggle("on", b.dataset.k === k));
  try {
    if (k === "hotspots") {
      wide(false); setWorkMode(true); document.body.classList.add("work-on");
      await showHotspots();
    } else {
      $("i-side").innerHTML = "";
      setWorkMode(false); document.body.classList.remove("work-on");
      wide(true);
      $("wide-main").innerHTML = `<div class="meta"><span class="spin"></span>Computing…</div>`;
      if (k === "aging") await showAging(); else await showEquity();
    }
  } catch (e) {
    $("i-side").innerHTML = `<div class="ans-status err">${esc(e.message)}</div>`;
  }
}

// -- backlog aging ----------------------------------------------------------------

async function showAging() {
  const a = await get("aging"), h = a.headline, t = a.tables;
  const live = a.live_years?.length ? (a.live_years.length > 1 ? `${a.live_years[0]}–${a.live_years.at(-1)}` : String(a.live_years[0])) : "recently";
  const m = $("wide-main");
  m.innerHTML = `<div class="ins">
    <h2 class="ih">How old is the open backlog?</h2>
    <p class="lede">Open work requests (info calls excluded) in the city's latest republish of each year's layer
      (as of ${a.as_of.map(esc).join(", ")}). The live backlog is the open work filed ${esc(live)}, the same set the Dispatch tab works.</p>
    <div class="stats">${stat(fmt(h.live_backlog), `live backlog (filed ${esc(live)})`)}${stat(days(h.live_median_age_days), "median age, live backlog")}
      ${stat(fmt(h.live_over_90_days), "live backlog open over 90 days")}${stat(fmt(h.older_still_open), `filed ${h.older_from}–${h.older_to}, still open in the records`)}</div>
    <div class="igrid"><div id="ag-c1"></div><div id="ag-c2"></div></div>
    <h3 class="ih3">The types that go stale</h3>
    <table class="pb itab"><thead><tr><th>Request type</th><th class="num">Open</th><th class="num">Median age</th>
      <th class="num">Open over 1 year</th><th>Share over 1 year</th></tr></thead><tbody>
      ${t.by_type.rows.map((r) => `<tr><td>${esc(r[0])}</td><td class="num">${fmt(r[1])}</td><td class="num">${days(r[2])}</td>
        <td class="num">${fmt(r[3])}</td><td><span class="ibar"><i style="width:${Math.min(100, r[4])}%"></i></span> ${r[4]}%</td></tr>`).join("")}
    </tbody></table>
    ${caveats(a.caveats)}${sqlBlock(a.sql)}</div>`;
  const w = Math.min(520, (m.clientWidth - 60) / 2);
  $("ag-c1").appendChild(chartEl({title: `Live backlog by age (filed ${live})`, kind: "bar", x: "age", labels: t.buckets.rows.map((r) => r[0]),
                                  series: [{name: "open work", values: t.buckets.rows.map((r) => r[1])}]}, w));
  $("ag-c2").appendChild(chartEl({title: "Open work by year filed", kind: "bar", x: "filed", labels: t.by_year.rows.map((r) => r[0]),
                                  series: [{name: "open work", values: t.by_year.rows.map((r) => r[1])}]}, w));
}

// -- where requests are rising ------------------------------------------------------

async function showHotspots() {
  const h = await get("hotspots");
  const groups = (await (await fetch("/api/summary")).json()).groups.filter((g) => !/NSR|Info/i.test(g));
  const w = h.windows;
  $("i-side").innerHTML = `
    <div class="toolbar" style="margin-top:10px"><select id="i-group"><option value="">All work requests</option>
      ${groups.map((g) => `<option ${g === group ? "selected" : ""}>${esc(g)}</option>`).join("")}</select></div>
    <p class="meta">Last 13 weeks (${esc(w.recent[0])} – ${esc(w.recent[1])}) against the same weeks a year earlier ·
      citywide ${fmt(h.citywide.recent)} vs ${fmt(h.citywide.year_before)} · ${fmt(h.cells_compared)} areas compared; shown only
      if they rose beyond chance (z ≥ ${h.z_bar})</p>
    ${h.cells.length ? `<ol class="hot">${h.cells.map((c) => `<li data-cell="${c.cell}"><span class="rk">${c.rank}</span>
      <div><b>near ${esc(c.busiest_address || "—")}</b>${c.district ? ` · district ${c.district}` : ""}
      <div class="meta">${fmt(c.recent)} vs ${fmt(c.year_before)} (+${fmt(c.change)}) · mostly ${esc(c.top_type || "—")} (+${fmt(c.type_grew)}) · z ${c.z}</div>
      <div class="meta">via the call center ${fmt(c.call_center[0])} → ${fmt(c.call_center[1])} · no channel recorded ${fmt(c.no_channel_recorded[0])} → ${fmt(c.no_channel_recorded[1])}</div></div></li>`).join("")}</ol>`
      : `<p class="lede">No area rose beyond chance for this group.</p>`}
    <p class="meta">${esc(h.method)}</p>${caveats(h.caveats)}${sqlBlock(h.sql)}`;
  $("i-group").onchange = (e) => { group = e.target.value; showHotspots(); };
  $("i-side").querySelectorAll("ol.hot li").forEach((li) => (li.onclick = () => {
    const [lat, lon] = h3.cellToLatLng(li.dataset.cell);
    flyTo(lon, lat, 14.5);
  }));
  const cells = h.cells.map((c) => ({...c, pos: h3.cellToLatLng(c.cell).reverse()}));
  const maxZ = Math.max(...cells.map((c) => c.z), 1);
  setWorkLayers([
    new deck.H3HexagonLayer({
      id: "hot", data: cells, pickable: true, extruded: false, stroked: true, filled: true,
      getHexagon: (c) => c.cell, getFillColor: (c) => [...RISE, 90 + Math.round(130 * (c.z / maxZ))],
      getLineColor: [242, 244, 247, 220], lineWidthUnits: "pixels", getLineWidth: 1.5,
      workTooltip: (c) => `<b>#${c.rank} near ${esc(c.busiest_address || "—")}</b><br>${fmt(c.recent)} requests vs ${fmt(c.year_before)} a year earlier (+${fmt(c.change)})<br><span style="color:#7E8A9A">mostly ${esc(c.top_type || "—")} · z ${c.z}</span>`,
    }),
    new deck.TextLayer({id: "hot-n", data: cells, getPosition: (c) => c.pos, getText: (c) => String(c.rank), getSize: 13,
      getColor: [255, 255, 255, 255], fontWeight: 700, outlineWidth: 3, outlineColor: [10, 14, 20, 255],
      fontSettings: {sdf: true}, characterSet: "0123456789"}),
  ], `<div class="mode">Requests rising</div><div class="row"><span class="swatch" style="background:rgb(${RISE})"></span>Rose beyond chance (corrected for ${fmt(h.cells_compared)} areas)</div><div class="meta">Deeper = stronger · number = rank</div>`);
  if (cells.length) fitTo(cells.map((c) => c.pos), 80);
}

// -- district response, type-adjusted ---------------------------------------------

function dotPlot(rows, W) {
  const rowH = 17, top = 22, H = top + rows.length * rowH + 22, x0 = 70, x1 = W - 16;
  const lim = Math.max(8, ...rows.map((r) => Math.abs(r.slower_than_city_pts) + r.ci95_pts));
  const X = (v) => x0 + ((v + lim) / (2 * lim)) * (x1 - x0);
  const color = (r) => (r.verdict === "slower" ? SLOWER : r.verdict === "faster" ? FASTER : SAME);
  let g = `<text x="${X(0)}" y="12" fill="#B8C0CC" font-size="10.5" text-anchor="middle">city norm</text>
    <text x="${x0}" y="12" fill="#7E8A9A" font-size="10.5">← faster</text><text x="${x1}" y="12" fill="#7E8A9A" font-size="10.5" text-anchor="end">slower →</text>`;
  for (const t of [-lim, -lim / 2, lim / 2, lim].map((v) => Math.round(v))) {
    g += `<line x1="${X(t)}" x2="${X(t)}" y1="${top - 4}" y2="${H - 18}" stroke="rgba(255,255,255,0.07)"/>
      <text x="${X(t)}" y="${H - 5}" fill="#7E8A9A" font-size="10" text-anchor="middle">${t > 0 ? "+" : ""}${t}</text>`;
  }
  g += `<line x1="${X(0)}" x2="${X(0)}" y1="${top - 4}" y2="${H - 18}" stroke="rgba(255,255,255,0.3)"/>`;
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    g += `<text x="${x0 - 8}" y="${y + 3.5}" fill="#B8C0CC" font-size="10.5" text-anchor="end">District ${r.district}</text>
      <line x1="${X(r.slower_than_city_pts - r.ci95_pts)}" x2="${X(r.slower_than_city_pts + r.ci95_pts)}" y1="${y}" y2="${y}" stroke="${color(r)}" stroke-width="2" stroke-linecap="round"/>
      <circle cx="${X(r.slower_than_city_pts)}" cy="${y}" r="4.5" fill="${color(r)}" stroke="#0A0E14" stroke-width="2"><title>District ${r.district}: ${r.slower_than_city_pts > 0 ? "+" : ""}${r.slower_than_city_pts} ± ${r.ci95_pts} points (${r.verdict})</title></circle>`;
  });
  return `<svg viewBox="0 0 ${W} ${H}" width="${W}" role="img" aria-label="Type-adjusted response by district">${g}</svg>`;
}

async function showEquity() {
  const e = await get("equity"), s = e.scope;
  const verdict = (v) => v === "slower" ? `<span class="vd slow">▲ slower</span>` : v === "faster" ? `<span class="vd fast">▼ faster</span>` : `<span class="vd same">● about the same</span>`;
  const m = $("wide-main");
  m.innerHTML = `<div class="ins">
    <h2 class="ih">Which districts wait longer — for the same kinds of requests?</h2>
    <p class="lede">${fmt(s.closed_requests)} closed requests of ${s.types} types, filed ${s.from_year}–${s.to_year}. Raw medians mislead:
      a district that files mostly slow kinds of work (code cases) looks slow even when every case is handled on time.
      Here each request is compared only with the same type, same year, citywide.</p>
    <div class="igrid eq"><div id="eq-plot"></div><div class="tscroll">
    <table class="pb itab"><thead><tr><th>District</th><th class="num">Score (pts)</th><th>Verdict</th>
      <th class="num">Raw median</th><th class="num" title="Rank by raw median days → rank adjusted for request mix (1 = slowest)">Rank raw → adj.</th>
      <th class="num" title="Share of the same requests still open: high means the closed ones may flatter the score">Still open</th><th class="num">Closed</th></tr></thead><tbody>
      ${e.districts.map((r) => `<tr><td>District ${r.district}</td><td class="num">${r.slower_than_city_pts > 0 ? "+" : ""}${r.slower_than_city_pts} ± ${r.ci95_pts}</td>
        <td>${verdict(r.verdict)}</td><td class="num">${days(r.raw_median_days)}</td><td class="num">${r.rank_raw} → ${r.rank_adjusted}</td>
        <td class="num">${r.pct_still_open ?? "—"}%</td><td class="num">${fmt(r.closed)}</td></tr>`).join("")}
    </tbody></table></div></div>
    <p class="meta">${esc(e.method)}</p>${caveats(e.caveats)}${sqlBlock(e.sql)}</div>`;
  $("eq-plot").innerHTML = dotPlot(e.districts, 360);
}

// -- the director's briefing --------------------------------------------------------

async function brief() {
  if (briefing) return;
  briefing = true; $("i-brief-btn").disabled = true;
  const box = $("i-brief");
  box.innerHTML = `<div class="ans-status" id="i-brief-status"><span class="spin"></span>Sending to the model…</div><div class="ai-label">AI-written from the figures above</div><div class="ans-summary" id="i-brief-text"></div><div class="ground" id="i-brief-ground"></div>`;
  let text = "";
  try {
    await postSSE("/api/insights/brief", {}, (ev, d) => {
      if (ev === "status") $("i-brief-status").innerHTML = `<span class="spin"></span>${esc(d.text)}`;
      else if (ev === "error") { $("i-brief-status").className = "ans-status err"; $("i-brief-status").textContent = d.text; }
      else if (ev === "token") { text += d.text; $("i-brief-text").textContent = text; }
      else if (ev === "grounding") {
        const g = $("i-brief-ground");
        let html = esc(text);
        for (const b of [...new Set(d.ungrounded)]) html = html.split(esc(b)).join(`<mark class="ungrounded" title="Not in the insight figures">${esc(b)}</mark>`);
        $("i-brief-text").innerHTML = html;
        if (d.checked) {
          g.className = "ground " + (d.ungrounded.length ? "warn" : "ok");
          g.innerHTML = d.ungrounded.length
            ? `<span class="ic">⚠</span> ${d.ungrounded.length} of ${d.checked} numbers are not in the figures above (underlined).`
            : `<span class="ic">✓</span> All ${d.checked} numbers come from the figures above.`;
        }
      } else if (ev === "done") $("i-brief-status")?.remove();
    });
  } catch (e) {
    box.innerHTML = `<div class="ans-status err">${esc(e.message)}</div>`;
  } finally {
    briefing = false; $("i-brief-btn").disabled = false;
  }
}

export function setupInsights() {
  $("i-brief-btn").onclick = brief;
  onTab("insights", {
    show: async () => {
      visible = true;
      try { await cards(); await select(current); }
      catch (e) { $("i-cards").innerHTML = `<div class="ans-status err">${esc(e.message)}</div>`; }
    },
    hide: () => { visible = false; setWorkMode(false); document.body.classList.remove("work-on"); },
  });
}
