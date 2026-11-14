// The map: offline Protomaps basemap + deck.gl overlay. Ported from
// wildfire-atlas; hexes when zoomed out, individual requests when zoomed in
// (or as soon as a filtered view is small enough -- the server decides).
import {$, esc, fmt, fmtDay, ERAS} from "./util.js";
import {params, state} from "./state.js";

// Sequential ramp, one hue (blue 650 -> 100): few requests recede into the
// dark map, many glow. Matches the #legend .ramp gradient in index.html.
const RAMP = [[16, 66, 129], [24, 79, 149], [37, 106, 191], [57, 135, 229], [109, 167, 236], [158, 197, 244], [205, 226, 251]];
// Status pair (index.html --st-open / --st-closed), validated colour-blind safe.
export const OPEN = [217, 89, 38], CLOSED = [57, 135, 229];
const SURFACE = [10, 14, 20];
const COUNTY = [[-85.96, 37.99], [-85.40, 38.39]];
const DOWNTOWN = [[-85.79, 38.225], [-85.725, 38.265]];
const TIP = {background: "#131820", color: "#F2F4F7", fontSize: "12px", border: "1px solid #ffffff29"};

let map, overlay, onStats = () => {};
// Work mode: the Dispatch / Plan tabs draw their own layers (session requests,
// crew routes) instead of the request map. Lanes use the validated status pair
// plus a neutral gray: three hues at most (dataviz rule for scatter).
let workMode = false, workLayers = [], workLegend = "";
export const LANE = {review: OPEN, routed: CLOSED, other: [126, 138, 154]};
// Status not known: a 2010-2021 request the old system's frozen export left open. Neutral, not a third hue.
export const UNKNOWN = LANE.other;
const protocol = new pmtiles.Protocol();
maplibregl.addProtocol("pmtiles", protocol.tile);

function baseStyle(hasBasemap) {
  if (!hasBasemap) {
    return {version: 8, sources: {}, layers: [{id: "bg", type: "background", paint: {"background-color": "#0d1218"}}]};
  }
  return {
    version: 8,
    glyphs: location.origin + "/assets/fonts/{fontstack}/{range}.pbf",
    sprite: location.origin + "/assets/sprites/v4/dark",
    sources: {
      protomaps: {
        type: "vector", url: "pmtiles://" + location.origin + "/tiles/basemap.pmtiles",
        attribution: '© <a href="https://openstreetmap.org/copyright">OpenStreetMap</a> · <a href="https://protomaps.com">Protomaps</a>',
      },
    },
    layers: basemaps.layers("protomaps", basemaps.namedFlavor("dark"), {lang: "en"}),
  };
}

export function initMap(hasBasemap, statsCallback) {
  onStats = statsCallback;
  map = new maplibregl.Map({
    container: "map", style: baseStyle(hasBasemap), bounds: COUNTY, fitBoundsOptions: {padding: 20},
    minZoom: 8.5, maxZoom: 17.5, maxBounds: [[-86.6, 37.6], [-84.9, 38.8]],
    attributionControl: {compact: true}, dragRotate: true,
    hash: true,  // #zoom/lat/lon/bearing/pitch -- a presenter can bookmark a view
  });
  map.addControl(new maplibregl.NavigationControl({visualizePitch: true}), "bottom-right");
  overlay = new deck.MapboxOverlay({interleaved: false, layers: [], getTooltip: tooltip});
  map.addControl(overlay);
  map.on("moveend", scheduleMap);
  map.on("load", scheduleMap);
  $("basemap-warn").style.display = hasBasemap ? "none" : "block";
  $("btn-county").onclick = () => map.fitBounds(COUNTY, {padding: 20, duration: 900});
  $("btn-downtown").onclick = () => map.fitBounds(DOWNTOWN, {padding: 20, duration: 900});
  $("btn-3d").onclick = () => {
    state.extrude = !state.extrude;
    $("btn-3d").classList.toggle("primary", state.extrude);
    map.easeTo({pitch: state.extrude ? 50 : 0, bearing: state.extrude ? -12 : 0, duration: 700});
    if (state.lastData) render(state.lastData);
  };
  $("detail-x").onclick = () => ($("detail").style.display = "none");
}

export function notice(text) {
  const n = $("notice");
  n.textContent = text || "";
  n.style.display = text ? "block" : "none";
}

function rampColor(t) {
  t = Math.max(0, Math.min(1, t)) * (RAMP.length - 1);
  const i = Math.min(Math.floor(t), RAMP.length - 2), f = t - i;
  return RAMP[i].map((v, k) => Math.round(v + (RAMP[i + 1][k] - v) * f));
}

function serviceName(i) {
  return state.summary?.services?.[i]?.name ?? "Unknown type";
}

function tooltip({index, layer, object}) {
  if (layer?.props?.workTooltip) return object ? {html: layer.props.workTooltip(object), style: TIP} : null;
  const d = state.lastData;
  if (!d || index < 0 || !layer) return null;
  if (layer.id === "bins") {
    return {html: `<b>${fmt(d.count[index])}</b> requests<br>${fmt(d.open[index])} still open`, style: TIP};
  }
  if (layer.id === "points") {
    const i = layer.props.data[index];
    return {html: `${esc(serviceName(d.svc[i]))} · ${d.open[i] ? "Open" : "Closed"}<br><span style="color:#7E8A9A">click for details</span>`,
            style: TIP};
  }
  return null;
}

export function setWorkMode(on) {
  workMode = on;
  if (on) { overlay?.setProps({layers: workLayers}); $("legend").innerHTML = workLegend; }
  else if (state.lastData) { render(state.lastData); scheduleMap(); }
}

export function setWorkLayers(layers, legendHtml) {
  workLayers = layers; workLegend = legendHtml || "";
  if (workMode && overlay) { overlay.setProps({layers}); $("legend").innerHTML = workLegend; }
}

// One map click, for "pick on the map": resolves [lon, lat].
export function pickPoint() {
  return new Promise((resolve) => {
    map.getCanvas().style.cursor = "crosshair";
    map.once("click", (e) => { map.getCanvas().style.cursor = ""; resolve([e.lngLat.lng, e.lngLat.lat]); });
  });
}

export function flyTo(lon, lat, zoom = 15) {
  map?.flyTo({center: [lon, lat], zoom: Math.max(map.getZoom(), zoom), duration: 800});
}

export function fitTo(points, padding = 60) {
  if (!map || !points.length) return;
  let w = 180, s = 90, e = -180, n = -90;
  for (const [lon, lat] of points) { w = Math.min(w, lon); e = Math.max(e, lon); s = Math.min(s, lat); n = Math.max(n, lat); }
  map.fitBounds([[w, s], [e, n]], {padding, duration: 800, maxZoom: 14});
}

export function render(d) {
  state.lastData = d;
  if (workMode) return;
  const layers = [];
  if (d.mode === "bins") {
    const idx = d.cell.map((_, i) => i);
    const maxLog = Math.log10(Math.max(2, ...d.count));
    const maxCount = Math.max(1, ...d.count);
    layers.push(new deck.H3HexagonLayer({
      id: "bins", data: idx, pickable: true, extruded: state.extrude, coverage: 0.9,
      getHexagon: (i) => d.cell[i],
      getFillColor: (i) => [...rampColor(Math.log10(d.count[i] + 1) / maxLog), 210],
      getElevation: (i) => Math.sqrt(d.count[i] / maxCount),
      elevationScale: {7: 6000, 8: 2500, 9: 1000, 10: 400}[d.res] ?? 1000,
      updateTriggers: {getFillColor: [d], getElevation: [d]},
      material: {ambient: 0.5, diffuse: 0.6, shininess: 20},
    }));
  } else {
    // Closed first, open last: the open backlog draws on top.
    const unk = d.unknown || [];
    const idx = d.id.map((_, i) => i).sort((a, b) => (d.open[a] - (unk[a] || 0)) - (d.open[b] - (unk[b] || 0)));
    layers.push(new deck.ScatterplotLayer({
      id: "points", data: idx, pickable: true, stroked: true, filled: true,
      getPosition: (i) => [d.lon[i], d.lat[i]],
      radiusUnits: "pixels", getRadius: (i) => (d.open[i] ? 4.5 : 3.5),
      getFillColor: (i) => (d.open[i] ? [...OPEN, 235] : unk[i] ? [...UNKNOWN, 150] : [...CLOSED, 170]),
      // A surface-coloured ring keeps overlapping points separable.
      getLineColor: [...SURFACE, 220], lineWidthUnits: "pixels", getLineWidth: 1,
      onClick: ({index}) => index >= 0 && showRequest(d.id[idx[index]]),
      updateTriggers: {getFillColor: [d], getRadius: [d]},
    }));
  }
  overlay.setProps({layers});
  renderLegend(d);
}

function renderLegend(d) {
  let html;
  if (d.mode === "bins") {
    const max = Math.max(0, ...d.count);
    html = `<div class="mode">Requests per hex · H3 res ${d.res}</div><div class="ramp"></div>
      <div class="ends"><span>1</span><span>${fmt(max)}</span></div>
      <div class="meta">${state.extrude ? "Height = request count" : "Zoom in for individual requests"}</div>`;
  } else {
    const open = d.open.reduce((a, b) => a + b, 0);
    const unknown = (d.unknown || []).reduce((a, b) => a + b, 0);
    html = `<div class="mode">Individual requests</div>
      <div class="row"><span class="swatch" style="background:rgb(${OPEN})"></span>Open · ${fmt(open)}</div>
      <div class="row"><span class="swatch" style="background:rgb(${CLOSED})"></span>Closed · ${fmt(d.id.length - open - unknown)}</div>` +
      (unknown ? `<div class="row"><span class="swatch" style="background:rgb(${UNKNOWN})"></span>Status not recorded (2010–21) · ${fmt(unknown)}</div>` : "") +
      (d.truncated ? `<div class="meta">Newest ${fmt(d.id.length)} of ${fmt(d.total)} shown</div>` : "");
  }
  $("legend").innerHTML = html;
}

let mapCtl = null, mapTimer = null;
export function scheduleMap() { clearTimeout(mapTimer); mapTimer = setTimeout(loadMap, 120); }

export async function loadMap() {
  if (!map || !state.summary || workMode) return;
  mapCtl?.abort();
  mapCtl = new AbortController();
  const b = map.getBounds();
  const p = params();
  p.set("zoom", map.getZoom().toFixed(2));
  p.set("bbox", [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()].map((v) => v.toFixed(5)).join(","));
  try {
    const r = await fetch("/api/map?" + p, {signal: mapCtl.signal});
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const d = await r.json();
    render(d);
    // Bins carry an open count per hex; points carry one flag each. Either sums
    // to the open total in view -- unless the points were truncated.
    const open = d.open.reduce((a, c) => a + c, 0);
    onStats({total: d.total, open: d.truncated ? null : open, ms: d.ms, unmapped: d.unmapped});
    notice("");
  } catch (e) {
    if (e.name !== "AbortError") notice("Map query failed: " + e.message);
  }
}

export async function showRequest(rid) {
  const r = await fetch("/api/request/" + encodeURIComponent(rid));
  if (!r.ok) return;
  const f = await r.json();
  const open = f.status === "OPEN", known = f.status != null;
  const old = f.era && f.era !== "E";
  const hh = f.requested_hour != null ? String(f.requested_hour).padStart(2, "0") : null;
  const hour = hh ? ` · ${hh}:00–${hh}:59` : "";
  const where = {address_match: " (located from the address)", street_match: " (located from the nearest house number on the street)"}[f.geo_quality] || "";
  const district = f.council_district != null ? String(f.council_district) : "not recorded";
  const now = f.district_now != null && f.district_now !== f.council_district ? ` · today's lines: ${f.district_now}` : "";
  const rows = [
    ["Status", known
      ? `<span class="pill"><span class="swatch" style="background:rgb(${open ? OPEN : CLOSED})"></span>${open ? "Open" : "Closed"}</span>`
      : `<span class="pill"><span class="swatch" style="background:rgb(${UNKNOWN})"></span>Not recorded</span> <span class="meta">the old system's export said "${esc(f.status_raw || "—")}"</span>`],
    ["Requested", esc(fmtDay(f.requested_date)) + esc(hour)],
    ["Closed", f.closed_date ? esc(`${fmtDay(f.closed_date)} (${f.days_to_close} day${f.days_to_close === 1 ? "" : "s"})`)
      : old && f.era !== "C" ? "not recorded by that system" : "—"],
    ["Address", esc((f.address || "—") + where)],
    ["District", esc(district + now)],
    ["ZIP", esc(f.zip || "—")],
    ["Agency", esc(f.agency || "not recorded")],
    ["Channel", esc(f.channel || "not recorded")],
  ];
  if (f.type_mapping && f.type_mapping !== "as_filed") rows.splice(1, 0, ["Filed as", esc(f.service_name_raw || "—") +
    (f.type_mapping === "crosswalk" ? " <span class=\"meta\">(an old code, mapped to today's type)</span>" : " <span class=\"meta\">(no type today)</span>")]);
  $("detail-body").innerHTML = `<h3>${esc(f.service_name || "Request")}</h3><dl>` +
    rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join("") + `</dl>` +
    (f.description ? `<div class="desc">${esc(f.description)}</div>`
      : `<div class="meta">${old && ["A", "B", "C"].includes(f.era) ? "That system kept no resident description." : "No description recorded."}</div>`) +
    `<div class="meta">${esc(f.rid)} · ${esc(f.service_group)}${f.era ? " · " + esc(ERAS[f.era] || "") : ""}</div>`;
  $("detail").style.display = "block";
}
