// Small SVG charts for research answers and insights. No library: the page
// loads nothing from the internet, and two forms cover what the agent may ask
// for (deep.py make_chart): horizontal bars for a ranking or categories, lines
// for years / months / dates.
//
// Dataviz rules applied (the suite's chart method):
//  - series colours are categorical slots 1-3 in fixed order, dark steps,
//    validated on the panel surface #131820 (worst adjacent CVD dE 9.4);
//  - one axis only; bars start at zero; 2px lines; thin bars with 4px rounded
//    ends and a 2px gap; recessive grid;
//  - >= 2 series get a legend AND direct labels at the line ends; a single
//    series is named by the title, no legend box;
//  - selective labels: the five largest bars carry their value, every mark
//    has a hover tooltip; the result table sits under the chart (table view);
//  - text wears text colours, never the series colour.
import {esc} from "./util.js";

export const SERIES = ["#3987e5", "#d95926", "#199e70"];
const INK = "#F2F4F7", INK2 = "#B8C0CC", MUTED = "#7E8A9A", GRID = "rgba(255,255,255,0.07)", AXIS = "rgba(255,255,255,0.18)";
const FONT = `font-family="ui-sans-serif, system-ui, sans-serif"`;

const num = (v) => (v == null ? "—" : Number(v).toLocaleString("en-US", {maximumFractionDigits: 2}));
const short = (v) => {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + "M";
  if (a >= 1e4) return Math.round(v / 1e3) + "k";
  if (a >= 1e3) return (v / 1e3).toFixed(1) + "k";
  return Number.isInteger(v) ? String(v) : v.toFixed(1);
};

function niceTicks(max, n = 4) {
  if (!(max > 0)) return [0, 1];
  const raw = max / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = 0; v <= max + step * 0.001; v += step) out.push(+v.toFixed(10));
  if (out[out.length - 1] < max) out.push(+(out[out.length - 1] + step).toFixed(10));
  return out;
}

// spec: {title, kind: "bar"|"line", x, labels: [...], series: [{name, values}]}
export function chartEl(spec, width = 340) {
  const box = document.createElement("div");
  box.className = "chart";
  const multi = spec.series.length > 1;
  const legend = multi
    ? `<div class="chart-legend">${spec.series.map((s, i) => `<span><i style="background:${SERIES[i]}"></i>${esc(s.name)}</span>`).join("")}</div>`
    : "";
  box.innerHTML = `<div class="chart-title">${esc(spec.title)}</div>${legend}`;
  const svg = spec.kind === "line" ? lineSvg(spec, width) : barSvg(spec, width);
  box.insertAdjacentHTML("beforeend", svg.html);
  const tip = document.createElement("div");
  tip.className = "chart-tip";
  box.appendChild(tip);
  svg.wire(box.querySelector("svg"), tip, box);
  return box;
}

function barSvg(spec, W) {
  const n = spec.labels.length, S = spec.series.length;
  const labels = spec.labels.map((l) => String(l ?? "—"));
  const labW = Math.min(130, Math.max(28, ...labels.map((l) => Math.min(l.length, 22) * 6.2)));
  const bar = S === 1 ? 10 : 7, gap = 2, rowH = S * bar + (S - 1) * gap + 8;
  const top = 6, H = top + n * rowH + 22, x0 = labW + 8, x1 = W - 40;
  const all = spec.series.flatMap((s) => s.values.filter((v) => v != null));
  const min = Math.min(0, ...all), max = Math.max(0, ...all);
  const ticks = niceTicks(max > 0 ? max : 1);
  const hi = ticks[ticks.length - 1], lo = min < 0 ? -niceTicks(-min)[niceTicks(-min).length - 1] : 0;
  const X = (v) => x0 + ((v - lo) / (hi - lo || 1)) * (x1 - x0);
  // Selective labels: the five largest values of the first series.
  const top5 = new Set(spec.series[0].values.map((v, i) => [v ?? -Infinity, i]).sort((a, b) => b[0] - a[0]).slice(0, 5).map((p) => p[1]));
  let g = "";
  for (const t of ticks) g += `<line x1="${X(t)}" x2="${X(t)}" y1="${top}" y2="${H - 18}" stroke="${GRID}"/>`
    + `<text x="${X(t)}" y="${H - 5}" fill="${MUTED}" font-size="10" text-anchor="middle" ${FONT}>${short(t)}</text>`;
  g += `<line x1="${X(0)}" x2="${X(0)}" y1="${top}" y2="${H - 18}" stroke="${AXIS}"/>`;
  labels.forEach((l, i) => {
    const y = top + i * rowH;
    g += `<text x="${labW}" y="${y + rowH / 2 + 3.5}" fill="${INK2}" font-size="10.5" text-anchor="end" ${FONT}>${esc(l.length > 22 ? l.slice(0, 21) + "…" : l)}</text>`;
    spec.series.forEach((s, k) => {
      const v = s.values[i];
      if (v == null) return;
      const by = y + 4 + k * (bar + gap), xa = X(Math.min(0, v)), xb = X(Math.max(0, v));
      const w = Math.max(1, xb - xa), r = Math.min(4, w / 2);
      // Rounded at the data end only: the baseline end stays square.
      const d = v >= 0
        ? `M${xa},${by} H${xb - r} Q${xb},${by} ${xb},${by + r} V${by + bar - r} Q${xb},${by + bar} ${xb - r},${by + bar} H${xa} Z`
        : `M${xb},${by} H${xa + r} Q${xa},${by} ${xa},${by + r} V${by + bar - r} Q${xa},${by + bar} ${xa + r},${by + bar} H${xb} Z`;
      g += `<path d="${d}" fill="${SERIES[k]}"/>`;
      if (k === 0 && S === 1 && top5.has(i)) {
        g += `<text x="${xb + 4}" y="${by + bar - 1}" fill="${INK2}" font-size="10" ${FONT}>${short(v)}</text>`;
      }
    });
    g += `<rect class="hit" data-i="${i}" x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/>`;
  });
  return {
    html: `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(spec.title)}">${g}</svg>`,
    wire(svgEl, tip, box) {
      svgEl.addEventListener("mousemove", (e) => {
        const r = e.target.closest?.(".hit");
        if (!r) { tip.style.display = "none"; return; }
        const i = +r.dataset.i;
        tip.innerHTML = `<b>${esc(labels[i])}</b>` + spec.series.map((s, k) =>
          `<div>${multiSw(k, spec)}${esc(s.name)} <b>${num(s.values[i])}</b></div>`).join("");
        place(tip, box, e);
      });
      svgEl.addEventListener("mouseleave", () => (tip.style.display = "none"));
    },
  };
}

function multiSw(k, spec) {
  return spec.series.length > 1 ? `<i class="sw" style="background:${SERIES[k]}"></i>` : "";
}

function lineSvg(spec, W) {
  const n = spec.labels.length;
  const H = 170, top = 10, bottom = H - 20, x0 = 38, x1 = W - (spec.series.length > 1 ? 64 : 12);
  const all = spec.series.flatMap((s) => s.values.filter((v) => v != null));
  const min = Math.min(0, ...all), max = Math.max(...all, 0);
  const ticks = niceTicks(max > 0 ? max : 1);
  const hi = ticks[ticks.length - 1], lo = min < 0 ? min : 0;
  const X = (i) => (n === 1 ? (x0 + x1) / 2 : x0 + (i / (n - 1)) * (x1 - x0));
  const Y = (v) => bottom - ((v - lo) / (hi - lo || 1)) * (bottom - top);
  let g = "";
  for (const t of ticks) g += `<line x1="${x0}" x2="${x1}" y1="${Y(t)}" y2="${Y(t)}" stroke="${t === 0 ? AXIS : GRID}"/>`
    + `<text x="${x0 - 5}" y="${Y(t) + 3.5}" fill="${MUTED}" font-size="10" text-anchor="end" ${FONT}>${short(t)}</text>`;
  // x labels: first, last, and a few between, never crowded.
  const every = Math.max(1, Math.ceil(n / 6));
  spec.labels.forEach((l, i) => {
    if (i % every && i !== n - 1) return;
    if (i !== n - 1 && n - 1 - i < every * 0.6) return;
    g += `<text x="${X(i)}" y="${H - 5}" fill="${MUTED}" font-size="10" text-anchor="middle" ${FONT}>${esc(String(l).slice(0, 10))}</text>`;
  });
  spec.series.forEach((s, k) => {
    let d = "", pen = false;
    s.values.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`;
      pen = true;
    });
    g += `<path d="${d}" fill="none" stroke="${SERIES[k]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    if (n === 1) g += `<circle cx="${X(0)}" cy="${Y(s.values[0])}" r="4" fill="${SERIES[k]}"/>`;
    if (spec.series.length > 1) {   // direct label at the line's end
      const last = s.values.map((v, i) => [v, i]).filter((p) => p[0] != null).pop();
      if (last) g += `<text x="${X(last[1]) + 5}" y="${Y(last[0]) + 3.5}" fill="${INK2}" font-size="10" ${FONT}>${esc(String(s.name).slice(0, 10))}</text>`;
    }
  });
  g += `<line class="xh" x1="0" x2="0" y1="${top}" y2="${bottom}" stroke="${INK2}" stroke-width="1" visibility="hidden"/>`;
  spec.series.forEach((_, k) => (g += `<circle class="dot" data-k="${k}" r="4.5" fill="${SERIES[k]}" stroke="#131820" stroke-width="2" visibility="hidden"/>`));
  g += `<rect class="plot" x="${x0}" y="${top}" width="${x1 - x0}" height="${bottom - top}" fill="transparent"/>`;
  return {
    html: `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(spec.title)}">${g}</svg>`,
    wire(svgEl, tip, box) {
      const xh = svgEl.querySelector(".xh"), dots = [...svgEl.querySelectorAll(".dot")];
      svgEl.addEventListener("mousemove", (e) => {
        const pt = svgEl.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
        const p = pt.matrixTransform(svgEl.getScreenCTM().inverse());
        if (p.x < x0 - 8 || p.x > x1 + 8) { hide(); return; }
        const i = n === 1 ? 0 : Math.max(0, Math.min(n - 1, Math.round(((p.x - x0) / (x1 - x0)) * (n - 1))));
        xh.setAttribute("x1", X(i)); xh.setAttribute("x2", X(i)); xh.setAttribute("visibility", "visible");
        dots.forEach((c, k) => {
          const v = spec.series[k].values[i];
          if (v == null) { c.setAttribute("visibility", "hidden"); return; }
          c.setAttribute("cx", X(i)); c.setAttribute("cy", Y(v)); c.setAttribute("visibility", "visible");
        });
        tip.innerHTML = `<b>${esc(String(spec.labels[i]))}</b>` + spec.series.map((s, k) =>
          `<div>${multiSw(k, spec)}${esc(s.name)} <b>${num(s.values[i])}</b></div>`).join("");
        place(tip, box, e);
      });
      const hide = () => { tip.style.display = "none"; xh.setAttribute("visibility", "hidden"); dots.forEach((c) => c.setAttribute("visibility", "hidden")); };
      svgEl.addEventListener("mouseleave", hide);
    },
  };
}

function place(tip, box, e) {
  const r = box.getBoundingClientRect();
  tip.style.display = "block";
  let x = e.clientX - r.left + 12, y = e.clientY - r.top + 12;
  if (x + tip.offsetWidth > r.width) x = e.clientX - r.left - tip.offsetWidth - 12;
  tip.style.left = Math.max(0, x) + "px"; tip.style.top = y + "px";
}
