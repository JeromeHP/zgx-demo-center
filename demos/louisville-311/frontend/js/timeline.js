// Timeline: requests per week (or month) for the whole record, the selected
// range highlighted, two range thumbs and a play button. Ported from the
// wildfire-atlas year histogram; adds a hover readout per bar.
import {$, ERAS, fmt, fmtDay} from "./util.js";
import {params, state} from "./state.js";

const ON = "#3987e5", OFF = "#28313F", INK = "#7E8A9A";
let onRange = () => {};

export function setupTimeline(rangeChanged) {
  onRange = rangeChanged;
  const n = state.buckets.length;
  state.i0 = 0; state.i1 = n - 1;
  for (const id of ["r0", "r1"]) {
    const el = $(id);
    el.min = 0; el.max = n - 1; el.step = 1;
    el.value = id === "r0" ? 0 : n - 1;
    el.addEventListener("input", () => {
      let a = +$("r0").value, b = +$("r1").value;
      if (a > b) { if (id === "r0") b = a; else a = b; $("r0").value = a; $("r1").value = b; }
      state.i0 = a; state.i1 = b; stopPlay(); drawHist(); onRange();
    });
  }
  const c = $("hist");
  c.addEventListener("mousemove", (e) => hover(e));
  c.addEventListener("mouseleave", () => ($("hist-tip").style.display = "none"));
  $("play").onclick = () => (state.playing ? stopPlay() : play());
  window.addEventListener("resize", drawHist);
}

export function resetRange() {
  state.i0 = 0; state.i1 = state.buckets.length - 1;
  $("r0").value = state.i0; $("r1").value = state.i1;
}

export async function loadTimeline() {
  try {
    const r = await fetch("/api/timeline?" + params(false));
    if (!r.ok) return;
    const t = await r.json();
    const at = Object.fromEntries(t.t.map((d, i) => [d, i]));
    state.timeline = state.buckets.map((b) => {
      const i = at[b];
      return i == null ? {count: 0, open: 0} : {count: t.count[i], open: t.open[i]};
    });
    drawHist();
  } catch (_) { /* the histogram is decoration; the map still works */ }
}

export function drawHist() {
  const c = $("hist"), t = state.timeline;
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  g.clearRect(0, 0, w, h);
  if (!t) return;
  const n = t.length, max = Math.max(1, ...t.map((b) => b.count));
  const bw = w / n, top = 14;
  for (let k = 0; k < n; k++) {
    const bh = Math.max(1, (t[k].count / max) * (h - top));
    g.fillStyle = k >= state.i0 && k <= state.i1 ? ON : OFF;
    // 2px gap between bars; rounded top on wide bars only.
    g.fillRect(k * bw + 1, h - bh, Math.max(1, bw - 2), bh);
  }
  // A hairline where the city changed record systems: counts either side of
  // one are not like for like (what each system kept is in the hover).
  g.strokeStyle = INK; g.globalAlpha = 0.55; g.lineWidth = 1; g.setLineDash([2, 3]);
  for (const e of (state.summary.eras || []).slice(1)) {
    const k = state.buckets.findIndex((b) => b >= e.first_day.slice(0, state.buckets[0].length));
    if (k > 0) { const x = Math.round(k * bw) + 0.5; g.beginPath(); g.moveTo(x, top); g.lineTo(x, h); g.stroke(); }
  }
  g.setLineDash([]); g.globalAlpha = 1;
  // Month labels over a week histogram; year labels over a month one. The
  // first bucket can start before the record (week of Dec 30 for a record
  // starting Jan 1): it is labelled by the record's own first day, so it does
  // not print a stray "Dec" into "Jan". Labels that would run into the axis
  // title, or into the previous label, are skipped.
  g.fillStyle = INK; g.font = "10px system-ui";
  const title = `requests / ${state.summary.bucket}`;
  const titleX = w - 2 - g.measureText(title).width;
  g.textAlign = "left";
  let lastLabel = "", lastEnd = -Infinity;
  for (let k = 0; k < n; k++) {
    const d = k === 0 && state.buckets[0] < state.summary.date_min ? state.summary.date_min : state.buckets[k];
    const label = state.summary.bucket === "week" ? fmtDay(d, {month: "short"}) : d.slice(0, 4);
    if (label === lastLabel) continue;
    lastLabel = label;
    const x = k * bw + 2, lw = g.measureText(label).width;
    if (x > lastEnd + 6 && x + lw < titleX - 8) { g.fillText(label, x, 10); lastEnd = x + lw; }
  }
  g.fillText(title, titleX, 10);
}

function eraAt(day) {
  let hit = null;
  for (const e of state.summary.eras || []) if (e.first_day.slice(0, 7) <= day.slice(0, 7)) hit = e;
  return hit;
}

function hover(e) {
  const t = state.timeline, tip = $("hist-tip");
  if (!t) return;
  const c = $("hist"), x = e.offsetX;
  const k = Math.min(t.length - 1, Math.max(0, Math.floor(x / (c.clientWidth / t.length))));
  const lead = state.summary.bucket === "week" ? "Week of " + fmtDay(state.buckets[k])
                                               : fmtDay(state.buckets[k], {month: "long", year: "numeric"});
  const era = eraAt(state.buckets[k]);
  tip.innerHTML = `${lead}<br><b>${fmt(t[k].count)}</b> requests` +
    (era && era.era !== "E" ? `<br><span class="era">${ERAS[era.era] || ""}</span>` : ` · ${fmt(t[k].open)} still open`);
  tip.style.left = `${Math.min(Math.max(x, 70), c.clientWidth - 70)}px`;
  tip.style.display = "block";
}

// ---------- play ----------
let playTimer = null;
export function stopPlay() { state.playing = false; clearTimeout(playTimer); $("play").textContent = "▶"; }

function play() {
  state.playing = true; $("play").textContent = "❚❚";
  const n = state.buckets.length;
  let k = state.i0 === state.i1 && state.i0 < n - 1 ? state.i0 + 1 : 0;
  const step = () => {
    if (!state.playing) return;
    state.i0 = state.i1 = k; $("r0").value = $("r1").value = k;
    drawHist(); onRange();
    if (++k >= n) { playTimer = setTimeout(stopPlay, 900); return; }
    playTimer = setTimeout(step, 900);
  };
  step();
}
