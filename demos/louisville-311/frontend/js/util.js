// Small shared helpers. Dates are ISO calendar days (the 311 source has no
// time of day), so every date is handled in UTC to keep it from shifting.
export const $ = (id) => document.getElementById(id);
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
export const fmt = (n) => (n == null ? "—" : Math.round(n).toLocaleString("en-US"));

const DAY = 86400000;
export const parseDay = (iso) => new Date(iso + "T00:00:00Z");
export const isoDay = (d) => d.toISOString().slice(0, 10);
export const addDays = (iso, n) => isoDay(new Date(parseDay(iso).getTime() + n * DAY));

export function fmtDay(iso, opts = {month: "short", day: "numeric", year: "numeric"}) {
  return iso ? parseDay(iso).toLocaleDateString("en-US", {timeZone: "UTC", ...opts}) : "—";
}

export function fmtSpan(a, b) {
  if (a === b) return fmtDay(a);
  const ya = a.slice(0, 4), yb = b.slice(0, 4);
  return ya === yb
    ? `${fmtDay(a, {month: "short", day: "numeric"})} – ${fmtDay(b)}`
    : `${fmtDay(a)} – ${fmtDay(b)}`;
}

// What each record system kept (build_dataset.py / eras.py); shown in the request detail and the timeline.
export const ERAS = {
  A: "2010–2016 system: type codes, a time of day, no close dates, no resident text",
  B: "2017 – mid 2019 system: type codes, a time of day, no close dates, no resident text",
  C: "Jun–Dec 2019 export: close dates only for requests closed by then, no descriptions",
  D: "2020–2021 system: no close dates, no coordinates (located from the address)",
  E: "2022 on: today's system",
};
