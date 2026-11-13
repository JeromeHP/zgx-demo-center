// The page's one shared state, and the query string every map/timeline call sends.
import {addDays, isoDay, parseDay} from "./util.js";

export const state = {
  summary: null,
  buckets: [],          // ISO start day of every timeline bucket (week or month)
  i0: 0, i1: 0,         // selected bucket range, inclusive
  group: "", service: "", district: "", status: "", where: "",
  extrude: false, playing: false, timeline: null, lastData: null,
};

// Bucket starts covering the loaded record, matching DuckDB's date_trunc:
// weeks start on Monday, months on the 1st.
export function makeBuckets(dateMin, dateMax, bucket) {
  const out = [];
  let d = parseDay(dateMin);
  if (bucket === "week") d = new Date(d.getTime() - ((d.getUTCDay() + 6) % 7) * 86400000);
  else d = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1));
  const end = parseDay(dateMax);
  while (d <= end) {
    out.push(isoDay(d));
    d = bucket === "week" ? new Date(d.getTime() + 7 * 86400000)
                          : new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 1));
  }
  return out;
}

function bucketEnd(start) {
  if (state.summary.bucket === "week") return addDays(start, 6);
  const d = parseDay(start);
  return isoDay(new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 0)));
}

// The selected [from, to] calendar days, clipped to the loaded record.
export function rangeDates() {
  const s = state.summary;
  const from = state.buckets[state.i0] < s.date_min ? s.date_min : state.buckets[state.i0];
  const end = bucketEnd(state.buckets[state.i1]);
  return [from, end > s.date_max ? s.date_max : end];
}

export function isFullRange() {
  return state.i0 === 0 && state.i1 === state.buckets.length - 1;
}

export function params(withDates = true) {
  const p = new URLSearchParams();
  if (withDates && !isFullRange()) {
    const [a, b] = rangeDates();
    p.set("date_from", a); p.set("date_to", b);
  }
  if (state.group) p.set("group", state.group);
  if (state.service) p.set("service", state.service);
  if (state.district) p.set("district", state.district);
  if (state.status) p.set("status", state.status);
  if (state.where) p.set("where", state.where);
  return p;
}
