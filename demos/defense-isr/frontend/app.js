// Multi-Domain ISR Analyst — front end. Talks only to this demo's own API:
//   GET /api/health, /api/profiles, /api/samples; POST /api/analyze.
// Every model-written string is inserted as text, never as HTML.
"use strict";

const $ = (id) => document.getElementById(id);
const BRANCH_COLOR = { navy: "var(--navy)", air: "var(--air)", army: "var(--army)", uscg: "var(--uscg)", auto: "var(--none)" };
const DOMAIN_NAME = { maritime: "Maritime", air: "Air", ground: "Ground", none: "No platform" };

const state = {
  profiles: [],          // public profile objects, in order
  byId: {},
  samples: [],
  filter: "all",
  image: null,           // {kind:'sample', sample} | {kind:'upload', file, url}
  profile: "auto",
  last: null,            // last report
};

// ── tiny DOM helper ───────────────────────────────────────────────────────
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

function readyRow(id, cls, text) {
  const row = $(id);
  row.classList.remove("ok", "warn", "bad");
  row.classList.add(cls);
  row.querySelector(".ready-val").textContent = text;
}

// ── boot ──────────────────────────────────────────────────────────────────
async function boot() {
  try {
    const [p, s] = await Promise.all([fetch("/api/profiles").then(r => r.json()),
                                      fetch("/api/samples").then(r => r.json())]);
    state.profiles = p.order.map(id => p.profiles.find(x => x.id === id));
    state.profiles.forEach(x => (state.byId[x.id] = x));
    state.samples = s.samples;
    readyRow("ready-profiles", "ok", state.profiles.map(x => x.short).join(" · "));
  } catch (e) {
    readyRow("ready-profiles", "bad", "unavailable");
    $("setup-error").textContent = "Could not load profiles from the server.";
    return;
  }
  renderFilters();
  renderSamples();
  renderProfileSeg();
  selectProfile("auto");
  checkHealth();
  setInterval(checkHealth, 15000);
}

async function checkHealth() {
  try {
    const hl = await fetch("/api/health").then(r => r.json());
    if (!hl.ollama_reachable) readyRow("ready-model", "bad", "Ollama unreachable");
    else if (!hl.model_loaded) readyRow("ready-model", "warn", `${hl.model_name} not pulled`);
    else readyRow("ready-model", "ok", hl.model_name);
  } catch { readyRow("ready-model", "bad", "server unreachable"); }
}

// ── samples ───────────────────────────────────────────────────────────────
function branchOf(sample) { return sample.expected_domain === "none" ? "auto" : sample.suggested_profile; }
function branchLabel(id) { return id === "auto" ? "Control" : state.byId[id].short; }

function renderFilters() {
  const seg = $("sample-filter");
  seg.replaceChildren();
  const opts = [["all", "All"], ...state.profiles.map(p => [p.id, p.short]), ["auto", "Control"]];
  for (const [id, label] of opts) {
    seg.append(h("button", {
      type: "button", role: "radio", "aria-checked": String(state.filter === id), class: state.filter === id ? "on" : "",
      onclick: () => { state.filter = id; renderFilters(); renderSamples(); },
    }, id !== "all" ? h("span", { class: "sw", style: `background:${BRANCH_COLOR[id]}` }) : null, label));
  }
}

function renderSamples() {
  const box = $("samples");
  box.replaceChildren();
  for (const s of state.samples) {
    const b = branchOf(s);
    if (state.filter !== "all" && state.filter !== b) continue;
    const on = state.image?.kind === "sample" && state.image.sample.id === s.id;
    box.append(h("button", {
      type: "button", class: "sample" + (on ? " on" : ""), role: "option", "aria-selected": String(on),
      onclick: () => pickSample(s),
    },
      h("img", { src: `/samples/${encodeURIComponent(s.file)}`, alt: s.title, loading: "lazy" }),
      h("div", { class: "s-body" },
        h("span", { class: "badge", style: `background:${BRANCH_COLOR[b]}` }, branchLabel(b)),
        h("div", { class: "s-title" }, s.title),
        h("div", { class: "s-blurb" }, s.blurb))));
  }
}

function pickSample(s) {
  dropUpload();
  state.image = { kind: "sample", sample: s };
  $("own-note").textContent = "JPEG, PNG, WebP, AVIF or HEIC, up to 20 MB. It stays on this machine.";
  $("own-note").classList.remove("picked");
  selectProfile("auto");  // samples are there to show Auto routing first
  renderSamples();
  updateRun();
}

function dropUpload() {
  if (state.image?.kind === "upload") URL.revokeObjectURL(state.image.url);
}

$("upload").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (!f) return;
  if (f.size > 20 * 1024 * 1024) { $("setup-error").textContent = "That image is over 20 MB."; return; }
  dropUpload();
  state.image = { kind: "upload", file: f, url: URL.createObjectURL(f) };
  $("own-note").textContent = `Selected: ${f.name}`;
  $("own-note").classList.add("picked");
  $("setup-error").textContent = "";
  renderSamples();
  updateRun();
});

// ── profile picker ────────────────────────────────────────────────────────
function renderProfileSeg() {
  const seg = $("profile-seg");
  seg.replaceChildren();
  for (const id of ["auto", ...state.profiles.map(p => p.id)]) {
    seg.append(h("button", {
      type: "button", role: "radio", "data-v": id, onclick: () => selectProfile(id),
    }, h("span", { class: "sw", style: `background:${BRANCH_COLOR[id]}` }), id === "auto" ? "Auto" : state.byId[id].short));
  }
}

function selectProfile(id) {
  state.profile = id;
  for (const b of $("profile-seg").children) {
    const on = b.dataset.v === id;
    b.classList.toggle("on", on);
    b.setAttribute("aria-checked", String(on));
  }
  const areaOpt = $("area-opt");
  if (id === "auto") {
    $("profile-hint").textContent = "The model first decides whether this is a vessel, an aircraft or a ground vehicle, "
      + "then writes that branch's report. Two model calls.";
    areaOpt.hidden = true;
  } else {
    const p = state.byId[id];
    $("profile-hint").textContent = `${p.branch} — ${p.summary}`;
    $("area-label").textContent = p.area_label;
    $("area").replaceChildren(...p.areas.map(a => h("option", { value: a.id }, `${a.name} — ${a.designation}`)));
    areaOpt.hidden = false;
  }
}

function updateRun() { $("run-btn").disabled = !state.image; }

// ── run ───────────────────────────────────────────────────────────────────
$("run-btn").addEventListener("click", () => run(state.profile, state.profile === "auto" ? "" : $("area").value));
$("back-btn").addEventListener("click", () => { $("result").hidden = true; $("setup").hidden = false; window.scrollTo(0, 0); });

async function run(profileId, areaId) {
  if (!state.image) return;
  $("setup-error").textContent = "";
  $("setup").hidden = true;
  $("result").hidden = false;
  window.scrollTo(0, 0);

  const img = state.image;
  $("view-img").src = img.kind === "sample" ? `/samples/${encodeURIComponent(img.sample.file)}` : img.url;
  $("view-img").alt = img.kind === "sample" ? img.sample.title : img.file.name;
  $("rb-file").textContent = img.kind === "sample" ? img.sample.title : img.file.name;
  renderCredit(img);
  renderRerun(profileId, null);

  $("routing").replaceChildren();
  $("report-body").replaceChildren();
  $("working").hidden = false;
  $("working-title").textContent = profileId === "auto" ? "Auto: deciding the domain…" : `Writing the ${state.byId[profileId].short} report…`;
  $("working-sub").textContent = profileId === "auto"
    ? "Then the matching branch writes its report. Usually 3–8 seconds once the model is warm."
    : "One model call. Usually 2–5 seconds once the model is warm.";
  let tick = 0;
  const timer = setInterval(() => {
    tick += 1;
    if (profileId === "auto" && tick === 3) $("working-title").textContent = "Auto: writing the branch report…";
  }, 1000);

  const fd = new FormData();
  if (img.kind === "sample") fd.append("sample_id", img.sample.id);
  else fd.append("image", img.file);
  fd.append("profile", profileId);
  fd.append("area", areaId || "");
  fd.append("custom_instructions", $("note").value || "");

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
    state.last = body;
    renderReport(body);
  } catch (e) {
    $("report-body").replaceChildren(h("div", { class: "error" }, `Analysis failed: ${e.message}`));
  } finally {
    clearInterval(timer);
    $("working").hidden = true;
  }
}

function renderCredit(img) {
  const c = $("view-credit");
  c.replaceChildren();
  if (img.kind !== "sample") { c.textContent = "Your image — analyzed on this machine, not stored."; return; }
  const cr = img.sample.credit;
  c.append(`${cr.author} · ${cr.licence} · `, h("a", { href: cr.source, target: "_blank", rel: "noopener" }, "source"));
}

function renderRerun(current, domain) {
  const seg = $("rerun-seg");
  seg.replaceChildren();
  for (const id of ["auto", ...state.profiles.map(p => p.id)]) {
    const p = state.byId[id];
    const sameDomain = domain && p && p.domain === domain && id !== current;
    seg.append(h("button", {
      type: "button", role: "radio", "aria-checked": String(id === current), class: id === current ? "on" : "",
      title: sameDomain ? `Same image, ${p.branch} mission` : null,
      onclick: () => { selectProfile(id); run(id, ""); },
    }, h("span", { class: "sw", style: `background:${BRANCH_COLOR[id]}` }),
       id === "auto" ? "Auto" : p.short, sameDomain ? " ⇄" : null));
  }
}

// ── report ────────────────────────────────────────────────────────────────
function renderRouting(r) {
  const box = $("routing");
  const rt = r.routing;
  if (rt.mode === "manual") {
    box.replaceChildren(
      h("div", { class: "r-head" }, "Routing"),
      h("div", { class: "r-steps" }, h("span", { class: "r-step" }, "Manual"), h("span", { class: "r-arrow" }, "→"),
        h("span", { class: "r-step", style: `border-left:3px solid ${BRANCH_COLOR[rt.profile]}` },
          `${state.byId[rt.profile].short} · ${state.byId[rt.profile].name}`)));
    return;
  }
  const steps = [h("span", { class: "r-step" }, "Auto"), h("span", { class: "r-arrow" }, "→"),
    h("span", { class: "r-step" }, rt.domain ? DOMAIN_NAME[rt.domain] : "Unreadable")];
  if (rt.profile) {
    steps.push(h("span", { class: "r-arrow" }, "→"),
      h("span", { class: "r-step", style: `border-left:3px solid ${BRANCH_COLOR[rt.profile]}` },
        `${state.byId[rt.profile].short} · ${state.byId[rt.profile].name}`));
  }
  box.replaceChildren(h("div", { class: "r-head" }, "Routing — the model's own call"), h("div", { class: "r-steps" }, steps),
    rt.reason ? h("div", { class: "r-reason" }, `“${rt.reason}”`) : null);
}

function levelColor(i, n) { return `var(--t${n <= 1 ? 0 : Math.round(i * 4 / (n - 1))})`; }

function renderReport(r) {
  renderRouting(r);
  renderRerun(r.routing.mode === "auto" ? "auto" : r.profile?.id, r.profile?.domain);
  const body = $("report-body");

  if (!r.recognised) {
    body.replaceChildren(
      h("div", { class: "banner" }, r.banner),
      h("div", { class: "empty" },
        h("h3", {}, r.routing.domain === "none" ? "No military platform recognised" : "Routing answer unreadable"),
        h("p", {}, r.message),
        h("div", { class: "seg" }, state.profiles.map(p => h("button", {
          type: "button", onclick: () => { selectProfile(p.id); run(p.id, ""); },
        }, h("span", { class: "sw", style: `background:${BRANCH_COLOR[p.id]}` }), `Analyze as ${p.short}`)))),
      h("div", { class: "rp" }, footer(r)));
    return;
  }

  const t = r.threat;
  const n = t.levels.length;
  const idx = t.levels.indexOf(t.level);
  const scale = h("div", { class: "scale", role: "img", "aria-label": `${t.label}: ${t.level}` },
    t.levels.map((lv, i) => h("span", { class: i === idx ? "on" : "", style: i === idx ? `background:${levelColor(i, n)}` : "" }, lv)));

  const pos = r.location;
  const posRows = [["Coordinates", pos.coordinates_dms], ["Grid", pos.grid_reference], ["Relative", pos.relative_position],
    ["Area", pos.area]];
  if (pos.altitude_ft != null) posRows.push(["Altitude", `${pos.altitude_ft.toLocaleString()} ft`]);

  body.replaceChildren(
    h("div", { class: "banner" }, r.banner),
    h("div", { class: "rp" },
      h("div", { class: "rp-head" },
        h("div", {},
          h("div", { class: "rp-platform" }, r.platform),
          h("div", { class: "rp-category" }, `${r.category} · ${r.profile.branch}`)),
        h("div", { class: "rp-meta" }, r.report_id, h("br"), r.capture_time, h("br"), `${r.area.name} (${r.area.designation})`)),

      h("div", { class: "threat" },
        h("div", { class: "threat-top" },
          h("span", { class: "threat-label" }, t.label), scale,
          h("span", { class: `src ${t.source}` }, t.source === "model" ? "Model" : "Profile rules")),
        t.reason ? h("div", { class: "threat-reason" }, t.reason) : null,
        h("div", { class: "conf" }, `Confidence: ${r.confidence.level}${r.confidence.reason ? " — " + r.confidence.reason : ""}`)),

      h("div", { class: "sec" }, h("div", { class: "sec-title" }, "Observations"),
        h("dl", { class: "fields" }, r.fields.flatMap(f => [h("dt", {}, f.label), h("dd", {}, f.value)]))),

      h("div", { class: "sec" }, h("div", { class: "sec-title" }, "Recommended actions"),
        h("ul", { class: "recs" }, r.recommendations.map(x =>
          h("li", {}, h("span", { class: `tag ${x.source}` }, x.source === "profile" ? r.profile.short : x.source), x.text)))),

      h("div", { class: "sec" }, h("div", { class: "sec-title" }, "Position", h("span", { class: "tag syn" }, "Synthetic — not from the image")),
        h("div", { class: "pos" }, posRows.flatMap(([k, v]) => [h("div", {}, k), h("div", {}, v)]))),

      footer(r)));
}

function footer(r) {
  const u = r.token_usage;
  return h("div", {},
    h("div", { class: "foot" },
      h("span", {}, `${u.model || "model"} · ${u.calls} call${u.calls === 1 ? "" : "s"} · ${(u.latency_ms / 1000).toFixed(1)} s`),
      h("span", {}, `${u.prompt_tokens.toLocaleString()} in · ${u.completion_tokens.toLocaleString()} out tokens`)),
    r.raw ? h("details", { class: "raw" }, h("summary", {}, "Raw model output"), h("pre", {}, r.raw)) : null);
}

boot();
