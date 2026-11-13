/* PII Redaction Agent: front end.
 *
 * One page, two states: setup (pick a document and options) and workspace
 * (live agent timeline + the document with findings). Everything the agent
 * does arrives over SSE (/api/runs/{id}/events); the browser keeps no state the
 * server does not also have, so a reload or a dropped connection replays the
 * run from the event log and lands in the same place.
 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const GROUP_LABEL = { name: "Names", contact: "Contact", location: "Places", date: "Dates", gov: "Gov IDs",
    finance: "Financial", health: "Health", record: "Records", digital: "Digital", quasi: "Context", visual: "Visual" };
  const TOOL_TITLE = { set_plan: "Plan", run_rules: "Rules & checksums", run_ner: "GLiNER2 PII model",
    contextual_scan: "Contextual read", inspect_page_visual: "Visual inspection", list_findings: "Check findings",
    adjudicate: "Adjudicate", verify: "Adversarial verify", request_review: "Human review", finish: "Finish" };
  const SOURCE_LABEL = { rules: "Rules", ner: "NER", llm: "Agent", verify: "Verify", vision: "Vision",
    propagation: "Name links", human: "You" };
  const STORE_KEY = "pii-agent.run";

  const S = {
    scenarios: [], policies: [], cats: {}, health: null, library: { available: false, files: [] },
    selected: null, file: null, policy: "auto", review: "pause", label: "box",
    run: null, es: null, view: "original", layout: "text", timerId: null, healthId: null, countdownId: null,
  };

  // ── helpers ────────────────────────────────────────────────────────────
  async function api(path, opts) {
    const r = await fetch(path, opts);
    if (!r.ok) {
      let detail = r.statusText;
      try { detail = (await r.json()).detail || detail; } catch (e) { /* not JSON */ }
      const err = new Error(detail);
      err.status = r.status;
      throw err;
    }
    return r.json();
  }
  function store(v) { try { v ? sessionStorage.setItem(STORE_KEY, v) : sessionStorage.removeItem(STORE_KEY); } catch (e) { /* private mode */ } }
  function stored() { try { return sessionStorage.getItem(STORE_KEY); } catch (e) { return null; } }
  function cat(id) { return S.cats[id] || { label: id, group: "quasi", placeholder: "[" + id + "]" }; }
  function seg(el, value, onChange) {
    el.querySelectorAll("button").forEach((b) => {
      const on = b.dataset.v === value;
      b.classList.toggle("on", on);
      b.setAttribute("aria-checked", on ? "true" : "false");
      b.onclick = () => { seg(el, b.dataset.v, onChange); onChange(b.dataset.v); };
    });
  }

  // ── setup ──────────────────────────────────────────────────────────────
  async function init() {
    try {
      const [sc, pol] = await Promise.all([api("/api/scenarios"), api("/api/policies")]);
      S.scenarios = sc.scenarios;
      S.policies = pol.policies;
      pol.categories.forEach((c) => { S.cats[c.id] = c; });
    } catch (e) {
      $("setup-error").textContent = "Backend not reachable: " + e.message;
    }
    renderScenarios();
    renderPolicies();
    await loadLibrary();
    seg($("review-mode"), S.review, (v) => {
      S.review = v;
      $("review-hint").textContent = v === "auto"
        ? "Uncertain items resolve themselves after a short countdown; anything left undecided is redacted."
        : "Uncertain items wait for your decision.";
    });
    seg($("label-mode"), S.label, (v) => { S.label = v; });
    $("run-btn").onclick = startRun;
    $("cancel-btn").onclick = cancelRun;
    $("new-btn").onclick = newRun;
    pollHealth();
    S.healthId = setInterval(pollHealth, 5000);

    // ?run=<id> opens a run directly: watch it from a second screen, or come
    // back to it after closing the tab. Otherwise resume this tab's last run.
    const resume = new URLSearchParams(location.search).get("run") || stored();
    if (resume) {
      try {
        await api("/api/runs/" + resume + "/state");
        openWorkspace(resume);
      } catch (e) { store(null); }
    }
  }

  async function pollHealth() {
    let h;
    try { h = await api("/api/health"); } catch (e) { h = null; }
    S.health = h;
    const set = (id, cls, val) => {
      const row = $(id);
      row.querySelector(".dot").className = "dot " + cls;
      row.querySelector(".ready-val").textContent = val;
      row.querySelector(".ready-val").title = val;
    };
    if (!h) {
      set("ready-model", "bad", "backend offline");
      set("ready-detector", "", "—");
      set("ready-ocr", "", "—");
    } else {
      const o = h.ollama || {};
      if (!o.ollama_reachable) set("ready-model", "bad", "Ollama unreachable");
      else if (!o.model_present) set("ready-model", "bad", h.model + " not pulled");
      else set("ready-model", o.model_resident ? "ok" : "warn", h.model + (o.model_resident ? "" : " (loads on first run)"));
      const d = h.detector || {};
      set("ready-detector", d.loaded ? "ok" : d.available ? "warn" : "bad",
        d.loaded ? "GLiNER2-PII on CPU" : d.available ? "loading…" : d.error ? "failed to load" : "weights not installed");
      set("ready-ocr", h.ocr ? "ok" : "warn", h.ocr ? "Tesseract" : "unavailable: scans can't be read");
    }
    updateRunButton();
  }

  function renderScenarios() {
    const box = $("scenarios");
    box.innerHTML = "";
    S.scenarios.forEach((sc) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "card";
      b.setAttribute("role", "option");
      b.dataset.id = sc.id;
      const pol = S.policies.find((p) => p.id === sc.policy);
      b.innerHTML = '<span class="card-industry">' + esc(sc.industry) + "</span>" +
        '<span class="card-title">' + esc(sc.title) + "</span>" +
        '<span class="card-blurb">' + esc(sc.blurb) + "</span>" +
        '<span class="card-tags"><span class="tag' + (sc.scanned ? " scan" : "") + '">' + esc(sc.format) + "</span>" +
        (pol ? '<span class="tag">' + esc(pol.short) + "</span>" : "") + "</span>";
      b.onclick = () => select(sc.id);
      box.appendChild(b);
    });
  }

  const FORMAT = { pdf: "PDF", docx: "Word", txt: "Text", image: "Image" };
  const ACCEPT = /\.(pdf|docx|txt|png|jpe?g)$/i;

  async function loadLibrary() {
    try { S.library = await api("/api/library"); } catch (e) { S.library = { available: false, files: [] }; }
    renderMyDocs();
  }

  function renderMyDocs() {
    const box = $("mydocs");
    box.innerHTML = "";
    // One-off: used for this run, kept in memory, never written to disk.
    const up = document.createElement("label");
    up.className = "card upload" + (S.selected === "upload" ? " on" : "");
    up.dataset.id = "upload";
    up.innerHTML = '<input type="file" accept=".pdf,.docx,.txt,.png,.jpg,.jpeg">' +
      '<span class="up-icon" aria-hidden="true">⬆</span>' +
      '<span class="card-title" id="upload-title">' + (S.file ? esc(S.file.name) : "Use a document once") + "</span>" +
      '<span class="card-blurb" id="upload-sub">' + (S.file ? (S.file.size / 1024).toFixed(0) + " KB, ready to run"
        : "Click to browse or drop a file here. Used for this run only and never saved.") + "</span>";
    const input = up.querySelector("input");
    input.onchange = () => { if (input.files[0]) pickFile(input.files[0]); };
    up.addEventListener("dragover", (e) => { e.preventDefault(); up.classList.add("drag"); });
    up.addEventListener("dragleave", () => up.classList.remove("drag"));
    up.addEventListener("drop", (e) => {
      e.preventDefault();
      up.classList.remove("drag");
      if (e.dataTransfer.files[0]) pickFile(e.dataTransfer.files[0]);
    });
    box.appendChild(up);

    // Saved: My documents, kept on this machine until removed.
    S.library.files.forEach((f) => {
      const id = "lib:" + f.name;
      const c = document.createElement("div");
      c.className = "card lib" + (S.selected === id ? " on" : "");
      c.dataset.id = id;
      c.tabIndex = 0;
      c.setAttribute("role", "option");
      const when = new Date(f.modified).toLocaleDateString(undefined, { month: "short", day: "numeric" });
      c.innerHTML = '<span class="card-industry">My documents</span>' +
        '<span class="card-title" title="' + esc(f.name) + '">' + esc(f.name) + "</span>" +
        '<span class="card-blurb">' + (f.size / 1024).toFixed(0) + " KB · saved " + esc(when) + "</span>" +
        '<span class="card-tags"><span class="tag">' + esc(FORMAT[f.kind] || f.kind) + "</span></span>" +
        '<button type="button" class="card-del" title="Remove from My documents" aria-label="Remove ' + esc(f.name) + '">×</button>';
      c.onclick = (e) => { if (!e.target.closest(".card-del")) select(id); };
      c.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(id); } };
      c.querySelector(".card-del").onclick = () => removeDoc(f.name);
      box.appendChild(c);
    });

    const add = $("lib-add");
    add.hidden = !S.library.available;
    $("lib-note").textContent = S.library.available
      ? "PDF, Word, text or images (scans and photos are read with OCR), up to 15 MB each. " +
        "My documents are kept on this machine in the demo's my-documents/ folder (you can also copy files " +
        "there directly) until you remove them."
      : "PDF, Word, text or images (scans and photos are read with OCR), up to 15 MB each.";
    const libInput = add.querySelector("input");
    libInput.onchange = () => { if (libInput.files.length) addDocs([...libInput.files]); libInput.value = ""; };
  }

  async function addDocs(files) {
    $("setup-error").textContent = "";
    const ok = files.filter((f) => ACCEPT.test(f.name) && f.size <= 15 * 1024 * 1024);
    const skipped = files.length - ok.length;
    if (!ok.length) { $("setup-error").textContent = "Use PDF, DOCX, TXT, PNG or JPG files up to 15 MB."; return; }
    const fd = new FormData();
    ok.forEach((f) => fd.append("files", f));
    try {
      const r = await api("/api/library", { method: "POST", body: fd });
      await loadLibrary();
      if (r.saved.length) select("lib:" + r.saved[0].name);
      const notes = r.errors.slice();
      if (skipped) notes.push(skipped + " file(s) skipped: unsupported type or over 15 MB.");
      $("setup-error").textContent = notes.join(" ");
    } catch (e) {
      $("setup-error").textContent = e.message;
    }
  }

  async function removeDoc(name) {
    if (!window.confirm("Remove \u201c" + name + "\u201d from My documents? It is deleted from this machine.")) return;
    try {
      await api("/api/library/" + encodeURIComponent(name), { method: "DELETE" });
      if (S.selected === "lib:" + name) S.selected = null;
      await loadLibrary();
      select(S.selected);
    } catch (e) {
      $("setup-error").textContent = e.message;
    }
  }

  function pickFile(f) {
    if (!ACCEPT.test(f.name)) { $("setup-error").textContent = "Use a PDF, DOCX, TXT, PNG or JPG file."; return; }
    if (f.size > 15 * 1024 * 1024) { $("setup-error").textContent = "That file is over the 15 MB limit."; return; }
    $("setup-error").textContent = "";
    S.file = f;
    S.selected = "upload";
    renderMyDocs();
    select("upload");
  }

  function select(id) {
    S.selected = id;
    document.querySelectorAll("#scenarios .card, #mydocs .card").forEach((c) => c.classList.toggle("on", c.dataset.id === id));
    const sc = S.scenarios.find((s) => s.id === id);
    const pol = sc && S.policies.find((p) => p.id === sc.policy);
    $("policy-hint").textContent = S.policy === "auto"
      ? "The agent classifies the document and picks the regulation" + (pol ? " (expected: " + pol.short + ")." : ".")
      : "The agent applies the policy you chose.";
    updateRunButton();
  }

  function renderPolicies() {
    const sel = $("policy");
    sel.innerHTML = '<option value="auto">Auto: the agent decides</option>' +
      S.policies.map((p) => '<option value="' + esc(p.id) + '">' + esc(p.name) + " · " + esc(p.citation) + "</option>").join("");
    sel.value = S.policy;
    sel.onchange = () => { S.policy = sel.value; select(S.selected); };
  }

  function updateRunButton() {
    const ok = S.selected && (S.selected !== "upload" || S.file) && S.health && S.health.ollama && S.health.ollama.ollama_reachable;
    $("run-btn").disabled = !ok;
  }

  async function startRun() {
    $("setup-error").textContent = "";
    const fd = new FormData();
    if (S.selected === "upload") fd.append("file", S.file);
    else if (S.selected.startsWith("lib:")) fd.append("library_file", S.selected.slice(4));
    else fd.append("scenario_id", S.selected);
    fd.append("policy", S.policy);
    fd.append("review_mode", S.review);
    fd.append("label_mode", S.label);
    $("run-btn").disabled = true;
    try {
      const r = await api("/api/runs", { method: "POST", body: fd });
      openWorkspace(r.run_id);
    } catch (e) {
      $("setup-error").textContent = e.message;
      updateRunButton();
    }
  }

  // ── workspace ──────────────────────────────────────────────────────────
  async function openWorkspace(id) {
    store(id);
    clearInterval(S.healthId);
    const st = await api("/api/runs/" + id + "/state");
    S.run = { id, doc: st.document, text: st.text, spans: [], seen: new Set(), steps: {}, status: "running",
      started: null, elapsed: null, output: null, labelMode: st.label_mode, reviewIds: [], finished: false };
    S.view = "original";
    S.layout = st.document.has_pages ? "page" : "text";
    $("setup").hidden = true;
    $("workspace").hidden = false;
    $("timeline").innerHTML = "";
    follow = true;
    $("result").hidden = true;
    $("review").hidden = true;
    $("cancel-btn").hidden = false;
    $("new-btn").hidden = true;
    $("rb-file").textContent = st.document.filename;
    $("rb-policy").textContent = "policy pending";
    setStatus("running");
    seg($("view-mode"), "original", (v) => { S.view = v; renderDoc(); });
    $("layout-mode").hidden = !st.document.has_pages;
    seg($("layout-mode"), S.layout, (v) => { S.layout = v; renderDoc(); });
    buildPages();
    renderDoc();
    connect(id);
  }

  function setStatus(s) {
    S.run.status = s;
    const p = $("rb-status");
    p.className = "pill " + s;
    p.textContent = { running: "agent working", review: "waiting for you", finishing: "redacting", done: "done",
      failed: "failed", cancelled: "cancelled" }[s] || s;
  }

  function tick() {
    if (!S.run || S.run.started == null) return;
    const end = S.run.finished ? S.run.finishedAt : Date.now() / 1000;
    $("rb-timer").textContent = Math.max(0, end - S.run.started).toFixed(1) + "s";
  }

  function connect(id) {
    if (S.es) S.es.close();
    const es = new EventSource("/api/runs/" + id + "/events");
    S.es = es;
    const on = (type, fn) => es.addEventListener(type, (m) => { try { fn(JSON.parse(m.data)); } catch (e) { console.error(type, e); } });
    on("run_started", (e) => {
      S.run.started = e.ts;
      clearInterval(S.timerId);
      S.timerId = setInterval(tick, 100);
    });
    on("step_started", (e) => stepStarted(e.data));
    on("step_finished", (e) => stepFinished(e.data));
    on("thinking", (e) => thinking(e.data));
    on("agent_note", (e) => {
      const card = S.run.steps[e.data.sid];
      if (card) card.querySelector(".step-summary").textContent = e.data.text;
    });
    on("plan", (e) => planCard(e.data));
    on("spans", (e) => { S.run.spans = e.data.spans; renderDoc(); renderCounters(); });
    on("review_requested", (e) => showReview(e.data));
    on("review_resolved", () => hideReview());
    on("fallback", (e) => noteCard("fallback", "Fixed pipeline takes over", e.data.reason +
      (e.data.missing && e.data.missing.length ? ". Still needed: " + e.data.missing.join("; ") : "")));
    on("artifacts_ready", (e) => { S.run.output = e.data; });
    // Not "error": that name is EventSource's own connection-error event.
    on("run_error", (e) => noteCard("result-bad", "Error", e.data.message));
    on("run_finished", (e) => finished(e));
  }

  // ── timeline ───────────────────────────────────────────────────────────
  // Follow the live end of the timeline unless the presenter scrolled up to
  // read something. Cards keep growing after they are added (reasoning streams
  // in, summaries land), so "were we at the bottom when it was appended" is
  // not enough: every change re-pins while following.
  let follow = true;
  function stick() {
    const tl = $("timeline");
    if (follow) tl.scrollTop = tl.scrollHeight;
    $("jump").hidden = follow;
  }
  function addCard(li) {
    $("timeline").appendChild(li);
    stick();
  }
  $("timeline").addEventListener("scroll", () => {
    const tl = $("timeline");
    follow = tl.scrollHeight - tl.scrollTop - tl.clientHeight < 40;
    $("jump").hidden = follow;
  });
  $("jump").onclick = () => { follow = true; stick(); };

  function argChips(tool, args) {
    if (!args) return "";
    const chips = [];
    if (tool === "set_plan" && args.policy_id) chips.push(args.policy_id.toUpperCase());
    if (tool === "run_ner" && args.labels) chips.push("+" + args.labels.length + " labels");
    if (tool === "contextual_scan" && args.focus) chips.push(args.focus);
    if (tool === "inspect_page_visual" && args.page != null) chips.push("page " + (args.page + 1));
    if (tool === "adjudicate" && args.decisions) chips.push(args.decisions.length + " decision" + (args.decisions.length === 1 ? "" : "s"));
    if (tool === "list_findings") chips.push(args.status || "needs judgement");
    return chips.length ? '<div class="step-args">' + chips.map((c) => '<span class="tag">' + esc(String(c).slice(0, 80)) + "</span>").join("") + "</div>" : "";
  }

  function stepStarted(d) {
    const li = document.createElement("li");
    li.className = "step running " + d.kind;
    let title;
    if (d.kind === "agent") title = '<span class="who">Agent</span> thinking · turn ' + d.turn;
    else if (d.kind === "tool") title = esc(TOOL_TITLE[d.tool] || d.title) + (d.by === "fallback" ? ' <span class="who">fixed pipeline</span>' : "");
    else title = esc(d.title);
    li.innerHTML = '<div class="step-head"><span class="step-icon"></span><span class="step-title">' + title +
      '</span><span class="step-time"></span></div>' + (d.kind === "tool" ? argChips(d.tool, d.args) : "") +
      '<div class="step-summary"></div>' + (d.kind === "agent" ? '<div class="think"></div>' : "");
    S.run.steps[d.sid] = li;
    addCard(li);
  }

  function stepFinished(d) {
    const li = S.run.steps[d.sid];
    if (!li) return;
    li.classList.remove("running");
    li.classList.add(d.status === "done" ? "done" : d.status === "error" ? "error" : "warn");
    li.querySelector(".step-icon").textContent = d.status === "done" ? "✓" : d.status === "error" ? "✕" : "!";
    li.querySelector(".step-time").textContent = d.elapsed_s != null ? d.elapsed_s.toFixed(1) + "s" : "";
    const sum = li.querySelector(".step-summary");
    if (!sum.textContent) sum.textContent = d.summary || "";
    const th = li.querySelector(".think");
    if (th && th.textContent) {
      const t = document.createElement("button");
      t.type = "button";
      t.className = "think-toggle";
      t.textContent = "show reasoning";
      t.onclick = () => { th.classList.toggle("open"); t.textContent = th.classList.contains("open") ? "hide reasoning" : "show reasoning"; };
      th.after(t);
    }
    stick();
  }

  function thinking(d) {
    const li = S.run.steps[d.sid];
    if (!li) return;
    const th = li.querySelector(".think");
    th.textContent += d.text;     // CSS keeps the latest lines in view while it streams
    stick();
  }

  function planCard(p) {
    // The plan event fires inside the set_plan tool step: dress that card up
    // as the plan rather than adding a second card that says the same thing.
    $("rb-policy").textContent = p.policy + (p.chosen_by === "agent" ? " · chosen by agent" : "");
    const cards = [...document.querySelectorAll("#timeline .step.tool")];
    const li = cards[cards.length - 1];
    if (!li) return;
    li.classList.add("plan");
    li.querySelector(".step-title").innerHTML = "Plan: " + esc(p.doc_type);
    const args = li.querySelector(".step-args");
    if (args) args.remove();
    const line = document.createElement("div");
    line.className = "plan-line";
    line.innerHTML = "<b>" + esc(p.policy) + "</b> · " + esc(p.citation) +
      (p.chosen_by === "agent" ? " · chosen by the agent" : " · chosen by you");
    li.querySelector(".step-head").after(line);
    const sum = li.querySelector(".step-summary");
    sum.textContent = p.rationale + (p.note ? " " + p.note : "");
  }

  function noteCard(kind, title, text) {
    const li = document.createElement("li");
    li.className = "step " + kind;
    li.innerHTML = '<div class="step-head"><span class="step-icon">' + (kind === "result-ok" ? "✓" : "!") +
      '</span><span class="step-title">' + esc(title) + '</span><span></span></div><div class="step-summary">' + esc(text) + "</div>";
    addCard(li);
    return li;
  }

  function renderCounters() {
    const n = {};
    S.run.spans.forEach((s) => { const src = s.sources[0] && s.sources[0].source; n[src] = (n[src] || 0) + 1; });
    $("counters").innerHTML = Object.keys(SOURCE_LABEL).filter((k) => n[k])
      .map((k) => '<span class="counter">' + SOURCE_LABEL[k] + " <b>" + n[k] + "</b></span>").join("");
    const g = {};
    S.run.spans.forEach((s) => { if (s.status !== "keep") { const gr = cat(s.category).group; g[gr] = (g[gr] || 0) + 1; } });
    $("legend").innerHTML = Object.keys(GROUP_LABEL).filter((k) => g[k])
      .map((k) => '<span class="lg" data-g="' + k + '"><i></i>' + GROUP_LABEL[k] + " " + g[k] + "</span>").join("");
  }

  // ── document ───────────────────────────────────────────────────────────
  function buildPages() {
    const box = $("pages");
    box.innerHTML = "";
    if (!S.run.doc.has_pages) return;
    for (let i = 0; i < S.run.doc.pages; i++) {
      const d = document.createElement("div");
      d.className = "page";
      d.dataset.page = i;
      d.innerHTML = '<img alt="Page ' + (i + 1) + '" src="/api/runs/' + S.run.id + "/pages/" + i + '.png">';
      box.appendChild(d);
    }
  }

  function renderDoc() {
    if (!S.run) return;
    const redacted = S.view === "redacted";
    const pageMode = S.run.doc.has_pages && S.layout === "page";
    $("pages").hidden = !pageMode;
    $("paper").hidden = pageMode;
    const fresh = new Set();
    S.run.spans.forEach((s) => { if (!S.run.seen.has(s.id)) { fresh.add(s.id); S.run.seen.add(s.id); } });
    if (pageMode) renderPages(redacted, fresh);
    else renderText(redacted, fresh);
  }

  function renderText(redacted, fresh) {
    const text = S.run.text || "";
    const spans = S.run.spans.filter((s) => !s.visual && s.start >= 0).sort((a, b) => a.start - b.start);
    let html = "", pos = 0;
    spans.forEach((s) => {
      if (s.start < pos) return;
      if (s.start > pos) html += '<span data-o="' + pos + '">' + esc(text.slice(pos, s.start)) + "</span>";
      const c = cat(s.category);
      // Label mode in the preview shows the placeholder itself, as a white-on-
      // black chip. (A CSS ::after swap used to set font-size 0 on the mark,
      // which collapsed its black background: white text on white paper.)
      const asLabel = redacted && S.run.labelMode && s.status === "redact";
      html += '<mark class="f ' + s.status + (fresh.has(s.id) ? " new" : "") + (asLabel ? " ph" : "") +
        '" data-id="' + s.id + '" data-g="' + c.group + '" data-o="' + s.start + '">' +
        esc(asLabel ? c.placeholder : text.slice(s.start, s.end)) + "</mark>";
      pos = s.end;
    });
    if (pos < text.length) html += '<span data-o="' + pos + '">' + esc(text.slice(pos)) + "</span>";
    const paper = $("paper");
    paper.className = "paper" + (redacted ? " redacted" : "");
    paper.innerHTML = html;
  }

  function renderPages(redacted, fresh) {
    const final = redacted && S.run.output;
    document.querySelectorAll("#pages .page").forEach((pg) => {
      const i = +pg.dataset.page;
      const img = pg.querySelector("img");
      const want = "/api/runs/" + S.run.id + "/pages/" + i + ".png" + (final ? "?redacted=1" : "");
      if (img.getAttribute("src") !== want) img.setAttribute("src", want);
      pg.querySelectorAll(".box").forEach((b) => b.remove());
      pg.classList.toggle("redacted", !!redacted);
      if (final) return;
      // In the redacted preview a box lying inside a bigger redaction ("Marchetti"
      // inside "Josephine Adele Marchetti") is already covered: drawing it again
      // only stacks a second label. Same rule as the PDF output.
      const drawn = [];
      const inside = (b, o) => {
        const w = Math.min(b.x1, o.x1) - Math.max(b.x0, o.x0), h = Math.min(b.y1, o.y1) - Math.max(b.y0, o.y0);
        return w > 0 && h > 0 && w * h >= 0.97 * (b.x1 - b.x0) * (b.y1 - b.y0);
      };
      const area = (b) => (b.x1 - b.x0) * (b.y1 - b.y0);
      const items = [];
      S.run.spans.forEach((s) => (s.boxes || []).forEach((bx) => { if (bx.page === i) items.push([s, bx]); }));
      items.sort((a, b) => area(b[1]) - area(a[1]));
      items.forEach(([s, bx]) => {
        if (redacted && s.status === "redact") {
          if (drawn.some((o) => inside(bx, o))) return;
          drawn.push(bx);
        }
        const d = document.createElement("div");
        const c = cat(s.category);
        d.className = "box " + s.status + (fresh.has(s.id) ? " new" : "") +
          (redacted && S.run.labelMode && s.status === "redact" ? " ph" : "");
        d.dataset.id = s.id;
        d.dataset.g = c.group;
        d.dataset.ph = c.placeholder;
        d.style.left = (bx.x0 * 100) + "%";
        d.style.top = (bx.y0 * 100) + "%";
        d.style.width = ((bx.x1 - bx.x0) * 100) + "%";
        d.style.height = ((bx.y1 - bx.y0) * 100) + "%";
        if (redacted && s.status === "redact") { d.style.background = "#000"; d.style.borderColor = "#000"; }
        pg.appendChild(d);
      });
    });
  }

  // tooltip + click-to-override on any finding
  function spanById(id) { return S.run && S.run.spans.find((s) => s.id === id); }
  function describe(s) {
    const c = cat(s.category);
    const srcs = s.sources.map((x) => (SOURCE_LABEL[x.source] || x.source) + (x.confidence != null ? " " + Math.round(x.confidence * 100) + "%" : "")).join(", ");
    const st = { redact: "Redact", review: "Needs review", keep: "Keep" }[s.status] + " · " +
      ({ auto: "automatic", agent: "agent", human: "you", "auto-review": "hands-free", policy: "policy", "fail-closed": "fail-closed" }[s.decided_by] || s.decided_by);
    return "<b>" + esc(s.text) + '</b><span class="k">' + esc(c.label) + "</span> · " + esc(st) +
      '<br><span class="k">Found by</span> ' + esc(srcs) +
      (s.reason ? '<br><span class="k">Agent:</span> ' + esc(s.reason) : "") +
      (s.note ? '<br><span class="k">Note:</span> ' + esc(s.note) : "") +
      (s.rule ? '<br><span class="k">' + esc(s.rule) + "</span>" : "");
  }
  document.addEventListener("mouseover", (e) => {
    const t = e.target.closest("mark.f, .box");
    const tip = $("tip");
    if (!t) { tip.hidden = true; return; }
    const s = spanById(t.dataset.id);
    if (!s) return;
    tip.innerHTML = describe(s);
    tip.hidden = false;
    const r = t.getBoundingClientRect();
    tip.style.left = Math.min(window.innerWidth - 350, Math.max(8, r.left)) + "px";
    tip.style.top = (r.bottom + 8 + 120 > window.innerHeight ? r.top - tip.offsetHeight - 8 : r.bottom + 8) + "px";
  });
  document.addEventListener("click", (e) => {
    const pop = $("pop");
    if (!e.target.closest("#pop")) pop.hidden = true;
    const t = e.target.closest("mark.f, .box");
    if (!t || !S.run || !["running", "review"].includes(S.run.status)) return;
    const s = spanById(t.dataset.id);
    if (!s) return;
    pop.innerHTML = '<button type="button" data-a="redact">Redact</button><button type="button" data-a="keep">Keep</button>';
    pop.querySelectorAll("button").forEach((b) => { b.onclick = () => { decide([{ id: s.id, action: b.dataset.a }]); pop.hidden = true; }; });
    const r = t.getBoundingClientRect();
    pop.style.left = r.left + "px";
    pop.style.top = (r.bottom + 6) + "px";
    pop.hidden = false;
    $("tip").hidden = true;
    e.stopPropagation();
  });

  // select text in the document to add a redaction the agent missed
  function offsetOf(node, off) {
    const el = node.nodeType === 3 ? node.parentElement : node;
    const host = el && el.closest("[data-o]");
    if (!host) return null;
    let n = +host.dataset.o;
    const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      if (walker.currentNode === node) return n + off;
      n += walker.currentNode.textContent.length;
    }
    return n;
  }
  $("paper").addEventListener("mouseup", () => {
    const btn = $("add-redaction");
    const sel = window.getSelection();
    if (!S.run || !["running", "review"].includes(S.run.status) || !sel || sel.isCollapsed) { btn.hidden = true; return; }
    const a = offsetOf(sel.anchorNode, sel.anchorOffset), b = offsetOf(sel.focusNode, sel.focusOffset);
    if (a == null || b == null || a === b) { btn.hidden = true; return; }
    const start = Math.min(a, b), end = Math.max(a, b);
    const r = sel.getRangeAt(0).getBoundingClientRect();
    btn.style.left = r.left + "px";
    btn.style.top = (r.bottom + 6) + "px";
    btn.hidden = false;
    btn.onclick = async () => {
      btn.hidden = true;
      const txt = S.run.text.slice(start, end).trim();
      const category = /\d/.test(txt) ? "RECORD_ID" : /^[A-Z][a-z]+(\s[A-Z][a-z.]+)+$/.test(txt) ? "PERSON" : "QUASI";
      try { await api("/api/runs/" + S.run.id + "/spans", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ start, end, category }) }); }
      catch (e) { noteCard("fallback", "Could not add redaction", e.message); }
      sel.removeAllRanges();
    };
  });
  document.addEventListener("mousedown", (e) => { if (!e.target.closest("#add-redaction")) $("add-redaction").hidden = true; });

  // ── review ─────────────────────────────────────────────────────────────
  async function decide(decisions) {
    try {
      await api("/api/runs/" + S.run.id + "/review", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ decisions }) });
    } catch (e) { noteCard("fallback", "Decision not recorded", e.message); return; }
    decisions.forEach((d) => {
      const li = document.querySelector('.ri[data-id="' + d.id + '"]');
      if (li) {
        li.classList.add("done");
        li.querySelectorAll("button").forEach((b) => b.classList.toggle("sel", b.dataset.a === d.action));
      }
    });
    stopCountdown("You took over: decide the rest at your pace.");
  }

  function showReview(d) {
    setStatus("review");
    S.run.reviewIds = d.items.map((i) => i.id);
    $("review-q").textContent = d.question || "";
    $("review-title").textContent = d.items.length + " item" + (d.items.length === 1 ? "" : "s") + " need your call";
    $("review-list").innerHTML = d.items.map((it) => {
      const c = cat(it.category);
      const rec = it.recommendation || "redact";
      const why = it.reason || (it.sources[0] && it.sources[0].detail) || "";
      return '<li class="ri" data-id="' + it.id + '" data-g="' + c.group + '"><span class="ri-cat">' + esc(c.label) + "</span>" +
        '<span class="ri-text">' + esc(it.text) + '<span class="ri-rec">agent suggests ' + (rec === "keep" ? "keep" : "redact") + "</span>" +
        (why ? '<span class="ri-why">' + esc(why) + "</span>" : "") + "</span>" +
        '<span class="ri-btns"><button type="button" class="redact' + (rec !== "keep" ? " rec" : "") + '" data-a="redact">Redact</button>' +
        '<button type="button" class="keep' + (rec === "keep" ? " rec" : "") + '" data-a="keep">Keep</button></span></li>';
    }).join("");
    $("review-list").querySelectorAll(".ri").forEach((li) => {
      li.querySelectorAll("button").forEach((b) => { b.onclick = () => decide([{ id: li.dataset.id, action: b.dataset.a }]); });
    });
    $("accept-all").onclick = () => {
      const open = [...document.querySelectorAll(".ri:not(.done)")].map((li) => {
        const it = d.items.find((x) => x.id === li.dataset.id);
        return { id: li.dataset.id, action: it && it.recommendation === "keep" ? "keep" : "redact" };
      });
      if (open.length) decide(open);
    };
    $("review").hidden = false;
    if (d.mode === "auto" && d.countdown_s) startCountdown(d.countdown_s);
  }

  function startCountdown(secs) {
    const cd = $("countdown"), bar = $("countdown-bar"), fill = bar.querySelector("span");
    cd.hidden = false;
    bar.hidden = false;
    fill.style.transition = "none";
    fill.style.width = "100%";
    requestAnimationFrame(() => { fill.style.transition = "width " + secs + "s linear"; fill.style.width = "0%"; });
    const end = Date.now() + secs * 1000;
    clearInterval(S.countdownId);
    const upd = () => {
      const left = Math.max(0, (end - Date.now()) / 1000);
      cd.textContent = "Hands-free: resolving in " + left.toFixed(0) + "s. Click any decision to take over.";
      if (left <= 0) clearInterval(S.countdownId);
    };
    upd();
    S.countdownId = setInterval(upd, 250);
  }
  function stopCountdown(msg) {
    if ($("countdown").hidden) return;
    clearInterval(S.countdownId);
    $("countdown").textContent = msg;
    $("countdown-bar").hidden = true;
  }
  function hideReview() {
    clearInterval(S.countdownId);
    $("review").hidden = true;
    $("countdown").hidden = true;
    $("countdown-bar").hidden = true;
    if (S.run.status === "review") setStatus("running");
  }

  // ── finish ─────────────────────────────────────────────────────────────
  async function finished(e) {
    const d = e.data;
    S.run.finished = true;
    S.run.finishedAt = e.ts;
    tick();
    clearInterval(S.timerId);
    if (S.es) { S.es.close(); S.es = null; }
    setStatus(d.status);
    hideReview();
    $("cancel-btn").hidden = true;
    $("new-btn").hidden = false;
    if (d.status !== "done") {
      noteCard("result-bad", d.status === "cancelled" ? "Run cancelled" : "Run failed", d.error || "No output was produced.");
      return;
    }
    const st = await api("/api/runs/" + S.run.id + "/state");
    S.run.spans = st.spans;
    const bad = d.residual && d.residual.length;
    const human = st.spans.filter((s) => s.decided_by === "human").length;
    const box = $("result");
    box.className = "result" + (bad ? " bad" : "");
    box.innerHTML = '<div class="result-top"><div><h3>' + (bad ? "⚠ Output check failed: do not release" : "✓ Redacted copy ready") + "</h3>" +
      '<div class="sub">' + esc(st.summary || "") + (st.fallback ? " (Completed by the fixed pipeline: " + esc(st.fallback) + ")" : "") + "</div></div>" +
      '<div class="downloads"><a href="/api/runs/' + S.run.id + '/document">⬇ ' + esc((st.output && st.output.filename) || "Redacted file") + "</a>" +
      '<a class="secondary" href="/api/runs/' + S.run.id + '/report.csv">Audit report CSV</a>' +
      '<a class="secondary" href="/api/runs/' + S.run.id + '/report.json">JSON</a></div></div>' +
      '<div class="stats">' +
      stat(d.counts.redact, "redacted") + stat(d.counts.keep, "kept") + stat(human, "your decisions") +
      stat(d.elapsed_s != null ? d.elapsed_s.toFixed(0) + "s" : "—", "wall time") +
      stat(d.tokens && d.tokens.total_tokens != null ? d.tokens.total_tokens.toLocaleString() : "—", "tokens, on device") +
      stat(bad ? d.residual.length : "0", "values left in output") + "</div>";
    box.hidden = false;
    noteCard(bad ? "result-bad" : "result-ok", bad ? "Output check failed" : "Done",
      bad ? "Some values are still readable in the output." : "Redacted file re-read: nothing that was removed is still there.");
    S.view = "redacted";
    seg($("view-mode"), "redacted", (v) => { S.view = v; renderDoc(); });
    renderDoc();
    renderCounters();
  }
  function stat(v, label) { return '<div class="stat"><b>' + esc(v) + "</b><span>" + esc(label) + "</span></div>"; }

  async function cancelRun() {
    if (!S.run) return;
    try { await api("/api/runs/" + S.run.id + "/cancel", { method: "POST" }); } catch (e) { /* already over */ }
  }

  function newRun() {
    if (S.es) { S.es.close(); S.es = null; }
    clearInterval(S.timerId);
    store(null);
    S.run = null;
    $("workspace").hidden = true;
    $("setup").hidden = false;
    $("rb-timer").textContent = "0.0s";
    pollHealth();
    S.healthId = setInterval(pollHealth, 5000);
  }

  init();
})();
