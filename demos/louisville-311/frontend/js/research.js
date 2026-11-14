// Research chatbot.
//  Quick: ask -> SQL -> result table -> streamed briefing (wildfire-atlas ask()).
//  Deep:  an agent with tools (SQL, full-text search, value lookup, charts, the
//         map) for up to 8 turns; its trail, tables and charts appear as it
//         works, then a briefing whose every number is checked against the
//         tool results -- any that are not are marked, never hidden.
// The starters are deliberately NOT the few-shot examples in backend/research.py
// or deep.py, so a demo shows the model working on questions it was not shown.
import {$, esc, fmt} from "./util.js";
import {postSSE} from "./sse.js";
import {chartEl} from "./chart.js";

const STARTERS = {
  quick: [
    "Which council districts have the most open street and sidewalk requests?",
    "What are the 10 most common request types, and how many are still open?",
    "Which ZIP codes report the most high weeds and grass?",
    "Median days to close a graffiti report, by council district",
    "Show recent requests that mention flooding",
    "Which weekdays get the most large-item pickup appointments?",
    "Which years had the most illegal dumping reports?",
    "At what hours of the day did requests come in, 2010–2018?",
  ],
  deep: [
    "Where did illegal dumping rise most from 2023 to 2025, and what do residents describe?",
    "What do residents say about needles and syringes, and where are those reports concentrated?",
    "How has the mix of request types changed since 2010, and what explains the biggest shifts?",
    "Which districts have the oldest open code-enforcement requests, and of what kinds?",
    "Do flooding complaints rise in rainy months? Compare months across 2022–2025.",
    "Which channels do residents use to reach 311, and how has that changed since 2022?",
  ],
};
const TOOL_LABEL = {run_sql: "Query", search_text: "Text search", distinct_values: "Look up values",
                    make_chart: "Chart", map_filter: "Map", finish: "Finish"};

let asking = false, mode = "quick";
let onResult = () => {};

export function setupResearch(resultCallback) {
  onResult = resultCallback;
  fillChips();
  $("chips-toggle").onclick = () => { const c = $("chips"); c.hidden = !c.hidden; };
  $("ask-form").onsubmit = (e) => { e.preventDefault(); const q = $("ask-input").value.trim(); if (q) ask(q); };
  $("ask-mode").onclick = (e) => {
    const b = e.target.closest("button"); if (!b || asking) return;
    mode = b.dataset.v;
    $("ask-mode").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    $("ask-mode-note").textContent = mode === "deep"
      ? "Deep: an agent with SQL, text search, charts and the map, up to 8 turns (about 30–90 s)."
      : "Quick: one query and a briefing (about 5 s).";
    fillChips();
    $("chips").hidden = false;
  };
}

function fillChips() {
  $("chips").innerHTML = "";
  for (const q of STARTERS[mode]) {
    const b = document.createElement("button");
    b.className = "chip"; b.type = "button"; b.textContent = q;
    b.onclick = () => { $("ask-input").value = q; ask(q); };
    $("chips").appendChild(b);
  }
}

function ask(question) {
  if (asking) return;
  return mode === "deep" ? askDeep(question) : askQuick(question);
}

function begin() {
  asking = true; $("ask-btn").disabled = true;
  // The answer needs the room: fold the starters away (one click brings them back).
  $("chips").hidden = true; $("chips-toggle").hidden = false;
  $("ask-mode").querySelectorAll("button").forEach((b) => (b.disabled = true));
}
function end() {
  asking = false; $("ask-btn").disabled = false;
  $("ask-mode").querySelectorAll("button").forEach((b) => (b.disabled = false));
}

function statusSetter() {
  return (t, err) => {
    const el = $("ans-status"); if (!el) return;
    el.className = "ans-status" + (err ? " err" : "");
    el.innerHTML = err ? esc(t) : `<span class="spin"></span>${esc(t)}`;
  };
}

// -- quick ----------------------------------------------------------------------------

async function askQuick(question) {
  begin();
  const box = $("answer");
  box.innerHTML = `<div class="ans-status" id="ans-status"><span class="spin"></span>Sending to the model…</div>`;
  let summaryEl = null;
  const status = statusSetter();
  try {
    await postSSE("/api/research/ask", {question}, (ev, data) => {
      if (ev === "status") status(data.text);
      else if (ev === "error") status(data.text, true);
      else if (ev === "result") {
        box.insertAdjacentHTML("afterbegin", resultHtml(data));
        summaryEl = box.querySelector(".ans-summary");
        onResult(data.map_where);
      } else if (ev === "token" && summaryEl) summaryEl.textContent += data.text;
      else if (ev === "done") $("ans-status")?.remove();
    });
  } catch (e) {
    status("Request failed: " + e.message, true);
  } finally {
    end();
  }
}

function tableHtml(columns, rows, limit = 200) {
  const numeric = columns.map((_, j) => rows.length > 0 && rows.every((r) => r[j] == null || typeof r[j] === "number"));
  const long = columns.map((c, j) => /description|address|text/i.test(c) || rows.some((r) => typeof r[j] === "string" && r[j].length > 60));
  const plainInt = (c) => /year|district|month|zip|hour/i.test(c);
  const cell = (v, j) => {
    if (numeric[j] && typeof v === "number") {
      const s = Number.isInteger(v) && plainInt(columns[j]) ? String(v) : v.toLocaleString("en-US", {maximumFractionDigits: 2});
      return `<td class="num">${s}</td>`;
    }
    return `<td${long[j] ? ' class="long"' : ""}>${esc(v ?? "")}</td>`;
  };
  return rows.length
    ? `<div class="tbl-wrap"><table class="res"><thead><tr>${columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>
       <tbody>${rows.slice(0, limit).map((r) => `<tr>${r.map(cell).join("")}</tr>`).join("")}</tbody></table></div>`
    : `<div class="meta">The query returned no rows.</div>`;
}

function resultHtml(d) {
  return `<div class="ans-title">${esc(d.title)}</div>
    <div class="ans-summary"></div>
    ${tableHtml(d.columns, d.rows)}
    <div class="meta">${fmt(d.rows.length)} row${d.rows.length === 1 ? "" : "s"} · DuckDB ${d.ms.toFixed(0)} ms</div>
    <details class="sql"><summary>SQL written by the model</summary><pre>${esc(d.sql)}</pre></details>`;
}

// -- deep -----------------------------------------------------------------------------

async function askDeep(question) {
  begin();
  const box = $("answer");
  box.innerHTML = `<div class="ans-title">${esc(question)}</div>
    <div class="ans-status" id="ans-status"><span class="spin"></span>Starting the research agent…</div>
    <div class="ans-summary deep" id="deep-brief"></div>
    <div class="ground" id="deep-ground"></div>
    <div id="deep-charts"></div>
    <div class="h3">Agent trail</div>
    <ol class="trail" id="deep-trail"></ol>
    <div id="deep-tables"></div>
    <div class="meta" id="deep-meta"></div>`;
  const status = statusSetter();
  const brief = $("deep-brief");
  let text = "";
  const t0 = performance.now();
  try {
    await postSSE("/api/research/deep", {question}, (ev, d) => {
      if (ev === "status") status(d.text);
      else if (ev === "error") status(d.text, true);
      else if (ev === "note") {
        $("deep-trail").insertAdjacentHTML("beforeend", `<li class="anote">${esc(d.text)}</li>`);
      } else if (ev === "step") {
        const args = d.args || {};
        const what = args.sql || args.query || args.where || args.column || args.title || args.findings || "";
        $("deep-trail").insertAdjacentHTML("beforeend",
          `<li class="${d.ok ? "ok" : "bad"}"><span class="tool">${esc(TOOL_LABEL[d.tool] || d.tool)}</span>
           <span class="sum">${d.ok ? "" : "⚠ "}${esc(d.summary)}</span>
           ${what ? `<details><summary>details</summary><pre>${esc(typeof what === "string" ? what : JSON.stringify(what))}</pre></details>` : ""}</li>`);
      } else if (ev === "table") {
        $("deep-tables").insertAdjacentHTML("beforeend",
          `<details class="ttable"${d.kind === "search" ? " open" : ""}><summary><b>${esc(d.id)}</b> ${esc(d.title)}
             <span class="meta">${fmt(d.row_count)} row${d.row_count === 1 ? "" : "s"}${d.ms != null ? ` · ${d.ms.toFixed(0)} ms` : ""}</span></summary>
           ${d.extra ? searchHtml(d.extra) : ""}${tableHtml(d.columns, d.rows)}${d.sql ? `<details class="sql"><summary>SQL</summary><pre>${esc(d.sql)}</pre></details>` : ""}</details>`);
      } else if (ev === "chart") {
        $("deep-charts").appendChild(chartEl(d, Math.max(300, $("answer").clientWidth - 8)));
      } else if (ev === "map") {
        onResult(d.where);
        $("deep-trail").insertAdjacentHTML("beforeend", `<li class="anote">Map: ${esc(d.label)} — ${fmt(d.on_map)} of ${fmt(d.matching)} on the map</li>`);
      } else if (ev === "token") {
        text += d.text; brief.textContent = text;
      } else if (ev === "grounding") {
        brief.innerHTML = markUngrounded(text, d.ungrounded);
        const g = $("deep-ground");
        if (!d.checked) g.innerHTML = "";
        else if (!d.ungrounded.length) {
          g.className = "ground ok";
          g.innerHTML = `<span class="ic">✓</span> All ${d.checked} numbers in this briefing appear in the query results below.`;
        } else {
          g.className = "ground warn";
          g.innerHTML = `<span class="ic">⚠</span> ${d.ungrounded.length} of ${d.checked} numbers do not appear in any query result (underlined): treat them as unverified.`;
        }
      } else if (ev === "done") {
        $("ans-status")?.remove();
        $("deep-meta").textContent = `${d.turns} turn${d.turns === 1 ? "" : "s"} · ${d.steps} tool call${d.steps === 1 ? "" : "s"} · ${d.tables} table${d.tables === 1 ? "" : "s"} · ${((performance.now() - t0) / 1000).toFixed(0)} s`;
      }
    });
  } catch (e) {
    status("Request failed: " + e.message, true);
  } finally {
    end();
  }
}

// A text search's evidence: what residents wrote, and where it falls.
function searchHtml(x) {
  const pairs = (rows, label) => rows?.length
    ? `<div class="meta"><b>${label}</b> ${rows.map(([k, n]) => `${esc(k)} ${fmt(n)}`).join(" · ")}</div>` : "";
  return `<div class="meta">${fmt(x.matches)} requests' descriptions contain every word (${esc(x.words.join(", "))}) · ${x.engine === "bm25" ? "BM25 full-text index" : "word match"}</div>
    ${pairs(x.by_type, "By type:")}${pairs(x.by_district_now?.map(([d, n]) => ["district " + d, n]), "By district:")}
    <ul class="quotes">${(x.examples || []).slice(0, 5).map((e) =>
      `<li>“${esc(e.text)}”<span class="meta">${esc(e.type)} · ${esc(e.date)} · ${esc(e.rid)}</span></li>`).join("")}</ul>`;
}

function markUngrounded(text, bad) {
  let html = esc(text);
  for (const b of [...new Set(bad)].sort((a, c) => c.length - a.length)) {
    const e = esc(b).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    html = html.replace(new RegExp(`(^|[^\\w.,])(${e})(?![\\w])`, "g"),
      `$1<mark class="ungrounded" title="Not found in any query result">$2</mark>`);
  }
  return html;
}
