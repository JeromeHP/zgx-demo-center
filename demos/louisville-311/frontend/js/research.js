// Research chatbot, quick mode: ask -> SQL -> result table -> streamed briefing.
// Ported from wildfire-atlas ask(). The starters are deliberately NOT the
// few-shot examples in backend/research.py, so a demo shows the model working
// on questions it was not shown.
import {$, esc, fmt} from "./util.js";
import {postSSE} from "./sse.js";

const STARTERS = [
  "Which council districts have the most open street and sidewalk requests?",
  "What are the 10 most common request types, and how many are still open?",
  "Which ZIP codes report the most high weeds and grass?",
  "Median days to close a graffiti report, by council district",
  "Show recent requests that mention flooding",
  "Which weekdays get the most large-item pickup appointments?",
  "Which years had the most illegal dumping reports?",
  "At what hours of the day did requests come in, 2010–2018?",
];

let asking = false;
let onResult = () => {};

export function setupResearch(resultCallback) {
  onResult = resultCallback;
  for (const q of STARTERS) {
    const b = document.createElement("button");
    b.className = "chip"; b.type = "button"; b.textContent = q;
    b.onclick = () => { $("ask-input").value = q; ask(q); };
    $("chips").appendChild(b);
  }
  $("ask-form").onsubmit = (e) => { e.preventDefault(); const q = $("ask-input").value.trim(); if (q) ask(q); };
}

async function ask(question) {
  if (asking) return;
  asking = true; $("ask-btn").disabled = true;
  const box = $("answer");
  box.innerHTML = `<div class="ans-status" id="ans-status"><span class="spin"></span>Sending to the model…</div>`;
  let summaryEl = null;
  const status = (t, err) => {
    const el = $("ans-status"); if (!el) return;
    el.className = "ans-status" + (err ? " err" : "");
    el.innerHTML = err ? esc(t) : `<span class="spin"></span>${esc(t)}`;
  };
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
    asking = false; $("ask-btn").disabled = false;
  }
}

function resultHtml(d) {
  const numeric = d.columns.map((_, j) => d.rows.length > 0 && d.rows.every((r) => r[j] == null || typeof r[j] === "number"));
  const long = d.columns.map((c, j) => /description|address/i.test(c) || d.rows.some((r) => typeof r[j] === "string" && r[j].length > 60));
  const plainInt = (c) => /year|district|month|zip/i.test(c);
  const cell = (v, j) => {
    if (numeric[j] && typeof v === "number") {
      const s = Number.isInteger(v) && plainInt(d.columns[j]) ? String(v) : v.toLocaleString("en-US", {maximumFractionDigits: 2});
      return `<td class="num">${s}</td>`;
    }
    return `<td${long[j] ? ' class="long"' : ""}>${esc(v ?? "")}</td>`;
  };
  const table = d.rows.length
    ? `<div class="tbl-wrap"><table class="res"><thead><tr>${d.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>
       <tbody>${d.rows.slice(0, 200).map((r) => `<tr>${r.map(cell).join("")}</tr>`).join("")}</tbody></table></div>`
    : `<div class="meta">The query returned no rows.</div>`;
  return `<div class="ans-title">${esc(d.title)}</div>
    <div class="ans-summary"></div>
    ${table}
    <div class="meta">${fmt(d.rows.length)} row${d.rows.length === 1 ? "" : "s"} · DuckDB ${d.ms.toFixed(0)} ms</div>
    <details class="sql"><summary>SQL written by the model</summary><pre>${esc(d.sql)}</pre></details>`;
}
