// Tab strip. Each tab owns a pane in the left panel; a tab may also take the
// wide view over the map (Playbooks, plan details) via wide(true).
import {$} from "./util.js";

const hooks = {};
let current = "research";

export function onTab(name, h) { hooks[name] = h; }
export function currentTab() { return current; }

export function wide(on) {
  $("wide").hidden = !on;
  document.body.classList.toggle("wide-on", on);
  if (!on) { $("wide-drawer").hidden = true; }
}

export function activate(name) {
  if (name === current) return;
  hooks[current]?.hide?.();
  current = name;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  document.querySelectorAll(".tabpane").forEach((p) => (p.hidden = p.id !== "tab-" + name));
  wide(false);
  hooks[name]?.show?.();
}

export function setupTabs() {
  $("tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-tab]");
    if (b) activate(b.dataset.tab);
  });
}
