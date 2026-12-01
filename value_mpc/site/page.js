// Charts and the interactive route map of the one-page site. `D` is runs/page_data.json.
"use strict";
const $ = (selector) => document.querySelector(selector);
const NS = "http://www.w3.org/2000/svg";
function S(tag, attributes, parent, text) {             // create an SVG element
  const node = document.createElementNS(NS, tag);
  for (const key in attributes) node.setAttribute(key, attributes[key]);
  if (text != null) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}
const fmt = (x, d = 2) => (x == null || !isFinite(x) ? "–" : x.toFixed(d).replace("-", "−"));
const sgn = (x, d = 2) => (x == null || !isFinite(x) ? "–" : (x > 0 && +x.toFixed(d) !== 0 ? "+" : "") + fmt(x, d));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#333";

const METHOD = {
  myopic: { label: "Myopic rule: best speed towards the port, one edge at a time", short: "Myopic rule", color: "--myopic" },
  replan_when_blocked: { label: "Departure plan, re-planned when blocked (operators' baseline)", short: "Departure plan", color: "--plan" },
  trend: { label: "MPC on the extrapolated trend of the last hours", short: "Trend MPC", color: "--trend" },
  mpc_persistence: { label: "MPC, weather assumed to persist", short: "MPC (persistence)", color: "--mpc" },
  learned_value_no_history: { label: "MPC + learned cost-to-go, without the history features", short: "Learned, no history", color: "--trend" },
  learned_value: { label: "MPC + learned cost-to-go", short: "Learned-value MPC", color: "--learned" },
  oracle: { label: "Oracle (knows the future weather)", short: "Oracle", color: "--oracle" },
};
const methodKey = (name) => (name.startsWith("trend_mpc") ? "trend" : name);
const ORDER = ["myopic", "replan_when_blocked", "trend", "mpc_persistence", "learned_value_no_history", "learned_value"];
const byMethod = (rows) => Object.fromEntries(rows.map((r) => [methodKey(r.method), r]));
D.T = byMethod(D.test); D.Y = byMethod(D.year); D.X = Object.fromEntries(D.differences.map((r) => [methodKey(r.other), r]));

// Numbers in the text: <span data-n="T.learned_value.above_oracle_pct|2"> = path into D | decimals | "+" for a sign
function fillNumbers() {
  document.querySelectorAll("[data-n]").forEach((span) => {
    const [path, decimals, option] = span.getAttribute("data-n").split("|");
    let value = D;
    for (const key of path.split(".")) value = value == null ? null : value[key];
    if (typeof value !== "number") { span.textContent = "?"; span.className = "missing"; console.error("missing number: " + path); return; }
    span.textContent = option === "+" ? sgn(value, +decimals) : fmt(value, +decimals);
  });
}

// ---------------------------------------------------------------- results: chart and table
function resultsChart(target, table, methods, n) {
  const rows = methods.filter((m) => table[m]), W = 680, rowH = 30, left = 250, right = 70, top = 8, H = top + rows.length * rowH + 34;
  const max = Math.max(...rows.map((m) => table[m].above_oracle_pct_hi)) * 1.05, X = (v) => left + (W - left - right) * v / max;
  const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img" }, $(target));
  for (let v = 0; v <= max; v += max > 8 ? 2 : 1) {
    S("line", { x1: X(v), x2: X(v), y1: top, y2: H - 30, stroke: v === 0 ? css("--oracle") : "#e6e9ee", "stroke-width": v === 0 ? 2 : 1 }, svg);
    S("text", { x: X(v), y: H - 16, "text-anchor": "middle", fill: "#5d6b7a" }, svg, String(v));
  }
  S("text", { x: X(0) + 5, y: H - 34, fill: css("--oracle") }, svg, "oracle");
  S("text", { x: (left + W - right) / 2, y: H - 2, "text-anchor": "middle", fill: "#5d6b7a" }, svg, "sailing time above the oracle (%), lower is better");
  rows.forEach((m, i) => {
    const r = table[m], y = top + rowH * (i + 0.5), color = css(METHOD[m].color);
    S("text", { x: left - 10, y: y + 4, "text-anchor": "end" }, svg, METHOD[m].short + (m === "trend" ? "" : ""));
    S("line", { x1: X(r.above_oracle_pct_lo), x2: X(r.above_oracle_pct_hi), y1: y, y2: y, stroke: color, "stroke-width": 5, "stroke-linecap": "round", opacity: 0.4 }, svg);
    S("circle", { cx: X(r.above_oracle_pct), cy: y, r: 6, fill: color }, svg);
    S("text", { x: X(r.above_oracle_pct_hi) + 8, y: y + 4, fill: color, "font-weight": 600 }, svg, fmt(r.above_oracle_pct, 1) + " %");
  });
}
function resultsTable(target, table, methods) {
  let html = `<thead><tr><th>Controller</th><th>Reaches the port</th><th>Above the oracle <span class="ci">[95 % interval]</span></th><th>Saving against the departure plan</th><th>Ahead of MPC, % of oracle time <span class="ci">[95 % interval]</span></th></tr></thead><tbody>`;
  methods.filter((m) => table[m]).forEach((m) => {
    const r = table[m];
    html += `<tr><td><span class="dot" style="background:var(${METHOD[m].color})"></span>${METHOD[m].label}</td><td>${fmt(100 * r.reached, 1)} %</td>`
      + `<td>${fmt(r.above_oracle_pct, 2)} % <span class="ci">[${fmt(r.above_oracle_pct_lo, 2)}, ${fmt(r.above_oracle_pct_hi, 2)}]</span></td>`
      + `<td>${m === "replan_when_blocked" ? "0" : sgn(r.saving_pct, 2) + " %"}</td>`
      + `<td>${m === "mpc_persistence" ? "0" : sgn(r.ahead_of_mpc_pp, 2) + ` <span class="ci">[${fmt(r.ahead_of_mpc_pp_lo, 2)}, ${fmt(r.ahead_of_mpc_pp_hi, 2)}]</span>`}</td></tr>`;
  });
  $(target).innerHTML = html + "</tbody>";
}

// ---------------------------------------------------------------- interactive figure: routes for every lam
const state = { voyage: 0, lam: 0 };
const G = D.graph, meanLat = G.lat.reduce((a, b) => a + b, 0) / G.lat.length, kx = Math.cos(meanLat * Math.PI / 180);
const lonMin = Math.min(...G.lon), lonMax = Math.max(...G.lon), latMin = Math.min(...G.lat), latMax = Math.max(...G.lat);
const MAP = { w: 720, pad: 14 };
MAP.scale = (MAP.w - 2 * MAP.pad) / ((lonMax - lonMin) * kx);
MAP.h = Math.round((latMax - latMin) * MAP.scale + 2 * MAP.pad);
const PX = (node) => MAP.pad + (G.lon[node] - lonMin) * kx * MAP.scale, PY = (node) => MAP.pad + (latMax - G.lat[node]) * MAP.scale;
const portName = (code) => D.ports[code].name;
const dateOf = (atd) => `${atd.slice(0, 4)}-${atd.slice(4, 6)}-${atd.slice(6, 8)}`;
const voyageName = (v) => `${dateOf(v.atd)}  ${portName(v.start)} → ${portName(v.arrival)}`;
const aboveOracle = (run, v) => (run.cost == null || v.oracle.cost == null ? null : 100 * (run.cost / v.oracle.cost - 1));

function drawSea() {
  const svg = $("#map"); svg.setAttribute("viewBox", `0 0 ${MAP.w} ${MAP.h}`);
  const cell = Math.max(3, MAP.scale / 15 * 1.02);        // the grid has 15 nodes per degree of latitude
  let d = "";
  for (let i = 0; i < G.lat.length; i++) d += `M${(PX(i) - cell * kx / 2).toFixed(1)} ${(PY(i) - cell / 2).toFixed(1)}h${(cell * kx).toFixed(1)}v${cell.toFixed(1)}h${(-cell * kx).toFixed(1)}z`;
  S("rect", { x: 0, y: 0, width: MAP.w, height: MAP.h, fill: "#ece8dc" }, svg);
  S("path", { d, fill: "#dceaf5" }, svg);
  S("g", { id: "routes" }, svg);
}
function routePath(path) { return path.map((n, i) => (i ? "L" : "M") + PX(n).toFixed(1) + " " + PY(n).toFixed(1)).join(""); }
function drawRoutes() {
  const v = D.voyages[state.voyage], g = $("#routes"); g.innerHTML = "";
  const line = (run, color, width, dash) => S("path", { d: routePath(run.path), fill: "none", stroke: css(color), "stroke-width": width, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": dash || "none" }, g);
  line(v.plan, "--plan", 2);
  line(v.oracle, "--oracle", 2, "5 4");
  line(v.learned[0], "--mpc", 2.5);
  line(v.learned[state.lam], "--learned", 3.5);
  for (const code of [v.start, v.arrival]) {
    const n = D.ports[code].node, right = PX(n) < MAP.w / 2;
    S("circle", { cx: PX(n), cy: PY(n), r: 5, fill: "#111", stroke: "#fff", "stroke-width": 1.5 }, g);
    S("text", { x: PX(n) + (right ? 9 : -9), y: PY(n) - 8, "text-anchor": right ? "start" : "end", "font-weight": 650, stroke: "#fff", "stroke-width": 3, "paint-order": "stroke" }, g, portName(code) + (code === v.start ? " (start)" : ""));
  }
}
function drawReadout() {
  const v = D.voyages[state.voyage], lam = D.lams[state.lam], unit = D.cost_unit;
  const rows = [["--plan", "Departure plan", v.plan], ["--mpc", "MPC (persistence), λ = 0", v.learned[0]],
                ["--learned", `Learned-value MPC, λ = ${lam}`, v.learned[state.lam]], ["--oracle", "Oracle", v.oracle]];
  let html = `<thead><tr><th>This voyage</th><th>Sailing time (${unit})</th><th>Above the oracle</th><th>Legs</th></tr></thead><tbody>`;
  rows.forEach(([color, label, run]) => { html += `<tr><td><span class="dot" style="background:var(${color})"></span>${label}</td><td>${run.cost == null ? "did not arrive" : fmt(run.cost, 2)}</td><td>${run.cost == null ? "–" : sgn(aboveOracle(run, v), 2) + " %"}</td><td>${run.path.length - 1}</td></tr>`; });
  $("#readout").innerHTML = html + "</tbody>";
  const mpc = v.learned[0].cost, now = v.learned[state.lam].cost;
  $("#verdict").innerHTML = now == null || mpc == null ? "On this voyage a controller did not reach the port." : Math.abs(now - mpc) < 1e-9 ? "With this λ the learned controller sails MPC's route on this voyage."
    : `With this λ the learned controller is <b>${fmt(Math.abs(now - mpc), 2)} ${unit} ${now < mpc ? "faster" : "slower"}</b> than MPC on this voyage.`;
}
function lineChart(target, points, options) {
  // points: [{x, y, lo, hi}] over the values of lam; draws a line with dots (and a band if lo/hi are given)
  const box = $(target); box.innerHTML = "";
  const W = 340, H = 190, ml = 46, mr = 12, mt = 10, mb = 38, ys = points.flatMap((p) => [p.y, p.lo, p.hi, ...(options.lines || []).map((l) => l.y)]).filter((y) => y != null);
  let lo = Math.min(...ys), hi = Math.max(...ys); const pad = 0.08 * (hi - lo || 1); lo -= pad; hi += pad;
  const X = (x) => ml + (W - ml - mr) * x / D.lams[D.lams.length - 1], Y = (y) => mt + (H - mt - mb) * (hi - y) / (hi - lo);
  const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" }, box);
  for (let k = 0; k <= 4; k++) { const y = lo + (hi - lo) * k / 4; S("line", { x1: ml, x2: W - mr, y1: Y(y), y2: Y(y), stroke: "#e6e9ee" }, svg); S("text", { x: ml - 6, y: Y(y) + 4, "text-anchor": "end", fill: "#5d6b7a" }, svg, fmt(y, options.decimals)); }
  D.lams.forEach((l) => S("text", { x: X(l), y: H - mb + 15, "text-anchor": "middle", fill: "#5d6b7a" }, svg, String(l)));
  S("text", { x: (ml + W - mr) / 2, y: H - 4, "text-anchor": "middle", fill: "#5d6b7a" }, svg, "λ (weight of the learned correction)");
  (options.lines || []).forEach((l) => { S("line", { x1: ml, x2: W - mr, y1: Y(l.y), y2: Y(l.y), stroke: css(l.color), "stroke-width": 1.5, "stroke-dasharray": l.dash || "none" }, svg); S("text", { x: W - mr - 2, y: Y(l.y) - 4, "text-anchor": "end", fill: css(l.color) }, svg, l.label); });
  const ok = points.filter((p) => p.y != null);
  if (ok.some((p) => p.lo != null)) S("path", { d: ok.map((p, i) => (i ? "L" : "M") + X(p.x) + " " + Y(p.hi)).join("") + ok.slice().reverse().map((p) => "L" + X(p.x) + " " + Y(p.lo)).join("") + "z", fill: css("--learned"), opacity: 0.13 }, svg);
  S("path", { d: ok.map((p, i) => (i ? "L" : "M") + X(p.x) + " " + Y(p.y)).join(""), fill: "none", stroke: css("--learned"), "stroke-width": 2 }, svg);
  ok.forEach((p) => S("circle", { cx: X(p.x), cy: Y(p.y), r: p.x === D.lams[state.lam] ? 6.5 : 3.5, fill: p.x === 0 ? css("--mpc") : css("--learned"), stroke: "#fff", "stroke-width": 1.5 }, svg));
  if (options.mark != null) S("text", { x: X(options.mark), y: mt + 10, "text-anchor": "middle", fill: css("--learned") }, svg, "▼ chosen");
}
function drawCharts() {
  const v = D.voyages[state.voyage];
  lineChart("#chart-voyage", v.learned.map((run, k) => ({ x: D.lams[k], y: run.cost })), { decimals: 1,
    lines: [{ y: v.oracle.cost, color: "--oracle", label: "oracle", dash: "5 4" }].filter((l) => l.y != null) });
  lineChart("#chart-sweep", D.sweep.map((r) => ({ x: r.lam, y: r.above_oracle_pct, lo: r.above_oracle_pct_lo, hi: r.above_oracle_pct_hi })), { decimals: 1, mark: D.selected.lam });
}
function render() {
  $("#voyage").value = String(state.voyage); $("#lam").value = String(state.lam); $("#lam-value").textContent = String(D.lams[state.lam]);
  drawRoutes(); drawReadout(); drawCharts();
}
function setVoyage(i) { state.voyage = (i + D.voyages.length) % D.voyages.length; render(); }
function setLam(k) { state.lam = Math.max(0, Math.min(D.lams.length - 1, k)); render(); }
function extremeVoyage(sign) {       // voyage on which the current lam gains (+1) or loses (-1) most against MPC
  let best = state.voyage, bestGain = -Infinity;
  D.voyages.forEach((v, i) => { const a = v.learned[0].cost, b = v.learned[state.lam].cost; if (a != null && b != null && sign * (a - b) > bestGain) { bestGain = sign * (a - b); best = i; } });
  setVoyage(best);
}
function start() {
  fillNumbers();
  const testMethods = ORDER.filter((m) => D.T[m]);
  resultsChart("#chart-results", D.T, testMethods); resultsTable("#table-results", D.T, testMethods);
  resultsChart("#chart-year", D.Y, ["myopic", "replan_when_blocked", "trend", "mpc_persistence"]);
  const select = $("#voyage");
  D.voyages.forEach((v, i) => { const option = document.createElement("option"); option.value = String(i); option.textContent = voyageName(v); select.appendChild(option); });
  select.addEventListener("change", () => setVoyage(+select.value));
  $("#lam").max = String(D.lams.length - 1);
  $("#lam").addEventListener("input", () => setLam(+$("#lam").value));
  $("#previous").addEventListener("click", () => setVoyage(state.voyage - 1));
  $("#next").addEventListener("click", () => setVoyage(state.voyage + 1));
  $("#gain").addEventListener("click", () => extremeVoyage(+1));
  $("#loss").addEventListener("click", () => extremeVoyage(-1));
  drawSea();
  state.lam = Math.max(0, D.lams.indexOf(D.selected.lam));
  extremeVoyage(+1);
  document.body.setAttribute("data-ready", "1");
}
window.setVoyage = setVoyage; window.setLam = setLam;
try { start(); } catch (error) { document.body.setAttribute("data-error", String(error && error.stack || error)); throw error; }
