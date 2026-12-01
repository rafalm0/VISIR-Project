"use strict";
// ---------------------------------------------------------------------------------------------
// Data and small helpers
// ---------------------------------------------------------------------------------------------
const D = JSON.parse(document.getElementById("data").textContent);
let VESSEL = "ferry";
const $ = (sel, root) => (root || document).querySelector(sel);
const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
const el = (tag, attrs, html) => { const e = document.createElement(tag); for (const k in (attrs || {})) e.setAttribute(k, attrs[k]); if (html != null) e.innerHTML = html; return e; };
const fmt = (x, d) => {            // number with d decimals, thousands separators, a real minus sign, and no "-0"
  if (x == null || !isFinite(x)) return "–";
  const s = Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  return /^-0(\.0*)?$/.test(s) ? s.slice(1) : s.replace(/^-/, "−");
};
const sgn = (x, d) => {            // like fmt, with an explicit sign (none when the value rounds to zero)
  if (x == null || !isFinite(x)) return "–";
  const s = fmt(Math.abs(x), d);
  return (/^0(\.0*)?$/.test(s) ? "" : x > 0 ? "+" : "−") + s;
};
const PORT = { ITPTO: "Porto Torres", FRTLN: "Toulon", GRMON: "Monemvasia", TRMRM: "Marmaris" };
const METHOD = {
  dist: { label: "Least distance", short: "Least distance", color: "#8c8c8c", kind: "open loop" },
  initial_condition: { label: "Departure-time plan, never re-planned", short: "Plan, never re-planned", color: "#b9770e", kind: "open loop" },
  replan_when_blocked: { label: "Departure-time plan, re-planned when blocked", short: "Plan, re-planned when blocked", color: "#e08a1e", kind: "event-triggered" },
  mpc_persistence: { label: "MPC with persistence forecast", short: "MPC", color: "#1b8a6b", kind: "closed loop" },
  mpc_forecast: { label: "MPC on the forecast", short: "MPC on the forecast", color: "#2b6cb0", kind: "closed loop" },
  blend: { label: "Blend (trust tuned on validation)", short: "Blend", color: "#8a8f1c", kind: "closed loop, one tuned number" },
  bc_dagger: { label: "Imitation network (BC + DAgger)", short: "Imitation", color: "#8a6bb1", kind: "closed loop, learned" },
  ppo: { label: "PPO network", short: "PPO", color: "#c2185b", kind: "closed loop, learned" },
  oracle: { label: "Oracle (perfect information)", short: "Oracle", color: "#1f4e9c", kind: "upper bound" },
};
const ORDER = ["dist", "initial_condition", "replan_when_blocked", "mpc_persistence", "blend", "ppo", "bc_dagger", "oracle"];
const vd = () => D.vessels[VESSEL];
const color = (m) => (m === vd().baseline ? "#e08a1e" : METHOD[m].color);
const unit = () => vd().unit;
const costName = () => (vd().objective === "co2" ? "CO<sub>2</sub>" : "sailing time");
const costDec = () => (vd().objective === "co2" ? 2 : 1);
const dateOf = (atd) => new Date(Date.UTC(+atd.slice(0, 4), +atd.slice(4, 6) - 1, +atd.slice(6, 8), +atd.slice(9, 11), +atd.slice(11, 13)));
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const niceDate = (d) => d.getUTCDate() + " " + MONTHS[d.getUTCMonth()] + " " + d.getUTCFullYear();
const niceTime = (d) => String(d.getUTCHours()).padStart(2, "0") + ":" + String(d.getUTCMinutes()).padStart(2, "0");

// Numbers in the text: <span data-n="ferry.T.ppo.gap_closed_vs_mpc|3"> ... path into the data | decimals | options
function fillNumbers() {
  $$("[data-n]").forEach((span) => {
    const [path, dec, opt] = span.getAttribute("data-n").split("|");
    const keys = path.split(".");
    let v = keys[0] === "model" ? D.model : D.vessels[keys[0]];
    for (const k of keys.slice(1)) v = (v == null) ? undefined : v[k];
    if (v == null || typeof v !== "number") { span.textContent = "?"; span.className = "num-missing"; console.error("missing number: " + path); return; }
    if (opt === "x100") v = 100 * v;
    span.textContent = (v < 0 && +Math.abs(v).toFixed(+dec) > 0 ? "−" : "") + fmt(Math.abs(v), +dec);     // no "−0.00"
  });
}

// Tooltip
const TIP = $("#tip");
function showTip(evt, html) { TIP.innerHTML = html; TIP.style.display = "block"; const w = TIP.offsetWidth, h = TIP.offsetHeight; let x = evt.clientX + 14, y = evt.clientY + 14; if (x + w > innerWidth - 8) x = evt.clientX - w - 14; if (y + h > innerHeight - 8) y = evt.clientY - h - 14; TIP.style.left = Math.max(4, x) + "px"; TIP.style.top = Math.max(4, y) + "px"; }
function hideTip() { TIP.style.display = "none"; }
function tipOn(node, htmlFn) { node.addEventListener("mousemove", (e) => showTip(e, htmlFn())); node.addEventListener("mouseleave", hideTip); }

// ---------------------------------------------------------------------------------------------
// 1 Results
// ---------------------------------------------------------------------------------------------
let SORT = { col: null, dir: 1 };
function directionKey() { return $("#res-direction").value; }
function summaryRows() { return vd().test_summary.filter((r) => r.direction === directionKey()); }

function renderDirectionSelect() {
  const sel = $("#res-direction"); sel.innerHTML = "";
  sel.appendChild(el("option", { value: "both" }, "both directions"));
  vd().directions.forEach(([a, b]) => sel.appendChild(el("option", { value: a + "->" + b }, PORT[a] + " → " + PORT[b])));
}

function renderKpis() {
  const v = vd(), T = v.T, S = v.S, base = v.baseline, dec = costDec();
  const learned = ["bc_dagger", "ppo"].sort((a, b) => S[b].mean_saving_pct - S[a].mean_saving_pct)[0];
  const cards = [
    { c: color(base), v: fmt(T[base].mean_cost, dec) + " " + unit(), l: "Baseline to beat: " + METHOD[base].short.toLowerCase(), s: "mean " + (v.objective === "co2" ? "CO<sub>2</sub>" : "time") + " per voyage, " + T[base].n + " test voyages" },
    { c: color("mpc_persistence"), v: sgn(S.mpc_persistence.mean_saving_pct, 2) + " %", l: "MPC: saving vs baseline", s: "95 % interval " + fmt(S.mpc_persistence.ci_lo, 2) + " to " + fmt(S.mpc_persistence.ci_hi, 2) },
    { c: color(learned), v: sgn(S[learned].mean_saving_pct, 2) + " %", l: "Best learned policy (" + METHOD[learned].short + "): saving vs baseline", s: "gap closed vs MPC " + sgn(T[learned].gap_closed_vs_mpc, 3) + " [" + fmt(T[learned].gap_closed_vs_mpc_ci_low, 3) + ", " + fmt(T[learned].gap_closed_vs_mpc_ci_high, 3) + "]" },
    { c: color("oracle"), v: sgn(S.oracle.mean_saving_pct, 2) + " %", l: "Oracle: the most that could be saved", s: "MPC is " + fmt(T.mpc_persistence.excess_vs_oracle_pct, 2) + " % above the oracle" },
  ];
  $("#kpis").innerHTML = cards.map((k) => `<div class="kpi" style="border-top-color:${k.c}"><div class="v">${k.v}</div><div class="l">${k.l}</div><div class="s">${k.s}</div></div>`).join("");
}

function renderResults() {
  const v = vd(), base = v.baseline, dec = costDec(), both = directionKey() === "both";
  const rows = summaryRows().map((r) => {
    const s = both ? v.S[r.method] : null, rare = r.reached_port < 0.9;
    return {
      method: r.method, reached: 100 * r.reached_port, rare,
      cost: rare ? null : r.mean_cost, above: rare ? null : r.excess_vs_oracle_pct,
      saving: rare ? null : (r.method === base ? 0 : (s ? s.mean_saving_pct : r.saving_vs_baseline_pct)),
      saving_ci: (!rare && s && r.method !== base) ? [s.ci_lo, s.ci_hi] : null,
      gap_b: r.gap_closed_vs_baseline, gap_b_ci: r.gap_closed_vs_baseline_ci_low != null ? [r.gap_closed_vs_baseline_ci_low, r.gap_closed_vs_baseline_ci_high] : null,
      gap_m: r.gap_closed_vs_mpc, gap_m_ci: r.gap_closed_vs_mpc_ci_low != null ? [r.gap_closed_vs_mpc_ci_low, r.gap_closed_vs_mpc_ci_high] : null,
      better: r.better_than_mpc_pct, worse: r.worse_than_mpc_pct,
    };
  });
  rows.sort((a, b) => ORDER.indexOf(a.method) - ORDER.indexOf(b.method));
  if (SORT.col) rows.sort((a, b) => { const x = a[SORT.col], y = b[SORT.col]; if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1; return SORT.dir * (x - y); });
  const cols = [
    ["reached", "Reaches the port"], ["cost", "Mean " + (v.objective === "co2" ? "CO<sub>2</sub>" : "time") + " (" + unit() + ")"], ["above", "Above the oracle"],
    ["saving", "Saving vs baseline<br><span class='ci'>mean [95 % interval]</span>"], ["gap_b", "Gap closed vs baseline<br><span class='ci'>0 = baseline, 1 = oracle</span>"],
    ["gap_m", "Gap closed vs MPC<br><span class='ci'>0 = MPC, 1 = oracle</span>"], ["better", "Voyages better / worse than MPC"],
  ];
  const learned = (m) => m === "ppo" || m === "bc_dagger";
  const arrow = (c) => (SORT.col === c ? `<span class="arr">${SORT.dir > 0 ? "▲" : "▼"}</span>` : "");
  const ci = (c, d) => (c ? ` <span class="ci">[${fmt(c[0], d)}, ${fmt(c[1], d)}]</span>` : "");
  const bestLearned = ["bc_dagger", "ppo", "mpc_persistence"].map((m) => rows.find((r) => r.method === m)).filter(Boolean).sort((a, b) => b.gap_b - a.gap_b)[0];
  let html = `<thead><tr><th class="l">Method</th><th class="l">Kind</th>` + cols.map(([c, t]) => `<th class="sortable" data-col="${c}">${t} ${arrow(c)}</th>`).join("") + `</tr></thead><tbody>`;
  rows.forEach((r) => {
    const cls = r.method === base ? "base" : r.method === "oracle" ? "bound" : (bestLearned && r.method === bestLearned.method ? "best" : "");
    const isBaseOrOracle = r.method === base || r.method === "oracle";
    html += `<tr class="${cls}"><td><span class="dot" style="background:${color(r.method)}"></span>${METHOD[r.method].label}${r.method === base ? " <span class='tag bg'>baseline</span>" : ""}</td>`
      + `<td class="l small muted">${METHOD[r.method].kind}</td>`
      + `<td>${fmt(r.reached, 0)} %</td><td>${r.cost == null ? "–" : fmt(r.cost, dec)}</td><td>${r.above == null ? "–" : sgn(r.above, 2) + " %"}</td>`
      + `<td>${r.saving == null ? "–" : (r.method === base ? "0" : sgn(r.saving, 2) + " %" + ci(r.saving_ci, 2))}</td>`
      + `<td>${r.rare ? "–" : (r.method === base ? "0" : r.method === "oracle" ? "1" : fmt(r.gap_b, 2) + ci(r.gap_b_ci, 2))}</td>`
      + `<td>${r.rare ? "–" : (r.method === "mpc_persistence" ? "0" : r.method === "oracle" ? "1" : fmt(r.gap_m, learned(r.method) ? 3 : 2) + ci(r.gap_m_ci, learned(r.method) ? 3 : 2))}</td>`
      + `<td>${(r.rare || r.method === "mpc_persistence") ? "–" : fmt(r.better, 0) + " % / " + fmt(r.worse, 0) + " %"}</td></tr>`;
  });
  $("#res-table").innerHTML = html + "</tbody>";
  $$("#res-table th.sortable").forEach((th) => th.addEventListener("click", () => { const c = th.getAttribute("data-col"); if (SORT.col === c) { SORT.dir = -SORT.dir; } else { SORT = { col: c, dir: -1 }; } renderResults(); }));
  const n = summaryRows()[0].n, [a, b] = v.directions[0];
  $("#res-title").innerHTML = "Held-out test weeks: " + n + " voyages" + (both ? "" : " (" + directionKey().split("->").map((p) => PORT[p]).join(" → ") + ")");
  $("#res-sub").innerHTML = (VESSEL === "ferry" ? "Ferry, " : "Sailboat, ") + PORT[a] + " ⇄ " + PORT[b] + ", objective: least " + costName() + ". " + v.split.departures.test + " departure days in " + v.split.weeks.test + " ISO weeks that no method was trained or tuned on.";
  const rare = rows.filter((r) => r.rare).map((r) => METHOD[r.method].short.toLowerCase() + " (" + fmt(r.reached, 0) + " %)");
  $("#res-foot").innerHTML = (rare.length ? "No cost figures for methods that seldom arrive: " + rare.join(", ") + ". " : "") + (both ? "" : "Per-direction rows have no intervals. ") + "The learned policies' gap closed vs MPC is shown with three decimals because it is close to zero.";
}

function renderYear() {
  const v = vd(), base = v.baseline, dec = costDec();
  let html = `<thead><tr><th class="l">Method</th><th>Reaches the port</th><th>Mean ${v.objective === "co2" ? "CO<sub>2</sub>" : "time"} (${unit()})</th><th>Above the oracle</th><th>Saving vs baseline <span class="ci">[95 % interval]</span></th><th>Total saved vs baseline (${unit()})</th><th>Voyages better / worse than baseline</th></tr></thead><tbody>`;
  ORDER.filter((m) => v.Y[m]).forEach((m) => {
    const r = v.Y[m], rare = r.reached < 0.9 * v.Y.oracle.reached, has = r.saving_pct != null && m !== base;
    html += `<tr class="${m === base ? "base" : m === "oracle" ? "bound" : ""}"><td><span class="dot" style="background:${color(m)}"></span>${METHOD[m].label}${m === base ? " <span class='tag bg'>baseline</span>" : ""}</td>`
      + `<td>${fmt(r.reached, 0)} / ${fmt(r.n_voyages, 0)}</td><td>${rare ? "–" : fmt(r.mean_cost, dec)}</td><td>${rare ? "–" : sgn(r.above_oracle_pct, 2) + " %"}</td>`
      + `<td>${m === base ? "0" : has ? sgn(r.saving_pct, 2) + " % <span class='ci'>[" + fmt(r.saving_lo, 2) + ", " + fmt(r.saving_hi, 2) + "]</span>" : "–"}</td>`
      + `<td>${m === base ? "0" : has ? sgn(r.saving_total, 0) : "–"}</td><td>${has ? fmt(r.pct_better, 0) + " % / " + fmt(r.pct_worse, 0) + " %" : "–"}</td></tr>`;
  });
  $("#year-table").innerHTML = html + "</tbody>";
}

// ---------------------------------------------------------------------------------------------
// 2 Theory: feature table and glossary
// ---------------------------------------------------------------------------------------------
const FEATURE_TEXT = {
  cost_now: "Cost of sailing this edge in the current weather (CO<sub>2</sub> or time), divided by the reference cost.",
  time_now: "Time to sail this edge in the current weather, divided by the reference time.",
  ctg_cost: "<b>Cost-to-go under persistence</b> from the edge's end node to the port: least cost if the current weather stayed as it is.",
  ctg_time: "The same for time.",
  est_total_cost: "cost_now + ctg_cost: MPC's estimate of the remaining cost if this edge is taken.",
  est_excess_cost: "est_total_cost minus the smallest est_total_cost among the candidates (0 for MPC's favourite). This is Δ(e) in the network.",
  dist_to_go: "Shortest distance on the graph from the edge's end node to the port (does not depend on the weather).",
  edge_length: "Length of the edge.",
  head_reachable: "1 if the port can be reached from the edge's end node in the current weather, else 0 (matters for the sailboat).",
  elapsed_time: "Time since departure. Same value for every candidate.",
  column: "Index of the current weather time step, as a fraction of the last one.",
  legs: "Number of edges sailed so far, as a fraction of the limit.",
  cost_so_far: "Cost accumulated so far.",
  plan_excess_cost: "Like est_excess_cost, but with the weather of the <b>ship's plan</b> for the edge and for everything beyond it: 0 for the edge the baseline's plan would take from here. The plan is made in port on the departure weather and made again, on the weather the ship knows, only when its next leg cannot be sailed (never for the ferry).",
  forecast_excess_cost: "Only with a forecast (Section 5): 0 for the first edge of the route planned from here on the <b>forecast</b>, est_excess_cost + 0.02 for every other edge. Without a forecast the column is 0.",
};
function renderFeatures() {
  let html = `<thead><tr><th class="l" style="width:36px">#</th><th class="l" style="width:170px">Feature</th><th class="l">Meaning</th></tr></thead><tbody>`;
  D.model.feature_names.forEach((f, i) => { html += `<tr><td>${i + 1}</td><td class="l"><code>${f}</code></td><td class="l">${FEATURE_TEXT[f] || ""}</td></tr>`; });
  $("#feat-table").innerHTML = html + "</tbody>";
}
const GLOSSARY = [
  ["Visibility", "used", "How far the ship sees the current weather, as a fraction of the largest distance across the graph (Section 4). 1 = everywhere, 0 = only the edges leaving its position."],
  ["Belief (believed weather map)", "used", "What the ship takes the weather to be: current values inside its visibility range, the last values it knew outside. All estimates of a limited-visibility controller are computed on this map."],
  ["Policy search", "used", "Optimising the parameters of a policy directly on its measured cost. Here in its simplest form: a line search over one number, the trust in the departure plan (Section 4) or in the forecast (Section 5)."],
  ["Forecast noise σ", "used", "Size of the forecast's timing error as a multiple of the lead time (Section 5): the forecast shows the weather of now + L · (1 + σ · ε) as the weather of now + L. 0 = the forecast is the true future."],
  ["Model mismatch", "used", "The difference between the model a controller plans with and the real system. A certainty-equivalent controller is optimal for its model, not for the system; Sections 4 and 5 measure what that costs."],
  ["Baseline (in policy gradients)", "used", "A state-dependent value subtracted from the return to reduce the variance of the gradient. Here the critic, which starts from MPC's cost-to-go estimate."],
  ["Optimal control problem", "bg", "Choose a control function that minimises a cost subject to dynamics and constraints. Routing: choose headings to minimise time or emissions."],
  ["Zermelo's navigation problem", "bg", "The classical minimum-time problem of steering a vessel through a moving medium. Least-time routing is its real-world version."],
  ["Pontryagin's minimum principle", "notused", "Necessary conditions for an optimal control (indirect method). Not used: local, needs smooth dynamics."],
  ["Direct collocation", "notused", "Turn the control problem into a nonlinear programme with states and controls at time nodes and the dynamics as constraints. Not used: a local method on a non-convex problem; a possible refinement of a graph route."],
  ["Shooting / multiple shooting", "notused", "Direct or indirect methods that integrate the dynamics forward from guessed controls or costates."],
  ["Dynamic programming", "used", "Solve for the optimal cost-to-go of every state using Bellman's principle of optimality. On a graph: a shortest-path algorithm."],
  ["Bellman equation", "used", "Cost-to-go of a state = best over actions of (stage cost + cost-to-go of the next state)."],
  ["Hamilton–Jacobi–Bellman equation", "bg", "The continuous-time, continuous-space form of the Bellman equation. The graph search is a discretisation of it."],
  ["Time-dependent shortest path, Dijkstra", "used", "Shortest path when edge costs depend on the time the edge is entered. Exact label-setting needs the FIFO property."],
  ["FIFO property", "used", "Entering an edge later never means leaving it earlier. Holds for the ferry data; almost always for the sailboat."],
  ["Markov decision process (MDP)", "used", "States, actions, transition law, reward. The next state depends only on the current state and action."],
  ["Partially observable MDP (POMDP)", "used", "An MDP whose state the agent does not see completely. Here the future weather is the hidden part."],
  ["Stochastic shortest path", "used", "Episodic MDP with no discounting that ends at a goal state; the return is the total cost to reach it."],
  ["Policy", "used", "Rule that maps what the agent knows to an action. Open loop: fixed in advance. Closed loop (feedback): depends on the current observation."],
  ["Value function / cost-to-go", "used", "Expected remaining cost from a state under a policy. MPC uses an approximate one computed from the current weather."],
  ["Model predictive control (MPC)", "used", "Optimise the remaining trajectory with a model, apply the first action, repeat. Also called receding-horizon control."],
  ["Certainty equivalence", "used", "Replace uncertain quantities by a single forecast and optimise as if it were exact."],
  ["Persistence forecast", "used", "The forecast that the weather stays as it is now. The simplest prediction model."],
  ["Event-triggered re-planning", "used", "Re-optimise only when an event occurs (here: the next planned leg cannot be sailed), not at every step."],
  ["Approximation in value space", "used", "Act by one-step lookahead on an approximate cost-to-go. MPC is this."],
  ["Approximation in policy space", "used", "Search directly in a parametrised family of policies. BC, DAgger and PPO are this."],
  ["Imitation learning", "used", "Learn a policy from an expert's decisions instead of from rewards."],
  ["Behaviour cloning", "used", "Supervised learning of the expert's action given the observation, on states the expert visited."],
  ["Covariate shift", "used", "The learned policy visits states that differ from the expert's training states, so its errors compound."],
  ["DAgger", "used", "Dataset aggregation: run the learner, label the states it visits with the expert's action, retrain, repeat."],
  ["Privileged expert", "used", "An expert that uses information the learner does not have (here: the future weather)."],
  ["Policy gradient", "used", "Gradient of the expected return with respect to the policy parameters, estimated from sampled episodes."],
  ["Actor–critic", "used", "A policy (actor) trained with the help of a learned value function (critic) that reduces the variance of the gradient."],
  ["Proximal policy optimisation (PPO)", "used", "Actor–critic method that limits each policy update by clipping the probability ratio."],
  ["Generalised advantage estimation", "used", "Exponentially weighted sum of temporal-difference errors; trades bias against variance with the parameter λ."],
  ["Entropy bonus", "used", "Small reward for keeping the policy random, to sustain exploration."],
  ["Action masking", "used", "Give actions that are not allowed probability zero by setting their logits to −∞."],
  ["Residual policy learning", "used", "Learn a correction on top of an existing controller instead of a policy from scratch. Here the controller is MPC."],
  ["Multilayer perceptron", "used", "Fully connected network. Here 15 → 64 → 64 → 1 with tanh, applied to each candidate edge with shared weights."],
  ["Q-learning, DQN", "notused", "Value-based deep RL. Not used; the policy was learned directly."],
  ["Model-based RL", "notused", "Learning a model of the dynamics. Not needed: VISIR's edge weights are the simulator. A learned <em>weather</em> forecast would be the model-based extension."],
  ["Gap closed", "used", "Share of the distance from a reference method to the oracle that a method recovers."],
  ["Bootstrap confidence interval", "used", "Interval obtained by recomputing a statistic on resampled data. Used for all intervals on this page."],
];
function renderGlossary() {
  const name = { used: "used", notused: "not used", bg: "background" };
  $("#gloss").innerHTML = GLOSSARY.map(([k, t, d]) => `<div class="g"><b>${k} <span class="tag ${t}">${name[t]}</span></b>${d}</div>`).join("");
}

// ---------------------------------------------------------------------------------------------
// 3 Charts: a very small SVG plotting helper
// ---------------------------------------------------------------------------------------------
const NS = "http://www.w3.org/2000/svg";
function S(tag, attrs, parent, text) { const e = document.createElementNS(NS, tag); for (const k in (attrs || {})) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e; }
function ticks(lo, hi, n) {
  const span = hi - lo || 1, step0 = span / (n || 6), mag = Math.pow(10, Math.floor(Math.log10(step0))), norm = step0 / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag, out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * span; v += step) out.push(Math.abs(v) < 1e-12 ? 0 : +v.toPrecision(12));
  return out;
}
function plot(container, o) {
  // o: {w,h,ml,mr,mt,mb,x:[lo,hi],y:[lo,hi],xlabel,ylabel,xticks,yticks,xfmt,yfmt,ycats,xgrid}
  const c = (typeof container === "string") ? $(container) : container; c.innerHTML = "";
  const w = o.w || 520, h = o.h || 330, ml = o.ml || 56, mr = o.mr || 16, mt = o.mt || 12, mb = o.mb || 46;
  const svg = S("svg", { viewBox: `0 0 ${w} ${h}`, class: "plot" }, c);
  const X = (v) => ml + (v - o.x[0]) / (o.x[1] - o.x[0]) * (w - ml - mr);
  const Y = (v) => h - mb - (v - o.y[0]) / (o.y[1] - o.y[0]) * (h - mt - mb);
  const grid = S("g", { class: "grid" }, svg), axis = S("g", { class: "axis" }, svg);
  const xt = o.xticks || ticks(o.x[0], o.x[1], 6), xf = o.xfmt || ((v) => String(v));
  xt.forEach((v) => { if (o.xgrid !== false) S("line", { x1: X(v), x2: X(v), y1: mt, y2: h - mb }, grid); S("line", { x1: X(v), x2: X(v), y1: h - mb, y2: h - mb + 5 }, axis); S("text", { x: X(v), y: h - mb + 19, "text-anchor": "middle" }, svg, xf(v)); });
  if (o.ycats) {
    o.ycats.forEach((name, i) => { S("text", { x: ml - 8, y: Y(i) + 4, "text-anchor": "end" }, svg, name); });
  } else {
    const yt = o.yticks || ticks(o.y[0], o.y[1], 6), yf = o.yfmt || ((v) => String(v));
    yt.forEach((v) => { S("line", { x1: ml, x2: w - mr, y1: Y(v), y2: Y(v) }, grid); S("line", { x1: ml - 5, x2: ml, y1: Y(v), y2: Y(v) }, axis); S("text", { x: ml - 8, y: Y(v) + 4, "text-anchor": "end" }, svg, yf(v)); });
  }
  S("line", { x1: ml, x2: w - mr, y1: h - mb, y2: h - mb }, axis); S("line", { x1: ml, x2: ml, y1: mt, y2: h - mb }, axis);
  if (o.xlabel) S("text", { x: (ml + w - mr) / 2, y: h - 8, "text-anchor": "middle", class: "lab" }, svg, o.xlabel);
  if (o.ylabel) S("text", { x: 14, y: (mt + h - mb) / 2, "text-anchor": "middle", class: "lab", transform: `rotate(-90 14 ${(mt + h - mb) / 2})` }, svg, o.ylabel);
  return { svg, X, Y, w, h, ml, mr, mt, mb };
}
const pathD = (pts) => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");
function legendHtml(items) { return `<div class="legend">` + items.map((it) => `<span><i class="${it.dash ? "dash" : ""}" style="border-color:${it.color}"></i>${it.label}</span>`).join("") + `</div>`; }
const cleanName = () => (vd().objective === "co2" ? "CO₂" : "sailing time");

function testWide() { return vd().test_voyages; }
function savingOf(row, m) { const b = row[vd().baseline], c = row[m]; return (b == null || c == null) ? null : 100 * (b - c) / b; }

function chartSavings() {
  const v = vd(), base = v.baseline, S_ = v.S;
  const methods = ORDER.filter((m) => S_[m] && m !== base && S_[m].n >= 0.9 * S_[m].n_plan_arrived).reverse();
  $("#t-savings").innerHTML = "Mean " + costName() + " saving against the baseline";
  $("#s-savings").innerHTML = "Test weeks, " + S_.oracle.n + " voyages; bars are 95 % bootstrap intervals. Baseline: " + METHOD[base].short.toLowerCase() + ".";
  const lo = Math.min(0, ...methods.map((m) => S_[m].ci_lo)), hi = Math.max(...methods.map((m) => S_[m].ci_hi)), pad = 0.08 * (hi - lo);
  const p = plot("#ch-savings", { x: [lo - pad, hi + pad], y: [-0.6, methods.length - 0.4], ycats: methods.map((m) => METHOD[m].short), ml: 92, h: 60 + 46 * methods.length, xlabel: "Saving vs baseline (%)", xfmt: (x) => fmt(x, x % 1 ? 1 : 0) });
  S("line", { x1: p.X(0), x2: p.X(0), y1: p.mt, y2: p.h - p.mb, stroke: "#e08a1e", "stroke-width": 2 }, p.svg);
  S("text", { x: p.X(0) + 5, y: p.mt + 11, fill: "#b9770e" }, p.svg, "baseline");
  methods.forEach((m, i) => {
    const r = S_[m], g = S("g", {}, p.svg);
    S("line", { x1: p.X(r.ci_lo), x2: p.X(r.ci_hi), y1: p.Y(i), y2: p.Y(i), stroke: color(m), "stroke-width": 5, "stroke-linecap": "round", opacity: 0.55 }, g);
    S("circle", { cx: p.X(r.mean_saving_pct), cy: p.Y(i), r: 7, fill: color(m) }, g);
    S("text", { x: p.X(r.mean_saving_pct), y: p.Y(i) - 12, "text-anchor": "middle", fill: color(m), "font-weight": 600 }, g, sgn(r.mean_saving_pct, 2) + " %");
    S("rect", { x: p.ml, y: p.Y(i) - 18, width: p.w - p.ml - p.mr, height: 36, fill: "transparent" }, g);
    tipOn(g, () => `<b>${METHOD[m].label}</b><br>mean saving ${sgn(r.mean_saving_pct, 2)} %<br>95 % interval ${fmt(r.ci_lo, 2)} to ${fmt(r.ci_hi, 2)}<br>median ${sgn(r.median, 2)} %, best voyage ${sgn(r.max, 1)} %<br>better on ${fmt(r.pct_better, 0)} %, worse on ${fmt(r.pct_worse, 0)} % of voyages`);
  });
}

function chartScatter() {
  const v = vd(), m = $("#scatter-method").value, rows = testWide().map((r) => ({ r, x: savingOf(r, "oracle"), y: savingOf(r, m) })).filter((d) => d.x != null && d.y != null);
  const hi = Math.max(...rows.map((d) => d.x)) * 1.06, lo = Math.min(0, ...rows.map((d) => d.y)) - 0.04 * hi;
  const p = plot("#ch-scatter", { x: [-0.03 * hi, hi], y: [lo, hi], xlabel: "Oracle saving vs baseline (%)", ylabel: METHOD[m].short + " saving vs baseline (%)", h: 360 });
  S("line", { x1: p.X(0), y1: p.Y(0), x2: p.X(hi), y2: p.Y(hi), stroke: color("oracle"), "stroke-dasharray": "5 4" }, p.svg);
  S("line", { x1: p.ml, x2: p.w - p.mr, y1: p.Y(0), y2: p.Y(0), stroke: "#e08a1e", "stroke-width": 2 }, p.svg);
  const first = v.directions[0][0];
  rows.forEach((d) => {
    const filled = d.r.start === first, c = S(filled ? "circle" : "rect", filled ? { cx: p.X(d.x), cy: p.Y(d.y), r: 4.2, fill: color(m), "fill-opacity": 0.6, stroke: color(m) } : { x: p.X(d.x) - 3.6, y: p.Y(d.y) - 3.6, width: 7.2, height: 7.2, fill: "#fff", "fill-opacity": 0.7, stroke: color(m), "stroke-width": 1.4 }, p.svg);
    tipOn(c, () => `<b>${niceDate(dateOf(d.r.atd))}</b>, ${PORT[d.r.start]} → ${PORT[d.r.arrival]}<br>baseline ${fmt(d.r[v.baseline], 2)} ${unit()}<br>${METHOD[m].short} ${fmt(d.r[m], 2)} ${unit()} (${sgn(d.y, 2)} %)<br>oracle ${fmt(d.r.oracle, 2)} ${unit()} (${sgn(d.x, 2)} %)`);
  });
  const better = rows.filter((d) => d.y > 1e-9).length, worse = rows.filter((d) => d.y < -1e-9).length;
  $("#ch-scatter").insertAdjacentHTML("beforeend", `<div class="legend"><span>● ${PORT[v.directions[0][0]]} → ${PORT[v.directions[0][1]]}</span><span>□ ${PORT[v.directions[1][0]]} → ${PORT[v.directions[1][1]]}</span><span><i class="dash" style="border-color:${color("oracle")}"></i>oracle bound</span><span><i style="border-color:#e08a1e"></i>baseline</span></div><div class="small muted">${METHOD[m].short} beats the baseline on ${better} of ${rows.length} voyages and loses on ${worse}.</div>`);
}

function chartCumulative() {
  const v = vd(), base = v.baseline, rows = v.year_voyages.filter((r) => r[base] != null).map((r) => ({ t: dateOf(r.atd).getTime(), r })).sort((a, b) => a.t - b.t);
  $("#t-cum").innerHTML = "Cumulative " + costName() + " saved against the baseline over 2022 (" + unit() + ")";
  const methods = ["oracle", "mpc_persistence"].concat(VESSEL === "ferry" ? ["dist"] : []);
  const series = {}; let lo = 0, hi = 0;
  methods.forEach((m) => { let acc = 0; series[m] = rows.map((d) => { acc += (d.r[m] == null ? 0 : d.r[base] - d.r[m]); lo = Math.min(lo, acc); hi = Math.max(hi, acc); return [d.t, acc]; }); });
  const t0 = Date.UTC(2022, 0, 1), t1 = Date.UTC(2022, 11, 31, 23), months = [0, 2, 4, 6, 8, 10].map((mo) => Date.UTC(2022, mo, 1));
  const p = plot("#ch-cum", { x: [t0, t1], y: [lo - 0.04 * (hi - lo), hi * 1.05], xticks: months, xfmt: (t) => MONTHS[new Date(t).getUTCMonth()], ylabel: "Saved vs baseline (" + unit() + ")", xlabel: "Departure date", ml: 64, xgrid: false });
  v.split.test_atds.forEach((a) => { const t = dateOf(a).getTime(); S("rect", { x: p.X(t - 432e5), y: p.mt, width: Math.max(1, p.X(t + 432e5) - p.X(t - 432e5)), height: p.h - p.mt - p.mb, fill: "#000", opacity: 0.07 }, p.svg); });
  S("line", { x1: p.ml, x2: p.w - p.mr, y1: p.Y(0), y2: p.Y(0), stroke: "#e08a1e", "stroke-width": 2 }, p.svg);
  methods.forEach((m) => { S("path", { d: pathD(series[m].map(([t, y]) => [p.X(t), p.Y(y)])), fill: "none", stroke: color(m), "stroke-width": m === "dist" ? 1.6 : 2.4 }, p.svg); });
  const hover = S("rect", { x: p.ml, y: p.mt, width: p.w - p.ml - p.mr, height: p.h - p.mt - p.mb, fill: "transparent" }, p.svg), marker = S("line", { y1: p.mt, y2: p.h - p.mb, stroke: "#16263d", "stroke-dasharray": "3 3", visibility: "hidden" }, p.svg);
  hover.addEventListener("mousemove", (e) => {
    const box = p.svg.getBoundingClientRect(), xs = (e.clientX - box.left) / box.width * p.w, t = t0 + (xs - p.ml) / (p.w - p.ml - p.mr) * (t1 - t0);
    let i = 0; while (i < rows.length - 1 && rows[i].t < t) i++;
    marker.setAttribute("x1", p.X(rows[i].t)); marker.setAttribute("x2", p.X(rows[i].t)); marker.setAttribute("visibility", "visible");
    showTip(e, `<b>up to ${niceDate(new Date(rows[i].t))}</b><br>` + methods.map((m) => `${METHOD[m].short}: ${sgn(series[m][i][1], 1)} ${unit()}`).join("<br>"));
  });
  hover.addEventListener("mouseleave", () => { hideTip(); marker.setAttribute("visibility", "hidden"); });
  $("#ch-cum").insertAdjacentHTML("beforeend", legendHtml(methods.map((m) => ({ color: color(m), label: METHOD[m].short })).concat([{ color: "#e08a1e", label: "baseline (" + METHOD[base].short.toLowerCase() + ")" }])));
}

function chartEcdf() {
  const v = vd(), base = v.baseline, sets = [];
  const add = (label, rows, m, dash) => { const xs = rows.filter((r) => r[m] != null && r.oracle != null).map((r) => 100 * (r[m] / r.oracle - 1)).sort((a, b) => a - b); if (xs.length) sets.push({ label, m, xs, dash }); };
  add(METHOD[base].short + " (year)", v.year_voyages, base, false); add("MPC (year)", v.year_voyages, "mpc_persistence", false);
  add("Imitation (test weeks)", v.test_voyages, "bc_dagger", true); add("MPC (test weeks)", v.test_voyages, "mpc_persistence", true);
  $("#s-ecdf").innerHTML = "Cumulative share of voyages by their " + costName() + " above the oracle. Curves further left are better. Solid: all voyages of the year; dashed: test weeks.";
  const q = (xs, f) => xs[Math.min(xs.length - 1, Math.floor(f * xs.length))], hi = Math.max(...sets.map((s) => q(s.xs, 0.985)));
  const p = plot("#ch-ecdf", { x: [Math.min(0, sets[0].xs[0]) - 0.01 * hi, hi], y: [0, 100], xlabel: "Above the oracle (%)", ylabel: "Voyages (cumulative %)", yticks: [0, 25, 50, 75, 100] });
  sets.forEach((s) => {
    const pts = []; s.xs.forEach((x, i) => { if (x <= hi) { pts.push([p.X(x), p.Y(100 * i / s.xs.length)]); pts.push([p.X(x), p.Y(100 * (i + 1) / s.xs.length)]); } });
    const path = S("path", { d: pathD(pts), fill: "none", stroke: color(s.m), "stroke-width": 2.2, "stroke-dasharray": s.dash ? "6 4" : "", opacity: s.dash ? 0.9 : 1 }, p.svg);
    const mean = s.xs.reduce((a, b) => a + b, 0) / s.xs.length;
    tipOn(path, () => `<b>${s.label}</b><br>${s.xs.length} voyages<br>mean ${sgn(mean, 2)} %, median ${sgn(q(s.xs, 0.5), 2)} %, 90th percentile ${sgn(q(s.xs, 0.9), 2)} %`);
  });
  $("#ch-ecdf").insertAdjacentHTML("beforeend", legendHtml(sets.map((s) => ({ color: color(s.m), label: s.label, dash: s.dash }))));
}

function chartDagger() {
  const v = vd(), bc = v.bc, ys = bc.map((r) => r.val_gap_closed_vs_mpc), lo = Math.min(0, ...ys), hi = Math.max(0.02, ...ys), pad = 0.1 * (hi - lo);
  const p = plot("#ch-dagger", { x: [-0.3, bc.length - 0.7], y: [lo - pad, hi + pad], xticks: bc.map((r) => r.round), xfmt: (r) => (r === 0 ? "0 (BC)" : String(r)), xlabel: "Round (0 = behaviour cloning, then DAgger)", ylabel: "Validation gap closed vs MPC", h: 300, ml: 68, yfmt: (y) => fmt(y, 2) });
  S("line", { x1: p.ml, x2: p.w - p.mr, y1: p.Y(0), y2: p.Y(0), stroke: color("mpc_persistence"), "stroke-width": 2 }, p.svg);
  S("text", { x: p.w - p.mr - 4, y: p.Y(0) - 6, "text-anchor": "end", fill: color("mpc_persistence") }, p.svg, "MPC");
  S("path", { d: pathD(bc.map((r) => [p.X(r.round), p.Y(r.val_gap_closed_vs_mpc)])), fill: "none", stroke: color("bc_dagger"), "stroke-width": 2.4 }, p.svg);
  const kept = v.checkpoints.bc_dagger.picked_at;
  bc.forEach((r) => { const c = S("circle", { cx: p.X(r.round), cy: p.Y(r.val_gap_closed_vs_mpc), r: r.round === kept ? 8 : 5.5, fill: color("bc_dagger"), stroke: r.round === kept ? "#16263d" : "none", "stroke-width": 2 }, p.svg);
    tipOn(c, () => `<b>Round ${r.round}${r.round === 0 ? " (behaviour cloning)" : ""}</b>${r.round === kept ? " — kept" : ""}<br>${fmt(r.n_states, 0)} labelled states<br>gap closed vs MPC ${sgn(r.val_gap_closed_vs_mpc, 3)}<br>gap closed vs baseline ${fmt(r.val_gap_closed_vs_baseline, 3)}<br>better / worse than MPC: ${fmt(r.val_better_than_mpc_pct, 0)} % / ${fmt(r.val_worse_than_mpc_pct, 0)} %<br>training accuracy ${fmt(100 * r.train_accuracy, 1)} %`); });
  $("#tb-dagger").innerHTML = `<div class="small muted">Outlined point: the round kept for testing (best on validation). Labelled states: ${bc.map((r) => fmt(r.n_states, 0)).join(" → ")}.</div>`;
}

function chartPpo() {
  const v = vd(), runs = v.ppo, all = runs.flatMap((r) => r.val.map((d) => d[1])), lo = Math.min(-0.02, ...all), hi = Math.max(0.02, ...all), pad = 0.08 * (hi - lo);
  const p = plot("#ch-ppo", { x: [-5, Math.max(...runs.map((r) => r.iterations)) + 5], y: [lo - pad, hi + pad], xlabel: "PPO iteration", ylabel: "Validation gap closed vs MPC", h: 300, ml: 68, yfmt: (y) => fmt(y, 2) });
  S("line", { x1: p.ml, x2: p.w - p.mr, y1: p.Y(0), y2: p.Y(0), stroke: color("mpc_persistence"), "stroke-width": 2 }, p.svg);
  const style = { "ppo_lr1e-3": { c: "#c2185b", d: "" }, ppo: { c: "#e58fb0", d: "" }, ppo_from_bc: { c: "#5b3a8c", d: "5 3" } };
  runs.forEach((r) => {
    S("path", { d: pathD(r.val.map(([i, g]) => [p.X(i), p.Y(g)])), fill: "none", stroke: style[r.key].c, "stroke-width": 2, "stroke-dasharray": style[r.key].d }, p.svg);
    r.val.forEach(([i, g]) => { const c = S("circle", { cx: p.X(i), cy: p.Y(g), r: 3.6, fill: style[r.key].c }, p.svg); tipOn(c, () => `<b>${r.label}</b><br>iteration ${i}: ${sgn(g, 4)}<br>best ${sgn(r.best, 4)} at iteration ${r.best_iteration}<br>β ${fmt(r.beta_first, 0)} → ${fmt(r.beta_last, 0)}`); });
  });
  $("#ch-ppo").insertAdjacentHTML("beforeend", legendHtml(runs.map((r) => ({ color: style[r.key].c, label: r.label, dash: !!style[r.key].d })).concat([{ color: color("mpc_persistence"), label: "MPC" }])));
}

function barChart(target, groups, series, ymax, ylabel, valueFmt) {
  // groups: [{label}], series: [{label,color,values:[...]}]
  const p = plot(target, { x: [0, groups.length], y: [0, ymax], xticks: [], ylabel, h: 300, mb: 40 });
  const gw = (p.w - p.ml - p.mr) / groups.length, bw = gw * 0.8 / series.length;
  groups.forEach((g, gi) => {
    S("text", { x: p.ml + gw * (gi + 0.5), y: p.h - p.mb + 20, "text-anchor": "middle", class: "lab" }, p.svg, g.label);
    series.forEach((s, si) => { const val = s.values[gi]; if (val == null) return; const x = p.ml + gw * gi + gw * 0.1 + bw * si, r = S("rect", { x, y: p.Y(val), width: bw - 3, height: Math.max(0.5, p.Y(0) - p.Y(val)), fill: s.color }, p.svg);
      S("text", { x: x + (bw - 3) / 2, y: p.Y(val) - 4, "text-anchor": "middle", "font-size": 11 }, p.svg, valueFmt(val)); tipOn(r, () => `<b>${s.label}</b>, ${g.label}: ${valueFmt(val)}${s.tips ? "<br>" + s.tips[gi] : ""}`); });
  });
  $(target).insertAdjacentHTML("beforeend", legendHtml(series.map((s) => ({ color: s.color, label: s.label }))));
}
function chartArrive() {
  const names = ["ferry", "sailboat"], ms = ["dist", "initial_condition", "replan_when_blocked", "mpc_persistence", "oracle"];
  const series = ms.map((m) => ({ label: METHOD[m].short, color: METHOD[m].color, values: names.map((n) => { const y = D.vessels[n].Y[m]; return y ? 100 * y.reached / y.n_voyages : null; }), tips: names.map((n) => { const y = D.vessels[n].Y[m]; return y ? y.reached + " of " + y.n_voyages + " voyages" : ""; }) }));
  barChart("#ch-arrive", [{ label: "Ferry" }, { label: "Sailboat" }], series, 110, "Voyages reaching the port (%)", (x) => fmt(x, 0) + " %");
}
function chartAgree() {
  const names = ["ferry", "sailboat"], ms = ["mpc_persistence", "bc_dagger", "ppo"];
  const series = ms.map((m) => ({ label: METHOD[m].short, color: METHOD[m].color, values: names.map((n) => D.vessels[n].A[m]), tips: names.map((n) => fmt(D.vessels[n].A.states, 0) + " decisions") }));
  barChart("#ch-agree", [{ label: "Ferry" }, { label: "Sailboat" }], series, 100, "Same edge as the oracle (%)", (x) => fmt(x, 1) + " %");
}
function renderScatterSelect() {
  const sel = $("#scatter-method"), keep = sel.value; sel.innerHTML = "";
  ["bc_dagger", "ppo", "mpc_persistence"].forEach((m) => sel.appendChild(el("option", { value: m }, METHOD[m].short)));
  sel.value = keep || (VESSEL === "sailboat" ? "bc_dagger" : "ppo");
}
function renderCharts() { renderScatterSelect(); chartSavings(); chartScatter(); chartCumulative(); chartEcdf(); chartDagger(); chartPpo(); }

// ---------------------------------------------------------------------------------------------
// 4 Visibility: results as a function of how far the ship sees the current weather
// ---------------------------------------------------------------------------------------------
const vis = () => vd().vis;
const visName = (v) => (v >= 1 ? "1 (everywhere)" : v <= 0 ? "0 (own position)" : String(v));
const interval = (r, col, d) => `<span class="ci">[${fmt(r[col + "_lo"], d)}, ${fmt(r[col + "_hi"], d)}]</span>`;
// Reading of a 95 % interval of a difference: clearly above zero, clearly below, or not distinguishable.
const verdict = (r, col, other) => (r[col + "_lo"] > 0 ? `<span class="tag good">ahead of ${other}</span>` : r[col + "_hi"] < 0 ? `<span class="tag bad">behind ${other}</span>` : `<span class="tag bg">level with ${other}</span>`);

// One line per method over the levels of an experiment (visibility, forecast noise), which are drawn evenly spaced.
// o: field (column holding the level), xlabel, tick(level), second(level) (optional second row under the ticks),
//    name(level) (for the tooltip), zeroLabel (optional: draws the zero line as MPC and labels it).
function levelChart(target, rows, column, methods, ylabel, o) {
  const used = rows.filter((r) => methods.includes(r.method) && r.reached >= 0.9 && r[column] != null);
  const grid = Array.from(new Set(rows.map((r) => r[o.field]))).sort((a, b) => a - b);
  const lo = Math.min(0, ...used.map((r) => r[column + "_lo"])), hi = Math.max(0.01, ...used.map((r) => r[column + "_hi"])), pad = 0.08 * (hi - lo);
  const p = plot(target, { x: [-0.5, grid.length - 0.5], y: [lo < 0 ? lo - pad : 0, hi + pad], xticks: grid.map((_, i) => i), xfmt: (i) => o.tick(grid[i]), xgrid: false,
    xlabel: o.xlabel, ylabel, h: 340, ml: 64, mb: o.second ? 66 : 50, yfmt: (y) => fmt(y, hi - lo < 4 ? 1 : 0) });
  if (o.second) grid.forEach((v, i) => S("text", { x: p.X(i), y: p.h - p.mb + 34, "text-anchor": "middle", fill: "#6b7785" }, p.svg, o.second(v)));
  if (o.zeroLabel) { S("line", { x1: p.ml, x2: p.w - p.mr, y1: p.Y(0), y2: p.Y(0), stroke: color("mpc_persistence"), "stroke-width": 2 }, p.svg); S("text", { x: p.w - p.mr - 4, y: p.Y(0) - 6, "text-anchor": "end", fill: color("mpc_persistence") }, p.svg, o.zeroLabel); }
  const drawn = methods.filter((m) => used.some((r) => r.method === m));
  drawn.forEach((m, k) => {
    const pts = used.filter((r) => r.method === m).sort((a, b) => a[o.field] - b[o.field]), dx = 0.1 * (k - (drawn.length - 1) / 2), x = (r) => p.X(grid.indexOf(r[o.field]) + dx);
    S("path", { d: pathD(pts.map((r) => [x(r), p.Y(r[column])])), fill: "none", stroke: color(m), "stroke-width": 2.2 }, p.svg);
    pts.forEach((r) => {
      const g = S("g", {}, p.svg);
      S("line", { x1: x(r), x2: x(r), y1: p.Y(r[column + "_lo"]), y2: p.Y(r[column + "_hi"]), stroke: color(m), "stroke-width": 4, "stroke-linecap": "round", opacity: 0.45 }, g);
      S("circle", { cx: x(r), cy: p.Y(r[column]), r: 5, fill: color(m) }, g);
      S("rect", { x: x(r) - 9, y: Math.min(p.Y(r[column + "_hi"]), p.Y(r[column]) - 9), width: 18, height: Math.max(18, p.Y(r[column + "_lo"]) - p.Y(r[column + "_hi"])), fill: "transparent" }, g);
      tipOn(g, () => `<b>${METHOD[m].label}</b><br>${o.name(r[o.field])}<br>${fmt(r[column], 2)} <span class="ci">[${fmt(r[column + "_lo"], 2)}, ${fmt(r[column + "_hi"], 2)}]</span><br>reaches the port on ${fmt(100 * r.reached, 1)} % of ${fmt(r.n, 0)} voyages`);
    });
  });
  $(target).insertAdjacentHTML("beforeend", legendHtml(drawn.map((m) => ({ color: color(m), label: METHOD[m].short + (m === vd().baseline ? " (baseline)" : "") }))));
}
function visChart(target, rows, column, methods, ylabel, zeroLabel) {
  const span = vis().span_nm;
  levelChart(target, rows, column, methods, ylabel, { field: "visibility", xlabel: "Visibility (second row: range in nautical miles)", tick: (v) => String(v),
    second: (v) => fmt(v * span, 0), name: (v) => `visibility ${visName(v)}: ${fmt(v * span, 0)} nm`, zeroLabel });
}

// Line search of a trust α: validation gap closed vs MPC for every candidate value, one line per level of the experiment.
// levels: [{label, search: rows with alpha, chosen: the α that was kept}]
function trustChart(target, levels, xlabel) {
  const all = levels.flatMap((l) => l.search.map((r) => r.gap_closed_vs_mpc));
  if (!levels.length) { $(target).innerHTML = `<p class="small muted">No line search was run for this vessel.</p>`; return; }
  const lo = Math.min(0, ...all), hi = Math.max(0.02, ...all), pad = 0.08 * (hi - lo), shade = levels.length > 5 ? ["#0b1a30", "#16335c", "#27548f", "#3f78bd", "#6b9fd6", "#9dc0e6", "#c9c9c9"] : ["#16263d", "#3f6ea5", "#6fa3d8", "#a9c9ea", "#c9c9c9"];
  const p = plot(target, { x: [-0.04, 1.04], y: [lo - pad, hi + pad], xticks: [0, 0.25, 0.5, 0.75, 1], xlabel, ylabel: "Validation gap closed vs MPC", h: 340, ml: 64, yfmt: (y) => fmt(y, 2) });
  S("line", { x1: p.ml, x2: p.w - p.mr, y1: p.Y(0), y2: p.Y(0), stroke: color("mpc_persistence"), "stroke-width": 2 }, p.svg);
  levels.forEach((l, k) => {
    const c = shade[Math.min(k, shade.length - 1)];
    S("path", { d: pathD(l.search.map((r) => [p.X(r.alpha), p.Y(r.gap_closed_vs_mpc)])), fill: "none", stroke: c, "stroke-width": 2.2 }, p.svg);
    l.search.forEach((r) => { const chosen = Math.abs(r.alpha - l.chosen) < 1e-6, dot = S("circle", { cx: p.X(r.alpha), cy: p.Y(r.gap_closed_vs_mpc), r: chosen ? 7.5 : 4.5, fill: c, stroke: chosen ? "#e08a1e" : "none", "stroke-width": 2.5 }, p.svg);
      tipOn(dot, () => `<b>${l.label}</b>, trust ${fmt(r.alpha, 2)}${chosen ? " — chosen" : ""}<br>gap closed vs MPC ${sgn(r.gap_closed_vs_mpc, 3)}<br>gap closed vs baseline ${sgn(r.gap_closed_vs_baseline, 3)}<br>${fmt(r.excess_vs_oracle_pct, 2)} % above the oracle`); });
  });
  $(target).insertAdjacentHTML("beforeend", legendHtml(levels.map((l, k) => ({ color: shade[Math.min(k, shade.length - 1)], label: l.label }))) + `<div class="small muted">Outlined point: the value chosen (best on the validation weeks).</div>`);
}
function chartTrust() {
  trustChart("#ch-vis-trust", vis().levels.filter((l) => l.search).map((l) => ({ label: "visibility " + String(l.visibility), search: l.search, chosen: l.plan_trust.blend })), "Trust in the plan α (0 = MPC, 1 = departure plan)");
}

function renderVisibility() {
  const v = vd(), V = vis(), base = v.baseline, dec = costDec(), u = unit(), cost = v.objective === "co2" ? "CO<sub>2</sub>" : "time";
  const above = cleanName() + " above the oracle (%)";
  visChart("#ch-vis-year", V.year, "above_oracle_pct", ["dist", base, "mpc_persistence"], above);
  visChart("#ch-vis-test", V.test, "above_oracle_pct", [base, "mpc_persistence", "blend", "ppo", "bc_dagger"], above);
  visChart("#ch-vis-ahead", V.test, "ahead_of_mpc_pp", [base, "blend", "ppo", "bc_dagger"], "Ahead of MPC (% of the oracle's cost)", "MPC at the same visibility");
  chartTrust();
  $("#s-vis-year").innerHTML = `All ${fmt(V.year[0].n, 0)} voyages of 2022 that have a route. Largest distance across the graph: ${fmt(V.span_nm, 0)} nm. Bars: 95 % bootstrap intervals.`;
  $("#s-vis-test").innerHTML = `Test weeks, ${fmt(V.test[0].n, 0)} voyages, at the visibilities where networks were trained (${V.levels.map((l) => String(l.visibility)).join(", ")}).`;

  // whole year, non-learning controllers
  const grid = Array.from(new Set(V.year.map((r) => r.visibility))).sort((a, b) => a - b), at = (rows, vv, m) => rows.find((r) => r.visibility === vv && r.method === m);
  let html = `<thead><tr><th class="l">Visibility</th><th>Range (nm)</th><th>MPC reaches the port</th><th>MPC above the oracle</th><th>Baseline above the oracle</th><th>MPC saving vs baseline <span class="ci">[95 % interval]</span></th><th>Voyages MPC better / worse than baseline</th><th class="l">MPC is</th></tr></thead><tbody>`;
  grid.forEach((vv) => {
    const m = at(V.year, vv, "mpc_persistence"), b = at(V.year, vv, base);
    html += `<tr><td class="l">${visName(vv)}</td><td>${fmt(vv * V.span_nm, 0)}</td><td>${fmt(100 * m.reached, 1)} %</td><td>${sgn(m.above_oracle_pct, 2)} %</td><td>${sgn(b.above_oracle_pct, 2)} %</td>`
      + `<td>${sgn(m.saving_pct, 2)} % ${interval(m, "saving_pct", 2)}</td><td>${fmt(b.worse_than_mpc, 0)} / ${fmt(b.better_than_mpc, 0)}</td><td class="l">${verdict(m, "saving_pct", "the baseline")}</td></tr>`;
  });
  $("#vis-year-table").innerHTML = html + "</tbody>";

  // test weeks, all methods, at the visibilities with trained networks
  html = `<thead><tr><th class="l">Visibility</th><th class="l">Method</th><th>Reaches the port</th><th>Mean ${cost} (${u})</th><th>Above the oracle</th><th>Saving vs baseline <span class="ci">[95 % interval]</span></th><th>Ahead of MPC, % of oracle cost <span class="ci">[95 % interval]</span></th><th>Ahead of the blend <span class="ci">[95 % interval]</span></th><th>Voyages better / worse than MPC</th><th class="l">Reading</th></tr></thead><tbody>`;
  V.levels.forEach((level) => {
    const methods = [base, "mpc_persistence", "blend", "ppo", "bc_dagger"].filter((m) => at(V.test, level.visibility, m));
    methods.forEach((m, i) => {
      const r = at(V.test, level.visibility, m);
      html += `<tr class="${i === 0 ? "groupstart " : ""}${m === base ? "base" : ""}">` + (i === 0 ? `<td class="l" rowspan="${methods.length}"><b>${visName(level.visibility)}</b><br><span class="ci">${fmt(level.range_nm, 0)} nm</span></td>` : "")
        + `<td class="l"><span class="dot" style="background:${color(m)}"></span>${METHOD[m].short}${m === base ? " <span class='tag bg'>baseline</span>" : ""}</td><td>${fmt(100 * r.reached, 1)} %</td><td>${fmt(r.mean_cost, dec + 1)}</td><td>${sgn(r.above_oracle_pct, 2)} %</td>`
        + `<td>${m === base ? "0" : sgn(r.saving_pct, 2) + " % " + interval(r, "saving_pct", 2)}</td><td>${m === "mpc_persistence" ? "0" : sgn(r.ahead_of_mpc_pp, 2) + " " + interval(r, "ahead_of_mpc_pp", 2)}</td>`
        + `<td>${(m === "ppo" && r.ahead_of_blend_pp != null) ? sgn(r.ahead_of_blend_pp, 2) + " " + interval(r, "ahead_of_blend_pp", 2) : "–"}</td>`
        + `<td>${m === "mpc_persistence" ? "–" : fmt(r.better_than_mpc, 0) + " / " + fmt(r.worse_than_mpc, 0)}</td><td class="l">${m === "mpc_persistence" ? verdict(r, "saving_pct", "the baseline") : verdict(r, "ahead_of_mpc_pp", "MPC")}</td></tr>`;
    });
  });
  $("#vis-test-table").innerHTML = html + "</tbody>";

  // agreement with the oracle's edge on the validation weeks
  const pct = (x) => (x == null ? "–" : fmt(x, 1) + " %"), trust = (x) => (x == null ? "–" : fmt(x, 2));
  html = `<thead><tr><th class="l">Visibility</th><th>Trust in the plan: blend</th><th>after PPO</th><th>States</th><th>MPC</th><th>Blend</th><th>PPO</th><th>Imitation</th></tr></thead><tbody>`;
  V.levels.forEach((level) => { const a = level.agreement, t = level.plan_trust || {}; html += `<tr><td class="l">${visName(level.visibility)}</td><td>${trust(t.blend)}</td><td>${trust(t.ppo)}</td><td>${fmt(a.states, 0)}</td><td>${pct(a.mpc_persistence)}</td><td>${pct(a.blend)}</td><td>${pct(a.ppo)}</td><td>${pct(a.bc_dagger)}</td></tr>`; });
  $("#vis-agree-table").innerHTML = html + "</tbody>";
}

// ---------------------------------------------------------------------------------------------
// 5 Forecast with noise: results as a function of how wrong the forecast's timing is
// ---------------------------------------------------------------------------------------------
const fc = () => vd().fc;
const noiseName = (s) => "σ = " + String(s);
function fcChart(target, rows, column, methods, ylabel, zeroLabel) {
  levelChart(target, rows, column, methods, ylabel, { field: "forecast_noise", xlabel: "Forecast noise σ (timing error as a multiple of the lead time)", tick: (s) => String(s),
    name: (s) => "forecast noise " + noiseName(s), zeroLabel });
}
function renderForecast() {
  const v = vd(), F = fc(), base = v.baseline, dec = costDec(), u = unit(), cost = v.objective === "co2" ? "CO<sub>2</sub>" : "time";
  const above = cleanName() + " above the oracle (%)", at = (rows, s, m) => rows.find((r) => r.forecast_noise === s && r.method === m);
  const grid = Array.from(new Set(F.year.map((r) => r.forecast_noise))).sort((a, b) => a - b);
  fcChart("#ch-fc-year", F.year, "above_oracle_pct", [base, "mpc_persistence", "mpc_forecast"], above);
  fcChart("#ch-fc-test", F.test, "above_oracle_pct", [base, "mpc_persistence", "mpc_forecast", "blend", "ppo"], above);
  fcChart("#ch-fc-ahead", F.test, "ahead_of_mpc_pp", [base, "mpc_forecast", "blend", "ppo"], "Ahead of MPC with persistence (% of the oracle's cost)", "MPC with persistence");
  trustChart("#ch-fc-trust", F.levels.map((l) => ({ label: noiseName(l.forecast_noise), search: l.search, chosen: l.trust.blend })), "Trust in the forecast α (0 = MPC with persistence, 1 = MPC on the forecast)");
  const y0 = F.year[0];
  $("#s-fc-year").innerHTML = `All ${fmt(y0.n, 0)} voyages of 2022 that have a route. The baseline and MPC with persistence do not use the forecast: their lines are flat. Bars: 95 % bootstrap intervals.`;
  $("#s-fc-test").innerHTML = `Test weeks, ${fmt(F.test[0].n, 0)} voyages. The blend is tuned at every noise level; PPO was trained at σ = ${F.levels.filter((l) => l.trust.ppo != null).map((l) => String(l.forecast_noise)).join(", ")}.`;

  // whole year: MPC on the forecast against MPC with persistence and the baseline
  let html = `<thead><tr><th class="l">Noise σ</th><th>Reaches the port</th><th>MPC on the forecast above the oracle <span class="ci">[95 % interval]</span></th><th>MPC with persistence above the oracle</th><th>Saving vs baseline <span class="ci">[95 % interval]</span></th><th>Ahead of MPC with persistence, % of oracle cost <span class="ci">[95 % interval]</span></th><th>Legs per voyage</th><th class="l">MPC on the forecast is</th></tr></thead><tbody>`;
  grid.forEach((s) => {
    const f = at(F.year, s, "mpc_forecast"), m = at(F.year, s, "mpc_persistence");
    html += `<tr><td class="l">${String(s)}</td><td>${fmt(100 * f.reached, 1)} %</td><td>${sgn(f.above_oracle_pct, 2)} % ${interval(f, "above_oracle_pct", 2)}</td><td>${sgn(m.above_oracle_pct, 2)} %</td>`
      + `<td>${sgn(f.saving_pct, 2)} % ${interval(f, "saving_pct", 2)}</td><td>${sgn(f.ahead_of_mpc_pp, 2)} ${interval(f, "ahead_of_mpc_pp", 2)}</td><td>${fmt(f.mean_legs, 1)}</td><td class="l">${verdict(f, "ahead_of_mpc_pp", "MPC with persistence")}</td></tr>`;
  });
  $("#fc-year-table").innerHTML = html + "</tbody>";

  // test weeks, all methods, every noise level
  const diff = (r, col) => (r[col] == null ? "–" : sgn(r[col], 2) + " " + interval(r, col, 2));
  html = `<thead><tr><th class="l">Noise σ</th><th class="l">Method</th><th>Reaches the port</th><th>Mean ${cost} (${u})</th><th>Above the oracle</th><th>Saving vs baseline <span class="ci">[95 % interval]</span></th><th>Ahead of MPC with persistence <span class="ci">[95 % interval]</span></th><th>Ahead of MPC on the forecast <span class="ci">[95 % interval]</span></th><th>Ahead of the blend <span class="ci">[95 % interval]</span></th><th class="l">Reading</th></tr></thead><tbody>`;
  F.levels.forEach((level) => {
    const s = level.forecast_noise, methods = [base, "mpc_persistence", "mpc_forecast", "blend", "ppo"].filter((m) => at(F.test, s, m));
    methods.forEach((m, i) => {
      const r = at(F.test, s, m), learned = m === "blend" || m === "ppo";
      const reading = m === base ? "" : m === "mpc_persistence" ? verdict(r, "saving_pct", "the baseline") : verdict(r, "ahead_of_mpc_pp", "MPC with persistence") + (learned ? " " + verdict(r, "ahead_of_forecast_mpc_pp", "MPC on the forecast") : "");
      html += `<tr class="${i === 0 ? "groupstart " : ""}${m === base ? "base" : ""}">` + (i === 0 ? `<td class="l" rowspan="${methods.length}"><b>${String(s)}</b></td>` : "")
        + `<td class="l"><span class="dot" style="background:${color(m)}"></span>${METHOD[m].short}${m === base ? " <span class='tag bg'>baseline</span>" : ""}</td><td>${fmt(100 * r.reached, 1)} %</td><td>${fmt(r.mean_cost, dec + 1)}</td><td>${sgn(r.above_oracle_pct, 2)} %</td>`
        + `<td>${m === base ? "0" : sgn(r.saving_pct, 2) + " % " + interval(r, "saving_pct", 2)}</td><td>${m === "mpc_persistence" ? "0" : diff(r, "ahead_of_mpc_pp")}</td><td>${m === "mpc_forecast" ? "0" : diff(r, "ahead_of_forecast_mpc_pp")}</td>`
        + `<td>${m === "ppo" ? diff(r, "ahead_of_blend_pp") : "–"}</td><td class="l">${reading}</td></tr>`;
    });
  });
  $("#fc-test-table").innerHTML = html + "</tbody>";

  // trust in the forecast: the line search and the value after PPO
  const trust = (x) => (x == null ? "–" : fmt(x, 2));
  const rule = (a) => (a == null ? "–" : a <= 0 ? "never, unless persistence rates it best as well" : a >= 1 ? "always" : `when persistence rates it less than ${fmt(2 * a / (1 - a), 2)} % of a voyage's cost worse than its own best edge`);
  html = `<thead><tr><th class="l">Noise σ</th><th>Trust α: line search</th><th>after PPO</th><th>PPO checkpoint kept (iteration)</th><th class="l">With the line search's α, the blend takes the edge the forecast recommends</th></tr></thead><tbody>`;
  F.levels.forEach((l) => { html += `<tr><td class="l">${String(l.forecast_noise)}</td><td>${trust(l.trust.blend)}</td><td>${trust(l.trust.ppo)}</td><td>${l.ppo_picked_at == null ? "–" : fmt(l.ppo_picked_at, 0)}</td><td class="l">${rule(l.trust.blend)}</td></tr>`; });
  $("#fc-trust-table").innerHTML = html + "</tbody>";
}

// ---------------------------------------------------------------------------------------------
// 6 Route player
// ---------------------------------------------------------------------------------------------
const P = { voyage: 0, method: "mpc_persistence", vis: "100", k: 0, layer: "weather", timer: null, hover: -1, cache: {} };
const TAKEN = "#16263d";
function lut(stops) { const out = []; for (let i = 0; i < 255; i++) { const f = i / 254 * (stops.length - 1), a = Math.min(stops.length - 2, Math.floor(f)), t = f - a; out.push("rgb(" + [0, 1, 2].map((c) => Math.round(stops[a][c] + t * (stops[a + 1][c] - stops[a][c]))).join(",") + ")"); } return out; }
const LUT = { weather: lut([[244, 248, 252], [198, 219, 239], [107, 174, 214], [33, 113, 181], [8, 48, 107]]), value: lut([[252, 253, 191], [254, 159, 109], [222, 73, 104], [140, 41, 129], [59, 15, 112]]) };
const NOVALUE = { weather: "#d4d4d4", value: "#b9bec4" };
const traces = () => vd().traces;
const voyage = () => traces().voyages[P.voyage];
const level = () => vis().levels.find((l) => l.key === P.vis);                  // the visibility chosen in the player
const limited = () => P.vis !== "100";
// The same voyage sailed at the chosen visibility (controllers and networks of that visibility).
const trace = (m) => (limited() ? voyage().by_visibility[P.vis] : voyage().methods)[m || P.method];
// Methods of the player, in display order; a method may not exist at every visibility.
const shownMethods = () => [traces().baseline, "mpc_persistence", "blend", "ppo", "bc_dagger", "oracle"].filter((m) => trace(m));
function decodeLayer(name) {
  const key = VESSEL + "/" + P.voyage + "/" + name;
  if (!P.cache[key]) { const bin = atob(voyage().maps[name].data), arr = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i); P.cache[key] = arr; }
  return P.cache[key];
}
function geometry() {
  const key = VESSEL + "/geo"; if (P.cache[key]) return P.cache[key];
  const g = traces().graph, lon = g.lon, lat = g.lat, pad = 0.18;
  const lo0 = Math.min(...lon) - pad, lo1 = Math.max(...lon) + pad, la0 = Math.min(...lat) - pad, la1 = Math.max(...lat) + pad, kx = Math.cos((la0 + la1) / 2 * Math.PI / 180);
  const step = (a) => { const u = Array.from(new Set(a.map((x) => +x.toFixed(4)))).sort((x, y) => x - y); let d = Infinity; for (let i = 1; i < u.length; i++) d = Math.min(d, u[i] - u[i - 1]); return d; };
  const W = 1600, scale = W / ((lo1 - lo0) * kx), H = Math.round((la1 - la0) * scale);
  return (P.cache[key] = { lon, lat, lo0, la1, kx, scale, W, H, dlon: step(lon), dlat: step(lat) });
}
// position (lon, lat), cost and status of a method at a given time since departure
function nodesTimes(tr) { const n = tr.steps.map((s) => s.node), t = tr.steps.map((s) => s.t), c = tr.steps.map((s) => s.cost); if (tr.reached) { n.push(tr.end.node); t.push(tr.end.t); c.push(tr.end.cost); } return { n, t, c }; }
function stateAt(tr, time) {
  const g = geometry(), { n, t, c } = nodesTimes(tr); let i = 0; while (i < t.length - 1 && t[i + 1] <= time) i++;
  if (i >= t.length - 1) return { lon: g.lon[n[i]], lat: g.lat[n[i]], cost: c[i], done: true, seg: i };
  const f = Math.max(0, Math.min(1, (time - t[i]) / (t[i + 1] - t[i])));
  return { lon: g.lon[n[i]] + f * (g.lon[n[i + 1]] - g.lon[n[i]]), lat: g.lat[n[i]] + f * (g.lat[n[i + 1]] - g.lat[n[i]]), cost: c[i] + f * (c[i + 1] - c[i]), done: false, seg: i, f };
}
function currentTime() { const tr = trace(); return P.k < tr.steps.length ? tr.steps[P.k].t : tr.end.t; }
function maxStep() { const tr = trace(); return tr.reached ? tr.steps.length : tr.steps.length - 1; }
function bearing(lat1, lon1, lat2, lon2) { const r = Math.PI / 180, y = Math.sin((lon2 - lon1) * r) * Math.cos(lat2 * r), x = Math.cos(lat1 * r) * Math.sin(lat2 * r) - Math.sin(lat1 * r) * Math.cos(lat2 * r) * Math.cos((lon2 - lon1) * r); return (Math.atan2(y, x) / r + 360) % 360; }
function distanceNm(lat1, lon1, lat2, lon2) { const r = Math.PI / 180, a = Math.sin((lat2 - lat1) * r / 2) ** 2 + Math.cos(lat1 * r) * Math.cos(lat2 * r) * Math.sin((lon2 - lon1) * r / 2) ** 2; return 2 * 3440.065 * Math.asin(Math.sqrt(a)); }
const COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];

// candidates of the current decision, sorted by MPC's estimate
function candidates() {
  const tr = trace(); if (P.k >= tr.steps.length) return null;
  const s = tr.steps[P.k], g = geometry(), rows = s.head.map((h, i) => {
    const est = s.ctg[i] < 0 ? Infinity : s.now[i] + s.ctg[i];
    return { i, head: h, now: s.now[i], ctg: s.ctg[i], est, pbc: s.p_bc_dagger ? s.p_bc_dagger[i] : null, pppo: s.p_ppo ? s.p_ppo[i] : null, mpc: i === s.mpc, oracle: i === s.oracle, taken: i === s.chosen,
      brg: bearing(g.lat[s.node], g.lon[s.node], g.lat[h], g.lon[h]), len: distanceNm(g.lat[s.node], g.lon[s.node], g.lat[h], g.lon[h]) };
  });
  rows.sort((a, b) => a.est - b.est); rows.forEach((r, k) => { r.rank = k + 1; });
  const best = rows.length ? rows[0].est : 0; rows.forEach((r) => { r.delta = r.est - best; });
  return { s, rows };
}

function drawLayer(ctx, layerName, frame, view) {
  // view: {x(lon), y(lat), cw, ch, test(lon,lat)} draws one coloured cell per graph node
  const g = geometry(), data = decodeLayer(layerName), n = g.lon.length, off = frame * n, table = LUT[layerName];
  for (let i = 0; i < n; i++) {
    if (view.test && !view.test(g.lon[i], g.lat[i])) continue;
    const val = data[off + i]; ctx.fillStyle = val === 255 ? NOVALUE[layerName] : table[val];
    ctx.fillRect(view.x(g.lon[i]) - view.cw / 2, view.y(g.lat[i]) - view.ch / 2, view.cw, view.ch);
  }
}
// Veil over the part of the map the ship does not see now (it remembers older weather there), and the range circle.
function drawRange(ctx, X, Y, W, H, node) {
  if (!limited()) return;
  const g = geometry(), r = level().range_nm, la = g.lat[node], lo = g.lon[node], rad = Math.PI / 180;
  const ring = () => { for (let k = 0; k <= 72; k++) { const a = k / 72 * 2 * Math.PI, x = X(lo + r / 60 * Math.sin(a) / Math.cos(la * rad)), y = Y(la + r / 60 * Math.cos(a)); if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y); } ctx.closePath(); };
  ctx.save(); ctx.beginPath(); ctx.rect(0, 0, W, H); if (r > 0) ring();
  ctx.fillStyle = "rgba(255,255,255,0.55)"; ctx.fill("evenodd");
  if (r > 0) { ctx.beginPath(); ring(); ctx.strokeStyle = "#16263d"; ctx.lineWidth = 2.5; ctx.setLineDash([10, 7]); ctx.stroke(); }
  ctx.restore();
}
function frameIndex() { const hours = voyage().maps.hours, t = currentTime(); let f = 0; while (f < hours.length - 1 && hours[f + 1] <= t + 1e-9) f++; return f; }

function drawMap() {
  const g = geometry(), cv = $("#map"); if (cv.width !== g.W || cv.height !== g.H) { cv.width = g.W; cv.height = g.H; }
  const ctx = cv.getContext("2d"), X = (lon) => (lon - g.lo0) * g.kx * g.scale, Y = (lat) => (g.la1 - lat) * g.scale, time = currentTime();
  ctx.fillStyle = "#e9e4d8"; ctx.fillRect(0, 0, g.W, g.H);
  drawLayer(ctx, P.layer, frameIndex(), { x: X, y: Y, cw: g.dlon * g.kx * g.scale + 1, ch: g.dlat * g.scale + 1 });
  { const tr = trace(); drawRange(ctx, X, Y, g.W, g.H, P.k < tr.steps.length ? tr.steps[P.k].node : tr.end.node); }
  const methods = shownMethods(), order = methods.filter((m) => m !== P.method).concat([P.method]);
  ctx.lineJoin = "round"; ctx.lineCap = "round";
  order.forEach((m) => {
    const tr = trace(m), { n } = nodesTimes(tr), st = stateAt(tr, time), focus = m === P.method, col = color(m);
    ctx.strokeStyle = "#ffffff"; ctx.globalAlpha = 0.55; ctx.lineWidth = focus ? 9 : 6; ctx.beginPath();                 // light halo, full route
    n.forEach((node, i) => { if (i) ctx.lineTo(X(g.lon[node]), Y(g.lat[node])); else ctx.moveTo(X(g.lon[node]), Y(g.lat[node])); }); ctx.stroke();
    ctx.strokeStyle = col; ctx.globalAlpha = focus ? 0.5 : 0.35; ctx.lineWidth = focus ? 3 : 2; ctx.setLineDash([7, 7]); ctx.stroke(); ctx.setLineDash([]);   // route still ahead: dashed
    ctx.globalAlpha = 1; ctx.lineWidth = focus ? 6 : 3.5; ctx.beginPath();                                                // part already sailed: solid
    for (let i = 0; i <= st.seg; i++) { if (i) ctx.lineTo(X(g.lon[n[i]]), Y(g.lat[n[i]])); else ctx.moveTo(X(g.lon[n[i]]), Y(g.lat[n[i]])); }
    ctx.lineTo(X(st.lon), Y(st.lat)); ctx.stroke();
  });
  const cand = candidates();
  if (cand) {                                                         // edges of the current decision
    const s = cand.s, x0 = X(g.lon[s.node]), y0 = Y(g.lat[s.node]), line = (h, c, w, dash) => { ctx.strokeStyle = c; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(X(g.lon[h]), Y(g.lat[h])); ctx.stroke(); ctx.setLineDash([]); };
    ctx.globalAlpha = 0.55; s.blocked.forEach((h) => line(h, "#c0392b", 1.5, [5, 5]));
    ctx.globalAlpha = 0.75; cand.rows.forEach((r) => line(r.head, "#3d4a59", 1.6)); ctx.globalAlpha = 1;
    cand.rows.filter((r) => r.taken).forEach((r) => line(r.head, TAKEN, 9));
    cand.rows.filter((r) => r.oracle).forEach((r) => line(r.head, METHOD.oracle.color, 5.5));
    cand.rows.filter((r) => r.mpc).forEach((r) => line(r.head, METHOD.mpc_persistence.color, 2.5));
    if (P.hover >= 0) line(P.hover, "#f5b301", 5);
  }
  ctx.font = "600 30px system-ui, sans-serif"; ctx.textBaseline = "middle";
  const v = voyage(); [[v.start, "departure"], [v.arrival, "arrival"]].forEach(([code, role]) => {
    const node = traces().graph.ports[code], x = X(g.lon[node]), y = Y(g.lat[node]); ctx.fillStyle = "#111"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 3;
    ctx.beginPath(); if (role === "departure") { ctx.moveTo(x, y - 17); ctx.lineTo(x + 15, y + 12); ctx.lineTo(x - 15, y + 12); ctx.closePath(); } else { ctx.rect(x - 13, y - 13, 26, 26); } ctx.fill(); ctx.stroke();
    const right = x < g.W * 0.75, tx = right ? x + 24 : x - 24; ctx.textAlign = right ? "left" : "right"; ctx.lineWidth = 7; ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.strokeText(PORT[code], tx, y - 30); ctx.fillStyle = "#111"; ctx.fillText(PORT[code], tx, y - 30);
  });
  order.forEach((m) => { const st = stateAt(trace(m), time), focus = m === P.method; ctx.beginPath(); ctx.arc(X(st.lon), Y(st.lat), focus ? 15 : 10, 0, 6.2832); ctx.fillStyle = color(m); ctx.fill(); ctx.lineWidth = focus ? 5 : 3; ctx.strokeStyle = "#fff"; ctx.stroke(); });
}

function drawInset() {
  const cv = $("#inset"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height, g = geometry(), cand = candidates();
  ctx.fillStyle = "#e9e4d8"; ctx.fillRect(0, 0, W, H);
  const tr = trace(), node = cand ? cand.s.node : tr.end.node, lon0 = g.lon[node], lat0 = g.lat[node];
  let ext = 0.22; if (cand) cand.s.head.concat(cand.s.blocked).forEach((h) => { ext = Math.max(ext, Math.abs(g.lon[h] - lon0) * g.kx * (H / W), Math.abs(g.lat[h] - lat0)); });
  ext *= 1.22; const sc = (H / 2) / ext, X = (lon) => W / 2 + (lon - lon0) * g.kx * sc, Y = (lat) => H / 2 - (lat - lat0) * sc;
  drawLayer(ctx, P.layer, frameIndex(), { x: X, y: Y, cw: g.dlon * g.kx * sc + 1, ch: g.dlat * sc + 1, test: (lo, la) => Math.abs(X(lo) - W / 2) < W / 2 + 40 && Math.abs(Y(la) - H / 2) < H / 2 + 40 });
  drawRange(ctx, X, Y, W, H, node);
  if (!cand) { ctx.fillStyle = "#111"; ctx.font = "600 26px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.fillText(tr.reached ? "Arrived at " + PORT[voyage().arrival] : "Voyage ended here", W / 2, 44); }
  else {
    const s = cand.s, line = (h, c, w, dash) => { ctx.strokeStyle = c; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); ctx.moveTo(W / 2, H / 2); ctx.lineTo(X(g.lon[h]), Y(g.lat[h])); ctx.stroke(); ctx.setLineDash([]); };
    ctx.lineCap = "round"; ctx.globalAlpha = 0.7; s.blocked.forEach((h) => line(h, "#c0392b", 1.6, [6, 6]));
    ctx.globalAlpha = 0.8; cand.rows.forEach((r) => line(r.head, "#56626f", 1.6)); ctx.globalAlpha = 1;
    cand.rows.filter((r) => r.taken).forEach((r) => line(r.head, TAKEN, 11));
    cand.rows.filter((r) => r.oracle).forEach((r) => line(r.head, METHOD.oracle.color, 6.5));
    cand.rows.filter((r) => r.mpc).forEach((r) => line(r.head, METHOD.mpc_persistence.color, 3));
    if (P.hover >= 0) line(P.hover, "#f5b301", 6);
    cand.rows.forEach((r) => { if (r.pbc > 0.004) { ctx.beginPath(); ctx.arc(X(g.lon[r.head]), Y(g.lat[r.head]), 5 + 30 * Math.sqrt(r.pbc), 0, 6.2832); ctx.fillStyle = "rgba(138,107,177,.45)"; ctx.fill(); ctx.strokeStyle = METHOD.bc_dagger.color; ctx.lineWidth = 2; ctx.stroke(); } });
    const shown = shownRows(cand); ctx.font = "600 21px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    shown.forEach((r) => { const x = X(g.lon[r.head]), y = Y(g.lat[r.head]), dx = x - W / 2, dy = y - H / 2, d = Math.hypot(dx, dy) || 1, tx = x + 20 * dx / d, ty = y + 20 * dy / d; ctx.lineWidth = 5; ctx.strokeStyle = "rgba(255,255,255,.92)"; ctx.strokeText(String(r.rank), tx, ty); ctx.fillStyle = "#111"; ctx.fillText(String(r.rank), tx, ty); });
  }
  ctx.beginPath(); ctx.arc(W / 2, H / 2, 12, 0, 6.2832); ctx.fillStyle = color(P.method); ctx.fill(); ctx.lineWidth = 4; ctx.strokeStyle = "#fff"; ctx.stroke();
}
function shownRows(cand) { const top = cand.rows.slice(0, 8); cand.rows.forEach((r) => { if ((r.taken || r.oracle || r.mpc || r.pbc > 0.1) && !top.includes(r)) top.push(r); }); return top; }

function renderCandidates() {
  const cand = candidates(), tb = $("#cands"), foot = $("#cands-foot"), u = unit(), d = vd().objective === "co2" ? 3 : 2;
  if (!cand) { tb.innerHTML = ""; foot.innerHTML = trace().reached ? "The ship has arrived; there is no further decision." : "The voyage ended here: " + trace().failure + "."; return; }
  if (!cand.rows.length) { tb.innerHTML = ""; foot.innerHTML = "No edge can be sailed from this node in the current weather: " + trace().failure + "."; return; }
  const bar = (p, c) => (p == null ? "–" : `<span class="pbar" style="width:${Math.round(34 * p)}px;background:${c}"></span>${p < 0.0005 ? "0" : fmt(100 * p, p < 0.1 ? 1 : 0)} %`);
  let html = `<thead><tr><th>#</th><th>Heading</th><th>Length (nm)</th><th>Now (${u})</th><th>To go (${u})</th><th>Estimate (${u})</th><th>vs best</th><th>Imitation</th><th>PPO</th><th class="l">Picked by</th></tr></thead><tbody>`;
  shownRows(cand).forEach((r) => {
    const tags = [r.taken ? `<span class="tag took">taken</span>` : "", r.mpc ? `<span class="tag mpc">MPC</span>` : "", r.oracle ? `<span class="tag orc">oracle</span>` : ""].filter(Boolean).join(" ");
    html += `<tr data-head="${r.head}" class="${r.taken ? "taken" : ""}"><td>${r.rank}</td><td>${fmt(r.brg, 0)}° ${COMPASS[Math.round(r.brg / 22.5) % 16]}</td><td>${fmt(r.len, 1)}</td><td>${fmt(r.now, d)}</td>`
      + `<td>${r.ctg < 0 ? "no route" : fmt(r.ctg, d)}</td><td>${isFinite(r.est) ? fmt(r.est, d) : "–"}</td><td>${isFinite(r.delta) ? (r.delta < 5e-4 ? "best" : "+" + fmt(r.delta, d)) : "–"}</td>`
      + `<td>${bar(r.pbc, METHOD.bc_dagger.color)}</td><td>${bar(r.pppo, METHOD.ppo.color)}</td><td class="l">${tags}</td></tr>`;
  });
  tb.innerHTML = html + "</tbody>";
  $$("#cands tbody tr").forEach((row) => { row.addEventListener("mouseenter", () => { P.hover = +row.getAttribute("data-head"); row.classList.add("hl"); drawMap(); drawInset(); }); row.addEventListener("mouseleave", () => { P.hover = -1; row.classList.remove("hl"); drawMap(); drawInset(); }); });
  foot.innerHTML = `${cand.rows.length} edges can be sailed from this node now` + (cand.s.blocked.length ? `, ${cand.s.blocked.length} cannot` : "") + `. Shown: the ${Math.min(8, cand.rows.length)} best by MPC's estimate and any edge picked by a rule. "Now" = cost of the edge in the current weather; "To go" = cost from its end to the port ` + (limited() ? `on the weather map the ship believes (current weather within ${fmt(level().range_nm, 0)} nm, the last weather it knew beyond), if that map persisted` : `if this weather persisted`) + `; "Estimate" = their sum. The numbers in the close-up are the row numbers.`;
}

function renderState() {
  const tr = trace(), v = voyage(), time = currentTime(), when = new Date(dateOf(v.atd).getTime() + time * 36e5), N = tr.steps.length, u = unit(), dec = vd().objective === "co2" ? 2 : 1;
  const st = P.k < N ? tr.steps[P.k] : tr.end, costTxt = vd().objective === "co2" ? `${fmt(st.cost, 2)} t CO<sub>2</sub> emitted` : "";
  $("#p-stepno").textContent = (P.k < N ? "decision " + (P.k + 1) + " of " + N : (tr.reached ? "arrived" : "ended"));
  $("#p-state").innerHTML = `<span class="dot" style="background:${color(P.method)}"></span><b>${METHOD[P.method].label}</b> &nbsp;·&nbsp; ${fmt(time, 1)} h after departure (${niceDate(when)} ${niceTime(when)} UTC)` + (costTxt ? " &nbsp;·&nbsp; " + costTxt : "") + (P.k < N ? ` &nbsp;·&nbsp; weather time step ${st.col}` : "");
  let story = "";
  if (P.k >= N) { story = tr.reached ? `Arrived at ${PORT[v.arrival]} after ${fmt(tr.end.t, 1)} h` + (vd().objective === "co2" ? ` with ${fmt(tr.end.cost, 2)} t CO<sub>2</sub>.` : ".") : `The voyage ended without reaching the port: ${tr.failure}.`; }
  else {
    const s = tr.steps[P.k], same = s.mpc === s.oracle;
    if (s.chosen < 0) story = `The voyage ends here: ${tr.failure}.`;
    else {
      const cand = candidates(), row = (i) => cand.rows.find((r) => r.i === i);
      story = same ? "MPC's estimate and the oracle agree on the best edge here. " : (s.oracle < 0 ? "From this state the oracle finds no route. " : `The oracle would take edge #${row(s.oracle).rank}, which today's weather rates ${fmt(row(s.oracle).delta, vd().objective === "co2" ? 3 : 2)} ${u} worse than MPC's edge: it is better under the weather that actually comes. `);
      const took = (s.chosen === s.oracle && s.chosen === s.mpc) ? "takes that edge"
        : P.method === "mpc_persistence" ? "takes the edge with the smallest estimate, as it always does"
        : P.method === "oracle" ? "takes it"
        : s.chosen === s.oracle ? "takes the oracle's edge" : s.chosen === s.mpc ? "takes MPC's edge" : `takes a third edge (#${row(s.chosen).rank})`;
      story += `<b>${METHOD[P.method].short}</b> ${took}` + (s.replanned ? ": its planned edge could not be sailed, so it re-planned here on the weather it knows." : (P.method === vd().baseline ? ", following its plan." : "."));
    }
  }
  const agree = tr.steps.filter((s) => s.chosen >= 0 && s.chosen === s.oracle).length, withMpc = tr.steps.filter((s) => s.chosen >= 0 && s.chosen === s.mpc).length, dec_n = tr.steps.filter((s) => s.chosen >= 0).length;
  $("#p-story").innerHTML = story + ` <span class="muted small">Over this voyage it took the oracle's edge at ${agree} of ${dec_n} decisions and MPC's edge at ${withMpc}.</span>`;
  // scoreboard
  const base = vd().baseline, bcost = trace(base).reached ? trace(base).end.cost : null;
  let html = `<thead><tr><th class="l">Method</th><th>At this time</th><th>Final ${vd().objective === "co2" ? "CO<sub>2</sub> (t)" : "time (h)"}</th>${vd().objective === "co2" ? "<th>Voyage time (h)</th>" : ""}<th>Saving vs baseline</th><th>Decisions equal to the oracle's</th></tr></thead><tbody>`;
  shownMethods().forEach((m) => {
    const t = trace(m), s = stateAt(t, time), n = t.steps.filter((x) => x.chosen >= 0).length, a = t.steps.filter((x) => x.chosen >= 0 && x.chosen === x.oracle).length;
    const now = s.done ? (t.reached ? "arrived (" + fmt(t.end.t, 1) + " h)" : "stopped") : (vd().objective === "co2" ? fmt(s.cost, 2) + " t so far" : "under way");
    html += `<tr data-m="${m}" class="${m === P.method ? "focus" : ""}"><td><span class="dot" style="background:${color(m)}"></span>${METHOD[m].short}${m === base ? " <span class='tag bg'>baseline</span>" : ""}</td><td>${now}</td>`
      + `<td>${t.reached ? fmt(t.end.cost, dec + 1) : "did not arrive"}</td>${vd().objective === "co2" ? "<td>" + (t.reached ? fmt(t.end.t, 1) : "–") + "</td>" : ""}`
      + `<td>${(t.reached && bcost != null && m !== base) ? sgn(100 * (bcost - t.end.cost) / bcost, 1) + " %" : (m === base ? "0" : "–")}</td><td>${a} / ${n}</td></tr>`;
  });
  $("#score").innerHTML = html + "</tbody>";
  $$("#score tbody tr").forEach((row) => row.addEventListener("click", () => { setMethod(row.getAttribute("data-m")); }));
}

function renderColourbar() {
  const m = voyage().maps[P.layer], cv = $("#cbar"), ctx = cv.getContext("2d"); for (let x = 0; x < cv.width; x++) { ctx.fillStyle = LUT[P.layer][Math.round(x / (cv.width - 1) * 254)]; ctx.fillRect(x, 0, 1, cv.height); }
  $("#cb-name").innerHTML = "<b>" + m.name + "</b>"; $("#cb-lo").textContent = "0"; $("#cb-hi").textContent = fmt(m.vmax, m.vmax < 10 ? 1 : 0) + " " + m.unit.replace("CO2", "CO₂");
  $("#cb-extra").innerHTML = (P.layer === "value" ? `<span style="display:inline-block;width:12px;height:12px;background:${NOVALUE.value};vertical-align:middle;border:1px solid #999"></span> port cannot be reached in this weather` : "")
    + (limited() ? ` <span class="muted">The map is the true current ${P.layer === "value" ? "cost-to-go" : "weather"}; the ship sees it only inside the dashed circle (${fmt(level().range_nm, 0)} nm) and remembers older values under the veil.</span>` : "");
  $("#mapkey").innerHTML = shownMethods().map((mm) => `<span><i style="border-color:${color(mm)}"></i>${METHOD[mm].short}</span>`).join("") + `<span>▲ departure</span><span>■ arrival</span><span class="muted">solid = sailed so far, dashed = still ahead; sand colour = land</span>`;
}
function renderPlayer() { const max = maxStep(), sl = $("#p-slider"); sl.max = max; if (P.k > max) P.k = max; sl.value = P.k; drawMap(); drawInset(); renderCandidates(); renderState(); }
function setStep(k) { P.k = Math.max(0, Math.min(maxStep(), k)); P.hover = -1; renderPlayer(); }
function fillMethodSelect() { const ms = $("#p-method"); ms.innerHTML = ""; shownMethods().forEach((m) => ms.appendChild(el("option", { value: m }, METHOD[m].label + (m === traces().baseline ? " (baseline)" : "")))); }
function setVisibility(key) { const time = currentTime(); P.vis = key; $("#p-vis").value = key; fillMethodSelect(); renderColourbar(); setMethodAt(trace(P.method) ? P.method : "mpc_persistence", time); }
function setMethodAt(m, time) { if (!trace(m)) m = "mpc_persistence"; P.method = m; $("#p-method").value = m; const tr = trace(); let k = 0; while (k < tr.steps.length - 1 && tr.steps[k + 1].t <= time + 1e-9) k++; if (tr.reached && time >= tr.end.t - 1e-9) k = tr.steps.length; P.k = Math.min(k, maxStep()); P.hover = -1; renderPlayer(); }
function setMethod(m) { setMethodAt(m, currentTime()); }
function stopPlay() { if (P.timer) { clearInterval(P.timer); P.timer = null; } $("#p-play").textContent = "Play"; }
function setupPlayer() {
  stopPlay(); const T = traces(), vs = $("#p-voyage"), ms = $("#p-method"), ls = $("#p-layer"), ws = $("#p-vis");
  ws.innerHTML = ""; vis().levels.slice().reverse().forEach((l) => ws.appendChild(el("option", { value: l.key }, visName(l.visibility) + (l.visibility < 1 ? " — sees " + fmt(l.range_nm, 0) + " nm" : ""))));
  P.vis = "100"; ws.value = P.vis;
  vs.innerHTML = ""; T.voyages.forEach((v, i) => vs.appendChild(el("option", { value: i }, niceDate(dateOf(v.atd)) + ", " + PORT[v.start] + " → " + PORT[v.arrival] + " — " + v.why.toLowerCase())));
  P.voyage = 0; fillMethodSelect(); P.method = VESSEL === "sailboat" ? "bc_dagger" : "mpc_persistence"; P.k = 0; P.hover = -1; ms.value = P.method;
  ls.innerHTML = ""; ["weather", "value"].forEach((k) => ls.appendChild(el("option", { value: k }, k === "weather" ? T.voyages[0].maps.weather.name : "Cost-to-go under persistence (MPC's value function)"))); ls.value = P.layer;
  renderColourbar(); renderPlayer();
}
function wirePlayer() {
  $("#p-voyage").addEventListener("change", (e) => { stopPlay(); P.voyage = +e.target.value; P.k = 0; renderColourbar(); renderPlayer(); });
  $("#p-method").addEventListener("change", (e) => setMethod(e.target.value));
  $("#p-vis").addEventListener("change", (e) => { stopPlay(); setVisibility(e.target.value); });
  $("#p-layer").addEventListener("change", (e) => { P.layer = e.target.value; renderColourbar(); drawMap(); drawInset(); });
  $("#p-slider").addEventListener("input", (e) => { stopPlay(); setStep(+e.target.value); });
  $("#p-first").addEventListener("click", () => { stopPlay(); setStep(0); }); $("#p-last").addEventListener("click", () => { stopPlay(); setStep(maxStep()); });
  $("#p-prev").addEventListener("click", () => { stopPlay(); setStep(P.k - 1); }); $("#p-next").addEventListener("click", () => { stopPlay(); setStep(P.k + 1); });
  $("#p-play").addEventListener("click", () => { if (P.timer) { stopPlay(); return; } if (P.k >= maxStep()) setStep(0); $("#p-play").textContent = "Pause"; P.timer = setInterval(() => { if (P.k >= maxStep()) stopPlay(); else setStep(P.k + 1); }, 850); });
}

// ---------------------------------------------------------------------------------------------
// Vessel switch and start-up
// ---------------------------------------------------------------------------------------------
function setVessel(name) {
  VESSEL = name; SORT = { col: null, dir: 1 };
  $$("[data-vessel-btn]").forEach((b) => b.classList.toggle("on", b.getAttribute("data-vessel-btn") === name));
  $$("[data-vessel]").forEach((d) => { d.style.display = d.getAttribute("data-vessel") === name ? "" : "none"; });
  renderDirectionSelect(); renderKpis(); renderResults(); renderYear(); renderCharts(); renderVisibility(); renderForecast(); setupPlayer();
}
function init() {
  fillNumbers(); renderFeatures(); renderGlossary(); chartArrive(); chartAgree(); wirePlayer();
  $("#built").textContent = D.built;
  $$("[data-vessel-btn]").forEach((b) => b.addEventListener("click", () => setVessel(b.getAttribute("data-vessel-btn"))));
  $("#res-direction").addEventListener("change", () => { renderResults(); });
  $("#scatter-method").addEventListener("change", chartScatter);
  setVessel("ferry");
  document.body.setAttribute("data-ready", "1");
}
try { init(); } catch (err) { document.body.setAttribute("data-error", String(err && err.stack || err)); console.error(err); throw err; }
