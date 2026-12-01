// Execute the report page in jsdom: start-up, every vessel / direction / sort / chart / voyage / method / step.
const fs = require("fs"); const { JSDOM, VirtualConsole } = require("jsdom"); const { createCanvas } = require("@napi-rs/canvas");
const html = fs.readFileSync(process.argv[2], "utf8"), out = process.argv[3]; fs.mkdirSync(out, { recursive: true });
const problems = [], canvases = new Map();
const vc = new VirtualConsole(); vc.on("error", (e) => problems.push("console.error: " + e)); vc.on("jsdomError", (e) => problems.push("jsdomError: " + (e.detail && e.detail.stack || e.stack || e)));
const dom = new JSDOM(html, { runScripts: "dangerously", pretendToBeVisual: true, virtualConsole: vc, beforeParse(window) {
  window.HTMLCanvasElement.prototype.getContext = function () { let c = canvases.get(this); if (!c || c.width !== this.width || c.height !== this.height) { c = createCanvas(this.width, this.height); canvases.set(this, c); } return c.getContext("2d"); };
} });
const w = dom.window, doc = w.document, $ = (s) => doc.querySelector(s), $$ = (s) => Array.from(doc.querySelectorAll(s));
const bad = /NaN|undefined|Infinity|\bnull\b|\[object/;
const check = (what, text) => { const m = bad.exec(text); if (m) problems.push(what + ": contains '" + m[0] + "' near: " + text.slice(Math.max(0, m.index - 60), m.index + 40).replace(/\s+/g, " ")); };
const fire = (node, type) => node.dispatchEvent(new w.MouseEvent(type, { bubbles: true, clientX: 100, clientY: 100 }));
const change = (sel, value) => { sel.value = value; sel.dispatchEvent(new w.Event("change", { bubbles: true })); };
const png = (id, name) => { const c = canvases.get($(id)); if (c) fs.writeFileSync(out + "/" + name, c.toBuffer("image/png")); };

if (doc.body.getAttribute("data-ready") !== "1") problems.push("page did not finish start-up: " + doc.body.getAttribute("data-error"));
console.log("data-n spans:", $$("[data-n]").length, "unresolved:", $$(".num-missing").length);
$$(".num-missing").forEach((s) => problems.push("unresolved number " + s.getAttribute("data-n")));
console.log("feature rows:", $$("#feat-table tbody tr").length, "glossary cards:", $$("#gloss .g").length);
const stats = { steps: 0, tips: 0 };
for (const vessel of ["ferry", "sailboat"]) {
  w.setVessel(vessel);
  for (const opt of Array.from($("#res-direction").options)) { change($("#res-direction"), opt.value); check(vessel + " results " + opt.value, $("#res-table").textContent + $("#res-foot").textContent + $("#kpis").textContent); }
  change($("#res-direction"), "both");
  $$("#res-table th.sortable").map((th) => th.getAttribute("data-col")).forEach((c) => { for (let i = 0; i < 2; i++) { fire($(`#res-table th[data-col="${c}"]`), "click"); check(vessel + " sorted " + c, $("#res-table").textContent); } });
  console.log(vessel, "result rows:", $$("#res-table tbody tr").length, "| year rows:", $$("#year-table tbody tr").length, "| kpis:", $$("#kpis .kpi").length);
  check(vessel + " year table", $("#year-table").textContent); check(vessel + " takeaways", $$("[data-vessel]").filter((d) => d.style.display !== "none").map((d) => d.textContent).join(" "));
  for (const m of Array.from($("#scatter-method").options)) { change($("#scatter-method"), m.value); check(vessel + " scatter " + m.value, $("#ch-scatter").innerHTML); }
  check(vessel + " visibility tables", $("#vis-test-table").textContent + $("#vis-year-table").textContent + $("#vis-agree-table").textContent + $("#s-vis-year").textContent + $("#s-vis-test").textContent);
  console.log(vessel, "visibility rows: test", $$("#vis-test-table tbody tr").length, "| year", $$("#vis-year-table tbody tr").length, "| agreement", $$("#vis-agree-table tbody tr").length);
  check(vessel + " forecast tables", $("#fc-test-table").textContent + $("#fc-year-table").textContent + $("#fc-trust-table").textContent + $("#s-fc-year").textContent + $("#s-fc-test").textContent);
  console.log(vessel, "forecast rows: test", $$("#fc-test-table tbody tr").length, "| year", $$("#fc-year-table tbody tr").length, "| trust", $$("#fc-trust-table tbody tr").length);
  for (const id of ["savings", "scatter", "cum", "ecdf", "dagger", "ppo", "arrive", "agree", "vis-year", "vis-test", "vis-ahead", "vis-trust", "fc-year", "fc-test", "fc-ahead", "fc-trust"]) {
    const box = $("#ch-" + id), svg = box.querySelector("svg"); if (!svg) { problems.push(vessel + ": chart " + id + " has no svg"); continue; }
    check(vessel + " chart " + id, box.innerHTML);
    box.querySelectorAll("circle,rect,path,g").forEach((n) => { fire(n, "mousemove"); const tip = $("#tip").innerHTML; if (tip) { stats.tips++; check(vessel + " tooltip " + id, tip); } fire(n, "mouseleave"); });
    fs.writeFileSync(`${out}/${vessel}_${id}.svg`, svg.outerHTML.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" width="1040" ').replace(/class="plot"/, 'class="plot" style="background:#fff;font:12px sans-serif"'));
  }
  const nVoy = $("#p-voyage").options.length, methods = Array.from($("#p-method").options).map((o) => o.value), levels = Array.from($("#p-vis").options).map((o) => o.value);
  for (let v = 0; v < nVoy; v++) {
    change($("#p-voyage"), String(v));
    for (const layer of ["weather", "value"]) change($("#p-layer"), layer);
    for (const level of levels) {
      change($("#p-vis"), level);
      for (const m of Array.from($("#p-method").options).map((o) => o.value)) {      // the methods that exist at this visibility
        w.setMethod(m); const max = +$("#p-slider").max;
        for (let k = 0; k <= max; k++) {
          w.setStep(k); stats.steps++;
          check(`${vessel} voyage ${v} visibility ${level} ${m} step ${k}`, $("#cands").textContent + $("#cands-foot").textContent + $("#p-state").textContent + $("#p-story").textContent + $("#score").textContent + $("#p-stepno").textContent + $("#cb-extra").textContent);
          if (k === 3) $$("#cands tbody tr").slice(0, 3).forEach((r) => { fire(r, "mouseenter"); fire(r, "mouseleave"); });
        }
      }
    }
    change($("#p-vis"), "100");
  }
  // pictures at the smallest and at a middle visibility: the veil and the range circle
  change($("#p-voyage"), "0"); w.setMethod("mpc_persistence");
  levels.filter((l) => l !== "100").forEach((l) => { change($("#p-vis"), l); w.setStep(Math.floor(+$("#p-slider").max / 2)); png("#map", `${vessel}_map_visibility_${l}.png`); png("#inset", `${vessel}_inset_visibility_${l}.png`); });
  change($("#p-vis"), "100");
  // pictures of one decision per vessel and layer, and of an arrival state
  change($("#p-voyage"), "0"); w.setMethod(vessel === "sailboat" ? "bc_dagger" : "mpc_persistence");
  const mid = Math.floor(+$("#p-slider").max / 2);
  change($("#p-layer"), "weather"); w.setStep(mid); png("#map", vessel + "_map_weather.png"); png("#inset", vessel + "_inset_weather.png");
  fs.writeFileSync(out + "/" + vessel + "_decision.html", "<p>" + $("#p-state").innerHTML + "</p><p>" + $("#p-story").innerHTML + "</p><table>" + $("#cands").innerHTML + "</table><p>" + $("#cands-foot").innerHTML + "</p><table>" + $("#score").innerHTML + "</table>");
  change($("#p-layer"), "value"); png("#map", vessel + "_map_value.png"); png("#inset", vessel + "_inset_value.png"); png("#cbar", vessel + "_cbar.png");
  w.setStep(+$("#p-slider").max); png("#map", vessel + "_map_end.png"); change($("#p-layer"), "weather");
  fire($("#p-play"), "click"); fire($("#p-play"), "click"); fire($("#p-next"), "click"); fire($("#p-prev"), "click"); fire($("#p-first"), "click"); fire($("#p-last"), "click");
}
check("whole page text", doc.body.textContent.replace(/__DATA_JSON__/g, "").slice(0, 0) + $("main").textContent);
console.log("player states visited:", stats.steps, "| tooltips shown:", stats.tips);
console.log(problems.length ? "PROBLEMS (" + problems.length + "):\n" + Array.from(new Set(problems)).slice(0, 25).join("\n") : "NO PROBLEMS FOUND");
process.exit(problems.length ? 1 : 0);
