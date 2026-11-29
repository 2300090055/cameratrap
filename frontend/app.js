/* CamTrap Sentinel — CP1 dashboard (vanilla JS, no build step). Every control calls the FastAPI backend. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const pct = (w) => (w && w.value !== null && w.value !== undefined ? `${fmt(w.value)}%` : "—");
const ci = (w) => (w && w.lo !== null && w.lo !== undefined ? `95% CI ${fmt(w.lo)}–${fmt(w.hi)} · n=${w.n}` : "");
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const state = { catalog: null, run: null, batch: null, filter: "all", files: [], health: null, failures: [], manifestSplit: "", modal: null, cfg: null };
const PAGES = {
  overview: ["Overview", "Camera-Trap Species Detection for Wildlife Conservation"],
  analyze: ["Analyze images", "Upload → empty-frame filter → species classification → decision"],
  reference: ["O2 reference & metrics", "Fine-tuned species classifier on detected animals · mAP / per-class recall"],
  assurance: ["Assurance & failures", "Negative tests NT-1…NT-5, degraded mode, recovery and failure log"],
  evidence: ["Evidence & manifest", "Provenance, partitions, hashes and CP1 charter artefacts"],
  reports: ["Reports", "Exportable CP1 evidence pack"],
  settings: ["Settings & telemetry", "Validated configuration, health and runtime telemetry"],
};

/* ------------------------------------------------------------------ API */
async function api(path, opts = {}) {
  const o = { ...opts, headers: { ...(opts.headers || {}) } };
  if (o.json !== undefined) { o.body = JSON.stringify(o.json); o.headers["Content-Type"] = "application/json"; delete o.json; }
  let res;
  try { res = await fetch(path, o); } catch (e) { throw new Error("Backend unreachable — is `python -m camtrap serve` running?"); }
  const ct = res.headers.get("content-type") || "";
  const body = ct.includes("json") ? await res.json() : await res.text();
  if (!res.ok) {
    let msg = body && body.detail !== undefined ? body.detail : body;
    if (Array.isArray(msg)) msg = msg.map((m) => (typeof m === "string" ? m : m.msg || JSON.stringify(m))).join("; ");
    else if (typeof msg === "object") msg = msg.message || JSON.stringify(msg);
    throw new Error(`${res.status}: ${msg}`);
  }
  return body;
}
function toast(msg, kind = "") {
  const t = document.createElement("div");
  t.className = `toast ${kind}`; t.textContent = msg;
  $("#toasts").appendChild(t);
  setTimeout(() => t.remove(), kind === "error" ? 7000 : 3800);
}
async function withBtn(btn, fn) {
  if (btn) { btn.classList.add("loading"); btn.disabled = true; }
  try { return await fn(); } catch (e) { toast(e.message, "error"); console.error(e); } finally { if (btn) { btn.classList.remove("loading"); btn.disabled = false; } }
}
function download(url) { const a = document.createElement("a"); a.href = url; a.download = ""; document.body.appendChild(a); a.click(); a.remove(); }

/* ------------------------------------------------------------------ routing */
function route() {
  const page = (location.hash || "#overview").slice(1).split("?")[0];
  const p = PAGES[page] ? page : "overview";
  $$(".page").forEach((s) => (s.hidden = s.id !== `page-${p}`));
  $$(".nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === p));
  $("#pageTitle").textContent = PAGES[p][0]; $("#pageSub").textContent = PAGES[p][1];
  $("#sidebar").classList.remove("open");
  ({ overview: loadOverview, analyze: loadAnalyze, reference: loadReference, assurance: loadAssurance, evidence: loadEvidence, reports: loadReports, settings: loadSettings })[p]();
}

/* ------------------------------------------------------------------ health */
async function refreshHealth() {
  const box = $("#healthBox");
  try {
    const h = await api("/api/health");
    state.health = h;
    box.className = `health ${h.status === "ok" ? "ok" : "degraded"}`;
    $("#healthText").textContent = h.status === "ok" ? `Healthy · ${h.detector}` : `Degraded: ${h.degraded.join(", ")}`;
    $("#cfgChip").textContent = `cfg ${h.config_fingerprint}`;
    $("#modelChip").textContent = h.classifier ? `model ${h.classifier}` : "model — (not trained)";
  } catch (e) {
    box.className = "health down"; $("#healthText").textContent = "Backend offline";
  }
}

/* ------------------------------------------------------------------ jobs */
async function runJob(kind, startPath, body) {
  const card = $("#jobCard");
  const { job_id } = await api(startPath, { method: "POST", json: body || {} });
  if (location.hash !== "#overview" && kind === "reproduce") toast("Reference reproduction started — progress on Overview", "ok");
  card.hidden = false; $("#jobTitle").textContent = kind === "reproduce" ? "Reference reproduction (FR-2)" : "Negative-test campaign";
  for (;;) {
    const j = await api(`/api/jobs/${job_id}`);
    $("#jobBar").style.width = `${j.progress}%`; $("#jobPct").textContent = `${j.progress}%`; $("#jobMsg").textContent = j.message;
    if (j.status === "done") { setTimeout(() => (card.hidden = true), 1500); return j.result; }
    if (j.status === "failed") { card.hidden = true; throw new Error(j.error); }
    await new Promise((r) => setTimeout(r, 700));
  }
}
async function doReproduce(btn) {
  await withBtn(btn, async () => {
    $$("[data-action=reproduce]").forEach((b) => (b.disabled = true));
    try {
      const r = await runJob("reproduce", "/api/reproduce");
      toast(`Reference ready: ${r.selected} · run ${r.run_id}`, "ok");
      state.run = null; await refreshHealth(); route();
    } finally { $$("[data-action=reproduce]").forEach((b) => (b.disabled = false)); }
  });
}

async function getRun(force = false) {
  if (state.run && !force) return state.run;
  try { state.run = await api("/api/runs/latest"); } catch { state.run = null; }
  return state.run;
}

/* ------------------------------------------------------------------ charts (SVG) */
const NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs = {}, parent) { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (parent) parent.appendChild(e); return e; }
let tipEl;
function tip(e, html) { if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "svg-tip"; document.body.appendChild(tipEl); } tipEl.innerHTML = html; tipEl.style.display = "block"; tipEl.style.left = `${e.clientX + 12}px`; tipEl.style.top = `${e.clientY + 12}px`; }
function untip() { if (tipEl) tipEl.style.display = "none"; }

/** Horizontal bar chart with optional CI whiskers. rows: [{label, value, lo, hi, color, note}] value in 0..max */
function hbar(el, rows, { max = 100, unit = "%", height = 26 } = {}) {
  el.innerHTML = "";
  const W = Math.max(360, el.clientWidth || 560), L = 110, R = 50, H = rows.length * height + 26;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` }, el);
  const x = (v) => L + ((W - L - R) * Math.max(0, Math.min(max, v))) / max;
  for (let t = 0; t <= max; t += max / 4) {
    svgEl("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 20, class: "grid" }, svg);
    svgEl("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, svg).textContent = `${t}${unit}`;
  }
  rows.forEach((r, i) => {
    const y = i * height + 4;
    svgEl("text", { x: L - 8, y: y + height / 2 + 1, "text-anchor": "end" }, svg).textContent = r.label;
    const b = svgEl("rect", { x: L, y: y + 4, width: Math.max(1, x(r.value ?? 0) - L), height: height - 10, rx: 4, fill: r.color || css("--chart-1") }, svg);
    if (r.lo !== undefined && r.lo !== null) {
      const g = svgEl("g", { stroke: css("--text"), "stroke-width": 1.3, opacity: 0.7 }, svg);
      const cy = y + height / 2 - 1;
      svgEl("line", { x1: x(r.lo), x2: x(r.hi), y1: cy, y2: cy }, g);
      svgEl("line", { x1: x(r.lo), x2: x(r.lo), y1: cy - 4, y2: cy + 4 }, g);
      svgEl("line", { x1: x(r.hi), x2: x(r.hi), y1: cy - 4, y2: cy + 4 }, g);
    }
    svgEl("text", { x: Math.min(W - 4, Math.max(x(r.value ?? 0), x(r.hi ?? 0)) + 6), y: y + height / 2 + 1 }, svg).textContent = r.value === null || r.value === undefined ? "n/a" : `${fmt(r.value)}${unit}`;
    b.addEventListener("mousemove", (e) => tip(e, `<b>${esc(r.label)}</b><br>${fmt(r.value)}${unit}${r.lo !== undefined ? ` (CI ${fmt(r.lo)}–${fmt(r.hi)})` : ""}${r.note ? `<br>${esc(r.note)}` : ""}`));
    b.addEventListener("mouseleave", untip);
  });
}

/** Grouped vertical bars. groups: [{label, values:[v...]}], series: [{name,color}] */
function vbars(el, groups, series, { max, unit = "" } = {}) {
  el.innerHTML = "";
  const W = Math.max(360, el.clientWidth || 560), H = 240, L = 44, B = 36, T = 10;
  const mx = max || Math.max(1, ...groups.flatMap((g) => g.values.filter((v) => v !== null))) * 1.15;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` }, el);
  const y = (v) => H - B - ((H - B - T) * v) / mx;
  for (let i = 0; i <= 4; i++) {
    const v = (mx * i) / 4;
    svgEl("line", { x1: L, x2: W - 6, y1: y(v), y2: y(v), class: "grid" }, svg);
    svgEl("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = fmt(v, v < 10 ? 1 : 0);
  }
  const gw = (W - L - 10) / groups.length, bw = Math.min(28, (gw - 14) / series.length);
  groups.forEach((g, gi) => {
    const x0 = L + gi * gw + (gw - bw * series.length) / 2;
    g.values.forEach((v, si) => {
      if (v === null || v === undefined) return;
      const r = svgEl("rect", { x: x0 + si * bw, y: y(v), width: bw - 3, height: Math.max(0, H - B - y(v)), rx: 3, fill: series[si].color }, svg);
      r.addEventListener("mousemove", (e) => tip(e, `<b>${esc(g.label)}</b> · ${esc(series[si].name)}<br>${fmt(v, 2)}${unit}`));
      r.addEventListener("mouseleave", untip);
    });
    svgEl("text", { x: L + gi * gw + gw / 2, y: H - B + 16, "text-anchor": "middle" }, svg).textContent = g.label;
  });
  const lg = document.createElement("div"); lg.className = "legend";
  lg.innerHTML = series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("");
  el.appendChild(lg);
}

/* ------------------------------------------------------------------ OVERVIEW */
async function loadOverview() {
  const run = await getRun(true);
  refreshEvents();
  const grid = $("#kpiGrid");
  if (!run) {
    grid.innerHTML = `<div class="empty-state">No reference run yet. Click <b>Run reference reproduction</b> (≈40 s on CPU) to train and evaluate the O2 reference.</div>`;
    $("#guardBanner").hidden = true; ["#ovRecall", "#ovTime", "#ovCond"].forEach((s) => ($(s).innerHTML = `<div class="empty-state">Waiting for first run</div>`));
    return;
  }
  const m = run.metrics, k = run.kpi_baseline, g = run.metric_guard;
  const banner = $("#guardBanner");
  banner.hidden = false; banner.className = `banner ${g.decision === "PASS" ? "pass" : "hold"}`;
  banner.innerHTML = `<div>${g.decision === "PASS" ? "✓" : "⚠"}</div><div><b>Metric guard: ${g.decision}</b> — rare-class results are reported separately and cannot be hidden by the aggregate.${g.reasons.length ? `<ul>${g.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}</div>`;
  const cards = [
    ["KPI-1", "Recall on rare species", pct(m.species.rare_recall), ci(m.species.rare_recall), m.species.rare_recall.value, true],
    ["KPI-2", "Empty-frame filter accuracy", pct(m.empty_filter.accuracy), ci(m.empty_filter.accuracy), m.empty_filter.accuracy.value],
    ["KPI-3", "Manual-review time saved", `${fmt(run.time_saved.saved_pct)}%`, `${fmt(run.time_saved.baseline_s / 60)} → ${fmt(run.time_saved.assisted_s / 60)} min for ${run.time_saved.images} images`, run.time_saved.saved_pct],
    ["KPI-4", "Critical-scene silent failure rate", pct(m.operational.critical_scene_failure_rate), ci(m.operational.critical_scene_failure_rate), 100 - (m.operational.critical_scene_failure_rate.value || 0)],
    ["KPI-5", "Cross-condition recall gap", `${fmt(m.cross_condition_gap_pct)} pp`, "max − min species recall over conditions", 100 - m.cross_condition_gap_pct],
    ["KPI-6", "Inference latency p95 (worst cond.)", `${fmt(k["KPI-6 inference latency p95 (ms, worst condition)"])} <small>ms</small>`, `${run.latency.trials_per_condition} warmed trials / condition`, 60],
    ["O2", "Species mAP", `${fmt(m.species.mAP)}%`, `bootstrap CI ${fmt(m.species.mAP_ci95[0])}–${fmt(m.species.mAP_ci95[1])}`, m.species.mAP],
    ["O2", "Macro recall (8 species)", `${fmt(m.species.macro_recall)}%`, `top-1 ${pct(m.species.top1_accuracy)}`, m.species.macro_recall],
  ];
  grid.innerHTML = cards.map(([id, label, val, sub, bar, rare]) => `<div class="kpi ${rare ? "rare" : ""}"><div class="k-id">${id}</div><div class="k-label">${label}</div><div class="k-val">${val}</div><div class="k-ci">${sub}</div><div class="bar" style="width:${Math.max(0, Math.min(100, bar || 0))}%;${rare ? `background:${css("--rare")}` : ""}"></div></div>`).join("");
  const pc = m.species.per_class;
  hbar($("#ovRecall"), Object.entries(pc).map(([c, v]) => ({ label: `${v.rare ? "★ " : ""}${c}`, value: v.recall.value, lo: v.recall.lo, hi: v.recall.hi, color: v.rare ? css("--chart-3") : css("--chart-1"), note: `support ${v.support} · AP ${v.ap}` })));
  const ts = run.time_saved;
  vbars($("#ovTime"), [{ label: "Manual review", values: [ts.baseline_s / 60, null] }, { label: "Assisted (CP1)", values: [null, ts.assisted_s / 60] }],
    [{ name: "manual (min)", color: css("--chart-2") }, { name: "assisted (min)", color: css("--chart-1") }], { unit: " min" });
  $("#ovTime").insertAdjacentHTML("beforeend", `<div class="stats mt">${Object.entries(ts.status_counts).map(([s, n]) => `<div class="stat"><b>${n}</b><span><span class="tag ${s}">${s}</span></span></div>`).join("")}</div>`);
  condTable($("#ovCond"), m);
}
function condTable(el, m) {
  el.innerHTML = `<div class="table-wrap"><table class="tbl"><thead><tr><th>Condition</th><th class="num">Images</th><th class="num">Empty-filter acc.</th><th class="num">Species recall</th><th class="num">Rare recall</th><th class="num">Silent errors</th></tr></thead><tbody>${Object.entries(m.condition_slices).map(([c, s]) => `<tr><td><span class="tag ${c === "day" ? "ok" : "warn"}">${c}</span></td><td class="num">${s.images}</td><td class="num" title="${ci(s.empty_filter_accuracy)}">${pct(s.empty_filter_accuracy)}</td><td class="num" title="${ci(s.species_recall)}">${pct(s.species_recall)}</td><td class="num" title="${ci(m.rare_recall_by_condition[c])}">${pct(m.rare_recall_by_condition[c])} <span class="muted small">(n=${m.rare_recall_by_condition[c].n})</span></td><td class="num">${s.silent_errors ? `<span class="tag fail">${s.silent_errors}</span>` : "0"}</td></tr>`).join("")}</tbody></table></div>`;
}
async function refreshEvents() {
  try {
    const t = await api("/api/telemetry");
    $("#ovEvents").innerHTML = t.events.length ? t.events.map((e) => `<li><span class="lv ${e.level}">${e.level}</span><span class="muted mono">${e.t}</span><span>${esc(e.msg)}</span></li>`).join("") : `<li class="muted">No events yet</li>`;
    return t;
  } catch { return null; }
}

/* ------------------------------------------------------------------ ANALYZE */
async function loadCatalog() {
  if (state.catalog) return state.catalog;
  state.catalog = await api("/api/catalog");
  const c = state.catalog;
  $("#sSpecies").innerHTML = c.species.map((s) => `<option value="${s.name}">${s.name}${s.rare ? " (rare)" : ""}</option>`).join("") + `<option value="">— empty frame —</option>`;
  $("#sCondition").innerHTML = c.conditions.map((x) => `<option>${x}</option>`).join("");
  const sites = Object.entries(c.sites).map(([k, v]) => `<option value="${k}">${k} · ${v}${v === "test" ? " (unseen)" : ""}</option>`).join("");
  $("#sSite").innerHTML = sites; $("#fSite").innerHTML = sites; $("#uploadSite").innerHTML = `<option value="">Camera / site (optional)</option>` + sites;
  $("#sSite").value = "S06"; $("#fSite").value = "S06";
  return c;
}
async function loadAnalyze() {
  await loadCatalog().catch((e) => toast(e.message, "error"));
  refreshBatches();
}
function setFiles(list) {
  state.files = [...list].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|bmp|webp|tiff?)$/i.test(f.name));
  $("#fileList").innerHTML = state.files.slice(0, 40).map((f) => `<span class="tag">${esc(f.name)}</span>`).join("") + (state.files.length > 40 ? `<span class="tag">+${state.files.length - 40} more</span>` : "");
  $("#uploadBtn").disabled = !state.files.length;
  $("#uploadBtn").textContent = `Analyze ${state.files.length} file${state.files.length === 1 ? "" : "s"}`;
}
async function uploadFiles(btn) {
  if (!state.files.length) return;
  await withBtn(btn, async () => {
    const fd = new FormData();
    state.files.forEach((f) => fd.append("files", f, f.name));
    if ($("#uploadSite").value) fd.append("site", $("#uploadSite").value);
    const b = await api("/api/analyze", { method: "POST", body: fd });
    if (b.rejected && b.rejected.length) toast(`${b.rejected.length} file(s) rejected: ${b.rejected.map((r) => r.reason).join(", ")}`, "error");
    toast(`Analyzed ${b.n} images`, "ok");
    setFiles([]); $("#fileInput").value = "";
    showBatch(b); refreshBatches();
  });
}
async function genSample(btn, preset) {
  await withBtn(btn, async () => {
    await loadCatalog();
    const body = preset || { species: $("#sSpecies").value || null, condition: $("#sCondition").value, site: $("#sSite").value, count: Number($("#sCount").value) || 1 };
    const b = await api("/api/sample", { method: "POST", json: body });
    toast(`Sample batch ready (${b.n} frames incl. 8 empty references)`, "ok");
    if (location.hash !== "#analyze") location.hash = "#analyze";
    showBatch(b); refreshBatches();
  });
}
async function analyzeFixture(btn) {
  await withBtn(btn, async () => {
    const b = await api("/api/fixtures/analyze", { method: "POST", json: { site: $("#fSite").value, limit: Number($("#fLimit").value) || 30 } });
    toast(`Analyzed ${b.n} fixture frames from ${b.site}`, "ok");
    showBatch(b); refreshBatches();
  });
}
function showBatch(b) {
  state.batch = b; state.filter = "all";
  $$("#statusFilter button").forEach((x) => x.classList.toggle("on", x.dataset.f === "all"));
  $("#batchPanel").hidden = false;
  $("#batchTitle").textContent = `Batch ${b.id}`;
  $("#batchMeta").textContent = `${b.source} · ${b.created} · ${b.background_model ? "camera background model ✓" : "single-image saliency mode"} · cfg ${b.config}`;
  const ts = b.time_saved, sm = b.summary;
  const withTruth = b.results.filter((r) => r.truth !== undefined);
  let truthStat = "";
  if (withTruth.length) {
    const ok = withTruth.filter((r) => (r.truth === null ? !r.is_animal : r.top_species === r.truth)).length;
    truthStat = `<div class="stat"><b>${ok}/${withTruth.length}</b><span>correct vs. ground truth</span></div>`;
  }
  $("#batchStats").innerHTML = `<div class="stat"><b>${b.n}</b><span>images</span></div>` +
    Object.entries(sm.status_counts).map(([s, n]) => `<div class="stat"><b>${n}</b><span><span class="tag ${s}">${s}</span></span></div>`).join("") +
    `<div class="stat"><b>${fmt(ts.saved_pct)}%</b><span>review time saved (${fmt(ts.saved_s / 60)} min)</span></div>` + truthStat +
    `<div class="stat"><b>${Object.entries(sm.species_counts).map(([k, v]) => `${v}×${k}`).join(", ") || "—"}</b><span>species detected</span></div>`;
  renderGallery();
  $("#batchPanel").scrollIntoView({ behavior: "smooth", block: "start" });
}
function renderGallery() {
  const b = state.batch; if (!b) return;
  const rs = b.results.filter((r) => state.filter === "all" || r.status === state.filter);
  const g = $("#gallery");
  g.innerHTML = rs.length ? "" : `<div class="empty-state">No images with status “${state.filter}”.</div>`;
  rs.forEach((r) => {
    const t = document.createElement("div"); t.className = "tile";
    const truth = r.truth !== undefined ? (r.truth === null ? (!r.is_animal ? `<span class="truth-ok">✓ truth: empty</span>` : `<span class="truth-bad">✗ truth: empty</span>`) : (r.top_species === r.truth ? `<span class="truth-ok">✓ truth: ${esc(r.truth)}</span>` : `<span class="truth-bad">✗ truth: ${esc(r.truth)}</span>`)) : "";
    const reason = r.detections.map((d) => d.abstain_reason).filter(Boolean)[0];
    t.innerHTML = `<div class="imgbox"><canvas></canvas></div><div class="meta"><div class="row"><span class="sp">${r.top_species ? esc(r.top_species) : r.is_animal ? "animal" : "empty"}</span><span class="tag ${r.status}">${r.status}</span></div><div class="row"><span class="name">${esc(r.image_id)}</span><span class="muted small">${r.top_species ? fmt(r.top_species_conf * 100, 0) + "%" : ""}</span></div>${reason ? `<div class="small muted">↳ ${esc(reason)}</div>` : ""}${r.flags.length ? `<div>${r.flags.map((f) => `<span class="tag warn">${esc(f)}</span>`).join(" ")}</div>` : ""}${r.human_label !== undefined ? `<div class="small">👤 reviewed: <b>${esc(r.human_label)}</b></div>` : ""}${truth}</div>`;
    g.appendChild(t);
    const img = new Image(); img.src = r.image_url;
    img.onload = () => drawFrame(t.querySelector("canvas"), img, r, { boxes: true });
    t.addEventListener("click", () => openDetail(r));
  });
}
function drawFrame(cv, img, r, { boxes = true, heat = null } = {}) {
  cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  const ctx = cv.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const W = cv.width, H = cv.height, lw = Math.max(2, W / 160);
  if (heat) {
    const [x0, y0, x1, y1] = heat.crop_box_px, n = heat.grid, cw = (x1 - x0) / n, ch = (y1 - y0) / n;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const v = heat.heat[i][j]; if (v <= 0.02) continue;
      ctx.fillStyle = `rgba(255, ${Math.round(200 - 170 * v)}, 0, ${0.15 + 0.5 * v})`;
      ctx.fillRect(x0 + j * cw, y0 + i * ch, cw, ch);
    }
    ctx.strokeStyle = heat.status === "indicative" ? "#facc15" : "#ef4444"; ctx.setLineDash([6, 4]); ctx.lineWidth = lw;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.setLineDash([]);
  }
  if (!boxes) return;
  r.detections.forEach((d) => {
    const [x, y, w, h] = d.bbox;
    const col = d.abstained ? "#f59e0b" : d.rare ? "#a78bfa" : "#22c55e";
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.strokeRect(x * W, y * H, w * W, h * H);
    const label = `${d.species || "animal"} ${Math.round((d.species ? d.species_conf : d.conf) * 100)}%${d.abstained ? " ?" : ""}`;
    ctx.font = `600 ${Math.max(11, W / 30)}px Inter, sans-serif`;
    const tw = ctx.measureText(label).width + 8, th = Math.max(15, W / 24);
    const ly = y * H - th < 0 ? y * H : y * H - th;
    ctx.fillStyle = col; ctx.fillRect(x * W - lw / 2, ly, tw, th);
    ctx.fillStyle = "#0b1310"; ctx.fillText(label, x * W + 4, ly + th * 0.75);
  });
}
function openDetail(r) {
  state.modal = { r, heat: null, img: null };
  $("#modal").hidden = false; $("#mTitle").textContent = r.image_id; $("#mHeat").checked = false; $("#mHeat").disabled = true; $("#mBoxes").checked = true;
  $("#mExplainInfo").textContent = ""; $("#mExplain").disabled = !r.detections.length;
  const img = new Image(); img.src = r.image_url;
  img.onload = () => { state.modal.img = img; redrawModal(); };
  const q = r.quality || {};
  const labels = state.catalog ? state.catalog.species.map((s) => s.name) : [];
  $("#mDetail").innerHTML = `
    <div class="row gap wrap"><span class="tag ${r.status}">${r.status}</span>${r.flags.map((f) => `<span class="tag warn">${esc(f)}</span>`).join("")}${r.truth !== undefined ? `<span class="tag">truth: ${esc(r.truth ?? "empty")}</span>` : ""}</div>
    <div class="muted">${esc(r.status_help)}</div>
    <div class="det-card"><h4>Scene quality (NT-2 envelope)</h4><div class="kv"><span class="k">Brightness</span><span class="v">${fmt(q.brightness)}</span><span class="k">Chroma</span><span class="v">${fmt(q.chroma)} ${q.chroma < 2 ? "(IR / greyscale)" : ""}</span><span class="k">Sharpness</span><span class="v">${fmt(q.sharpness)}</span><span class="k">In envelope</span><span class="v">${q.in_envelope ? "yes" : "<b>no</b> — degraded"}</span></div></div>
    ${r.detections.length ? r.detections.map((d, i) => `<div class="det-card"><div class="row between"><h4>Detection ${i + 1} · conf ${fmt(d.conf * 100, 0)}%</h4>${d.abstained ? `<span class="tag review">abstained: ${esc(d.abstain_reason)}</span>` : `<span class="tag auto">accepted</span>`}</div>
      ${(d.top3 || []).map((t) => `<div class="pbar ${state.catalog && state.catalog.rare.includes(t.species) ? "rare" : ""}"><span>${esc(t.species)}</span><div class="track"><div class="fill" style="width:${t.p * 100}%"></div></div><span class="mono">${fmt(t.p * 100, 1)}%</span></div>`).join("") || `<div class="muted small">No species model (degraded mode)</div>`}
      <div class="kv mt"><span class="k">BBox (norm xywh)</span><span class="v mono">${d.bbox.map((v) => fmt(v, 3)).join(", ")}</span><span class="k">OOD score</span><span class="v">${d.ood_score !== undefined ? fmt(d.ood_score, 2) + (d.ood_score > 1 ? " — out of distribution" : "") : "—"}</span><span class="k">Occlusion</span><span class="v">${fmt(d.occlusion * 100, 0)}%</span></div></div>`).join("") : `<div class="det-card muted">No animal detections above threshold.</div>`}
    <div class="det-card"><h4>Human review (retained as evidence)</h4><div class="row gap wrap"><select class="input" id="mLabel"><option value="">— choose label —</option>${labels.map((l) => `<option ${r.human_label === l ? "selected" : ""}>${l}</option>`).join("")}<option value="empty">empty</option><option value="unknown">unknown</option></select><button class="btn primary sm" id="mConfirm">Save review</button>${r.top_species ? `<button class="btn sm" id="mAccept">Accept “${esc(r.top_species)}”</button>` : ""}</div>${r.human_label !== undefined ? `<div class="small muted mt">Last review: ${esc(r.human_label)} by ${esc(r.reviewed_by)} at ${esc(r.reviewed_at)}</div>` : ""}</div>
    <div class="det-card"><h4>Latency & versions</h4><div class="kv"><span class="k">Total</span><span class="v">${fmt(r.latency_ms.total, 1)} ms</span><span class="k">Detect / classify</span><span class="v">${fmt(r.latency_ms.detect, 1)} / ${fmt(r.latency_ms.classify, 1)} ms</span>${r.versions ? `<span class="k">Detector</span><span class="v mono">${esc(r.versions.detector)}</span><span class="k">Classifier</span><span class="v mono">${esc(r.versions.classifier)}</span><span class="k">Config</span><span class="v mono">${esc(r.versions.config)}</span>` : ""}</div></div>`;
  const save = async (label, btn) => withBtn(btn, async () => {
    if (!label) throw new Error("Choose a label first");
    const upd = await api(`/api/batches/${state.batch.id}/review`, { method: "POST", json: { image_id: r.image_id, label } });
    const i = state.batch.results.findIndex((x) => x.image_id === r.image_id); state.batch.results[i] = upd;
    toast(`Saved review: ${label}`, "ok"); renderGallery(); openDetail(upd);
  });
  $("#mConfirm").onclick = (e) => save($("#mLabel").value, e.currentTarget);
  if ($("#mAccept")) $("#mAccept").onclick = (e) => save(r.top_species, e.currentTarget);
}
function redrawModal() {
  const m = state.modal; if (!m || !m.img) return;
  drawFrame($("#mCanvas"), m.img, m.r, { boxes: $("#mBoxes").checked, heat: $("#mHeat").checked ? m.heat : null });
}
async function explainTop(btn) {
  const m = state.modal; if (!m || !state.batch) return;
  await withBtn(btn, async () => {
    const idx = m.r.detections.reduce((bi, d, i, a) => (d.conf > a[bi].conf ? i : bi), 0);
    const h = await api("/api/explain", { method: "POST", json: { batch_id: state.batch.id, image_id: m.r.image_id, det_index: idx } });
    m.heat = h; $("#mHeat").disabled = false; $("#mHeat").checked = true; redrawModal();
    $("#mExplainInfo").innerHTML = `<span class="tag ${h.status === "indicative" ? "ok" : "fail"}">${h.status}</span> target <b>${esc(h.target)}</b> · on-object attribution ${fmt(h.on_object_fraction * 100, 0)}% · ${esc(h.disclaimer)}`;
  });
}
async function refreshBatches() {
  try {
    const bs = await api("/api/batches");
    $("#batchTable tbody").innerHTML = bs.length ? bs.map((b) => `<tr class="click" data-bid="${b.id}"><td class="mono">${b.id}</td><td>${esc(b.created)}</td><td>${esc(b.source)}</td><td class="num">${b.n}</td><td>${Object.entries(b.summary.status_counts).map(([s, n]) => `<span class="tag ${s}">${s} ${n}</span>`).join(" ")}</td><td class="num">${fmt(b.time_saved.saved_pct)}%</td><td><button class="btn sm" data-open="${b.id}">Open</button></td></tr>`).join("") : `<tr><td colspan="7" class="muted">No batches yet — upload images or generate a sample.</td></tr>`;
  } catch (e) { toast(e.message, "error"); }
}

/* ------------------------------------------------------------------ REFERENCE */
async function loadReference() {
  const run = await getRun(true);
  const ids = ["#cmpTable", "#cmpTest", "#apChart", "#confusion", "#emptyBox", "#latChart", "#rareCond"];
  if (!run) { ids.forEach((s) => ($(s).innerHTML = `<div class="empty-state">Run the reproduction to populate.</div>`)); $("#runMeta").innerHTML = ""; return; }
  const m = run.metrics, sel = run.selection;
  $("#runMeta").innerHTML = [`run <b class="mono">${run.run_id}</b>`, `selected <b>${sel.selected}</b>`, `bundle <span class="mono">${run.bundle.checksum}</span>`, `detector ${run.bundle.detector}`, `config <span class="mono">${run.bundle.config_fingerprint}</span>`, `oracle ${run.oracle.agree ? `<span class="tag ok">agrees</span>` : `<span class="tag fail">DISAGREES</span>`}`, `${run.n_detected_training_crops} detected-animal training crops`, `corpus <span class="mono">${run.bundle.corpus_sha256.slice(0, 12)}</span>`].map((x) => `<span class="chip">${x}</span>`).join("");
  const cmp = sel.comparison;
  $("#cmpTable").innerHTML = `<div class="table-wrap"><table class="tbl"><thead><tr><th>Approach</th><th class="num">Top-1</th><th class="num">Macro recall</th><th class="num">Rare recall</th><th class="num">Train s</th><th class="num">ms/crop</th><th class="num">Size KB</th></tr></thead><tbody>${Object.entries(cmp).map(([a, c]) => `<tr><td><b>${a}</b> ${a === sel.selected ? `<span class="tag ok">selected</span>` : ""}</td><td class="num">${fmt(c.val_top1)}</td><td class="num">${fmt(c.val_macro_recall)}</td><td class="num">${fmt(c.val_rare_recall)}</td><td class="num">${fmt(c.train_seconds, 3)}</td><td class="num">${fmt(c.infer_ms_per_crop, 3)}</td><td class="num">${fmt(c.model_kb)}</td></tr>`).join("")}</tbody></table></div>`;
  $("#cmpRule").textContent = `Trade-off rule (ADR-002): ${sel.rule}. Test sites S06/S07 were not used for selection.`;
  const all = run.metrics_all_approaches, names = Object.keys(all);
  vbars($("#cmpTest"), [["mAP", "mAP"], ["Macro recall", "macro_recall"], ["Rare recall", "rare_recall"], ["Top-1", "top1"], ["Empty acc.", "empty_filter_accuracy"]].map(([l, k]) => ({ label: l, values: names.map((n) => all[n][k]) })),
    names.map((n, i) => ({ name: n + (n === sel.selected ? " (selected)" : ""), color: [css("--chart-1"), css("--chart-2"), css("--chart-3")][i] })), { max: 100, unit: "%" });
  const pc = m.species.per_class;
  $("#mapLabel").textContent = `mAP ${fmt(m.species.mAP)}% (CI ${fmt(m.species.mAP_ci95[0])}–${fmt(m.species.mAP_ci95[1])})`;
  vbars($("#apChart"), Object.entries(pc).map(([c, v]) => ({ label: (v.rare ? "★" : "") + c.replace("_", " "), values: [v.ap === null ? null : v.ap * 100, v.recall.value] })),
    [{ name: "AP (%)", color: css("--chart-2") }, { name: "Recall (%)", color: css("--chart-1") }], { max: 100, unit: "%" });
  // confusion
  const cf = m.species.confusion, mx = Math.max(1, ...cf.matrix.flat());
  $("#confusion").innerHTML = `<table><tr><th></th>${cf.cols.map((c) => `<th class="rot">${c === "__missed__" ? "missed" : c}</th>`).join("")}</tr>${cf.rows.map((r, i) => `<tr><th style="text-align:right">${r}</th>${cf.matrix[i].map((v, j) => { const diag = cf.cols[j] === r; const a = v / mx; return `<td title="truth ${r} → ${cf.cols[j]}: ${v}" style="background:${v ? (diag ? `rgba(22,163,74,${0.15 + 0.75 * a})` : `rgba(220,38,38,${0.15 + 0.7 * a})`) : "transparent"};color:${a > 0.55 ? "#fff" : "inherit"}">${v || ""}</td>`; }).join("")}</tr>`).join("")}</table>`;
  const ef = m.empty_filter, c = ef.confusion;
  $("#emptyBox").innerHTML = `<div class="stats"><div class="stat"><b>${pct(ef.accuracy)}</b><span>accuracy · ${ci(ef.accuracy)}</span></div><div class="stat"><b>${pct(ef.animal_recall)}</b><span>animal-frame recall</span></div><div class="stat"><b>${pct(ef.empty_precision)}</b><span>“empty” precision</span></div><div class="stat"><b>${fmt(ef.detector_ap50 * 100)}%</b><span>detector AP@0.5</span></div></div>
    <div class="table-wrap"><table class="tbl"><thead><tr><th></th><th class="num">Predicted animal</th><th class="num">Predicted empty</th></tr></thead><tbody><tr><td>Truth animal</td><td class="num">${c.tp}</td><td class="num">${c.fn ? `<span class="tag fail">${c.fn}</span>` : 0}</td></tr><tr><td>Truth empty</td><td class="num">${c.fp}</td><td class="num">${c.tn}</td></tr></tbody></table></div>
    <p class="muted small">Missed animals under night/blur are routed to <span class="tag empty_review">empty_review</span>, not silently discarded.</p>`;
  const lat = run.latency.per_condition;
  vbars($("#latChart"), Object.entries(lat).map(([k, v]) => ({ label: k, values: [v.p50, v.p95, v.p99] })), [{ name: "p50", color: css("--chart-1") }, { name: "p95", color: css("--chart-2") }, { name: "p99", color: css("--chart-3") }], { unit: " ms" });
  hbar($("#rareCond"), Object.entries(m.rare_recall_by_condition).map(([k, v]) => ({ label: `${k} (n=${v.n})`, value: v.value, lo: v.lo, hi: v.hi, color: css("--chart-3") })));
}

/* ------------------------------------------------------------------ ASSURANCE */
async function loadAssurance() {
  try { renderNT(await api("/api/negative-tests/latest")); } catch { $("#ntGrid").innerHTML = `<div class="empty-state">Negative tests not run yet — click <b>Run negative tests</b>.</div>`; }
  const run = await getRun();
  if (run) {
    const o = run.metrics.operational;
    $("#safetyBox").innerHTML = `<div class="stats">${[["Silent error rate", o.silent_error_rate], ["Critical-scene silent failures", o.critical_scene_failure_rate], ["Critical-scene raw error (before abstention)", o.critical_scene_raw_error_rate], ["Abstention rate (animal frames)", o.abstention_rate], ["Auto-label precision", o.auto_label_precision]].map(([l, w]) => `<div class="stat"><b>${pct(w)}</b><span>${l}<br>${ci(w)}</span></div>`).join("")}</div><p class="muted small">Abstention converts raw classifier errors under night/blur/occlusion and on rare species into explicit human-review work instead of silent mislabels (NFR-2).</p>`;
  } else $("#safetyBox").innerHTML = `<div class="empty-state">Run the reproduction first.</div>`;
  try {
    state.failures = await api("/api/runs/latest/failures");
    const kinds = [...new Set(state.failures.map((f) => f.kind))], conds = [...new Set(state.failures.map((f) => f.condition))];
    $("#flKind").innerHTML = `<option value="">All kinds (${state.failures.length})</option>` + kinds.map((k) => `<option>${k}</option>`).join("");
    $("#flCond").innerHTML = `<option value="">All conditions</option>` + conds.map((k) => `<option>${k}</option>`).join("");
    renderFailures();
  } catch { $("#flTable tbody").innerHTML = `<tr><td colspan="10" class="muted">No failure log yet.</td></tr>`; }
}
function renderFailures() {
  const k = $("#flKind").value, c = $("#flCond").value;
  const rows = state.failures.filter((f) => (!k || f.kind === k) && (!c || f.condition === c));
  $("#flTable tbody").innerHTML = rows.length ? rows.map((f) => `<tr><td><img class="thumb" loading="lazy" src="/api/fixtures/image/${encodeURIComponent(f.image_id)}" alt=""></td><td class="mono">${f.image_id}</td><td>${f.site}</td><td><span class="tag warn">${f.condition}</span></td><td><span class="tag ${f.kind.startsWith("SILENT") ? "fail" : "review"}">${esc(f.kind)}</span></td><td>${esc(f.expected ?? "empty")}</td><td>${esc(f.observed ?? "—")}</td><td class="num">${fmt(f.confidence * 100, 0)}%</td><td><span class="tag ${f.status}">${f.status}</span></td><td>${(f.flags || []).join(", ")}</td></tr>`).join("") : `<tr><td colspan="10" class="muted">No matching failures.</td></tr>`;
}
function renderNT(rep) {
  $("#ntGrid").innerHTML = `<div class="banner ${rep.passed === rep.total ? "pass" : "bad"}" style="grid-column:1/-1">${rep.passed === rep.total ? "✓" : "✗"} ${rep.passed}/${rep.total} negative tests passed · ${esc(rep.created)}</div>` +
    rep.tests.map((t) => `<div class="nt ${t.passed ? "pass" : "fail"}"><div class="row between"><span class="t">${t.id}</span><span class="tag ${t.passed ? "pass" : "fail"}">${t.passed ? "PASS" : "FAIL"}</span></div><div><b>${esc(t.title)}</b></div><dl><dt>Expected safe behaviour</dt><dd>${esc(t.expected)}</dd><dt>Observed</dt><dd>${esc(t.observed)}</dd><dt>Recovery</dt><dd>bundle <span class="mono">${t.recovery.restored_bundle}</span> restored in ${t.recovery.recovery_seconds}s · rerun ${t.recovery.rerun_ok ? "consistent" : "INCONSISTENT"}</dd><dt>Residual risk</dt><dd>${esc(t.residual_risk)}</dd></dl></div>`).join("");
}

/* ------------------------------------------------------------------ EVIDENCE */
async function loadEvidence() {
  loadDocs();
  try {
    const m = await api(`/api/manifest?split=${state.manifestSplit}&limit=1000`);
    const sc = m.split_counts;
    $("#manifestMeta").innerHTML = [["Schema", m.schema], ["Dataset", `${m.dataset.name} v${m.dataset.version} (seed ${m.dataset.seed})`], ["Source", m.source_url], ["Access date", m.access_date], ["Licence", m.licence], ["Custodian", m.custodian], ["Partition rule", m.partition_rule], ["Splits", Object.entries(sc).map(([k, v]) => `${k}: ${v.images} (${v.animals} animal / ${v.empty} empty)`).join(" · ")], ["Transformations", m.transformations.join("; ")], ["Corpus SHA-256", `<span class="mono">${m.corpus_sha256}</span>`]].map(([k, v]) => `<span class="k">${k}</span><span class="v">${typeof v === "string" && v.startsWith("<") ? v : esc(v)}</span>`).join("");
    $("#manTable tbody").innerHTML = m.items.map((i) => `<tr><td><img class="thumb" loading="lazy" src="/api/fixtures/image/${i.id}" alt=""></td><td class="mono">${i.id}</td><td>${i.site}</td><td><span class="tag ${i.split === "test" ? "rare" : ""}">${i.split}</span></td><td>${i.condition}</td><td>${i.labels.length ? i.labels.map((l) => `<span class="tag">${l}</span>`).join(" ") : `<span class="muted">empty</span>`}</td><td class="mono small" title="${i.sha256}">${i.sha256.slice(0, 16)}…</td><td class="small">${i.used_by.join(", ")}</td></tr>`).join("");
  } catch (e) {
    $("#manifestMeta").innerHTML = `<span class="k">Status</span><span class="v">${esc(e.message)}</span>`;
    $("#manTable tbody").innerHTML = `<tr><td colspan="8" class="muted">Manifest not generated — run the reference reproduction.</td></tr>`;
  }
}
async function loadDocs() {
  try {
    const docs = await api("/api/docs-list");
    $("#docList").innerHTML = docs.map((d) => `<button data-doc="${d.name}"><span>${esc(d.title)}</span><span class="muted mono small">${d.name}</span></button>`).join("");
  } catch (e) { $("#docList").innerHTML = `<div class="muted">${esc(e.message)}</div>`; }
}
function md2html(md) {
  const lines = md.split("\n"); let out = "", inT = false, inL = false, inC = false, headerDone = false;
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\[([^\]]+)\]\((https?:[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  for (const line of lines) {
    if (line.startsWith("```")) { out += inC ? "</pre>" : "<pre>"; inC = !inC; continue; }
    if (inC) { out += esc(line) + "\n"; continue; }
    if (line.trim().startsWith("|")) {
      const cells = line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      if (cells.every((c) => /^:?-+:?$/.test(c))) { headerDone = true; continue; }
      if (!inT) { out += "<table>"; inT = true; headerDone = false; out += `<tr>${cells.map((c) => `<th>${inline(c)}</th>`).join("")}</tr>`; continue; }
      out += `<tr>${cells.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`; continue;
    }
    if (inT) { out += "</table>"; inT = false; }
    if (/^\s*[-*] /.test(line)) { if (!inL) { out += "<ul>"; inL = true; } out += `<li>${inline(line.replace(/^\s*[-*] /, ""))}</li>`; continue; }
    if (inL) { out += "</ul>"; inL = false; }
    const h = line.match(/^(#{1,4}) (.*)/);
    if (h) out += `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`;
    else if (line.startsWith("> ")) out += `<blockquote>${inline(line.slice(2))}</blockquote>`;
    else if (line.trim()) out += `<p>${inline(line)}</p>`;
  }
  if (inT) out += "</table>"; if (inL) out += "</ul>"; if (inC) out += "</pre>";
  return out;
}
async function openDoc(name) {
  const txt = await api(`/api/docs-file/${encodeURIComponent(name)}`);
  $("#docViewer").hidden = false; $("#docTitle").textContent = name; $("#docBody").innerHTML = md2html(txt);
  $("#docViewer").scrollIntoView({ behavior: "smooth" });
}

/* ------------------------------------------------------------------ REPORTS */
async function loadReports() {
  try {
    const rs = await api("/api/reports");
    $("#repTable tbody").innerHTML = rs.length ? rs.map((r) => `<tr><td class="mono">${r.name}</td><td class="num">${(r.bytes / 1024).toFixed(1)} KB</td><td>${r.modified}</td><td><div class="row gap"><button class="btn sm" data-dl="${r.name}">⇩ Download</button>${/\.(html|md|json|csv)$/.test(r.name) ? `<a class="btn sm" target="_blank" href="/api/reports/${r.name}?inline=true">View ↗</a>` : ""}</div></td></tr>`).join("") : `<tr><td colspan="4" class="muted">No reports yet — click Generate reports.</td></tr>`;
  } catch (e) { toast(e.message, "error"); }
  const run = await getRun();
  if (!run) { $("#baselineBox").innerHTML = `<div class="empty-state">Run the reproduction first.</div>`; $("#resBox").innerHTML = ""; return; }
  const k = run.kpi_baseline, tg = k["CP2 targets"];
  $("#baselineBox").innerHTML = `<div class="table-wrap"><table class="tbl"><thead><tr><th>KPI</th><th class="num">O2 baseline</th><th>CP2 pass rule</th></tr></thead><tbody>${Object.entries(k).filter(([n]) => n !== "CP2 targets").map(([n, v]) => { const id = (n.match(/^KPI-\d/) || [""])[0]; return `<tr><td>${esc(n)}</td><td class="num">${typeof v === "object" ? `${fmt(v.value)}% <span class="muted small">[${fmt(v.lo)}, ${fmt(v.hi)}]</span>` : fmt(v, 2)}</td><td class="small">${esc(tg[id] || "")}</td></tr>`; }).join("")}</tbody></table></div>`;
  $("#resBox").innerHTML = Object.entries(run.resource_profile).map(([a, b]) => `<span class="k">${a.replaceAll("_", " ")}</span><span class="v ${typeof b === "object" ? "mono small" : ""}">${esc(typeof b === "object" ? Object.entries(b).map(([x, y]) => `${x} ${y}`).join(" · ") : b)}</span>`).join("");
}

/* ------------------------------------------------------------------ SETTINGS */
const CFG_HELP = {
  detector_backend: ["Detector backend", "auto tries MegaDetector, falls back to lightweight", ["auto", "megadetector", "lightweight"]],
  det_conf_threshold: ["Detection confidence threshold", "MegaDetector-style animal threshold (0–1)"],
  min_box_area_frac: ["Min box area (fraction)", "smaller boxes are ignored"],
  diff_threshold: ["Background-diff threshold", "lightweight detector, 0–255"],
  classifier_approach: ["Classifier approach", "auto = documented trade-off rule", ["auto", "linear_probe", "mlp_finetune", "torch_efficientnet"]],
  abstain_threshold: ["Abstain below confidence", "NT-1 safe behaviour"],
  rare_abstain_threshold: ["Rare-species abstain threshold", "must be ≥ abstain threshold"],
  rare_candidate_p: ["Rare top-3 candidate p", "rare species in top-3 above this → review"],
  rare_always_review: ["Rare sightings always reviewed", "high-value records are human-confirmed", ["true", "false"]],
  night_brightness: ["Night brightness limit", "below → night flag (NT-2)"],
  blur_laplacian_var: ["Blur sharpness limit", "Laplacian variance below → blur flag"],
  occlusion_frac: ["Occlusion fraction limit", "crop occlusion above → review"],
  manual_seconds_per_image: ["Manual review s / image", "AC-1 time model"],
  verify_seconds_per_image: ["Verify s / image", "quick confirmation of an auto label"],
  seed: ["Seed", "reproducibility"],
};
async function loadSettings() {
  try {
    const c = await api("/api/config"); state.cfg = c;
    $("#cfgFp").textContent = `fingerprint ${c.fingerprint}`;
    $("#cfgForm").innerHTML = Object.entries(CFG_HELP).map(([k, [label, hint, opts]]) => {
      const v = c.config[k];
      const input = opts ? `<select class="input" name="${k}">${opts.map((o) => `<option ${String(v) === o ? "selected" : ""}>${o}</option>`).join("")}</select>` : `<input class="input" name="${k}" type="number" step="any" value="${v}">`;
      return `<label>${label}${input}<span class="hint">${hint} · default ${c.defaults[k]}</span></label>`;
    }).join("");
  } catch (e) { toast(e.message, "error"); }
  refreshTelemetry();
}
async function refreshTelemetry() {
  const t = await refreshEvents();
  if (t) $("#telBox").innerHTML = [["Requests", t.requests], ["Errors", t.errors], ["Images analysed", t.images_analyzed], ["Uptime", `${fmt(t.uptime_s / 60)} min`], ["Analyse latency p50 / p95 / p99", `${fmt(t.latency_ms.p50)} / ${fmt(t.latency_ms.p95)} / ${fmt(t.latency_ms.p99)} ms (n=${t.latency_ms.n})`]].map(([k, v]) => `<span class="k">${k}</span><span class="v">${v}</span>`).join("");
  try { $("#healthOut").textContent = JSON.stringify(await api("/api/health"), null, 2); } catch (e) { $("#healthOut").textContent = e.message; }
}
async function saveConfig(btn) {
  await withBtn(btn, async () => {
    const body = {};
    $$("#cfgForm [name]").forEach((el) => {
      const k = el.name; let v = el.value;
      if (k === "rare_always_review") v = v === "true";
      else if (!["detector_backend", "classifier_approach"].includes(k)) { v = Number(v); if (k === "seed") v = Math.round(v); }
      body[k] = v;
    });
    const r = await api("/api/config", { method: "PUT", json: body });
    toast(`Configuration saved · ${r.fingerprint}`, "ok"); refreshHealth(); loadSettings();
  });
}

/* ------------------------------------------------------------------ wiring */
function wire() {
  window.addEventListener("hashchange", route);
  $("#menuBtn").onclick = () => $("#sidebar").classList.toggle("open");
  $("#themeToggle").onclick = () => {
    const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const nx = cur === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = nx;
    try { localStorage.setItem("camtrap-theme", nx); } catch {}
    route();
  };
  document.addEventListener("click", (e) => {
    const a = e.target.closest("[data-action]");
    if (a) {
      const act = a.dataset.action;
      if (act === "reproduce") doReproduce(a);
      if (act === "quick-sample") genSample(a, { species: "leopard", condition: "day", site: "S06", count: 4 });
      if (act === "refresh-telemetry") refreshTelemetry();
    }
    const ex = e.target.closest("[data-export]");
    if (ex && state.batch) download(`/api/batches/${state.batch.id}/export?fmt=${ex.dataset.export}`);
    const op = e.target.closest("[data-bid]");
    if (op) withBtn(null, async () => showBatch(await api(`/api/batches/${op.dataset.bid}`)));
    const dl = e.target.closest("[data-dl]");
    if (dl) download(`/api/reports/${dl.dataset.dl}`);
    const doc = e.target.closest("[data-doc]");
    if (doc) openDoc(doc.dataset.doc).catch((er) => toast(er.message, "error"));
  });
  // upload
  const dz = $("#dropZone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("over"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); setFiles(e.dataTransfer.files); });
  $("#fileInput").addEventListener("change", (e) => setFiles(e.target.files));
  $("#uploadBtn").onclick = (e) => uploadFiles(e.currentTarget);
  $("#sampleBtn").onclick = (e) => genSample(e.currentTarget);
  $("#fixtureBtn").onclick = (e) => analyzeFixture(e.currentTarget);
  $("#refreshBatches").onclick = refreshBatches;
  $$("#statusFilter button").forEach((b) => (b.onclick = () => { state.filter = b.dataset.f; $$("#statusFilter button").forEach((x) => x.classList.toggle("on", x === b)); renderGallery(); }));
  $("#deleteBatch").onclick = (e) => withBtn(e.currentTarget, async () => {
    if (!state.batch) return;
    await api(`/api/batches/${state.batch.id}`, { method: "DELETE" });
    toast(`Deleted ${state.batch.id}`, "ok"); state.batch = null; $("#batchPanel").hidden = true; refreshBatches();
  });
  // modal
  $("#mClose").onclick = () => { $("#modal").hidden = true; state.modal = null; };
  $("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") $("#mClose").click(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#modal").hidden) $("#mClose").click(); });
  $("#mBoxes").onchange = redrawModal; $("#mHeat").onchange = redrawModal;
  $("#mExplain").onclick = (e) => explainTop(e.currentTarget);
  // assurance
  $("#runNT").onclick = (e) => withBtn(e.currentTarget, async () => {
    location.hash === "#assurance" || (location.hash = "#assurance");
    const card = $("#jobCard"); $("#page-assurance").prepend(card);
    try { const rep = await runJob("negative-tests", "/api/negative-tests"); renderNT(rep); toast(`Negative tests: ${rep.passed}/${rep.total} passed`, rep.passed === rep.total ? "ok" : "error"); }
    finally { $("#page-overview").insertBefore(card, $("#page-overview").children[2]); }
  });
  $("#flKind").onchange = renderFailures; $("#flCond").onchange = renderFailures;
  $("#faultBtn").onclick = (e) => withBtn(e.currentTarget, async () => { const r = await api("/api/model/simulate-fault", { method: "POST" }); $("#drillOut").textContent = `DEGRADED: ${JSON.stringify(r, null, 2)}\n\nAnalyse a sample now: animal frames are routed to manual review (detection-only).`; toast("Model fault simulated — degraded mode active", "error"); refreshHealth(); });
  $("#restoreBtn").onclick = (e) => withBtn(e.currentTarget, async () => { const r = await api("/api/model/clear-fault", { method: "POST" }); $("#drillOut").textContent = `RECOVERED in ${r.recovery_seconds}s\nloaded=${r.loaded} degraded=${JSON.stringify(r.degraded)}\nbundle=${r.bundle ? r.bundle.classifier + "@" + r.bundle.checksum : "none"}`; toast(r.loaded ? "Accepted bundle restored" : "Restore failed — no bundle", r.loaded ? "ok" : "error"); refreshHealth(); });
  // evidence
  $("#verifyBtn").onclick = (e) => withBtn(e.currentTarget, async () => { const r = await api("/api/manifest/verify", { method: "POST" }); $("#verifyOut").hidden = false; $("#verifyOut").textContent = `${r.ok ? "✓ All" : "✗"} ${r.checked} files checked · ${r.n_mismatched} mismatched\n${r.mismatched.join("\n")}`; toast(r.ok ? "Manifest hashes verified" : `${r.n_mismatched} hash mismatches`, r.ok ? "ok" : "error"); });
  $("#validateBtn").onclick = (e) => withBtn(e.currentTarget, async () => { const r = await api("/api/dataset/validate"); $("#verifyOut").hidden = false; $("#verifyOut").textContent = JSON.stringify(r, null, 2); toast(r.ok ? "Corpus passes all quality gates" : "Corpus validation failed", r.ok ? "ok" : "error"); });
  $$("#splitFilter button").forEach((b) => (b.onclick = () => { state.manifestSplit = b.dataset.s; $$("#splitFilter button").forEach((x) => x.classList.toggle("on", x === b)); loadEvidence(); }));
  $("#closeDoc").onclick = () => ($("#docViewer").hidden = true);
  // reports
  $("#genReports").onclick = (e) => withBtn(e.currentTarget, async () => { const r = await api("/api/reports", { method: "POST" }); toast(`Generated ${r.files.length} report files`, "ok"); loadReports(); });
  // settings
  $("#saveCfg").onclick = (e) => saveConfig(e.currentTarget);
  $("#resetCfg").onclick = (e) => withBtn(e.currentTarget, async () => { await api("/api/config/reset", { method: "POST" }); toast("Defaults restored", "ok"); refreshHealth(); loadSettings(); });
}

(function init() {
  try { const t = localStorage.getItem("camtrap-theme"); if (t) document.documentElement.dataset.theme = t; } catch {}
  wire(); refreshHealth(); route();
  setInterval(refreshHealth, 15000);
})();
