"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const thumbUrl = (p, size = 360, v = "") => `/api/thumb?size=${size}&path=${encodeURIComponent(p)}&v=${v}`;
const fileUrl = (p, v = "") => `/api/file?path=${encodeURIComponent(p)}&v=${v}`;
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} },
};

async function api(path, opts = {}) {
  const res = await fetch(path, opts.body && !(opts.body instanceof FormData)
    ? { ...opts, headers: { "Content-Type": "application/json" }, body: JSON.stringify(opts.body) }
    : opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}

function toast(msg, bad = false, ms = 4000) {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast" + (bad ? " bad" : ""); t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
}

function fmtTime(sec) {
  if (sec == null) return "–";
  sec = Math.round(sec);
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60), s = sec % 60;
  if (m < 60) return `${m}m ${String(s).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

/* ================================================================ settings */
const TONE0 = { brightness: 0, contrast: 0 };
const PRESETS = {
  id:       { ...TONE0, framing: "auto", remove_background: true, background_color: "#ffffff", face_model: "codeformer",
              face_fidelity: 0.7, face_strength: 1, color_correction: 0.7, studio_finish: 0.85, skin_texture: 0.7,
              sharpen: 0.3, headroom: 0.08 },
  passport: { ...TONE0, framing: "passport", remove_background: true, background_color: "#ffffff", face_model: "codeformer",
              face_fidelity: 0.7, face_strength: 1, color_correction: 0.7, studio_finish: 0.85, skin_texture: 0.7,
              sharpen: 0.3, headroom: 0.1 },
  faded:    { ...TONE0, framing: "auto", remove_background: true, background_color: "#ffffff", face_model: "codeformer",
              face_fidelity: 0.5, face_strength: 1, color_correction: 1, studio_finish: 1, skin_texture: 0.75,
              sharpen: 0.35, headroom: 0.08 },
  likeness: { ...TONE0, framing: "auto", remove_background: true, background_color: "#ffffff", face_model: "codeformer",
              face_fidelity: 0.9, face_strength: 0.85, color_correction: 0.6, studio_finish: 0.7, skin_texture: 0.85,
              sharpen: 0.25, headroom: 0.08 },
  natural:  { ...TONE0, framing: "auto", remove_background: false, face_model: "codeformer",
              face_fidelity: 0.7, face_strength: 1, color_correction: 0.5, studio_finish: 0.5, skin_texture: 0.8,
              sharpen: 0.25 },
};
const SLIDERS = ["face_fidelity", "face_strength", "color_correction", "studio_finish", "skin_texture",
                 "brightness", "contrast", "sharpen", "headroom"];
const SIGNED = new Set(["brightness", "contrast"]);
let settings = {};

function paintSlider(id) {
  const el = $("#" + id), v = parseFloat(el.value);
  const p = ((v - el.min) / (el.max - el.min)) * 100;
  el.style.setProperty("--p", p + "%");
  const pct = Math.round(v * 100);
  $("#" + id + "_v").textContent = (SIGNED.has(id) && pct > 0 ? "+" : "") + pct + "%";
}

/* ---- output size helpers */
const PER_INCH = { px: null, mm: 25.4, cm: 2.54, in: 1 };
const DECIMALS = { px: 0, mm: 1, cm: 2, in: 2 };
const toPx = (v, unit, dpi) => (PER_INCH[unit] ? (v / PER_INCH[unit]) * dpi : v);
const fromPx = (px, unit, dpi) => (PER_INCH[unit] ? (px / dpi) * PER_INCH[unit] : px);
const roundU = (v, unit) => +v.toFixed(DECIMALS[unit]);
const NUM_FIELDS = ["output_long_side", "size_w", "size_h", "dpi", "size_percent", "max_file_kb"];

function setNum(id, v) {
  const el = $("#" + id);
  if (document.activeElement === el) return;           // don't fight the user while typing
  el.value = v ? String(v) : "";
}

function sizeInfo() {
  const s = settings;
  if (s.size_mode === "custom") {
    const w = Math.round(toPx(s.size_w || 0, s.size_unit, s.dpi));
    const h = Math.round(toPx(s.size_h || 0, s.size_unit, s.dpi));
    if (!w && !h) return "enter a size";
    return `= ${w || "auto"} × ${h || "auto"} px`;
  }
  if (s.size_mode === "percent") return `${s.size_percent}% of each photo`;
  return `${s.output_long_side} px long side`;
}

function applySettings(s) {
  settings = { ...settings, ...s };
  NUM_FIELDS.forEach((id) => setNum(id, settings[id]));
  $("#size_unit").value = settings.size_unit;
  $$("#size_mode button").forEach((b) => b.classList.toggle("active", b.dataset.v === settings.size_mode));
  $$(".sizebox").forEach((el) => el.classList.toggle("on", el.dataset.mode === settings.size_mode));
  $("#sizeInfo").textContent = sizeInfo();
  $$("[data-size-chips] .chip").forEach((c) => {     // highlight the quick button that matches
    const want = JSON.parse(c.dataset.set);
    c.classList.toggle("active", Object.keys(want).every((k) => settings[k] === want[k]));
  });
  const locked = settings.size_mode === "custom" && settings.size_w > 0 && settings.size_h > 0;
  $("#framing").closest(".field").classList.toggle("framing-locked", locked);
  $("#framing").value = settings.framing;
  $("#output_format").value = settings.output_format;
  $("#remove_background").checked = !!settings.remove_background;
  $("#remove_dust").checked = !!settings.remove_dust;
  $("#skip_existing").checked = !!settings.skip_existing;
  $("#background_color").value = settings.background_color;
  SLIDERS.forEach((id) => { $("#" + id).value = settings[id]; paintSlider(id); });
  $$("#face_model button").forEach((b) => b.classList.toggle("active", b.dataset.v === settings.face_model));
  $$("[data-show=codeformer]").forEach((el) => (el.style.display = settings.face_model === "codeformer" ? "" : "none"));
  $("#face_strength").closest(".field").style.display = settings.face_model === "none" ? "none" : "";
  $("#bgSwatches").classList.toggle("off", !settings.remove_background);
  $$("#bgSwatches button").forEach((b) => b.classList.toggle("active", b.dataset.c === settings.background_color));
  $("#bgSwatches .custom").classList.toggle("active",
    !$$("#bgSwatches button").some((b) => b.dataset.c === settings.background_color));
  store.set("settings", settings);
}

/* ---- signature settings */
const SIG_SLIDERS = ["sensitivity", "clean", "margin"];
let sigSettings = {};

function applySig(s) {
  sigSettings = { ...sigSettings, ...s };
  setNum("sig_long_side", sigSettings.long_side);
  $$("#sigSizeChips .chip").forEach((c) => c.classList.toggle("active", +c.dataset.v === sigSettings.long_side));
  $("#sigSizeInfo").textContent = `${sigSettings.long_side} px wide (or tall)`;
  $$("#sig_pick button").forEach((b) => b.classList.toggle("active", b.dataset.v === sigSettings.pick));
  SIG_SLIDERS.forEach((k) => { $("#sig_" + k).value = sigSettings[k]; paintSlider("sig_" + k); });
  ["remove_lines", "straighten", "skip_existing"].forEach((k) => ($("#sig_" + k).checked = !!sigSettings[k]));
  store.set("sigSettings", sigSettings);
}

function bindSig() {
  const change = (k, v) => { applySig({ [k]: v }); if (k !== "skip_existing") autoTest(); };
  $("#sig_long_side").onchange = (e) => change("long_side", Math.min(6000, Math.max(100, +e.target.value || 1200)));
  $$("#sigSizeChips .chip").forEach((c) => (c.onclick = () => change("long_side", +c.dataset.v)));
  $$("#sig_pick button").forEach((b) => (b.onclick = () => change("pick", b.dataset.v)));
  SIG_SLIDERS.forEach((k) => {
    $("#sig_" + k).oninput = (e) => { applySig({ [k]: parseFloat(e.target.value) }); };
    $("#sig_" + k).onchange = () => autoTest();
  });
  ["remove_lines", "straighten", "skip_existing"].forEach((k) => ($("#sig_" + k).onchange = (e) => change(k, e.target.checked)));
}

/* ---- photos / signatures mode */
let mode = "photo", INFO = {};
const isSig = () => mode === "signature";
const dirKey = (id) => (isSig() ? "sig_" + id : id);
const SUBTITLE = {
  photo: "Batch crop · clean background · face restore · color fix · upscale",
  signature: "Rough signature photo → clean transparent PNG with pure black ink",
};

function setMode(m) {
  mode = m === "signature" ? "signature" : "photo";
  store.set("mode", mode);
  document.body.classList.toggle("mode-sig", isSig());
  $$("#appMode button").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("#brandSub").textContent = SUBTITLE[mode];
  document.title = isSig() ? "Signature Cleaner · Photo Enhancer" : "Photo Enhancer";
  $("#inputDir").value = store.get(dirKey("inputDir"), (isSig() ? INFO.default_sig_input : INFO.default_input) || "");
  $("#outputDir").value = store.get(dirKey("outputDir"), (isSig() ? INFO.default_sig_output : INFO.default_output) || "");
  testFile = null; $("#testFile").value = "";            // a photo and a signature need different tests
  $("#testResult").hidden = true; $("#testInfo").textContent = ""; $("#sigDownload").hidden = true;
  $("#rerunBtn").disabled = true;
  renderEngine();
  if (!gal.items.length) {                 // nothing shown yet: frames follow the chosen mode
    $("#grid").classList.toggle("sig", isSig());
    $("#liveCard").classList.toggle("sig", isSig());
  }
}

function setPreset(name) {
  $$("#presets .chip").forEach((c) => c.classList.toggle("active", c.dataset.preset === name));
  store.set("preset", name);
}

function bindSettings() {
  const change = (k, v) => { applySettings(k ? { [k]: v } : v); setPreset(null); };
  NUM_FIELDS.forEach((id) => ($("#" + id).onchange = (e) => change(id, Math.max(0, +e.target.value || 0))));
  $$("#size_mode button").forEach((b) => (b.onclick = () => change("size_mode", b.dataset.v)));
  $("#size_unit").onchange = (e) => {               // convert the numbers to the new unit
    const from = settings.size_unit, to = e.target.value, dpi = settings.dpi;
    const conv = (v) => (v > 0 ? roundU(fromPx(toPx(v, from, dpi), to, dpi), to) : 0);
    change(null, { size_unit: to, size_w: conv(settings.size_w), size_h: conv(settings.size_h) });
  };
  $$("[data-size-chips] .chip").forEach((c) => (c.onclick = () => change(null, JSON.parse(c.dataset.set))));
  $("#framing").onchange = (e) => change("framing", e.target.value);
  $("#output_format").onchange = (e) => change("output_format", e.target.value);
  $("#remove_background").onchange = (e) => change("remove_background", e.target.checked);
  $("#remove_dust").onchange = (e) => change("remove_dust", e.target.checked);
  $("#skip_existing").onchange = (e) => applySettings({ skip_existing: e.target.checked });
  $("#background_color").oninput = (e) => change("background_color", e.target.value);
  SLIDERS.forEach((id) => ($("#" + id).oninput = (e) => change(id, parseFloat(e.target.value))));
  $$("#face_model button").forEach((b) => (b.onclick = () => change("face_model", b.dataset.v)));
  $$("#bgSwatches button").forEach((b) => (b.onclick = () => change("background_color", b.dataset.c)));
  $$("#presets .chip").forEach((c) => (c.onclick = () => { applySettings(PRESETS[c.dataset.preset]); setPreset(c.dataset.preset); }));

  for (const id of ["inputDir", "outputDir"]) {
    $("#" + id).onchange = (e) => store.set(dirKey(id), e.target.value.trim());
  }
  $$("[data-browse]").forEach((b) => (b.onclick = async () => {
    const id = b.dataset.browse;
    b.disabled = true;
    try {
      const r = await api("/api/browse", { method: "POST", body: { initial: $("#" + id).value } });
      if (r.path) { $("#" + id).value = r.path; store.set(dirKey(id), r.path); }
    } catch (e) { toast(e.message, true); }
    b.disabled = false;
  }));
}

/* =================================================================== batch */
const gal = { items: [], filter: "all", sinceItem: 0, sinceLog: 0, lastState: "", openIndex: -1, gen: 0, kind: "photo" };
const facesText = (it) => (gal.kind === "signature" ? "" : ` · ${it.faces} face${it.faces === 1 ? "" : "s"}`);

function itemClass(it) {
  if (it.status === "failed") return "failed";
  if (it.status === "skipped") return "skipped";
  return it.message ? "warn" : "done";
}

function matchFilter(it) {
  const c = itemClass(it);
  return gal.filter === "all" || gal.filter === c || (gal.filter === "done" && c === "warn");
}

function tileFor(it, idx) {
  const el = document.createElement("div");
  const c = itemClass(it);
  el.className = "tile " + c;
  el.dataset.idx = idx;
  const v = Math.round(it.finished_at);
  if (c === "failed") {
    el.innerHTML = `<div class="imgs">Failed<br>${escapeHtml(it.message).slice(0, 120)}</div>`;
  } else {
    el.innerHTML = `<div class="imgs">
        <img class="after" loading="lazy" src="${thumbUrl(it.dst, 360, v)}" alt="">
        <img class="before" loading="lazy" src="${thumbUrl(it.src, 360)}" alt="">
        <span class="tag">Original</span>
      </div>`;
  }
  const badge = c === "warn" ? `<span class="badge warn" title="${escapeHtml(it.message)}">CHECK</span>`
    : c === "failed" ? `<span class="badge bad">FAILED</span>`
    : c === "skipped" ? `<span class="badge skip">DONE EARLIER</span>` : "";
  el.insertAdjacentHTML("beforeend", badge +
    `<div class="cap"><span title="${escapeHtml(it.name)}">${escapeHtml(it.name)}</span>
     <span>${it.status === "skipped" ? "" : it.seconds + "s"}</span></div>`);
  el.onclick = () => c !== "failed" && openModal(idx);
  return el;
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

function renderGrid() {
  const grid = $("#grid");
  grid.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (let i = gal.items.length - 1; i >= 0; i--) if (matchFilter(gal.items[i])) frag.appendChild(tileFor(gal.items[i], i));
  grid.appendChild(frag);
  updateGridCount();
}

function appendItems(items) {
  const grid = $("#grid");
  for (const it of items) {
    gal.items.push(it);
    if (matchFilter(it)) grid.prepend(tileFor(it, gal.items.length - 1));
  }
  updateGridCount();
}

function updateGridCount() {
  const n = gal.items.filter(matchFilter).length;
  $("#galCount").textContent = n;
  $("#gridEmpty").hidden = n > 0;
}

function resetGallery() {
  gal.gen++;
  gal.items = []; gal.sinceItem = 0; gal.sinceLog = 0;
  $("#grid").innerHTML = ""; $("#log").textContent = "";
  ["#liveBefore", "#liveAfter", "#nowImg"].forEach((s) => $(s).removeAttribute("src"));
  $("#liveName").textContent = "";
  updateGridCount();
}

const STATE_LABEL = { idle: "Idle", loading: "Loading models", running: "Running", stopping: "Stopping",
                      finished: "Finished", stopped: "Stopped", error: "Error" };

function renderStatus(s) {
  const active = ["loading", "running", "stopping"].includes(s.state);
  gal.kind = s.state === "idle" ? mode : (s.kind || "photo");
  const sig = gal.kind === "signature";
  $("#grid").classList.toggle("sig", sig);
  $("#liveCard").classList.toggle("sig", sig);
  $("#sDoneLbl").textContent = sig ? "Cleaned" : "Enhanced";
  $("#sAvgLbl").textContent = sig ? "Per signature" : "Per photo";
  const badge = $("#stateBadge");
  badge.textContent = STATE_LABEL[s.state] || s.state;
  badge.className = "state " + (active ? "running" : s.state);
  $("#liveCard").classList.toggle("running", s.state === "running");

  const pct = s.total ? Math.floor((s.processed / s.total) * 100) : 0;
  $("#pctText").textContent = pct + "%";
  $("#barFill").style.width = pct + "%";
  $("#barFill").classList.toggle("anim", active);

  let cur;
  if (s.state === "running" && s.current) cur = `Processing <b>${escapeHtml(s.current)}</b> · ${s.processed + 1} of ${s.total}`;
  else if (s.state === "loading") cur = sig ? "Starting…" : "Loading AI models onto the GPU…";
  else if (s.state === "finished") cur = `All done — <b>${s.done}</b> ${sig ? "signatures cleaned" : "photos enhanced"} in ${fmtTime(s.elapsed)}.`;
  else if (s.state === "stopped") cur = `Stopped at ${s.processed} of ${s.total}. Press Start to continue where you left off.`;
  else if (s.state === "stopping") cur = `Finishing the current ${sig ? "signature" : "photo"}, then stopping…`;
  else if (s.state === "error") cur = "Something went wrong — see the activity log.";
  else cur = "Choose your folders and press <b>Start batch</b>.";
  $("#currentText").innerHTML = cur;

  $("#sDone").textContent = s.done;
  $("#sTotal").textContent = s.total;
  $("#sSkipped").textContent = s.skipped;
  $("#sNoFace").textContent = s.no_face;
  $("#sFailed").textContent = s.failed;
  $("#sAvg").textContent = s.avg_seconds != null ? s.avg_seconds.toFixed(1) + "s" : "–";
  $("#sElapsed").textContent = s.elapsed ? fmtTime(s.elapsed) : "–";
  $("#sEta").textContent = active ? fmtTime(s.eta_seconds) : s.state === "finished" ? "Done" : "–";

  $("#startBtn").disabled = active;
  $("#stopBtn").disabled = !active || s.state === "stopping";
  $("#startBtn span").textContent = s.state === "stopped" ? "Resume batch" : "Start batch";

  if (s.current_src && s.state === "running") {
    const url = thumbUrl(s.current_src, 480);
    if ($("#nowImg").getAttribute("src") !== url) $("#nowImg").src = url;
  } else if (!active) $("#nowImg").removeAttribute("src");

  if (s.items.length) {
    appendItems(s.items);
    const last = [...s.items].reverse().find((i) => i.status === "done");
    if (last) {
      const v = Math.round(last.finished_at);
      $("#liveBefore").src = thumbUrl(last.src, 640);
      $("#liveAfter").src = thumbUrl(last.dst, 640, v);
      $("#liveName").textContent = `${last.name} · ${last.seconds}s${facesText(last)}`
        + (last.message ? ` · ⚠ ${last.message}` : "");
    }
  }
  gal.sinceItem = s.item_count;

  if (s.log.length) {
    const pre = $("#log");
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
    pre.textContent += s.log.join("\n") + "\n";
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  }
  gal.sinceLog = s.log_count;
  $("#logCount").textContent = s.log_count ? `${s.log_count} lines` : "";

  if (gal.lastState && active !== ["loading", "running", "stopping"].includes(gal.lastState)) {
    if (s.state === "finished") toast(`Finished! ${s.done} ${sig ? "signatures cleaned" : "photos enhanced"}.`);
  }
  gal.lastState = s.state;
  return active;
}

let pollTimer = null, polling = false;
async function poll() {
  clearTimeout(pollTimer);
  if (polling) return;
  polling = true;
  let active = false, again = false;
  const gen = gal.gen;
  try {
    const s = await api(`/api/batch/status?since_item=${gal.sinceItem}&since_log=${gal.sinceLog}`);
    if (gen !== gal.gen) again = true;                      // gallery was reset meanwhile
    else if (s.item_count < gal.sinceItem || s.log_count < gal.sinceLog) { resetGallery(); again = true; }
    else active = renderStatus(s);
  } catch { /* server restarting */ }
  polling = false;
  pollTimer = setTimeout(poll, again ? 50 : active ? 700 : 2500);
}

async function startBatch() {
  const input_dir = $("#inputDir").value.trim(), output_dir = $("#outputDir").value.trim();
  store.set(dirKey("inputDir"), input_dir); store.set(dirKey("outputDir"), output_dir);
  $("#startBtn").disabled = true;
  try {
    await api("/api/batch/start", { method: "POST",
      body: { input_dir, output_dir, kind: mode, settings: isSig() ? sigSettings : settings } });
    resetGallery();
    clearTimeout(pollTimer);
    pollTimer = setTimeout(poll, 100);
  } catch (e) {
    toast(e.message, true, 6000);
    $("#startBtn").disabled = false;
  }
}

/* ========================================================== compare slider */
function buildCompare(container, beforeSrc, afterSrc) {
  container.innerHTML = `<div class="stage">
      <img class="base" src="${afterSrc}" alt="">
      <img class="over" src="${beforeSrc}" alt="">
      <div class="handle"></div>
      <span class="lbl l">Before</span><span class="lbl r">After</span>
    </div>`;
  const stage = $(".stage", container);
  const set = (clientX) => {
    const r = stage.getBoundingClientRect();
    const x = Math.min(Math.max((clientX - r.left) / r.width, 0), 1) * 100;
    stage.style.setProperty("--x", x + "%");
  };
  let drag = false;
  stage.onpointerdown = (e) => { drag = true; stage.setPointerCapture(e.pointerId); set(e.clientX); };
  stage.onpointermove = (e) => drag && set(e.clientX);
  stage.onpointerup = () => (drag = false);
}

/* =================================================================== modal */
function visibleIndexes() {
  return gal.items.map((it, i) => [it, i]).filter(([it]) => matchFilter(it) && it.status !== "failed")
    .map(([, i]) => i).reverse();
}

function openModal(idx) {
  const it = gal.items[idx];
  if (!it) return;
  gal.openIndex = idx;
  $("#mName").textContent = it.name;
  $("#mMeta").textContent = it.status === "skipped" ? "Done in an earlier run"
    : `${it.seconds}s${facesText(it)}${it.message ? " · ⚠ " + it.message : ""}`;
  $("#modal").classList.toggle("sig", gal.kind === "signature");
  buildCompare($("#mCompare"), fileUrl(it.src), fileUrl(it.dst, Math.round(it.finished_at)));
  $("#modal").hidden = false;
}

function stepModal(d) {
  const list = visibleIndexes();
  const pos = list.indexOf(gal.openIndex);
  const next = list[pos + d];
  if (next != null) openModal(next);
}

function closeModal() { $("#modal").hidden = true; gal.openIndex = -1; }

/* ============================================================== quick test */
let testFile = null, testBusy = false, testAgain = false, autoTimer = null;
async function runTest() {
  if (!testFile) return;
  if (testBusy) { testAgain = true; return; }
  testBusy = true;
  const sig = isSig();
  const fd = new FormData();
  fd.append("image", testFile);
  fd.append("settings", JSON.stringify(sig ? sigSettings : settings));
  $("#drop").classList.add("busy");
  $("#rerunBtn").disabled = true;
  $("#testInfo").textContent = sig ? "Cleaning…" : "Enhancing…";
  try {
    const r = await api(sig ? "/api/sig-preview" : "/api/preview", { method: "POST", body: fd });
    if (sig === isSig()) {
      $("#testResult").hidden = false;
      $("#testCompare").classList.toggle("sig", sig);
      buildCompare($("#testCompare"), fileUrl(r.before), fileUrl(r.after));
      const warn = r.warnings.length ? ` · ⚠ ${r.warnings.join(", ")}` : "";
      if (sig) {
        $("#testInfo").textContent = `Done in ${r.seconds}s · ${r.size[0]}×${r.size[1]} px · ${r.kb} KB · transparent PNG`
          + (r.angle ? ` · straightened ${r.angle}°` : "") + warn;
        const a = $("#sigDownload");
        a.href = fileUrl(r.after); a.download = (testFile.name.replace(/\.[^.]+$/, "") || "signature") + ".png";
        a.hidden = false;
      } else {
        const t = Object.entries(r.timings).map(([k, v]) => `${k} ${v}s`).join(" · ");
        $("#testInfo").textContent = `Done in ${r.seconds}s · ${r.size[0]}×${r.size[1]} px · ${r.kb} KB · ${r.faces} face(s)`
          + warn + `  (${t})`;
      }
    }
  } catch (e) {
    $("#testInfo").textContent = "";
    toast(e.message, true, 6000);
  }
  $("#drop").classList.remove("busy");
  $("#rerunBtn").disabled = false;
  testBusy = false;
  if (testAgain) { testAgain = false; runTest(); }
}

function autoTest() {                       // signatures are fast: refresh the quick test as settings change
  if (!isSig() || !testFile) return;
  clearTimeout(autoTimer);
  autoTimer = setTimeout(runTest, 200);
}

function bindTest() {
  const drop = $("#drop");
  $("#testFile").onchange = (e) => { if (e.target.files[0]) { testFile = e.target.files[0]; runTest(); } };
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) { testFile = e.dataTransfer.files[0]; runTest(); } });
  $("#rerunBtn").onclick = runTest;
}

/* ==================================================================== init */
function renderEngine() {
  const i = INFO, el = $("#engine");
  if (!i.device) return;
  if (isSig()) {                            // signatures need no AI models
    el.className = "engine ready";
    $("#engineText").textContent = "Signature mode · ready";
    return;
  }
  el.className = "engine" + (i.ready ? " ready" : i.error ? " error" : "");
  $("#engineText").textContent = i.error ? "Model error: " + i.error
    : i.ready ? `${i.device} · ready` : `${i.device} · loading AI models…`;
}

async function engineStatus() {
  try {
    const i = await api("/api/info");
    INFO = i;
    renderEngine();
    if (!i.ready && !i.error) setTimeout(engineStatus, 1500);
    return i;
  } catch {
    $("#engineText").textContent = "Server offline";
    setTimeout(engineStatus, 3000);
  }
}

(async function init() {
  const info = await engineStatus();
  const defaults = info?.defaults || {};
  applySettings({ ...defaults, ...store.get("settings", {}) });
  setPreset(store.get("preset", "id"));
  applySig({ ...(info?.sig_defaults || {}), ...store.get("sigSettings", {}) });
  bindSettings();
  bindSig();
  bindTest();
  setMode(store.get("mode", "photo"));
  $$("#appMode button").forEach((b) => (b.onclick = () => b.dataset.mode !== mode && setMode(b.dataset.mode)));

  $("#startBtn").onclick = startBatch;
  $("#stopBtn").onclick = () => api("/api/batch/stop", { method: "POST" }).catch((e) => toast(e.message, true));
  $("#openOutput").onclick = () => api("/api/open", { method: "POST", body: { path: $("#outputDir").value } })
    .catch((e) => toast(e.message, true));
  $$(".tab").forEach((t) => (t.onclick = () => {
    $$(".tab").forEach((x) => x.classList.toggle("active", x === t));
    $$(".tabpane").forEach((p) => p.classList.toggle("active", p.id === "tab-" + t.dataset.tab));
  }));
  $$("#filters .chip").forEach((c) => (c.onclick = () => {
    $$("#filters .chip").forEach((x) => x.classList.toggle("active", x === c));
    gal.filter = c.dataset.f; renderGrid();
  }));
  $("#mClose").onclick = closeModal;
  $("#mPrev").onclick = () => stepModal(-1);
  $("#mNext").onclick = () => stepModal(1);
  $("#mShow").onclick = () => { const it = gal.items[gal.openIndex]; if (it) api("/api/open", { method: "POST", body: { path: it.dst } }); };
  $("#modal").onclick = (e) => e.target.id === "modal" && closeModal();
  document.addEventListener("keydown", (e) => {
    if ($("#modal").hidden) return;
    if (e.key === "Escape") closeModal();
    if (e.key === "ArrowLeft") stepModal(-1);
    if (e.key === "ArrowRight") stepModal(1);
  });
  poll();
})();
