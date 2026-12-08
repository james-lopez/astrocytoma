/* CellGemma web app. Plain JavaScript, no external dependencies. */
"use strict";

const state = { info: null, decoders: [], bundled: {}, controls: [], last: null, pollTimer: null };
const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// Timestamps are stored in UTC; show them in this Mac's time zone.
const localTime = (iso) => {
  const d = new Date(iso);
  if (!iso || Number.isNaN(d.getTime())) return "";
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
};

function toast(msg, ms = 4000) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("show"), ms);
}

async function api(path, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  if (opts.json !== undefined) { headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
  const resp = await fetch(path, Object.assign({}, opts, { headers }));
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try { const j = await resp.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(detail);
  }
  if (resp.status === 204) return null;
  const type = resp.headers.get("content-type") || "";
  return type.includes("application/json") ? resp.json() : resp.blob();
}

function saveBlob(blob, name) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

/* ------------------------------------------------------------------ tabs */
document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((b) => { b.classList.toggle("active", b === btn); b.setAttribute("aria-selected", b === btn); });
  document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== `tab-${btn.dataset.tab}`; });
  if (btn.dataset.tab === "screens") loadJobs();
  if (btn.dataset.tab === "controls") loadControls();
}));

/* ------------------------------------------------------------------ init */
async function init() {
  try {
    state.info = await api("v1/info");
    state.decoders = await api("v1/decoders");
    state.bundled = await api("v1/controls/bundled");
  } catch (e) { toast(`Could not reach the app: ${e.message}`, 8000); return; }
  $("#mockBanner").hidden = !state.info.mock_mode;
  $("#modelName").textContent = state.info.mock_mode ? "mock model" : (state.info.mlx_model || "local MLX model");
  const L = state.info.limits;
  if (L.max_upload_mb <= 0) {
    $("#h5adForm").hidden = true;
    $("#h5adForm").after("File uploads are disabled (CELLGEMMA_MAX_UPLOAD_MB=0).");
  }
  $("#limits").textContent = `Limits: interactive predictions up to ${L.max_sync_replicates} replicates and ${L.max_sync_tokens} tokens; ` +
    `screens up to ${L.max_job_perturbations} perturbations and ${L.max_job_replicates} replicates; ${L.max_active_jobs} queued or running screens at a time.`;
  $("#curlExample").textContent =
`curl -s ${location.origin}/v1/predict -H "Content-Type: application/json" \\
  -d '{"perturbation": {"type": "drug", "name": "Panobinostat",
        "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "concentration": 0.5},
       "control": {"decoder": "tahoe", "bundled_cell": 0},
       "sampling": {"replicates": 3, "max_new_tokens": 1024}}'`;
  for (const sel of ["#decoder", "#screenDecoder", "#h5adDecoder"]) {
    $(sel).innerHTML = state.decoders.map((d) =>
      `<option value="${esc(d.name)}">${esc(d.name)} (${esc(d.modality.replace("_", " "))}, ${esc(d.dataset)})</option>`).join("");
  }
  for (const [selector, limit] of [
    ["#predictForm [name=replicates]", L.max_sync_replicates],
    ["#predictForm [name=max_new_tokens]", L.max_sync_tokens],
    ["#screenForm [name=replicates]", L.max_job_replicates],
  ]) {
    const input = $(selector);
    input.max = limit;
    input.value = Math.min(Number(input.value), limit);
  }
  $("#runMode").value = "quick";
  setRunMode();
  try { await loadControls(); } catch (e) { toast(e.message, 8000); }
  refreshControlSelects();
  updateDecoderHint();
}

/* -------------------------------------------------------------- controls */
function controlOptions(decoder) {
  const opts = [];
  for (const c of state.controls.filter((c) => c.decoder === decoder)) {
    opts.push(`<option value="id:${esc(c.control_id)}">My profile: ${esc(c.cell_id)} (${esc(c.control_id)})</option>`);
  }
  const b = state.bundled[decoder];
  if (b) b.cell_ids.forEach((id, i) => opts.push(`<option value="cell:${i}">Example ${esc(b.cell_line)} cell ${i} (${esc(id)})</option>`));
  return opts.length ? opts.join("") : `<option value="">No control profiles for this decoder: add one under Control profiles</option>`;
}
function refreshControlSelects() {
  clearPreview();
  $("#controlSelect").innerHTML = controlOptions($("#decoder").value);
  $("#screenControl").innerHTML = controlOptions($("#screenDecoder").value);
}
function controlRef(value, decoder) {
  if (!value) throw new Error("Choose or upload a control profile for this decoder.");
  return value.startsWith("id:") ? { decoder, control_id: value.slice(3), bundled_cell: null } : { decoder, bundled_cell: Number(value.slice(5)) };
}
function updateDecoderHint() {
  const d = state.decoders.find((x) => x.name === $("#decoder").value);
  $("#decoderHint").textContent = d ? `${d.description} Assay: ${d.assay}. Expects a ${d.perturbation_field} perturbation.` : "";
}
$("#decoder").addEventListener("change", () => { refreshControlSelects(); updateDecoderHint(); });
$("#screenDecoder").addEventListener("change", refreshControlSelects);

async function loadControls() {
  state.controls = await api("v1/controls");
  const rows = state.controls.map((c) => `<tr><td>${esc(c.control_id)}</td><td>${esc(c.decoder)}</td><td>${esc(c.cell_id)}</td>
    <td class="num">${esc(c.metadata.n_cells ?? "")}</td><td class="num">${c.metadata.decoder_gene_coverage != null ? (100 * c.metadata.decoder_gene_coverage).toFixed(1) + "%" : ""}</td>
    <td><button class="btn btn--secondary btn--small" data-del="${esc(c.control_id)}">Delete</button></td></tr>`).join("");
  $("#controlsTable").innerHTML = `<thead><tr><th>ID</th><th>Decoder</th><th>Name</th><th>Cells</th><th>Gene coverage</th><th></th></tr></thead><tbody>${rows || `<tr><td colspan="6">None yet.</td></tr>`}</tbody>`;
  document.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", async () => {
    await api(`v1/controls/${encodeURIComponent(b.dataset.del)}`, { method: "DELETE" }); await loadControls(); refreshControlSelects();
  }));
}

$("#h5adForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const fd = new FormData(ev.target);
  for (const [k, v] of [...fd.entries()]) if (v === "") fd.delete(k);
  toast("Uploading and building profile(s)...", 60000);
  try {
    const r = await api("v1/controls/h5ad", { method: "POST", body: fd });
    toast(`Built ${r.profiles.length} profile(s). Gene coverage ${(100 * r.profiles[0].metadata.decoder_gene_coverage).toFixed(1)}%.`);
    await loadControls(); refreshControlSelects();
  } catch (e) { toast(`Failed: ${e.message}`, 10000); }
});
$("#jsonProfile").addEventListener("change", async (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  try { await api("v1/controls", { method: "POST", json: JSON.parse(await f.text()) }); toast("Profile uploaded."); await loadControls(); refreshControlSelects(); }
  catch (e) { toast(`Failed: ${e.message}`, 10000); }
  ev.target.value = "";
});

/* --------------------------------------------------------------- predict */
$("#ptype").addEventListener("change", () => {
  const t = $("#ptype").value;
  document.querySelectorAll(".ptype-fields").forEach((el) => { el.hidden = !el.dataset.for.split(" ").includes(t); });
  const preferred = { knockdown: "k562", activation: "norman", cytokine: "parse", clinical: "tisch", drug: "tahoe" }[t];
  if (preferred && state.decoders.some((d) => d.name === preferred)) { $("#decoder").value = preferred; refreshControlSelects(); updateDecoderHint(); }
});

function perturbationFromForm(f) {
  const t = f.ptype.value;
  if (t === "drug") return { type: t, name: f.drug_name.value, smiles: f.smiles.value, concentration: f.concentration.value, unit: f.unit.value };
  if (["knockdown", "activation", "cytokine"].includes(t)) return { type: t, genes: f.genes.value.split(/[+,;\s]+/).filter(Boolean) };
  if (t === "clinical") return { type: t, name: f.treatment.value };
  return { type: "raw", text: f.rawtext.value };
}

function setRunMode() {
  const research = $("#runMode").value === "research";
  const L = state.info.limits, f = $("#predictForm");
  f.replicates.max = research ? L.max_sync_replicates : 1;
  f.replicates.value = Math.min(research ? 3 : 1, Number(f.replicates.max));
  f.replicates.readOnly = !research;
  f.max_new_tokens.max = research ? L.max_sync_tokens : Math.min(256, L.max_sync_tokens);
  f.max_new_tokens.value = Math.min(research ? 1024 : 256, Number(f.max_new_tokens.max));
  $("#seedField").hidden = $("#vectorField").hidden = !research;
  f.seed.disabled = !research;
  f.seed.required = research;
  if (research && !f.seed.value) f.seed.value = "42";
  f.vectors.checked = research;
  $("#samplingHint").textContent = research
    ? `Up to ${L.max_sync_replicates} samples and ${L.max_sync_tokens} tokens each. Samples run one at a time with consecutive seeds. Long runs can take tens of minutes.`
    : "One short, unseeded sample. Choose Research for longer runs and a recorded seed.";
}
$("#runMode").addEventListener("change", setRunMode);

let previewVersion = 0;
function clearPreview() {
  previewVersion++;
  $("#promptPreview").hidden = true;
  $("#promptPreview").textContent = "";
  $("#previewPrompt").textContent = "Preview prompt";
  $("#previewPrompt").setAttribute("aria-expanded", "false");
}
$("#predictForm").addEventListener("input", clearPreview);
$("#previewPrompt").addEventListener("click", async () => {
  if (!$("#promptPreview").hidden) { clearPreview(); return; }
  const version = ++previewVersion, f = $("#predictForm");
  try {
    const ref = controlRef(f.control.value, f.decoder.value);
    const query = new URLSearchParams(Object.entries(ref).filter(([, v]) => v != null));
    const result = await api(`v1/prompt?${query}`, { method: "POST", json: perturbationFromForm(f) });
    if (version !== previewVersion) return;
    $("#promptPreview").textContent = result.prompt;
    $("#promptPreview").hidden = false;
    $("#previewPrompt").textContent = "Hide prompt";
    $("#previewPrompt").setAttribute("aria-expanded", "true");
  } catch (e) { toast(e.message); }
});

$("#predictForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const f = ev.target, btn = $("#predictBtn");
  let body;
  try {
    body = {
      perturbation: perturbationFromForm(f),
      control: controlRef(f.control.value, f.decoder.value),
      sampling: { replicates: Number(f.replicates.value), max_new_tokens: Number(f.max_new_tokens.value),
                  seed: f.seed.disabled || f.seed.value === "" ? null : Number(f.seed.value) },
      include_vectors: f.vectors.checked,
      readout_genes: f.readout.value.split(/[\s,;]+/).filter(Boolean), top: 50,
    };
  } catch (e) { toast(e.message); return; }
  btn.disabled = true;
  state.last = null;
  for (const id of ["#chartWrap", "#downloads", "#geneTable"]) $(id).hidden = true;
  $("#predictSummary").replaceChildren();
  $("#readouts").replaceChildren();
  const t0 = Date.now();
  const tick = setInterval(() => { $("#predictStatus").textContent = `Running... ${Math.round((Date.now() - t0) / 1000)} s`; }, 500);
  try {
    const r = await api("v1/predict", { method: "POST", json: body });
    state.last = r;
    renderPrediction(r, (Date.now() - t0) / 1000);
  } catch (e) { $("#predictStatus").textContent = `Error: ${e.message}`; }
  finally { clearInterval(tick); btn.disabled = false; }
});

function renderPrediction(r, secs) {
  const reps = r.replicates;
  const sd = (value) => reps.length === 1 || value == null ? "not estimated" : value.toFixed(4);
  const seeds = reps.every((x) => x.seed != null) ? reps.map((x) => x.seed).join(", ") : (r.sampling.seed ?? "unset");
  const meanGenes = reps.reduce((a, x) => a + x.up.length + x.down.length, 0) / reps.length;
  const truncated = reps.filter((x) => x.finish_reason === "length").length;
  $("#predictStatus").textContent = `${r.perturbation.label} on ${r.decoder}: ${r.control_id}${r.mock_mode ? " (MOCK OUTPUT)" : ""}`;
  $("#predictSummary").innerHTML = `<div class="stats">
    <div class="stat"><b>${reps.length}</b><span>model samples</span></div>
    <div class="stat"><b>${Math.round(meanGenes)}</b><span>genes called per replicate</span></div>
    <div class="stat"><b>${r.replicate_overlap_top50 ?? "n/a"}</b><span>replicate overlap (top 50, Jaccard)</span></div>
    <div class="stat"><b>${secs.toFixed(0)} s</b><span>wall time${truncated ? `, ${truncated} hit token limit` : ""}</span></div></div>
    <p>Seed(s) ${esc(seeds)} · Token limit ${esc(r.sampling.max_new_tokens)} per sample</p>
    <p class="hint">${reps.length === 1 ? "SD is not estimated from one sample." : "SD measures variation across model samples."}
    Genes absent from a sample receive only the baseline for that sample. Mean residual shows the model’s contribution beyond the baseline.</p>`;
  const ups = r.top_genes.filter((g) => g.direction === "up").slice(0, 15);
  const downs = r.top_genes.filter((g) => g.direction === "down").slice(0, 15);
  drawChart(ups, downs);
  const ro = Object.entries(r.readouts || {});
  $("#readouts").innerHTML = ro.length ? `<h3>Readout genes</h3><ul>${ro.map(([g, v]) => v
    ? `<li><b>${esc(g)}</b>${v.baseline_only ? " · baseline only" : ""} · mean LFC ${v.mean_lfc.toFixed(4)} (SD ${sd(v.sd_lfc)}), mean residual ${v.mean_residual?.toFixed(4) ?? "unavailable"}, called up in ${(100 * v.frac_called_up).toFixed(0)}% and down in ${(100 * v.frac_called_down).toFixed(0)}% of samples</li>`
    : `<li><b>${esc(g)}</b>: not in this decoder's gene list</li>`).join("")}</ul>` : "";
  const table = $("#geneTable");
  table.hidden = false;
  table.innerHTML = `<thead><tr><th>Direction</th><th>Gene</th><th>Frequency</th><th>Mean rank</th><th>Mean LFC</th><th>SD</th><th>Mean residual</th></tr></thead><tbody>${
    r.top_genes.map((g) => `<tr><td class="dir">${g.direction === "up" ? "+ up" : "&minus; down"}</td><td>${esc(g.gene)}</td><td class="num">${g.frequency.toFixed(2)}</td>
      <td class="num">${g.mean_rank}</td><td class="num">${g.mean_lfc.toFixed(4)}</td><td class="num">${sd(g.sd_lfc)}</td><td class="num">${g.mean_residual.toFixed(4)}</td></tr>`).join("")}</tbody>`;
  $("#downloads").hidden = false;
}

function drawChart(ups, downs) {
  const rows = [...ups.map((g) => ({ ...g, v: g.mean_lfc })), ...downs.map((g) => ({ ...g, v: g.mean_lfc }))];
  if (!rows.length) { $("#chartWrap").hidden = true; return; }
  const W = 640, rowH = 18, pad = 90, H = rows.length * rowH + 30, mid = W / 2;
  const maxAbs = Math.max(...rows.map((r) => Math.abs(r.v)), 1e-6);
  const scale = (W / 2 - pad) / maxAbs;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Bar chart of top predicted gene changes">`;
  rows.forEach((r, i) => {
    const y = 10 + i * rowH, len = Math.abs(r.v) * scale, up = r.direction === "up";
    const x = r.v >= 0 ? mid : mid - len;
    svg += `<rect x="${x.toFixed(1)}" y="${y}" width="${Math.max(len, 1).toFixed(1)}" height="${rowH - 5}" class="${up ? "bar-up" : "bar-down"}"><title>${esc(r.gene)} ${r.v.toFixed(4)}</title></rect>`;
    const label = `${up ? "+" : "−"}${esc(r.gene)}`;
    svg += r.v >= 0
      ? `<text x="${(mid - 6).toFixed(1)}" y="${y + rowH - 7}" text-anchor="end" class="chart-label">${label}</text><text x="${(mid + len + 4).toFixed(1)}" y="${y + rowH - 7}" class="chart-label">${r.v.toFixed(3)}</text>`
      : `<text x="${(mid + 6).toFixed(1)}" y="${y + rowH - 7}" class="chart-label">${label}</text><text x="${(mid - len - 4).toFixed(1)}" y="${y + rowH - 7}" text-anchor="end" class="chart-label">${r.v.toFixed(3)}</text>`;
  });
  svg += `<line x1="${mid}" y1="4" x2="${mid}" y2="${H - 16}" class="chart-axis"/><text x="${mid}" y="${H - 2}" text-anchor="middle" class="chart-label">predicted log-fold change</text></svg>`;
  $("#chart").innerHTML = svg;
  $("#chartWrap").hidden = false;
}

$("#dlJson").addEventListener("click", () => state.last && saveBlob(new Blob([JSON.stringify(state.last, null, 2)], { type: "application/json" }), "cellgemma_prediction.json"));
$("#dlCsv").addEventListener("click", () => {
  if (!state.last) return;
  const cols = ["direction", "gene", "frequency", "mean_rank", "mean_lfc", "sd_lfc", "mean_residual"];
  const backend = state.last.provenance.backend.backend;
  const csv = ["backend,n_replicates,base_seed," + cols.join(","), ...state.last.top_genes.map((g) =>
    [backend, state.last.n_replicates, state.last.sampling.seed, ...cols.map((c) => g[c])].join(","))].join("\n");
  saveBlob(new Blob([csv], { type: "text/csv" }), "cellgemma_prediction.csv");
});

/* --------------------------------------------------------------- screens */
$("#exampleCsv").addEventListener("click", (ev) => {
  ev.preventDefault();
  const csv = `id,type,name,smiles,concentration,unit,genes,text
panobinostat_0.5uM,drug,Panobinostat,Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1,0.5,uM,,
trametinib_0.5uM,drug,Trametinib,CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1,0.5,uM,,
myc_kd,knockdown,,,,,MYC,
myc_max_kd,knockdown,,,,,MYC+MAX,
`;
  saveBlob(new Blob([csv], { type: "text/csv" }), "example_screen.csv");
});

$("#screenForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const f = ev.target;
  const fd = new FormData();
  try {
    const ref = controlRef(f.control.value, f.decoder.value);
    fd.append("file", f.file.files[0]); fd.append("name", f.job_name.value); fd.append("decoder", f.decoder.value);
    if (ref.control_id) fd.append("control_id", ref.control_id); else fd.append("bundled_cell", ref.bundled_cell);
    fd.append("replicates", f.replicates.value); fd.append("max_new_tokens", f.max_new_tokens.value);
    fd.append("readout_genes", f.readout_genes.value);
    if (f.seed.value) fd.append("seed", f.seed.value);
    const r = await api("v1/jobs/csv", { method: "POST", body: fd });
    toast(`Submitted ${r.id} with ${r.n_total} perturbations.`);
    loadJobs();
  } catch (e) { toast(`Failed: ${e.message}`, 10000); }
});
$("#refreshJobs").addEventListener("click", loadJobs);

async function loadJobs() {
  let jobs;
  try { jobs = await api("v1/jobs"); } catch (e) { toast(e.message); return; }
  $("#jobsTable").innerHTML = `<thead><tr><th>Name</th><th>Status</th><th>Progress</th><th>Created</th><th></th></tr></thead><tbody>${
    jobs.map((j) => `<tr><td>${esc(j.name)}<br><span class="hint">${esc(j.id)}</span></td><td class="status">${esc(j.status)}</td>
      <td><div class="progress" title="${j.n_done}/${j.n_total}"><div style="width:${(100 * j.n_done / Math.max(1, j.n_total)).toFixed(1)}%"></div></div>
        <span class="hint">${j.n_done} / ${j.n_total}</span></td><td>${esc(localTime(j.created_at))}</td>
      <td><button class="btn btn--secondary btn--small" data-job="${esc(j.id)}">Open</button>
      ${["queued", "running"].includes(j.status) ? `<button class="btn btn--secondary btn--small" data-cancel="${esc(j.id)}">Cancel</button>` : ""}
      ${["interrupted", "failed", "cancelled"].includes(j.status) ? `<button class="btn btn--secondary btn--small" data-resume="${esc(j.id)}">Resume</button>` : ""}</td></tr>`).join("")
    || `<tr><td colspan="5">No screens yet.</td></tr>`}</tbody>`;
  document.querySelectorAll("[data-job]").forEach((b) => b.addEventListener("click", () => openJob(b.dataset.job)));
  document.querySelectorAll("[data-cancel]").forEach((b) => b.addEventListener("click", async () => { await api(`v1/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }); loadJobs(); }));
  document.querySelectorAll("[data-resume]").forEach((b) => b.addEventListener("click", async () => {
    try { await api(`v1/jobs/${b.dataset.resume}/resume`, { method: "POST" }); loadJobs(); } catch (e) { toast(e.message); } }));
  clearTimeout(state.pollTimer);
  if (jobs.some((j) => ["queued", "running"].includes(j.status)) && !$("#tab-screens").hidden) state.pollTimer = setTimeout(loadJobs, 5000);
}

async function openJob(id) {
  const s = await api(`v1/jobs/${id}/summary?limit=50`);
  const rows = s.rows;
  const cols = rows.length ? Object.keys(rows[0]).filter((c) => !["top_up", "top_down"].includes(c)) : [];
  const single = Number(rows[0]?.n_replicates) === 1;
  const flagged = (v) => v === true || v === "True";
  const cell = (r, c) => {
    if (single && /_(sd_lfc|t|z)$/.test(c)) return "not estimated";
    if (c.endsWith("_baseline_only")) return flagged(r[c]) ? "baseline only" : "called";
    if (c.endsWith("_z") && flagged(r[c.slice(0, -2) + "_baseline_only"])) return "unranked";
    return esc(r[c]);
  };
  const legacy = cols.some(c => c.endsWith("_frac_up")) && !cols.some(c => c.endsWith("_baseline_only"));
  const scoring = single ? "SD and consistency scores are not estimated from one sample."
    : legacy ? "Older screen. Check call fractions before interpreting rankings. Zero calls mean baseline only."
    : "Completed screens rank calls for the first readout by z-score. Baseline-only rows appear last, unranked. The reference score includes all rows.";
  const files = ["summary.csv", "replicates.jsonl", "provenance.json", "request.json"].filter((f) => s.job.files.includes(f));
  $("#jobDetail").innerHTML = `<h3>${esc(s.job.name)} (${esc(s.job.status)})</h3>
    ${s.job.error ? `<p><b>Error:</b> ${esc(s.job.error)}</p>` : ""}
    <div class="row">${files.map((f) => `<button class="btn btn--secondary btn--small" data-file="${esc(f)}">${esc(f)}</button>`).join("")}
    ${s.job.params?.sampling && s.job.status === "completed" ? `<button class="btn btn--secondary btn--small" data-file="vectors.zip">vectors.zip</button>` : ""}</div>
    <p class="hint">Showing ${rows.length} of ${s.n_rows ?? rows.length} rows. ${scoring}</p>
    <div class="table-wrap"><table><thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}<th>top up</th><th>top down</th></tr></thead><tbody>${
      rows.map((r) => `<tr>${cols.map((c) => `<td>${cell(r, c)}</td>`).join("")}<td>${esc(String(r.top_up || "").split(" ").slice(0, 6).join(" "))}</td><td>${esc(String(r.top_down || "").split(" ").slice(0, 6).join(" "))}</td></tr>`).join("")}</tbody></table></div>`;
  document.querySelectorAll("[data-file]").forEach((b) => b.addEventListener("click", async () => {
    try { saveBlob(await api(`v1/jobs/${id}/files/${b.dataset.file}`), `${id}_${b.dataset.file}`); } catch (e) { toast(e.message); }
  }));
}

init();
