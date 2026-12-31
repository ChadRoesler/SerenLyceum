// ── SerenLyceum viewer ────────────────────────────────────────────────────────
// Snaps onto the SerenMeninges shell, which provides api(), escapeHtml(),
// showTab(), getToken() and the token modal. Written for someone who has never
// trained a model: every choice is a card with a sentence on it, every number
// has a plain name, and a running training says what it is doing in words.

const L = { overview: null, jobs: [], datasets: [], sel: null, selDs: null, pick: {}, poll: null,
            job: null, imported: {}, modal: null,
            shown: 12, total: 0, dsShown: 12,   // how many rows each list shows; "Show more" adds a page
            busy: 0, busyTimer: null, ov: null };
const LIST_PAGE = 12;
const $ = (id) => document.getElementById(id);
const STAGE_SAY = { prepare: "Reading your data", download: "Getting the model", train: "Learning",
                    evaluate: "Testing itself", export: "Saving the result" };
const STATE_SAY = { queued: "waiting its turn", starting: "starting", running: "training", done: "done",
                    failed: "stopped with a problem", stopped: "stopped" };
const LIVE = ["queued", "starting", "running"];
const ADV = {
    epochs: ["Passes over the data", "epochs"], learning_rate: ["How big each lesson's step is", "learning rate"],
    lora_rank: ["How much new it can hold", "LoRA rank"], max_length: ["Longest example it reads", "max tokens"],
    batch_size: ["Examples at once", "batch size"], grad_accum: ["Steps added up per update", "gradient accumulation"],
    eval_fraction: ["Share held back to test with", "eval fraction"],
    exam_temperature: ["How it answers the test (0: the same every time)", "exam temperature"],
    exam_clips: ["Clips held back as the exam", "exam clips"], speaker: ["The name the voice answers to", "speaker"],
};
const ADV_TEXT = new Set(["speaker"]);

// ── voices (seren_lyceum.voice) ─────────────────────────────────────────────
// A voice dataset picks the walkthrough's voice mode: voice models, voice
// effort levels, no GGUF, no test set (the exam is held back from the clips).
function pickedDs() { return L.datasets.find(d => d.id === L.pick.data); }
function voiceMode() { const d = pickedDs(); return !!(d && d.use === "voice"); }

function err(msg) { $("globalErr").innerHTML = msg ? `<div class="ui-banner m-bad">${escapeHtml(msg)}</div>` : ""; }

// The shell's api() says "400 Bad Request"; this one says what the service said.
async function call(path, opts = {}) {
    const headers = Object.assign({}, opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {},
                                  opts.headers || {});
    const tok = getToken();
    if (tok) headers["Authorization"] = "Bearer " + tok;
    waiting(+1, opts.quiet);
    try {
        const res = await fetch(path, Object.assign({}, opts, { headers }));
        const ct = res.headers.get("content-type") || "";
        const body = ct.includes("application/json") ? await res.json().catch(() => ({})) : await res.text();
        if (!res.ok) throw new Error((body && body.detail) || `${res.status} ${res.statusText}`);
        return body;
    } finally { waiting(-1, opts.quiet); }
}

// A page that is waiting says so (28 Dec 2026). A refresh in the middle of a
// training used to sit on "Nothing's training yet." for as long as the box
// took to answer, with nothing moving. Any call that has been out for a third
// of a second lights the strip along the top; the heartbeat's own calls are
// quiet, or it would never go out.
function waiting(by, quiet) {
    if (quiet) return;
    L.busy = Math.max(0, L.busy + by);
    if (L.busy && !L.busyTimer) L.busyTimer = setTimeout(() => { L.busyTimer = null; if (L.busy) document.body.classList.add("waiting"); }, 300);
    if (!L.busy) { clearTimeout(L.busyTimer); L.busyTimer = null; document.body.classList.remove("waiting"); }
}

// The overview is asked for once and shared: the list of trainings does not
// wait for it, and whatever does need it (the stages, where a training ran)
// waits for the same asking.
function overview() {
    if (L.overview) return Promise.resolve(L.overview);
    if (!L.ov) L.ov = loadOverview().finally(() => { L.ov = null; });
    return L.ov;
}

function ago(ts) {
    if (!ts) return "";
    const s = Math.max(0, Math.round(Date.now() / 1000 - ts));
    if (s < 60) return `${s}s ago`;
    if (s < 3600) return `${Math.round(s / 60)} min ago`;
    if (s < 172800) return `${Math.round(s / 3600)} h ago`;
    return `${Math.round(s / 86400)} days ago`;
}
function dur(sec) {
    if (sec == null) return "";
    sec = Math.round(sec);
    if (sec < 90) return `${sec} s`;
    if (sec < 5400) return `${Math.round(sec / 60)} min`;
    return `${(sec / 3600).toFixed(1)} h`;
}
function human(n) {
    n = Number(n || 0);
    for (const u of ["B", "KB", "MB", "GB", "TB"]) { if (n < 1024 || u === "TB") return (u === "B" ? n : n.toFixed(1)) + " " + u; n /= 1024; }
}
function num(n) { return Number(n || 0).toLocaleString(); }
function localCheck() { return ((L.overview && L.overview.backends.find(b => b.name === "local")) || {}).check || {}; }
// Same families the service marks; for a model typed by hand.
function needsLogin(id) {
    const s = (L.overview.models.find(m => m.id === id) || {});
    if (s.id) return !!s.needs_login;
    return /^(meta-llama\/|google\/gemma|mistralai\/mistral-large)/i.test(id || "");
}

// ── downloads: ask for a short-lived link, then let the browser fetch it ────
// (a click can't carry the token, and fetching a 3 GB model into memory first
// looked like a dead click; see links.py)
async function download(kind, id, path) {
    try {
        const r = await call("/api/link", { method: "POST", body: JSON.stringify({ kind, id, path: path || "" }) });
        const a = document.createElement("a");
        a.href = r.url; a.rel = "noopener";
        document.body.appendChild(a); a.click(); a.remove();
    } catch (e) { err(`Couldn't download it: ${e.message}`); }
}
document.addEventListener("click", (ev) => {
    const el = ev.target.closest("[data-dl]");
    if (!el) return;
    ev.preventDefault();
    download(el.dataset.dl, el.dataset.id, el.dataset.path);
});
function dl(kind, id, label, path = "", cls = "") {
    return `<a href="#" class="${cls}" data-dl="${kind}" data-id="${escapeHtml(id)}" data-path="${escapeHtml(path)}">${label}</a>`;
}

// ── the one modal ─────────────────────────────────────────────────────────────
function openModal(title, body, actions = "", kind = null) {
    $("modalTitle").textContent = title;
    $("modalActions").innerHTML = actions;
    $("modalBody").innerHTML = body;
    $("modal").hidden = false;
    L.modal = kind;
    document.body.classList.add("modal-open");
}
function closeModal() {
    $("modal").hidden = true;
    L.modal = null;
    document.body.classList.remove("modal-open");
}
$("modal").addEventListener("click", (ev) => { if (ev.target === $("modal")) closeModal(); });
document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && !$("modal").hidden) closeModal(); });

// ── the box ───────────────────────────────────────────────────────────────────
async function loadOverview() {
    L.overview = await call("/api/overview");
    const local = L.overview.backends.find(b => b.name === "local");
    const pill = $("boxPill");
    pill.textContent = local ? (local.ready ? `${local.label}: ready` : `${local.label}: not set up`) : "no backends";
    pill.className = "head-pill" + (local && local.ready ? "" : " hot");
    $("count-running").textContent = L.overview.counts.running || "";
}

// The extras (seren_lyceum.extras): every one this Lyceum knows, whether this
// box has what it needs, and a switch for whether New training offers it.
function extrasCard() {
    const xs = L.overview.extras || [];
    return `<div class="box-card wide">
        <div class="bc-h">Extras</div>
        <p>Things a training can switch on that aren't the training itself. None is needed. Switched off here, it isn't
           offered in New training. Add your own to <code>seren-lyceum.yaml</code> under <code>extras:</code> (the sample shows how).</p>
        <ul class="xlist">${xs.map(e => `<li class="${e.available === false ? "not" : "has"}">
            <input type="checkbox" data-extra="${escapeHtml(e.id)}" ${e.on ? "checked" : ""} title="offer it in New training" />
            <div><b>${escapeHtml(e.name)}</b>
                <span class="ui-pill">${e.available === false ? "not on this box" : e.version ? escapeHtml(e.version) : e.available ? "always there" : "not checked"}</span>
                ${e.builtin ? "" : `<span class="ui-pill">yours</span>`}
                <div class="muted small">${escapeHtml(e.say || "")}</div>
                ${e.available === false && e.install ? `<div class="muted small">To get it: ${escapeHtml(e.install)}, into the training environment, then Check again.</div>` : ""}
            </div></li>`).join("")}</ul>
    </div>`;
}

function loginCard() {
    const h = L.overview.hf_login || {};
    return `<div class="box-card">
        <div class="bc-h"><i class="ui-lamp ${h.found ? "m-ok" : "m-idle"}"></i>Hugging Face login</div>
        <p>${h.found ? `Found: ${escapeHtml(h.where)}. Models that need a login (Llama, Gemma) will use it.`
            : `None on this box. Most models don't need one; Llama and Gemma do, from an account that has accepted
               the model's licence. If node setup was given one it would be here already.`}</p>
        ${loginForm(h.found ? "Replace it" : "Save it")}
    </div>`;
}
function loginForm(label) {
    return `<div class="login-form"><input type="password" class="hfTok" autocomplete="off" spellcheck="false"
        placeholder="hf_…" />
        <button class="btn" onclick="saveLogin(this)">${label}</button>
        <div class="muted small">Make one at huggingface.co/settings/tokens (read access is enough). Kept where Hugging Face keeps it on this box, owner-only; never shown again.</div></div>`;
}
async function saveLogin(btn) {
    const inp = btn.parentElement.querySelector(".hfTok");
    const token = inp.value.trim();
    if (!token) return;
    btn.disabled = true;
    try {
        await call("/api/hf-token", { method: "POST", body: JSON.stringify({ token }) });
        inp.value = "";
        await loadOverview();
        if ($("box").classList.contains("active")) renderBox(); else renderNew();
    } catch (e) { err(e.message); btn.disabled = false; }
}

function renderBox() {
    const o = L.overview;
    if (!o) return;
    $("boxGrid").innerHTML = o.backends.map(b => {
        const c = b.check || {};
        const rows = b.kind === "local" ? [
            ["GPU", c.gpu || "none found"], ["GPU memory", c.gpu_memory_gb ? `${c.gpu_memory_gb} GB` : "-"],
            ["Python", c.python || "-"], ["torch", c.torch || "missing"], ["transformers", c.transformers || "missing"],
            ["peft", c.peft || "missing"], ["trl", c.trl || "missing"],
        ] : [["Cost", b.cost || "-"]];
        return `<div class="box-card">
            <div class="bc-h"><i class="ui-lamp ${b.ready ? "m-ok" : "m-idle"}"></i>${escapeHtml(b.label)}
              <span class="ui-pill">${b.kind === "local" ? "this box" : "cloud"}</span>
              ${b.coming ? `<span class="ui-pill m-info">coming next</span>` : ""}</div>
            <p>${escapeHtml(b.say)}</p>
            <dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(String(v))}</dd>`).join("")}</dl>
            ${b.kind === "local" ? `<button class="btn" onclick="recheck('${b.name}')">Check again</button>` : ""}
        </div>`;
    }).join("") + loginCard() + captionersCard() + extrasCard();
    watchFetches();
}

async function recheck(name) {
    $("boxGrid").innerHTML = `<div class="ui-empty">Asking again…</div>`;
    await call(`/api/backends/${name}/check`, { method: "POST" });
    await loadOverview();
    renderBox();
}

// ── trainings ────────────────────────────────────────────────────────────────
async function loadJobs() {
    const d = await call(`/api/jobs?limit=${L.shown}`);
    L.jobs = d.jobs;
    L.total = d.total ?? d.jobs.length;
    document.querySelector("#trainings .ui-split").classList.remove("is-loading");
    renderJobList();
    if (!L.sel && L.jobs.length) selectJob(L.jobs[0].id);
    else if (L.sel) loadJob(L.sel);
}

async function moreJobs() {
    L.shown += LIST_PAGE;
    try { await loadJobs(); } catch (e) { err(e.message); }
}

// How a training stands, as the shell's pill (Meninges 7): the meaning picks the
// colour, and one still going carries a lamp that pulses.
const STATE_MEANS = { running: "m-hot", starting: "m-hot", done: "m-ok", failed: "m-bad" };
// In the list a pill has 300 px to share with the training's name, and in mono
// "stopped with a problem" left room for "qwen3-1-7..." (30 Dec 2026, Chad:
// say "problem" there, "with the full phrase in the detail"). No hover title
// carries the long one: the detail beside the list says it in full.
const STATE_SHORT = { queued: "waiting", failed: "problem" };
function stateChip(st, short) {
    const s = (st || {}).state || "queued", full = STATE_SAY[s] || s;
    return `<span class="ui-pill ${STATE_MEANS[s] || ""}">${LIVE.includes(s) ? `<i class="ui-lamp live"></i>` : ""}${escapeHtml(short ? (STATE_SHORT[s] || full) : full)}</span>`;
}

function jobProgress(st) {
    if (!st) return 0;
    if (st.state === "done") return 1;
    if (st.kind === "fetch") return st.total_bytes ? Math.min(1, (st.got_bytes || 0) / st.total_bytes) : 0;
    const si = st.stage_index ?? -1;
    if (si < 0) return 0;
    const inTrain = st.total ? (st.step || 0) / st.total : 0;
    const weights = [0.03, 0.07, 0.75, 0.07, 0.08];
    let p = weights.slice(0, si).reduce((a, b) => a + b, 0);
    p += weights[si] * (si === 2 ? inTrain : 0.5);
    return Math.min(1, p);
}

function renderJobList() {
    const el = $("jobList");
    el.closest(".ui-split").classList.toggle("solo", !L.jobs.length);
    if (!L.jobs.length) { el.innerHTML = ""; return; }
    // A table, not a stack of cards: one line a training (its name, when, how
    // it stands). The line under it (what it learned from, on which model) and
    // its bar open for the one chosen and for any still running.
    const left = Math.max(0, L.total - L.jobs.length);
    // the column scrolls by itself: a redraw leaves it where the reader had it
    keepingScroll(el, () => { el.innerHTML = L.jobs.map(j => {
        const st = j.status || {};
        const live = LIVE.includes(st.state);
        const pct = Math.round(jobProgress(st) * 100);
        return `<button class="ui-row picks ${L.sel === j.id ? "sel" : ""} ${live ? "live" : ""}" onclick="selectJob('${j.id}')">
            <span class="title" title="${escapeHtml(j.name)}">${escapeHtml(j.name)}</span><span class="when">${ago(j.created_at)}</span>${stateChip(st, true)}
            <span class="under quiet">${escapeHtml(j.base_model.split("/").pop())} · ${escapeHtml(j.kind === "fetch" ? "a download" : j.dataset)}</span>
            ${live ? `<span class="ui-bar under quiet"><i style="width:${pct}%"></i></span>` : ""}
        </button>`;
    }).join(""); });
    // the well's head counts them, and Show more sits under the rows, outside the scroll
    $("jobCount").textContent = left ? `${L.jobs.length} of ${L.total}` : `${L.total}`;
    $("jobMore").innerHTML = left ? `<button class="btn small ghost" onclick="moreJobs()">Show ${Math.min(LIST_PAGE, left)} more</button>` : "";
    uiFit();
}

function selectJob(id) {
    const other = L.sel !== id;
    L.sel = id;
    renderJobList();
    if (other) $("jobDetail").classList.add("busy");      // the one on show is not the one asked for, until it arrives
    loadJob(id);
}

async function loadJob(id, quiet = false) {
    let j;
    try { [j] = await Promise.all([call(`/api/jobs/${id}`, { quiet }), overview()]); }
    catch (e) { if (L.sel === id) { L.sel = null; $("jobDetail").classList.remove("busy"); } return; }
    if (L.sel !== id) return;
    $("jobDetail").classList.remove("busy");
    renderJob(j);
}

// The learning curve. Small in the page, big in the modal; both say what the
// numbers are on both axes.
function lossChart(metrics, big = false) {
    const pts = metrics.filter(m => typeof m.loss === "number" && m.step != null);
    const ev = metrics.filter(m => typeof m.eval_loss === "number" && m.step != null);
    if (pts.length < 2) return `<div class="chart empty-chart">The learning curve appears once it starts learning.</div>`;
    const W = big ? 1000 : 420, H = big ? 440 : 210, PL = 42, PR = 12, PT = 22, PB = big ? 40 : 36;
    const xs = [...pts, ...ev].map(m => m.step), ys = [...pts.map(m => m.loss), ...ev.map(m => m.eval_loss)];
    const x0 = Math.min(...xs), x1 = Math.max(...xs) || 1;
    let y0 = Math.min(...ys), y1 = Math.max(...ys);
    const pad = (y1 - y0) * 0.06 || 0.05;
    y0 = Math.max(0, y0 - pad); y1 += pad;
    const X = s => PL + (W - PL - PR) * ((s - x0) / Math.max(1, x1 - x0));
    const Y = v => H - PB - (H - PT - PB) * ((v - y0) / Math.max(1e-9, y1 - y0));
    const yt = ticks(y0, y1, big ? 6 : 4), xt = ticks(x0, x1, big ? 8 : 4).filter(t => Number.isInteger(t));
    const line = pts.map(m => `${X(m.step).toFixed(1)},${Y(m.loss).toFixed(1)}`).join(" ");
    const ydigits = (y1 - y0) < 0.5 ? 3 : 2;
    return `<svg class="chart ${big ? "big" : ""}" viewBox="0 0 ${W} ${H}" role="img" aria-label="mistakes over the training">
        <text x="${PL}" y="13" class="ax">mistakes (loss) · lower is better</text>
        ${yt.map(t => `<line x1="${PL}" x2="${W - PR}" y1="${Y(t).toFixed(1)}" y2="${Y(t).toFixed(1)}" class="grid"/>
            <text x="${PL - 6}" y="${(Y(t) + 4).toFixed(1)}" class="ax" text-anchor="end">${t.toFixed(ydigits)}</text>`).join("")}
        ${xt.map(t => `<text x="${X(t).toFixed(1)}" y="${H - PB + 16}" class="ax" text-anchor="middle">${num(t)}</text>`).join("")}
        <text x="${(PL + W - PR) / 2}" y="${H - 3}" class="ax" text-anchor="middle">step</text>
        <line x1="${PL}" y1="${H - PB}" x2="${W - PR}" y2="${H - PB}" class="axis"/>
        <line x1="${PL}" y1="${PT}" x2="${PL}" y2="${H - PB}" class="axis"/>
        <polyline points="${line}" class="loss"/>
        ${ev.map(m => `<circle cx="${X(m.step).toFixed(1)}" cy="${Y(m.eval_loss).toFixed(1)}" r="${big ? 5 : 4}" class="evalpt"><title>step ${m.step}, on held-back examples: ${m.eval_loss.toFixed(3)}</title></circle>`).join("")}
        ${big ? pts.map(m => `<circle cx="${X(m.step).toFixed(1)}" cy="${Y(m.loss).toFixed(1)}" r="7" class="hit"><title>step ${m.step}: ${m.loss.toFixed(3)}</title></circle>`).join("") : ""}
    </svg>
    <div class="legend"><span><i class="lg-loss"></i>while learning</span>${ev.length ? `<span><i class="lg-eval"></i>on examples it never saw</span>` : ""}
        </div>`;
}
function ticks(a, b, n) {
    const span = b - a || 1, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map(f => f * mag).find(s => s >= raw) || raw;
    const out = [];
    for (let t = Math.ceil(a / step) * step; t <= b + 1e-9; t += step) out.push(+t.toFixed(10));
    return out;
}
function bigChart() {
    const j = L.job;
    if (!j) return;
    openModal(`${j.spec.name}: how it learned`, lossChart(j.metrics || [], true), "", `chart:${j.id}`);
}

function stageTrack(st) {
    const si = st.state === "done" ? 5 : (st.stage_index ?? -1);
    const failed = st.state === "failed" || st.state === "stopped";
    return `<ol class="ui-steps">${L.overview.stages.map((s, i) => {
        const cls = i < si ? "past" : i === si ? (failed ? "bad" : "now") : "";
        return `<li class="${cls}"><i></i>${STAGE_SAY[s] || s}</li>`;
    }).join("")}</ol>`;
}

function logHtml(lines) {
    return lines.slice(-400).map(l => {
        const k = (l.match(/^\[SEREN:(\w+)\]/) || [])[1];
        return k ? `<b class="pl ${k.toLowerCase()}">${escapeHtml(l)}</b>` : escapeHtml(l);
    }).join("\n");
}

function renderJob(j) {
    if ((j.spec || {}).kind === "voice") return renderVoiceJob(j);
    if ((j.spec || {}).kind === "image") return renderImageJob(j);
    if ((j.spec || {}).kind === "caption") return renderCaptionJob(j);
    if ((j.spec || {}).kind === "fetch") return renderFetchJob(j);
    const st = j.status || {}, sp = j.spec || {}, p = sp.params || {};
    const live = LIVE.includes(st.state);
    let line = st.message || "";
    if (st.stage === "train" && st.total && st.state === "running") {
        line = `Learning: step ${num(st.step)} of ${num(st.total)}` + (st.eta_seconds ? ` · about ${dur(st.eta_seconds)} left` : "");
    }
    if (st.state === "done") {
        const made = (st.artifacts || []).find(a => a.endsWith(".gguf")) || (st.artifacts || [])[0];
        line = `Done in ${dur((st.ended_at || 0) - (st.started_at || 0))}. It learned from ${num(st.rows_train || 0)} examples` +
               (made ? `; what it made is below${made.endsWith(".gguf") ? ` (${made})` : ""}.` : ".");
    }
    const where = (L.overview.backends.find(b => b.name === sp.backend) || {}).label || sp.backend;
    const elapsed = st.started_at ? ((st.ended_at || Date.now() / 1000) - st.started_at) : null;
    const facts = [
        ["Started from", sp.base_model], ["Learning", `${sp.dataset}` + (st.rows_train ? ` · ${num(st.rows_train)} examples, ${num(st.rows_eval || 0)} held back` : "")],
        ...(sp.test_dataset ? [["Tested on", sp.test_dataset]] : []),
        ["Where", where], ["How hard", `${sp.effort} · ${p.epochs} pass${p.epochs === 1 ? "" : "es"} over the data`],
        ["Coming out as", sp.export && sp.export.quant === "none" ? "the merged model + adapter" : `GGUF, ${(sp.export || {}).quant}`],
        ["Time", elapsed ? dur(elapsed) : "-"],
    ];
    if (p.attention === "flash_attention_2" || p.load_4bit) {
        facts.push(["Extras", [p.attention === "flash_attention_2" && "flash attention", p.load_4bit && "4-bit loading"].filter(Boolean).join(", ")]);
    }
    if (st.loss != null) facts.push(["Mistakes now", `${Number(st.loss).toFixed(3)} while learning` + (st.eval_loss != null ? ` · ${Number(st.eval_loss).toFixed(3)} on held-back` : "")]);
    const samples = j.samples || [];
    const logLines = j.log || [];

    // A re-render every beat must not undo what the person did: folds they
    // opened stay open, folds they closed stay closed, and the log stays where
    // they scrolled it (or follows the end, if that's where they were).
    const host = $("jobDetail");
    const same = L.job && L.job.id === j.id;
    const keep = {};
    let logAt = null;
    if (same) {
        host.querySelectorAll("details[data-k]").forEach(d => { keep[d.dataset.k] = d.open; });
        const pre = host.querySelector(".logbox pre");
        if (pre) logAt = { top: pre.scrollTop, bottom: pre.scrollHeight - pre.scrollTop - pre.clientHeight < 24 };
    }
    L.job = j;
    const isOpen = (k, dflt) => (k in keep ? keep[k] : dflt);
    const op = (k, dflt = false) => (isOpen(k, dflt) ? "open" : "");

    host.innerHTML = `
        <div class="jd-head">
            <div><h2>${escapeHtml(sp.name)}</h2><div class="muted small">${escapeHtml(j.id)}${st.fake ? " · fake run" : ""}</div></div>
            <div class="jd-actions">${stateChip(st)}
                ${dl("config", j.id, "Export config", "", "btn ghost")}
                ${live ? `<button class="btn danger" onclick="stopJob('${j.id}')" ${j.stop_requested ? "disabled" : ""}>${j.stop_requested ? "Stopping…" : "Stop"}</button>`
                       : `<button class="btn ghost" onclick="forgetJob('${j.id}')">Forget</button>`}
            </div>
        </div>
        ${stageTrack(st)}
        <div class="now-say ${st.state}">${escapeHtml(line)}</div>
        ${st.warning ? `<div class="warnbox">${escapeHtml(st.warning)}</div>` : ""}
        <div class="ui-bar big"><i style="width:${Math.round(jobProgress(st) * 100)}%"></i></div>
        <div class="two">
            <div class="panel clickable" onclick="bigChart()" title="Make it bigger">${lossChart(j.metrics || [])}
                <span class="zoom" aria-hidden="true"><svg viewBox="0 0 24 24"><circle cx="10.5" cy="10.5" r="6.5"/>
                <path d="M15.5 15.5 21 21M10.5 7.5v6M7.5 10.5h6"/></svg></span></div>
            <dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(String(v))}</dd>`).join("")}</dl>
        </div>
        ${samples.length ? `<details class="says" data-k="says" ${op("says", true)}><summary class="h3row"><h3>What it says now</h3>
            <span class="muted small">${num(samples.length)} question${samples.length === 1 ? "" : "s"} it never saw while learning${sp.test_dataset ? `, from ${escapeHtml(sp.test_dataset)}` : ""}</span>
            <span class="grow"></span>
            ${dl("samples", j.id, "Download", "", "btn ghost small-btn")}</summary>
            <div class="samples">${samples.map((s, i) => sampleHtml(s, `s${i}`, isOpen)).join("")}</div></details>` : ""}
        ${madeHtml(j, op)}
        <div class="h3row logrow"><h3>The log</h3><span class="muted small">${num(logLines.length)} lines${live ? ", still writing" : ""}</span>
            <span class="grow"></span>${logLines.length ? dl("log", j.id, "Download the whole log", "", "btn ghost small-btn") : ""}</div>
        <details class="logbox" data-k="log" ${op("log", st.state === "failed")}><summary>${isOpen("log", st.state === "failed") ? "Hide it" : "Show it"}</summary>
            <pre>${logHtml(logLines)}</pre></details>`;

    // the person's click, not the re-render (a <details> parsed open fires
    // "toggle" too, which would throw away where they'd scrolled)
    const box = host.querySelector(".logbox");
    box.querySelector("summary").addEventListener("click", () => setTimeout(() => {
        box.querySelector("summary").textContent = box.open ? "Hide it" : "Show it";
        if (box.open) { const pre = box.querySelector("pre"); pre.scrollTop = pre.scrollHeight; }
    }, 0));
    const pre = box.querySelector("pre");
    if (!logAt || logAt.bottom) pre.scrollTop = pre.scrollHeight;
    else pre.scrollTop = logAt.top;

    if (L.modal === `chart:${j.id}`) $("modalBody").innerHTML = lossChart(j.metrics || [], true);
}

// ── a voice run's page ───────────────────────────────────────────────────────
// The stages and the learning curve as usual, then the exam: the same held-back
// lines read untrained (cloning) and after every pass, beside the real clip,
// with what Whisper heard. The exam only re-renders when a new pass lands, so
// a clip you are listening to keeps playing through the page's heartbeat.
function examPasses(samples) {
    const order = [], by = {};
    for (const s of samples) {
        const k = s.epoch;
        if (!by[k]) { by[k] = { tag: k, label: s.label || k, rows: [] }; order.push(by[k]); }
        by[k].rows.push(s);
    }
    for (const ps of order) {
        ps.wer = ps.rows.reduce((n, r) => n + (r.wer || 0), 0) / Math.max(1, ps.rows.length);
        ps.ranOn = ps.rows.filter(r => r.ran_on).length;
        const sp = ps.rows.map(r => r.speed).filter(Boolean);
        ps.speed = sp.length ? sp.reduce((a, b) => a + b, 0) / sp.length : null;
    }
    return order;
}
const pct = x => `${Math.round((x || 0) * 100)}%`;
function clip(path) { return `<audio controls preload="none" data-path="${escapeHtml(path)}"></audio>`; }
function examHtml(j, passes, isOpen) {
    if (!passes.length) return `<div class="muted small">The exam appears here: first the untrained model cloning the voice, then after every pass.</div>`;
    const trained = passes.filter(x => x.tag !== "before");
    const best = trained.slice().sort((a, b) => a.wer - b.wer || a.ranOn - b.ranOn || String(b.tag).localeCompare(String(a.tag)))[0];
    const before = passes.find(x => x.tag === "before"), last = passes[passes.length - 1];
    const table = `<table class="exam"><tr><th>Read by</th><th>Words wrong</th><th>Ran on</th><th>Speed</th></tr>
        ${passes.map(x => `<tr class="${x === best ? "best" : ""}"><td>${escapeHtml(x.label)}${x === best ? ` <span class="ui-pill m-hot">best</span>` : ""}</td>
            <td>${pct(x.wer)}</td><td>${x.ranOn ? `<span class="warn">${x.ranOn} of ${x.rows.length}</span>` : "none"}</td>
            <td>${x.speed ? `${x.speed.toFixed(2)}x real time` : "-"}</td></tr>`).join("")}</table>
        <div class="muted small">"Words wrong" is what Whisper heard against the line (lower is better). "Ran on" means it didn't stop by itself.
        Training has to beat the first row: that's the voice with no training at all.</div>`;
    const lines = (passes[0].rows || []).map((r0, i) => {
        const id = (r0.audio || "").split("/").pop();
        const show = [before, best, last].filter((x, k, a) => x && a.indexOf(x) === k);
        const row = (ps) => {
            const r = ps.rows.find(x => (x.audio || "").endsWith("/" + id)) || {};
            return `<div class="ex-take"><div class="ex-l">${escapeHtml(ps.label)}${ps === best ? " · best" : ""}</div>${r.audio ? clip(r.audio) : ""}
                <div class="ex-h">${escapeHtml(r.got || "")} <span class="${r.ran_on ? "warn" : "muted"}">${pct(r.wer)} wrong${r.ran_on ? ", ran on" : ""}</span></div></div>`;
        };
        const k = `ex-all-${i}`;
        return `<div class="sample"><div class="s-ask"><span>the line</span>${escapeHtml(r0.asked || "")}</div>
            <div class="ex-take"><div class="ex-l">the real clip</div>${clip(r0.real)}</div>
            ${show.map(row).join("")}
            ${passes.length > show.length ? `<details data-k="${k}" ${isOpen(k, false) ? "open" : ""}><summary>every pass</summary>${passes.filter(x => !show.includes(x)).map(row).join("")}</details>` : ""}</div>`;
    }).join("");
    return `<details class="says" data-k="exam" ${isOpen("exam", true) ? "open" : ""}><summary class="h3row"><h3>How it sounds</h3>
        <span class="muted small">${num(passes[0].rows.length)} clip${passes[0].rows.length === 1 ? "" : "s"} it never learned from, read ${passes.length} time${passes.length === 1 ? "" : "s"}</span>
        <span class="grow"></span>${dl("samples", j.id, "Download", "", "btn ghost small-btn")}</summary>
        ${table}<div class="samples">${lines}</div></details>`;
}
L.audio = L.audio || {};
async function hydrateAudio(jobId, root) {
    if (!root) return;
    const tok = getToken();
    for (const a of root.querySelectorAll("audio[data-path]")) {
        const key = `${jobId}/${a.dataset.path}`;
        if (L.audio[key]) { if (!a.src) a.src = L.audio[key]; continue; }
        try {
            const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/out/${a.dataset.path}`, { headers: tok ? { Authorization: "Bearer " + tok } : {} });
            if (!res.ok) continue;
            L.audio[key] = URL.createObjectURL(await res.blob());
            a.src = L.audio[key];
        } catch (_) { /* the next render tries again */ }
    }
}
function renderVoiceJob(j) {
    const st = j.status || {}, sp = j.spec || {}, p = sp.params || {};
    const live = LIVE.includes(st.state);
    let line = st.message || "";
    if (st.stage === "train" && st.total && st.state === "running" && /^pass \d/.test(st.message || "")) {
        line = `Learning the voice: ${st.message}, step ${num(st.step)} of ${num(st.total)}` + (st.eta_seconds ? ` · about ${dur(st.eta_seconds)} of learning left` : "");
    }
    if (st.state === "done") {
        line = `Done in ${dur((st.ended_at || 0) - (st.started_at || 0))}.` + (st.best_pass ? ` Pass ${st.best_pass} read the exam best; it's below as Your voice.` : "");
    }
    const where = (L.overview.backends.find(b => b.name === sp.backend) || {}).label || sp.backend;
    const elapsed = st.started_at ? ((st.ended_at || Date.now() / 1000) - st.started_at) : null;
    const facts = [
        ["Started from", sp.base_model],
        ["Learning", `${sp.dataset}` + (st.rows_train ? ` · ${num(st.rows_train)} clips${st.minutes ? ` (${st.minutes} min)` : ""}, ${num(st.rows_eval || 0)} held back as the exam` : "")],
        ["Where", where], ["How hard", `${sp.effort} · ${p.epochs} pass${p.epochs === 1 ? "" : "es"}, learning rate ${p.learning_rate}`],
        ["Its name", p.speaker], ["Time", elapsed ? dur(elapsed) : "-"],
    ];
    if (st.loss != null) facts.push(["Mistakes now", `${Number(st.loss).toFixed(3)} while learning`]);
    const samples = j.samples || [];
    const passes = examPasses(samples);
    const logLines = j.log || [];
    const host = $("jobDetail");
    const same = L.job && L.job.id === j.id;
    const keep = {};
    let logAt = null, oldExam = null;
    if (same) {
        host.querySelectorAll("details[data-k]").forEach(d => { keep[d.dataset.k] = d.open; });
        const pre = host.querySelector(".logbox pre");
        if (pre) logAt = { top: pre.scrollTop, bottom: pre.scrollHeight - pre.scrollTop - pre.clientHeight < 24 };
        oldExam = host.querySelector("#voiceExam");
    }
    L.job = j;
    const isOpen = (k, dflt) => (k in keep ? keep[k] : dflt);
    const op = (k, dflt = false) => (isOpen(k, dflt) ? "open" : "");
    const sig = `${samples.length}:${(samples[samples.length - 1] || {}).audio || ""}`;
    host.innerHTML = `
        <div class="jd-head">
            <div><h2>${escapeHtml(sp.name)}</h2><div class="muted small">${escapeHtml(j.id)} · a voice${st.fake ? " · fake run" : ""}</div></div>
            <div class="jd-actions">${stateChip(st)}
                ${dl("config", j.id, "Export config", "", "btn ghost")}
                ${live ? `<button class="btn danger" onclick="stopJob('${j.id}')" ${j.stop_requested ? "disabled" : ""}>${j.stop_requested ? "Stopping…" : "Stop"}</button>`
                       : `<button class="btn ghost" onclick="forgetJob('${j.id}')">Forget</button>`}
            </div>
        </div>
        ${stageTrack(st)}
        <div class="now-say ${st.state}">${escapeHtml(line)}</div>
        ${st.warning ? `<div class="warnbox">${escapeHtml(st.warning)}</div>` : ""}
        <div class="ui-bar big"><i style="width:${Math.round(jobProgress(st) * 100)}%"></i></div>
        <div class="two">
            <div class="panel clickable" onclick="bigChart()" title="Make it bigger">${lossChart(j.metrics || [])}
                <span class="zoom" aria-hidden="true"><svg viewBox="0 0 24 24"><circle cx="10.5" cy="10.5" r="6.5"/>
                <path d="M15.5 15.5 21 21M10.5 7.5v6M7.5 10.5h6"/></svg></span></div>
            <dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(String(v))}</dd>`).join("")}</dl>
        </div>
        <div id="voiceExam" data-sig="${escapeHtml(sig)}">${examHtml(j, passes, isOpen)}</div>
        ${madeHtml(j, op)}
        <div class="h3row logrow"><h3>The log</h3><span class="muted small">${num(logLines.length)} lines${live ? ", still writing" : ""}</span>
            <span class="grow"></span>${logLines.length ? dl("log", j.id, "Download the whole log", "", "btn ghost small-btn") : ""}</div>
        <details class="logbox" data-k="log" ${op("log", st.state === "failed")}><summary>${isOpen("log", st.state === "failed") ? "Hide it" : "Show it"}</summary>
            <pre>${logHtml(logLines)}</pre></details>`;
    // the same exam as last beat: put the old one back, players and all
    if (oldExam && oldExam.dataset.sig === sig) host.querySelector("#voiceExam").replaceWith(oldExam);
    else hydrateAudio(j.id, host.querySelector("#voiceExam"));
    const box = host.querySelector(".logbox");
    box.querySelector("summary").addEventListener("click", () => setTimeout(() => {
        box.querySelector("summary").textContent = box.open ? "Hide it" : "Show it";
        if (box.open) { const pre = box.querySelector("pre"); pre.scrollTop = pre.scrollHeight; }
    }, 0));
    const pre = box.querySelector("pre");
    if (!logAt || logAt.bottom) pre.scrollTop = pre.scrollHeight;
    else pre.scrollTop = logAt.top;
    if (L.modal === `chart:${j.id}`) $("modalBody").innerHTML = lossChart(j.metrics || [], true);
}

// A thinking model writes <think>...</think> before it answers: the answer
// leads, the thinking folds away.
function sampleHtml(s, k, isOpen = () => false) {
    const got = s.got || "";
    const m = got.match(/^\s*<think>([\s\S]*?)(<\/think>|$)([\s\S]*)$/);
    const think = m ? m[1].trim() : "", said = m ? m[3].trim() : got;
    const op = (kk) => (isOpen(kk, false) ? "open" : "");
    return `<div class="sample"><div class="s-ask"><span>asked</span>${escapeHtml(s.asked || "")}</div>
        <div class="s-got"><span>it said</span>${said ? escapeHtml(said) : `<em class="muted">(it was still thinking when it ran out of room)</em>`}</div>
        ${think ? `<details data-k="${k}-think" ${op(`${k}-think`)}><summary>how it thought</summary><div class="s-exp">${escapeHtml(think)}</div></details>` : ""}
        ${s.expected ? `<details data-k="${k}-exp" ${op(`${k}-exp`)}><summary>the answer you expected</summary><div class="s-exp">${escapeHtml(s.expected)}</div></details>` : ""}</div>`;
}

// What it made, the way a person thinks of it: the model to download first,
// then the two folders behind it, each folded with its files inside.
function madeHtml(j, op) {
    const all = j.artifacts || [];
    if (!all.length) return "";
    if ((j.spec || {}).kind === "image") return madeLoraHtml(j, op);
    const link = a => dl("out", j.id, escapeHtml(a.path.split("/").pop()), a.path);
    const gguf = all.filter(a => a.path.endsWith(".gguf"));
    const group = (dir, title, say) => {
        const files = all.filter(a => a.path.startsWith(dir + "/"));
        if (!files.length) return "";
        const size = files.reduce((n, a) => n + a.bytes, 0);
        return `<details class="made-group" data-k="made-${dir}" ${op(`made-${dir}`)}><summary><b>${title}</b> <span class="muted">${human(size)} · ${say}</span></summary>
            <ul class="files">${files.map(a => `<li>${link(a)}<span>${human(a.bytes)}</span></li>`).join("")}</ul></details>`;
    };
    if (all.some(a => a.path.startsWith("voice-model/"))) {
        const files = all.filter(a => a.path.startsWith("voice-model/")), size = files.reduce((n, a) => n + a.bytes, 0);
        const top = all.filter(a => !a.path.includes("/"));
        return `<h3>What it made</h3>
            <details class="made-group" data-k="made-voice" ${op("made-voice")}><summary><b>Your voice</b> <span class="muted">${human(size)} ·
            voice-model/, a Qwen3-TTS custom voice; HOW-TO-USE.txt says how to load it</span></summary>
            <ul class="files">${files.map(a => `<li>${link(a)}<span>${human(a.bytes)}</span></li>`).join("")}</ul></details>
            <ul class="files">${top.map(a => `<li>${link(a)}<span>${human(a.bytes)}</span></li>`).join("")}</ul>`;
    }
    const rest = all.filter(a => !a.path.endsWith(".gguf") && !a.path.includes("/"));
    return `<h3>What it made</h3>
        ${gguf.map(a => `<div class="made-main"><div><div class="mm-t">Your model</div>${link(a)}
            <div class="muted small">One file. Load it in llama.cpp's llama-server, LM Studio, Ollama, or anything that reads GGUF.</div></div>
            <span class="mm-size">${human(a.bytes)}</span></div>`).join("")}
        ${group("merged", "The full model", "the base model with what it learned merged in; for more training or converting yourself")}
        ${group("adapter", "The adapter", "only what it learned, small; it goes on top of the base model")}
        ${rest.length ? `<ul class="files">${rest.map(a => `<li>${link(a)}<span>${human(a.bytes)}</span></li>`).join("")}</ul>` : ""}`;
}

async function stopJob(id) {
    if (!confirm("Stop this training? It finishes the step it's on and keeps nothing it hasn't saved.")) return;
    try { await call(`/api/jobs/${id}/stop`, { method: "POST" }); } catch (e) { err(e.message); }
    loadJob(id);
}

async function forgetJob(id) {
    if (!confirm("Forget this training? Its folder - and anything it made - is deleted.")) return;
    try { await call(`/api/jobs/${id}`, { method: "DELETE" }); } catch (e) { err(e.message); }
    L.sel = null; L.job = null;
    loadJobs();
}

// ── new training ────────────────────────────────────────────────────────────
function card(group, value, title, say, extra = "", disabled = false) {
    const on = L.pick[group] === value;
    return `<button class="card ${on ? "on" : ""}" ${disabled ? "disabled" : ""} onclick="pick('${group}', '${escapeHtml(value)}')">
        <div class="c-t">${title}</div><div class="c-s">${say}</div>${extra}</button>`;
}

function pick(group, value) {
    L.pick[group] = value;
    if (group === "model") $("modelOther").value = "";
    if (group === "effort") fillAdvanced();
    if (group === "quant") $("quantOther").value = value === L.overview.recommended_quant ? "" : value;
    renderNew();
}

function fillAdvanced(values = {}) {
    if (L.overview.image && pictureMode()) return fillAdvancedPictures(values);
    const vo = L.overview.voice, voice = vo && voiceMode();
    const lvl = (voice ? vo.effort : L.overview.effort)[L.pick.effort || "normal"];
    const dflt = voice
        ? { epochs: lvl.epochs, learning_rate: lvl.learning_rate, batch_size: vo.defaults.batch_size,
            grad_accum: vo.defaults.grad_accum, exam_clips: vo.defaults.exam_clips, speaker: vo.defaults.speaker }
        : { epochs: lvl.epochs, learning_rate: lvl.learning_rate, lora_rank: lvl.lora_rank,
            max_length: 4096, batch_size: 2, grad_accum: 8, eval_fraction: 0.05, exam_temperature: 0.7 };
    const fromPictures = (L.advMode || "").startsWith("pictures-");
    L.advMode = voice ? "voice" : "model";
    const typed = {};
    if (!fromPictures) document.querySelectorAll("[data-adv]").forEach(i => { if (i.value.trim()) typed[i.dataset.adv] = i.value.trim(); });
    $("advGrid").innerHTML = Object.entries(dflt).map(([k, v]) => `<label><span>${ADV[k][0]} <em>${ADV[k][1]}</em></span>
        <input data-adv="${k}" placeholder="${v}" value="${escapeHtml(values[k] ?? typed[k] ?? "")}" /></label>`).join("");
    if (voice) { $("advExtras").innerHTML = ""; return; }
    renderExtras();
}

// Advanced: the extras switched on in Config. A switch for each this box
// has; the ones it is missing are listed, greyed, with how to get them - a
// switch that is simply absent reads as a feature that does not exist
// (24 Oct 2026). Ticks survive a redraw, and an imported config's are put in.
function renderExtras() {
    const ticked = new Set([...document.querySelectorAll("[data-x]:checked")].map(i => i.dataset.x));
    for (const id of L.pick.extrasIds || []) ticked.add(id);
    delete L.pick.extrasIds;
    const on = (L.overview.extras || []).filter(e => e.on);
    const have = on.filter(e => e.available !== false), lack = on.filter(e => e.available === false);
    $("advExtras").innerHTML = !on.length ? "" :
        (have.length ? `<div class="ex-h">Extras</div>` + have.map(e => `<label class="ex check">
            <input type="checkbox" data-x="${escapeHtml(e.id)}" ${ticked.has(e.id) ? "checked" : ""} />
            <span>${escapeHtml(e.name)} ${e.version ? `<em>${escapeHtml(e.version)}</em>` : ""}
            <div class="muted small">${escapeHtml(e.say || "")}</div></span></label>`).join("") : "") +
        (lack.length ? `<div class="ex-h">Not on this box</div>` + lack.map(e => `<div class="ex dim"><span>${escapeHtml(e.name)}</span>
            <div class="muted small">${escapeHtml(e.say || "")} To get it: ${escapeHtml(e.install || "install what it needs")}, into the training environment, then Check again on Config.</div></div>`).join("") : "");
}

async function loadNew() {
    L.datasets = (await call("/api/datasets")).datasets;
    if (!L.pick.effort) L.pick.effort = "normal";
    if (!L.pick.quant) L.pick.quant = L.overview.recommended_quant || "Q5_K_M";
    if (!L.pick.where) {
        const ready = L.overview.backends.find(b => b.ready);
        if (ready) L.pick.where = ready.name;
    }
    if (!$("advGrid").innerHTML) fillAdvanced();
    renderNew();
}

function renderNew() {
    const o = L.overview;
    if (!o) return;
    const learn = L.datasets.filter(d => d.use !== "questions"), qsets = L.datasets.filter(d => d.use === "questions");
    const ds = learn.find(d => d.id === L.pick.data);
    $("pickData").innerHTML = (learn.length ? learn.map(d => card("data", d.id, escapeHtml(d.name),
        `${num(d.rows)} ${unitOf(d)} · ${escapeHtml(d.shape_say || "")}` + (d.note ? `<br><span class="c-note">${escapeHtml(d.note)}</span>` : ""))).join("")
        : `<div class="ui-empty">No datasets yet - add one below.</div>`) +
        (ds ? `<div class="peek-row"><button class="btn ghost small-btn" onclick="readDataset('${ds.id}')">Preview ${escapeHtml(ds.name)}</button></div>` : "");
    if (!learn.length) $("addDataBox").open = true;
    // the questions it is tested on: a question set (added as "questions to
    // test with"), or a few of its own examples held back at random
    const tsel = $("testSel"), was = L.pick.test || "";
    tsel.innerHTML = `<option value="">a few of its own examples, held back at random</option>` +
        qsets.map(d => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.name)} (${num(d.rows)} question${d.rows === 1 ? "" : "s"})</option>`).join("") +
        (qsets.length ? "" : `<option value="" disabled>no question sets yet: add one as "questions to test with"</option>`);
    tsel.value = qsets.some(d => d.id === was) ? was : "";
    L.pick.test = tsel.value;
    $("fromHip").innerHTML = (o.hippocampus || {}).configured
        ? `<div class="from-hip"><span class="muted small">Or the hippocampus's lessons: every reviewed drafting call,
            the prompt the small model saw and what finally landed.</span>
            <button class="btn" id="hipBtn" onclick="fromHippocampus()">From the hippocampus</button></div>` : "";

    const pic = !!(o.image && ds && isPictures(ds));
    $("picKind").innerHTML = "";
    if (pic) return renderNewPictures(ds);
    $("modelOther").placeholder = "owner/model-name";
    const voice = !!(o.voice && ds && ds.use === "voice");
    if ((L.advMode || "model") !== (voice ? "voice" : "model")) fillAdvanced();
    $("testRow").hidden = voice; $("quantRow").hidden = voice;
    $("outHead").innerHTML = `<span class="num">5</span> What should come out?` +
        (voice ? ` <span class="muted small">a voice model folder, and every pass's exam to listen to</span>` : "");
    const models = voice ? o.voice.models : o.models;
    if (voice && L.pick.model && !models.some(m => m.id === L.pick.model)) delete L.pick.model;
    if (!voice && L.pick.model && o.voice && o.voice.models.some(m => m.id === L.pick.model)) delete L.pick.model;
    if (L.pick.model && o.image && o.image.models.some(m => m.id === L.pick.model)) delete L.pick.model;
    $("pickModel").innerHTML = models.map(m => card("model", m.id, `${escapeHtml(m.id.split("/").pop())} <span class="size">${m.size}</span>`,
        escapeHtml(m.say), (m.fits === false ? `<span class="warn">may not fit here (~${m.need_gb} GB)</span>` : m.fits ? `<span class="fits">fits here</span>` : "") +
        (m.needs_login ? `<span class="${o.hf_login.found ? "fits" : "warn"}">${o.hf_login.found ? "login found" : "needs a login"}</span>` : ""))).join("");
    const model = $("modelOther").value.trim() || L.pick.model;
    // rebuilt only when the question changes, so a half-typed token survives a click elsewhere
    const ask = model && needsLogin(model) && !o.hf_login.found ? model : "";
    if (ask !== L.loginAskFor) $("loginAsk").innerHTML = ask
        ? `<div class="warnbox login-ask"><b>${escapeHtml(model.split("/").pop())} needs a Hugging Face login</b> from an account that has
           accepted its licence on huggingface.co. This box doesn't have one yet.${loginForm("Save it")}</div>` : "";
    L.loginAskFor = ask;

    const ready = b => voice ? !!(b.voice && b.voice.ready) : b.ready;
    $("pickWhere").innerHTML = o.backends.map(b => card("where", b.name, escapeHtml(b.label), escapeHtml(voice ? ((b.voice || {}).say || "can't train voices") : b.say),
        `<span class="cost">${escapeHtml(b.cost || "")}</span>`, !ready(b))).join("");
    $("pickEffort").innerHTML = Object.entries(voice ? o.voice.effort : o.effort).map(([k, v]) => card("effort", k, k[0].toUpperCase() + k.slice(1), escapeHtml(v.say))).join("");

    // the recommended way out leads; the rest wait in a list
    const rec = o.recommended_quant || "Q5_K_M";
    $("quantMain").innerHTML = card("quant", rec, `${rec} <span class="ui-pill m-hot">recommended</span>`, escapeHtml(o.quants[rec] || ""));
    const sel = $("quantOther");
    const others = Object.keys(o.quants).filter(k => k !== rec);
    if (sel.options.length !== others.length + 1) {
        sel.innerHTML = `<option value="">-</option>` + others.map(k => `<option value="${k}">${k === "none" ? "No GGUF" : k}: ${escapeHtml(o.quants[k])}</option>`).join("");
    }
    sel.value = L.pick.quant === rec ? "" : L.pick.quant;
    sel.classList.toggle("on", L.pick.quant !== rec);

    const where = o.backends.find(b => b.name === L.pick.where);
    const missing = [!ds && "what to learn", !model && "a model", !(where && ready(where)) && "where to train"].filter(Boolean);
    $("goSummary").innerHTML = missing.length ? `Still needed: ${missing.join(", ")}.`
        : voice ? `Teach <b>${escapeHtml(model.split("/").pop())}</b> the voice in <b>${escapeHtml(ds.name)}</b> (${num(ds.rows)} clips, ${ds.minutes} minutes), on <b>${escapeHtml(where.label)}</b>, ${escapeHtml(L.pick.effort)} effort. It reads the exam untrained first, then after every pass.`
        : `Teach <b>${escapeHtml(model.split("/").pop())}</b> the <b>${num(ds.rows)}</b> examples in <b>${escapeHtml(ds.name)}</b>, on <b>${escapeHtml(where.label)}</b>, ${escapeHtml(L.pick.effort)} effort, out as <b>${escapeHtml(L.pick.quant === "none" ? "no GGUF" : L.pick.quant)}</b>.`;
    $("goBtn").disabled = missing.length > 0;
}

// The add form, in New training (p = "ds") and on Datasets (p = "im").
function useChanged(p) {
    const use = $(p + "Use").value, folder = use === "voice" || use === "pictures";
    $(p + "File").accept = folder ? ".zip" : ".jsonl,.json,.txt";
    $(p + "Path").hidden = !folder;
    $(p + "Path").placeholder = use === "pictures" ? "or a folder on this box, e.g. /mnt/nvme/lora-train/my-set" : "or a folder on this box, e.g. /mnt/nvme/clips";
}
async function addVoiceDataset(p, name, note) {
    const f = $(p + "File").files[0], path = $(p + "Path").value.trim();
    const need = [!name && "a name", !f && !path && "a zip or a folder", !note && "a description"].filter(Boolean);
    if (need.length) { $(p + "Found").innerHTML = `<div class="ui-banner m-bad">Give it ${need.join(", ")}.</div>`; return; }
    const fd = new FormData();
    fd.append("name", name); fd.append("note", note);
    if (f) fd.append("file", f); else fd.append("path", path);
    $(p + "Found").innerHTML = `<div class="muted">Reading the clips…</div>`;
    let body;
    try { body = await call("/api/datasets/voice", { method: "POST", body: fd }); }
    catch (e) { $(p + "Found").innerHTML = `<div class="ui-banner m-bad">Couldn't use it: ${escapeHtml(e.message)}</div>`; return; }
    const d = body.dataset;
    $(p + "Found").innerHTML = foundReport(d);
    L.pick.data = d.id;
    $(p + "Name").value = ""; $(p + "File").value = ""; $(p + "Note").value = ""; $(p + "Path").value = "";
    await loadOverview();
    if (p === "im") { L.selDs = d.id; await loadDatasets(); } else { await loadNew(); fillAdvanced(); renderNew(); }
}
async function addDataset(p = "ds") {
    const f = $(p + "File").files[0], name = $(p + "Name").value.trim(), note = $(p + "Note").value.trim(), use = $(p + "Use").value;
    if (use === "voice") return addVoiceDataset(p, name, note);
    if (use === "pictures") return addPictureDataset(p, name, note);
    const need = [!name && "a name", !f && "a file", !note && "a description"].filter(Boolean);
    if (need.length) { $(p + "Found").innerHTML = `<div class="ui-banner m-bad">Give it ${need.join(", ")}.</div>`; return; }
    const fd = new FormData();
    fd.append("name", name); fd.append("note", note); fd.append("use", use); fd.append("file", f);
    $(p + "Found").innerHTML = `<div class="muted">Reading it…</div>`;
    let body;
    try { body = await call("/api/datasets", { method: "POST", body: fd }); }
    catch (e) { $(p + "Found").innerHTML = `<div class="ui-banner m-bad">Couldn't use it: ${escapeHtml(e.message)}</div>`; return; }
    const d = body.dataset;
    $(p + "Found").innerHTML = foundReport(d);
    if (use === "questions") L.pick.test = d.id; else L.pick.data = d.id;
    $(p + "Name").value = ""; $(p + "File").value = ""; $(p + "Note").value = "";
    await loadOverview();
    if (p === "im") { L.selDs = d.id; await loadDatasets(); } else await loadNew();
}

async function fromHippocampus() {
    const btn = $("hipBtn");
    btn.disabled = true;
    $("dsFound").innerHTML = `<div class="muted">Asking the hippocampus for its lessons…</div>`;
    try {
        const r = await call("/api/datasets/from-hippocampus", { method: "POST", body: JSON.stringify({ name: $("dsName").value.trim(), note: $("dsNote").value.trim() }) });
        $("dsFound").innerHTML = foundReport(r.dataset);
        L.pick.data = r.dataset.id;
        $("dsName").value = ""; $("dsNote").value = "";
        await loadOverview();
        await loadNew();
    } catch (e) {
        $("dsFound").innerHTML = `<div class="ui-banner m-bad">Couldn't get them: ${escapeHtml(e.message)}</div>`;
    } finally { if ($("hipBtn")) $("hipBtn").disabled = false; }
}

function foundReport(d) {
    if (isPictures(d)) return pictureReport(d);
    if (d.use === "voice") return `<div class="found"><b>Found ${num(d.rows)} clips</b>: ${escapeHtml(d.shape_say || "")}.
        ${d.minutes} minutes in all, ${d.seconds_avg} seconds each on average, recorded at
        ${Object.entries(d.sample_rates || {}).map(([r, n]) => `${num(r)} Hz (${num(n)})`).join(", ")}.
        ${d.has_ref ? "It has a ref.wav: that is the voice's reference." : "No ref.wav: the trainer stitches one from the cleanest clips."}
        ${d.minutes < 5 ? `<div class="warn">That's short. 10-20 minutes of clips trains well; under 5, try the no-training clone first.</div>` : ""}
        ${d.unusable ? `<div class="warn">${num(d.unusable)} couldn't be used:
          <ul>${d.unusable_shown.map(b => `<li>${b.line ? `line ${b.line}: ` : ""}${escapeHtml(b.why)}</li>`).join("")}</ul></div>` : ""}</div>`;
    return `<div class="found"><b>Found ${num(d.rows)} ${d.use === "questions" ? "questions" : "examples"}</b>: ${escapeHtml(d.shape_say || "")}.
        About ${num(d.tokens_est)} tokens in all (the pieces a model reads, about three quarters of a word each),
        ${num(d.chars_avg)} characters per example on average.
        ${d.unusable ? `<div class="warn">${num(d.unusable)} line${d.unusable === 1 ? "" : "s"} couldn't be used:
          <ul>${d.unusable_shown.map(b => `<li>line ${b.line}: ${escapeHtml(b.why)}</li>`).join("")}</ul></div>` : ""}</div>`;
}

function collectAdvanced() {
    const adv = { ...L.imported };
    document.querySelectorAll("[data-adv]").forEach(i => { if (i.value.trim()) adv[i.dataset.adv] = ADV_TEXT.has(i.dataset.adv) ? i.value.trim() : Number(i.value); });
    if (voiceMode()) return adv;
    if (pictureMode()) return collectAdvancedPictures(adv);
    // an imported lora_alpha belongs to the rank it came with; a new rank gets its own
    const rank = adv.lora_rank ?? L.overview.effort[L.pick.effort].lora_rank;
    if (adv.lora_alpha != null && rank !== L.importedRank) delete adv.lora_alpha;
    adv.extras = [...document.querySelectorAll("[data-x]:checked")].map(i => i.dataset.x);
    return adv;
}

async function startTraining() {
    const body = { dataset: L.pick.data, base_model: $("modelOther").value.trim() || L.pick.model,
                   backend: L.pick.where, effort: L.pick.effort, quant: L.pick.quant,
                   name: $("jobName").value.trim(), notes: $("jobNotes").value.trim(), advanced: collectAdvanced(),
                   test_dataset: L.pick.test || "" };
    if (pictureMode()) {
        delete body.quant; delete body.test_dataset;
        body.lora_kind = L.pick.loraKind || "character";
        body.trigger = ($("picTrigger") || {}).value?.trim() ?? "";
        if (body.advanced.arch) body.arch = body.advanced.arch;
    }
    $("goBtn").disabled = true;
    try {
        const r = await call("/api/jobs", { method: "POST", body: JSON.stringify(body) });
        L.sel = r.id;
        $("jobName").value = ""; $("jobNotes").value = "";
        L.imported = {}; $("cfgNote").textContent = "";
        switchTab("trainings");
    } catch (e) {
        err(`Couldn't start it: ${e.message}`);
        $("goBtn").disabled = false;
    }
}

// A config exported from a training fills the walkthrough back in. What it
// can't fill (a dataset this box doesn't have) it says, and leaves to pick.
async function importConfig(file) {
    let c;
    try { c = JSON.parse(await file.text()); } catch (_) { $("cfgNote").textContent = "That file isn't a config (it isn't JSON)."; return; }
    if (!c || c.kind !== "seren-lyceum-config") { $("cfgNote").textContent = "That file isn't a Lyceum config."; return; }
    const o = L.overview, said = [];
    if (c.effort && o.effort[c.effort]) L.pick.effort = c.effort;
    if (c.quant && o.quants[c.quant]) L.pick.quant = c.quant;
    if (c.base_model) {
        if (o.models.some(m => m.id === c.base_model)) { L.pick.model = c.base_model; $("modelOther").value = ""; }
        else { delete L.pick.model; $("modelOther").value = c.base_model; }
    }
    if (c.test_dataset && L.datasets.some(d => d.id === c.test_dataset)) L.pick.test = c.test_dataset;
    else if (c.test_dataset) said.push(`its test dataset (${c.test_dataset}) isn't here; it will hold back a few at random`);
    if (c.dataset && L.datasets.some(d => d.id === c.dataset)) L.pick.data = c.dataset;
    else if (c.dataset) { delete L.pick.data; said.push(`its dataset (${c.dataset}) isn't here; pick one`); }
    const b = o.backends.find(x => x.name === c.backend);
    if (b && b.ready) L.pick.where = b.name;
    else if (c.backend) said.push(`${c.backend} can't train right now; pick where`);
    const adv = c.advanced || {};
    L.imported = {};
    L.importedRank = adv.lora_rank;
    for (const k of ["lora_alpha", "warmup_ratio", "seed"]) if (adv[k] != null) L.imported[k] = adv[k];
    const lvl = o.effort[L.pick.effort];
    const values = {};
    for (const k of Object.keys(ADV)) {
        const dflt = k in lvl ? lvl[k] : { max_length: 4096, batch_size: 2, grad_accum: 8, eval_fraction: 0.05, exam_temperature: 0.7 }[k];
        if (adv[k] != null && adv[k] !== dflt) values[k] = adv[k];
    }
    // an older config said attention / load_4bit; today they are extras
    L.pick.extrasIds = [...(adv.extras || []), ...(adv.attention === "flash_attention_2" ? ["flash_attention"] : []),
                        ...(adv.load_4bit ? ["load_4bit"] : [])];
    document.querySelectorAll("[data-x]").forEach(i => { i.checked = false; });
    fillAdvanced(values);
    if (Object.keys(values).length) $("advBox").open = true;
    $("jobName").value = c.name ? `${c.name} again` : "";
    $("jobNotes").value = c.notes || "";
    $("cfgNote").textContent = `Filled in from ${c.name || file.name}.` + (said.length ? ` But ${said.join("; ")}.` : "");
    renderNew();
}

// ── datasets ─────────────────────────────────────────────────────────────────
async function loadDatasets() {
    L.datasets = (await call("/api/datasets")).datasets;
    renderDatasetList();
    if (L.selDs) showDataset(L.selDs);
}

function renderDatasetList() {
    const el = $("dsList");
    // the one chosen is always among the rows, however far down the list it sits
    const rows = L.datasets.filter((d, i) => i < L.dsShown || d.id === L.selDs);
    const left = L.datasets.length - rows.length;
    keepingScroll(el, () => { el.innerHTML = L.datasets.length ? rows.map(d => `<button class="ui-row picks ${L.selDs === d.id ? "sel" : ""}" data-ds="${d.id}" onclick="showDataset('${d.id}')">
        <span class="title" title="${escapeHtml(d.name)}">${escapeHtml(d.name)}</span><span class="when">${ago(d.added_at)}</span>${d.use === "questions" ? `<span class="ui-pill">questions</span>`
            : isPictures(d) ? `<span class="ui-pill">${d.use === "video" ? "clips" : "pictures"}</span>` : d.use === "voice" ? `<span class="ui-pill">voice</span>` : ""}
        <span class="under quiet">${num(d.rows)} ${d.use === "questions" ? "to test with" : `${unitOf(d)} to learn from`}${isPictures(d) && d.uncaptioned ? ` · ${num(d.uncaptioned)} need a caption` : ""}</span></button>`).join("")
        : `<div class="ui-empty">No datasets yet. Import one above.</div>`; });
    $("dsCount").textContent = left > 0 ? `${rows.length} of ${L.datasets.length}` : `${L.datasets.length}`;
    $("dsMore").innerHTML = left > 0 ? `<button class="btn small ghost" onclick="L.dsShown += LIST_PAGE; renderDatasetList()">Show ${Math.min(LIST_PAGE, left)} more</button>` : "";
    uiFit();
}

function rowHtml(s, clip = 1200) {
    const cut = t => escapeHtml(clip ? String(t).slice(0, clip) + (String(t).length > clip ? "…" : "") : String(t));
    return `<div class="sample">${s.text != null ? `<div class="s-got">${cut(s.text)}</div>`
        : (s.messages || []).map(m => `<div class="msg ${m.role}"><span>${m.role}</span>${cut(m.content)}</div>`).join("")}</div>`;
}

async function showDataset(id) {
    const other = L.selDs !== id;
    L.selDs = id;
    document.querySelectorAll("#dsList .ui-row").forEach(b => b.classList.toggle("sel", b.dataset.ds === id));
    if (other) $("dsDetail").classList.add("busy");
    let r;
    try { r = await call(`/api/datasets/${id}`); } catch (e) { err(e.message); return; } finally { $("dsDetail").classList.remove("busy"); }
    const d = r.dataset;
    if (isPictures(d)) return showPictureDataset(d);
    $("dsDetail").innerHTML = `<div class="jd-head"><div><h2>${escapeHtml(d.name)}</h2>
        <div class="muted small">${escapeHtml(d.source || "")}</div></div>
        <div class="jd-actions"><button class="btn" onclick="readDataset('${d.id}')">Read it all</button>
            ${dl("dataset", d.id, "Download", "", "btn ghost")}
            <button class="btn ghost" onclick="dropDataset('${d.id}')">Delete</button></div></div>
        ${d.note ? `<p class="ds-note">${escapeHtml(d.note)}</p>` : `<p class="ds-note muted">No description.</p>`}
        ${foundReport(d)}
        <h3>A few examples</h3>
        ${r.sample.map(s => rowHtml(s)).join("")}`;
    document.querySelectorAll("#dsList .ui-row").forEach(b => b.classList.toggle("sel", b.dataset.ds === id));
}

// The whole dataset, a page at a time, in the modal.
const PAGE = 25;
async function readDataset(id, offset = 0) {
    let r;
    try { r = await call(`/api/datasets/${id}/rows?offset=${offset}&limit=${PAGE}`); } catch (e) { err(e.message); return; }
    const d = L.datasets.find(x => x.id === id) || { name: id };
    const last = Math.min(r.total, offset + r.rows.length);
    const pager = `<div class="pager">
        <button class="btn ghost small-btn" ${offset <= 0 ? "disabled" : ""} onclick="readDataset('${id}', ${Math.max(0, offset - PAGE)})">← Earlier</button>
        <span class="muted small">${num(offset + 1)}-${num(last)} of ${num(r.total)}</span>
        <button class="btn ghost small-btn" ${last >= r.total ? "disabled" : ""} onclick="readDataset('${id}', ${offset + PAGE})">Later →</button></div>`;
    openModal(`${d.name}: every example`,
              `${pager}${r.rows.map((s, i) => `<div class="s-n muted small">example ${num(offset + i + 1)}</div>${rowHtml(s, 0)}`).join("")}${pager}`,
              dl("dataset", id, "Download", "", "btn ghost small-btn"), `dataset:${id}`);
    $("modalBody").scrollTop = 0;
}

async function dropDataset(id) {
    if (!confirm("Delete this dataset? Trainings that already used it keep their own copy.")) return;
    try { await call(`/api/datasets/${id}`, { method: "DELETE" }); } catch (e) { err(e.message); return; }
    L.selDs = null;
    $("dsDetail").innerHTML = `<div class="ui-empty">Pick a dataset to see what's in it.</div>`;
    loadDatasets();
    loadOverview();
}

// ── tabs and the heartbeat ───────────────────────────────────────────────────
async function switchTab(tab) {
    showTab(tab);
    err("");
    try {
        if (tab === "trainings") { const ov = overview(); await loadJobs(); await ov; }
        else await overview();
        if (tab === "new") await loadNew();
        if (tab === "datasets") await loadDatasets();
        if (tab === "box") { await loadOverview(); renderBox(); }
    } catch (e) { err(e.message); }
}

// What a beat compares: each training's state and step, nothing that only ticks.
const beatKey = jobs => Object.fromEntries(jobs.map(j => [j.id, `${j.status.state}/${j.status.step}/${j.status.got_bytes || 0}`]));

// The shell's watch() does the beating: the list is redrawn only when a
// training's state or step moved, and only while the Trainings tab is the one
// showing (a falsy url sits the beat out). A failed beat says nothing; the
// next one tries again.
function heartbeat() {
    if (L.poll) L.poll();
    L.poll = watch(
        () => document.getElementById("trainings").classList.contains("active") && `/api/jobs?limit=${L.shown}`,
        2000,
        () => renderJobList(),
        {
            fetch: (path, opts) => call(path, Object.assign({ quiet: true }, opts || {})),   // ours says what the service said; and a beat is not "loading"
            signature: d => JSON.stringify(beatKey(d.jobs)),
            each: d => {
                const was = beatKey(L.jobs);
                L.jobs = d.jobs;
                L.total = d.total ?? d.jobs.length;
                const now = beatKey(L.jobs);
                const j = L.sel && L.jobs.find(x => x.id === L.sel);
                // a live one every beat; a finished one once more, the beat it changed
                if (j && (LIVE.includes(j.status.state) || now[j.id] !== was[j.id])) loadJob(L.sel, true);
                $("count-running").textContent = L.jobs.filter(j => LIVE.includes(j.status.state)).length || "";
            },
        });
}

function reload() { L.overview = null; boot(); }

async function boot() {
    try {
        // the tab asks for what it needs: the list of trainings comes first
        // and does not wait for the box's overview (switchTab)
        const active = document.querySelector(".view.active");
        await switchTab(active ? active.id : "trainings");
    } catch (e) {
        err(`${e.message}. If this Lyceum has a token, set it with 🔑 Token.`);
    }
}

$("dsAdd").onclick = () => addDataset("ds");
$("dsUse").addEventListener("change", () => useChanged("ds"));
$("imUse").addEventListener("change", () => useChanged("im"));
$("imAdd").onclick = () => addDataset("im");
$("boxGrid").addEventListener("change", async (e) => {
    const x = e.target.closest("[data-extra]");
    if (!x) return;
    try { await call(`/api/extras/${encodeURIComponent(x.dataset.extra)}`, { method: "PUT", body: JSON.stringify({ on: x.checked }) }); await loadOverview(); }
    catch (er) { err(er.message); x.checked = !x.checked; }
});
$("goBtn").onclick = startTraining;
$("modelOther").addEventListener("input", () => { if ($("modelOther").value.trim()) delete L.pick.model; renderNew(); });
$("testSel").addEventListener("change", () => { L.pick.test = $("testSel").value; renderNew(); });
$("quantOther").addEventListener("change", () => { L.pick.quant = $("quantOther").value || L.overview.recommended_quant; renderNew(); });
$("cfgFile").addEventListener("change", () => { const f = $("cfgFile").files[0]; if (f) importConfig(f); $("cfgFile").value = ""; });

// ── pictures (seren_lyceum.image) ────────────────────────────────────────────
// A picture dataset picks the walkthrough's picture mode: what kind of LoRA
// (character, style, thing - the same trainer, different advice about the
// captions), its trigger word, picture models, steps rather than passes, and
// a LoRA for ComfyUI out instead of a GGUF. The caption helper lives on the
// dataset's page. Pictures load through the token like the voice clips do.
function isPictures(d) { return !!d && (d.use === "image" || d.use === "video"); }
function pictureMode() { return isPictures(pickedDs()); }
function unitOf(d) { return d.use === "voice" || d.use === "video" ? "clips" : d.use === "image" ? "pictures" : "examples"; }
const PIC_ADV = {
    steps: ["Steps it learns for", "steps"], learning_rate: ["How big each lesson's step is", "learning rate"],
    lora_rank: ["How much new it can hold", "LoRA rank"], save_every: ["A checkpoint and samples every", "save every"],
    batch_size: ["Pictures at once", "batch size"], caption_dropout: ["Share of steps it sees no caption", "caption dropout"],
    sample_seed: ["The samples' seed", "seed"], resolution: ["Sizes it learns at", "resolution"],
};
L.imgs = L.imgs || {};

async function authedUrl(url) {
    if (L.imgs[url]) return L.imgs[url];
    const tok = getToken();
    const res = await fetch(url, { headers: tok ? { Authorization: "Bearer " + tok } : {} });
    if (!res.ok) throw new Error(res.status);
    return (L.imgs[url] = URL.createObjectURL(await res.blob()));
}
async function hydrateImgs(root) {
    if (!root) return;
    for (const el of root.querySelectorAll("[data-src]")) {
        if (el.src && el.src.startsWith("blob:")) continue;
        try { el.src = await authedUrl(el.dataset.src); } catch (_) { el.classList.add("broken"); }
    }
}
function mediaUrl(ds, media) { return `/api/datasets/${encodeURIComponent(ds)}/media/${encodeURIComponent(media.split("/").pop())}`; }
function outUrl(job, path) { return `/api/jobs/${encodeURIComponent(job)}/out/${path}`; }
function thumb(url, cls = "thumb", video = false) {
    return video ? `<video class="${cls}" data-src="${escapeHtml(url)}" muted loop preload="none" onmouseenter="this.play()" onmouseleave="this.pause()"></video>`
                 : `<img class="${cls}" data-src="${escapeHtml(url)}" alt="" loading="lazy" />`;
}

function pictureReport(d) {
    const kind = d.use === "video" ? "clips" : "pictures";
    return `<div class="found"><b>Found ${num(d.rows)} ${kind}</b>: ${escapeHtml(d.shape_say || "")}.
        ${num(d.captioned)} ha${d.captioned === 1 ? "s" : "ve"} a caption${d.uncaptioned ? `, <b>${num(d.uncaptioned)} need${d.uncaptioned === 1 ? "s" : ""} one</b>: the caption helper on the Datasets tab can write them` : ""}.
        ${d.largest ? `From ${num(d.smallest)} to ${num(d.largest)} px.` : ""}
        ${d.trigger_guess ? `Most captions start with <b>${escapeHtml(d.trigger_guess)}</b>: that looks like its trigger word.` : ""}
        ${d.warning ? `<div class="warn">${escapeHtml(d.warning)}</div>` : ""}
        ${d.rows < 15 ? `<div class="warn">That's few. A character wants 20-40 varied pictures, a style 30 or more.</div>` : ""}
        ${d.unusable ? `<div class="warn">${num(d.unusable)} couldn't be used:
          <ul>${d.unusable_shown.map(b => `<li>${escapeHtml(b.why)}</li>`).join("")}</ul></div>` : ""}</div>`;
}

async function addPictureDataset(p, name, note) {
    const f = $(p + "File").files[0], path = $(p + "Path").value.trim();
    const need = [!name && "a name", !f && !path && "a zip or a folder"].filter(Boolean);
    if (need.length) { $(p + "Found").innerHTML = `<div class="ui-banner m-bad">Give it ${need.join(", ")}.</div>`; return; }
    const fd = new FormData();
    fd.append("name", name); fd.append("note", note);
    if (f) fd.append("file", f); else fd.append("path", path);
    $(p + "Found").innerHTML = `<div class="muted">Reading the pictures…</div>`;
    let body;
    try { body = await call("/api/datasets/images", { method: "POST", body: fd }); }
    catch (e) { $(p + "Found").innerHTML = `<div class="ui-banner m-bad">Couldn't use it: ${escapeHtml(e.message)}</div>`; return; }
    const d = body.dataset;
    $(p + "Found").innerHTML = pictureReport(d);
    L.pick.data = d.id;
    $(p + "Name").value = ""; $(p + "File").value = ""; $(p + "Note").value = ""; $(p + "Path").value = "";
    await loadOverview();
    if (p === "im") { L.selDs = d.id; await loadDatasets(); } else { await loadNew(); fillAdvanced(); renderNew(); }
}

// ── the walkthrough in picture mode ──
function renderNewPictures(ds) {
    const o = L.overview, im = o.image, video = ds.use === "video";
    if (L.advMode !== "pictures-" + ds.use) fillAdvanced();
    if (!L.pick.loraKind) L.pick.loraKind = "character";
    const kinds = im.kinds, k = kinds[L.pick.loraKind];
    if (L.picTriggerFor !== ds.id) { L.picTriggerFor = ds.id; L.picTrigger = ds.trigger_guess || ""; }
    $("picKind").innerHTML = `<div class="pic-kind">
        <div class="step-h sub">What kind of LoRA?
            <span class="tip" title="The same training either way. What changes is the advice about captions: a LoRA learns whatever its captions DON'T explain.">?</span></div>
        <div class="cards three">${Object.entries(kinds).map(([id, v]) => `<button class="card ${L.pick.loraKind === id ? "on" : ""}" onclick="L.pick.loraKind='${id}'; renderNew()">
            <div class="c-t">${escapeHtml(v.name)}</div><div class="c-s">${escapeHtml(v.say)}</div></button>`).join("")}</div>
        <div class="kind-say"><b>Captions:</b> ${escapeHtml(k.captions)} <span class="muted">${escapeHtml(k.how_many)}</span></div>
        <div class="row"><label class="trig"><span class="muted small">Trigger word</span>
            <input id="picTrigger" placeholder="a made-up word, e.g. wr3n" value="${escapeHtml(L.picTrigger || "")}" oninput="L.picTrigger=this.value; renderGoPictures()" /></label>
            <span class="tip" title="A word the model doesn't know yet, used in your prompts to call this up. Captions that don't have it get it put in front. Leave it empty and the LoRA is always on when loaded.">?</span>
            ${ds.uncaptioned ? `<span class="warn small">${num(ds.uncaptioned)} of ${num(ds.rows)} have no caption yet.
                <button class="btn ghost small-btn" onclick="L.selDs='${ds.id}'; switchTab('datasets')">Caption them first</button></span>` : ""}
        </div></div>`;
    $("testRow").hidden = true; $("quantRow").hidden = true;
    $("outHead").innerHTML = `<span class="num">5</span> What should come out?
        <span class="muted small">a LoRA (.safetensors) for ComfyUI, a checkpoint every ${num(collectAdvancedPictures({}).save_every || im.defaults.save_every)} steps, and the sample grid to pick one by eye</span>`;
    const models = im.models.filter(m => m.modality === (video ? "video" : "image"));
    if (L.pick.model && !models.some(m => m.id === L.pick.model)) delete L.pick.model;
    $("pickModel").innerHTML = models.map(m => card("model", m.id, `${escapeHtml(m.name)} ${m.house ? `<span class="ui-pill m-hot">on this box</span>` : ""}`,
        escapeHtml(m.say || ""), (m.fits === false ? `<span class="warn">may not fit here (~${m.need_gb} GB)</span>` : m.fits ? `<span class="fits">fits here</span>` : "") +
        (m.gated ? `<span class="${o.hf_login.found ? "fits" : "warn"}">${o.hf_login.found ? "gated: accept its licence on Hugging Face" : "gated: needs a login"}</span>` : ""))).join("");
    $("modelOther").placeholder = "owner/model-name, or a file on this box (say its family in Advanced)";
    const ready = b => !!(b.image && b.image.ready);
    if (L.pick.where && !ready(o.backends.find(b => b.name === L.pick.where) || {})) delete L.pick.where;
    if (!L.pick.where) { const r = o.backends.find(ready); if (r) L.pick.where = r.name; }
    $("pickWhere").innerHTML = o.backends.map(b => card("where", b.name, escapeHtml(b.label),
        escapeHtml((b.image || {}).say || "can't train pictures"), `<span class="cost">${escapeHtml(b.cost || "")}</span>`, !ready(b))).join("");
    $("pickEffort").innerHTML = Object.entries(video ? im.video_effort : im.effort).map(([kk, v]) =>
        card("effort", kk, kk[0].toUpperCase() + kk.slice(1), escapeHtml(v.say))).join("");
    renderGoPictures();
}
function renderGoPictures() {
    const o = L.overview, ds = pickedDs();
    if (!ds) return;
    const model = $("modelOther").value.trim() || L.pick.model;
    const m = o.image.models.find(x => x.id === model);
    const where = o.backends.find(b => b.name === L.pick.where);
    const trig = ($("picTrigger") || {}).value || "";
    const missing = [!model && "a model", !(where && where.image && where.image.ready) && "where to train"].filter(Boolean);
    const kind = o.image.kinds[L.pick.loraKind || "character"].name.toLowerCase();
    $("goSummary").innerHTML = missing.length ? `Still needed: ${missing.join(", ")}.`
        : `Teach <b>${escapeHtml(m ? m.name : model.split("/").pop())}</b> ${escapeHtml(kind)} from the <b>${num(ds.rows)}</b> ${unitOf(ds)} in <b>${escapeHtml(ds.name)}</b>` +
          (trig ? `, called up by <b>${escapeHtml(trig)}</b>` : `, always on (no trigger word)`) +
          `, on <b>${escapeHtml(where.label)}</b>, ${escapeHtml(L.pick.effort)} effort. It draws the samples before it learns anything, then every few hundred steps.`;
    $("goBtn").disabled = missing.length > 0;
}
function fillAdvancedPictures(values = {}) {
    const im = L.overview.image, ds = pickedDs(), video = !!ds && ds.use === "video";
    const lvl = (video ? im.video_effort : im.effort)[L.pick.effort || "normal"] || im.effort.normal;
    const d = im.defaults;
    const dflt = { steps: lvl.steps, learning_rate: lvl.learning_rate, lora_rank: lvl.lora_rank, save_every: d.save_every,
                   batch_size: d.batch_size, caption_dropout: d.caption_dropout, sample_seed: d.sample_seed,
                   resolution: video ? "480" : d.resolution.join(", ") };
    const same = (L.advMode || "").startsWith("pictures-");
    L.advMode = "pictures-" + (ds ? ds.use : "image");
    const typed = {};
    if (same) document.querySelectorAll("[data-adv]").forEach(i => { if (i.value.trim()) typed[i.dataset.adv] = i.value.trim(); });
    const prompts = same && $("advPrompts") ? $("advPrompts").value : "";
    $("advGrid").innerHTML = Object.entries(dflt).map(([k, v]) => `<label><span>${PIC_ADV[k][0]} <em>${PIC_ADV[k][1]}</em></span>
        <input data-adv="${k}" placeholder="${escapeHtml(String(v))}" value="${escapeHtml(values[k] ?? typed[k] ?? "")}" /></label>`).join("") +
        `<label class="wide"><span>The model's family <em>arch</em></span><input data-adv="arch" placeholder="from the model you picked (krea2, flux, sdxl, wan22_14b…)" value="${escapeHtml(values.arch || typed.arch || "")}" /></label>`;
    $("advExtras").innerHTML = `<label class="wide prompts"><span>What the sample grid draws <em>one prompt a line; empty = the kind's own scenes and two of your captions</em></span>
        <textarea id="advPrompts" rows="4" placeholder="wr3n, sitting in a cafe holding a coffee cup, window light">${escapeHtml(values.sample_prompts || prompts)}</textarea></label>`;
}
function collectAdvancedPictures(adv) {
    const out = {};
    document.querySelectorAll("[data-adv]").forEach(i => {
        const k = i.dataset.adv, v = i.value.trim();
        if (!v || !(k in PIC_ADV || k === "arch")) return;
        out[k] = k === "resolution" ? v.split(/[ ,]+/).filter(Boolean).map(Number) : k === "arch" ? v : Number(v);
    });
    const pr = $("advPrompts") ? $("advPrompts").value.split("\n").map(x => x.trim()).filter(Boolean) : [];
    if (pr.length) out.sample_prompts = pr;
    if (out.save_every) out.sample_every = out.save_every;
    return { ...adv, ...out };
}

// ── a picture run's page: the sample grid is the exam ──
function gridSig(grid) { return grid ? Object.entries(grid.steps || {}).map(([k, v]) => `${k}:${v.length}`).join(",") : ""; }
function gridHtml(j) {
    const g = j.grid;
    if (!g || !Object.keys(g.steps || {}).length) return `<div class="muted small">The sample grid appears here: first what the model draws before it learns anything, then every ${num((j.spec.params || {}).sample_every || 250)} steps.</div>`;
    const steps = Object.keys(g.steps).map(Number).sort((a, b) => a - b);
    const cell = (step, i) => {
        const f = (g.steps[String(step)] || []).find(x => x.split("/").pop().startsWith(String(i).padStart(2, "0") + "."));
        return f ? `<td><button class="gcell" onclick="bigSample('${j.id}', '${escapeHtml(f)}', ${i}, ${step})">${thumb(outUrl(j.id, f), "gimg", f.endsWith(".mp4"))}</button></td>` : `<td class="gempty"></td>`;
    };
    return `<div class="gscroll"><table class="pgrid"><tr><th></th>${steps.map(s => `<th>${s === 0 ? "before" : `step ${num(s)}`}</th>`).join("")}</tr>
        ${g.prompts.map((p, i) => `<tr><th class="gp" title="${escapeHtml(p)}">${escapeHtml(p.length > 70 ? p.slice(0, 70) + "…" : p)}</th>${steps.map(s => cell(s, i)).join("")}</tr>`).join("")}</table></div>
        <div class="muted small">Same prompt and seed along each row, so the only thing changing across is what it's learned. The first column is the
        model untrained: the one to beat. Earlier checkpoints bend more; later ones are more faithful. Every one of them is kept.</div>`;
}
async function bigSample(job, path, i, step) {
    const p = ((L.job || {}).grid || {}).prompts || [];
    openModal(`${step === 0 ? "Before training" : `Step ${num(step)}`}: sample ${i + 1}`,
              `<div class="bigpic">${path.endsWith(".mp4") ? `<video controls autoplay loop data-src="${escapeHtml(outUrl(job, path))}"></video>` : `<img data-src="${escapeHtml(outUrl(job, path))}" alt="" />`}</div>
               <p class="muted">${escapeHtml(p[i] || "")}</p>`, "", `sample:${job}`);
    hydrateImgs($("modalBody"));
}
function renderImageJob(j) {
    const st = j.status || {}, sp = j.spec || {}, p = sp.params || {};
    const live = LIVE.includes(st.state);
    let line = st.message || "";
    if (st.stage === "train" && st.state === "running" && st.step && st.total && /^learning/.test(st.message || "")) {
        line = `Learning: step ${num(st.step)} of ${num(st.total)}` + (st.eta_s ? ` · about ${dur(st.eta_s)} left` : "") +
               (st.s_per_step ? ` · ${Number(st.s_per_step).toFixed(1)} s a step` : "");
    }
    if (st.state === "done") line = `Done in ${dur((st.ended_at || 0) - (st.started_at || 0))}. Pick a checkpoint from the grid; the LoRA and every checkpoint are below.`;
    const where = (L.overview.backends.find(b => b.name === sp.backend) || {}).label || sp.backend;
    const elapsed = st.started_at ? ((st.ended_at || Date.now() / 1000) - st.started_at) : null;
    const kinds = (L.overview.image || {}).kinds || {};
    const facts = [
        ["Started from", sp.base_model + (sp.arch ? ` (${sp.arch})` : "")],
        ["Learning", `${sp.dataset}` + (st.rows_train ? ` · ${num(st.rows_train)} ${p.modality === "video" ? "clips" : "pictures"}` : "")],
        ["Kind", ((kinds[p.lora_kind] || {}).name || p.lora_kind || "-") + (p.trigger ? ` · trigger ${p.trigger}` : " · no trigger")],
        ["Where", where], ["How hard", `${sp.effort} · ${num(p.steps)} steps, rank ${p.lora_rank}, learning rate ${p.learning_rate}`],
        ["Time", elapsed ? dur(elapsed) : "-"],
    ];
    if (st.loss != null) facts.push(["Mistakes now", `${Number(st.loss).toFixed(3)} (noisy for pictures: trust the grid, not this)`]);
    if ((st.checkpoints || []).length) facts.push(["Checkpoints", st.checkpoints.map(num).join(", ")]);
    const logLines = j.log || [];
    const host = $("jobDetail");
    const same = L.job && L.job.id === j.id;
    const keep = {};
    let logAt = null, oldGrid = null;
    if (same) {
        host.querySelectorAll("details[data-k]").forEach(d => { keep[d.dataset.k] = d.open; });
        const pre = host.querySelector(".logbox pre");
        if (pre) logAt = { top: pre.scrollTop, bottom: pre.scrollHeight - pre.scrollTop - pre.clientHeight < 24 };
        oldGrid = host.querySelector("#picGrid");
    }
    L.job = j;
    const isOpen = (k, dflt) => (k in keep ? keep[k] : dflt);
    const op = (k, dflt = false) => (isOpen(k, dflt) ? "open" : "");
    const sig = gridSig(j.grid);
    host.innerHTML = `
        <div class="jd-head">
            <div><h2>${escapeHtml(sp.name)}</h2><div class="muted small">${escapeHtml(j.id)} · a ${p.modality === "video" ? "video" : "picture"} LoRA${st.fake ? " · fake run" : ""}</div></div>
            <div class="jd-actions">${stateChip(st)}
                ${dl("config", j.id, "Export config", "", "btn ghost")}
                ${live ? `<button class="btn danger" onclick="stopJob('${j.id}')" ${j.stop_requested ? "disabled" : ""}>${j.stop_requested ? "Stopping…" : "Stop"}</button>`
                       : `<button class="btn ghost" onclick="forgetJob('${j.id}')">Forget</button>`}
            </div>
        </div>
        ${stageTrack(st)}
        <div class="now-say ${st.state}">${escapeHtml(line)}</div>
        ${st.warning ? `<div class="warnbox">${escapeHtml(st.warning)}</div>` : ""}
        <div class="ui-bar big"><i style="width:${Math.round(jobProgress(st) * 100)}%"></i></div>
        <div class="two">
            <div class="panel clickable" onclick="bigChart()" title="Make it bigger">${lossChart(j.metrics || [])}
                <span class="zoom" aria-hidden="true"><svg viewBox="0 0 24 24"><circle cx="10.5" cy="10.5" r="6.5"/>
                <path d="M15.5 15.5 21 21M10.5 7.5v6M7.5 10.5h6"/></svg></span></div>
            <dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(String(v))}</dd>`).join("")}</dl>
        </div>
        <details class="says" data-k="grid" ${op("grid", true)}><summary class="h3row"><h3>What it draws</h3>
            <span class="muted small">the sample grid: your eyes are the exam</span></summary>
            <div id="picGrid" data-sig="${escapeHtml(sig)}">${gridHtml(j)}</div></details>
        ${madeHtml(j, op)}
        <div class="h3row logrow"><h3>The log</h3><span class="muted small">${num(logLines.length)} lines${live ? ", still writing" : ""}</span>
            <span class="grow"></span>${logLines.length ? dl("log", j.id, "Download the whole log", "", "btn ghost small-btn") : ""}</div>
        <details class="logbox" data-k="log" ${op("log", st.state === "failed")}><summary>${isOpen("log", st.state === "failed") ? "Hide it" : "Show it"}</summary>
            <pre>${logHtml(logLines)}</pre></details>`;
    if (oldGrid && oldGrid.dataset.sig === sig) host.querySelector("#picGrid").replaceWith(oldGrid);
    else hydrateImgs(host.querySelector("#picGrid"));
    const box = host.querySelector(".logbox");
    box.querySelector("summary").addEventListener("click", () => setTimeout(() => {
        box.querySelector("summary").textContent = box.open ? "Hide it" : "Show it";
        if (box.open) { const pre = box.querySelector("pre"); pre.scrollTop = pre.scrollHeight; }
    }, 0));
    const pre = box.querySelector("pre");
    if (!logAt || logAt.bottom) pre.scrollTop = pre.scrollHeight;
    else pre.scrollTop = logAt.top;
    if (L.modal === `chart:${j.id}`) $("modalBody").innerHTML = lossChart(j.metrics || [], true);
}
function madeLoraHtml(j, op) {
    const all = j.artifacts || [];
    const link = a => dl("out", j.id, escapeHtml(a.path.split("/").pop()), a.path);
    const main = all.filter(a => a.path.endsWith(".safetensors") && !a.path.includes("/"));
    const ck = all.filter(a => a.path.startsWith("checkpoints/"));
    const rest = all.filter(a => !a.path.includes("/") && !a.path.endsWith(".safetensors"));
    if (!main.length && !ck.length) return "";
    const size = ck.reduce((n, a) => n + a.bytes, 0);
    return `<h3>What it made</h3>
        ${main.map(a => `<div class="made-main"><div><div class="mm-t">Your LoRA</div>${link(a)}
            <div class="muted small">One file. Into ComfyUI/models/loras/, then a Load LoRA node, strength 1.0 to start. HOW-TO-USE.txt has the rest.</div></div>
            <span class="mm-size">${human(a.bytes)}</span></div>`).join("")}
        ${ck.length ? `<details class="made-group" data-k="made-ck" ${op("made-ck")}><summary><b>Every checkpoint</b> <span class="muted">${human(size)} ·
            ${num(ck.length)} of them; the grid shows what each one draws</span></summary>
            <ul class="files">${ck.map(a => `<li>${link(a)}<span>${human(a.bytes)}</span></li>`).join("")}</ul></details>` : ""}
        ${rest.length ? `<ul class="files">${rest.map(a => `<li>${link(a)}<span>${human(a.bytes)}</span></li>`).join("")}</ul>` : ""}`;
}

// ── the caption helper's run page ──
function renderCaptionJob(j) {
    const st = j.status || {}, sp = j.spec || {}, p = sp.params || {};
    const live = LIVE.includes(st.state);
    const caps = j.captions || [];
    let line = st.message || "";
    if (st.state === "done") line = `${num(caps.length)} captions written in ${dur((st.ended_at || 0) - (st.started_at || 0))}. Read them, then use them; fix any by hand in the dataset after.`;
    const host = $("jobDetail");
    const same = L.job && L.job.id === j.id;
    const keep = {};
    if (same) host.querySelectorAll("details[data-k]").forEach(d => { keep[d.dataset.k] = d.open; });
    const old = same ? host.querySelector("#capList") : null;
    const used = same ? ($("capUsed") || {}).innerHTML || "" : "";
    L.job = j;
    const isOpen = (k, dflt) => (k in keep ? keep[k] : dflt);
    const sig = String(caps.length);
    const logLines = j.log || [];
    const kinds = (L.overview.image || {}).kinds || {};
    host.innerHTML = `
        <div class="jd-head">
            <div><h2>${escapeHtml(sp.name)}</h2><div class="muted small">${escapeHtml(j.id)} · the caption helper${st.fake ? " · fake run" : ""}</div></div>
            <div class="jd-actions">${stateChip(st)}
                ${caps.length && !live ? `<button class="btn primary" id="capUse" ${used ? "disabled" : ""} onclick="useCaptions('${j.id}', '${escapeHtml(sp.dataset)}')">Use these captions</button>` : ""}
                ${live ? `<button class="btn danger" onclick="stopJob('${j.id}')" ${j.stop_requested ? "disabled" : ""}>${j.stop_requested ? "Stopping…" : "Stop"}</button>`
                       : `<button class="btn ghost" onclick="forgetJob('${j.id}')">Forget</button>`}
            </div>
        </div>
        ${stageTrack(st)}
        <div class="now-say ${st.state}">${escapeHtml(line)}</div>
        <div id="capUsed">${used}</div>
        <div class="ui-bar big"><i style="width:${Math.round(jobProgress(st) * 100)}%"></i></div>
        <dl class="facts"><dt>Looked with</dt><dd>${escapeHtml(sp.base_model)}</dd><dt>For</dt><dd>${escapeHtml(sp.dataset)} · ${escapeHtml((kinds[p.lora_kind] || {}).name || p.lora_kind || "")}${p.trigger ? ` · trigger ${escapeHtml(p.trigger)}` : ""}</dd>
            <dt>Which</dt><dd>${p.overwrite ? "every picture, written again" : "only the ones with no caption"}</dd></dl>
        <div id="capList" data-sig="${sig}" class="pics">${caps.map(c => `<div class="pic"><div class="pic-img">${thumb(mediaUrl(sp.dataset, c.media), "thumb", c.media.endsWith(".mp4"))}</div>
            <div class="pic-cap"><div>${escapeHtml(c.caption)}</div>${c.before ? `<div class="muted small">before: ${escapeHtml(c.before)}</div>` : ""}</div></div>`).join("")
            || `<div class="muted small">The captions appear here as it writes them.</div>`}</div>
        <div class="h3row logrow"><h3>The log</h3><span class="grow"></span></div>
        <details class="logbox" data-k="log" ${isOpen("log", st.state === "failed") ? "open" : ""}><summary>Show it</summary><pre>${logHtml(logLines)}</pre></details>`;
    if (old && old.dataset.sig === sig) host.querySelector("#capList").replaceWith(old);
    else hydrateImgs(host.querySelector("#capList"));
}
async function useCaptions(job, ds) {
    const b = $("capUse");
    if (b) b.disabled = true;
    try {
        const r = await call(`/api/datasets/${ds}/captions/from/${job}`, { method: "POST", body: "{}" });
        $("capUsed").innerHTML = `<div class="found">${num(r.changed)} caption${r.changed === 1 ? "" : "s"} put into <b>${escapeHtml(ds)}</b>` +
            `${r.dataset.uncaptioned ? `; ${num(r.dataset.uncaptioned)} still have none` : "; every picture has one now"}.
            <button class="btn ghost small-btn" onclick="L.selDs='${escapeHtml(ds)}'; switchTab('datasets')">Read them in the dataset</button></div>`;
        loadOverview();
    } catch (e) { err(e.message); if (b) b.disabled = false; }
}

// ── a picture dataset's page: every picture with its caption, editable ──
const PIC_PAGE = 24;
async function showPictureDataset(d, offset = 0) {
    L.selDs = d.id;
    let r;
    try { r = await call(`/api/datasets/${d.id}/rows?offset=${offset}&limit=${PIC_PAGE}`); } catch (e) { err(e.message); return; }
    L.picRows = Object.fromEntries(r.rows.map(x => [x.media, x.caption || ""]));
    L.picDs = d;
    const o = L.overview, im = o.image || {}, pr = (o.backends || []).find(b => b.image && b.image.captions);
    const last = Math.min(r.total, offset + r.rows.length);
    const pager = `<div class="pager">
        <button class="btn ghost small-btn" ${offset <= 0 ? "disabled" : ""} onclick="showPictureDataset(L.picDs, ${Math.max(0, offset - PIC_PAGE)})">← Earlier</button>
        <span class="muted small">${num(offset + 1)}-${num(last)} of ${num(r.total)}</span>
        <button class="btn ghost small-btn" ${last >= r.total ? "disabled" : ""} onclick="showPictureDataset(L.picDs, ${offset + PIC_PAGE})">Later →</button></div>`;
    const kinds = im.kinds || {};
    const noBox = ((o.backends || []).find(b => b.name === "local") || {}).image;
    $("dsDetail").innerHTML = `<div class="jd-head"><div><h2>${escapeHtml(d.name)}</h2>
        <div class="muted small">${escapeHtml(d.source || "")}</div></div>
        <div class="jd-actions">${dl("dataset", d.id, "Download the captions", "", "btn ghost")}
            <button class="btn ghost" onclick="dropDataset('${d.id}')">Delete</button></div></div>
        ${d.note ? `<p class="ds-note">${escapeHtml(d.note)}</p>` : ""}
        ${pictureReport(d)}
        <details class="caphelp" ${d.uncaptioned ? "open" : ""}><summary><b>The caption helper</b> <span class="muted small">a vision model writes the captions; you read and fix them</span></summary>
            ${pr ? `<div class="adv-grid">
                <label><span>Kind of LoRA</span><select id="chKind" onchange="$('chSubjRow').hidden = this.value !== 'thing'">${Object.entries(kinds).map(([k, v]) => `<option value="${k}">${escapeHtml(v.name)}</option>`).join("")}</select></label>
                <label><span>Trigger word</span><input id="chTrig" value="${escapeHtml(d.trigger_guess || "")}" placeholder="e.g. wr3n" /></label>
                <label><span>Looks with</span><select id="chModel">${captionerOptions()}</select></label>
                <label id="chSubjRow" hidden><span>The thing, in a few words</span><input id="chSubj" placeholder="e.g. the green cable-knit sweater" /></label>
                <label class="check wide"><input type="checkbox" id="chOver" /> <span>write them all again (the old caption shows beside each new one)</span></label>
              </div>
              <div class="add-go"><button class="btn" onclick="startCaptions('${d.id}')">Write the captions</button>
              <span class="muted small">It runs like a training, on ${escapeHtml(pr.label)}; a model that isn't here yet is downloaded first.</span></div>
              <details class="cap-more"><summary>Captioning models</summary><div class="cap-models">${captionersHtml()}</div></details>`
            : `<div class="muted small">No box here can run it: ${escapeHtml(noBox ? noBox.say : "no picture training environment")}</div>`}
        </details>
        <div class="h3row"><h3>Every picture</h3><span class="grow"></span>
            <button class="btn small-btn" id="capSave" onclick="saveCaptions('${d.id}')" disabled>Save captions</button></div>
        ${pager}
        <div class="pics" id="dsPics">${r.rows.map(x => `<div class="pic"><div class="pic-img">${thumb(mediaUrl(d.id, x.media), "thumb", x.type === "video")}
            <div class="muted small">${escapeHtml(x.src || x.media.split("/").pop())}${x.w ? ` · ${x.w}×${x.h}` : ""}</div></div>
            <textarea class="pic-edit ${x.caption ? "" : "bare"}" data-media="${escapeHtml(x.media)}" rows="5" placeholder="no caption yet"
                oninput="$('capSave').disabled = false; this.classList.toggle('changed', this.value !== L.picRows[this.dataset.media])">${escapeHtml(x.caption || "")}</textarea></div>`).join("")}</div>
        ${pager}`;
    document.querySelectorAll("#dsList .ui-row").forEach(b => b.classList.toggle("sel", b.dataset.ds === d.id));
    hydrateImgs($("dsPics"));
    watchFetches();
}
async function saveCaptions(ds) {
    const caps = {};
    document.querySelectorAll("#dsPics textarea[data-media]").forEach(t => { if (t.value !== L.picRows[t.dataset.media]) caps[t.dataset.media] = t.value; });
    if (!Object.keys(caps).length) return;
    try {
        const r = await call(`/api/datasets/${ds}/captions`, { method: "PUT", body: JSON.stringify({ captions: caps }) });
        for (const [k, v] of Object.entries(caps)) L.picRows[k] = v.replace(/\s+/g, " ").trim();
        document.querySelectorAll("#dsPics textarea.changed").forEach(t => { t.classList.remove("changed"); t.classList.toggle("bare", !t.value.trim()); });
        $("capSave").disabled = true;
        const i = L.datasets.findIndex(x => x.id === ds);
        if (i >= 0) L.datasets[i] = r.dataset;
        L.picDs = r.dataset;
        loadOverview();
    } catch (e) { err(`Couldn't save them: ${e.message}`); }
}
async function startCaptions(ds) {
    const where = (L.overview.backends || []).find(b => b.image && b.image.captions);
    const body = { dataset: ds, kind: "caption", base_model: $("chModel").value, backend: where ? where.name : "local",
                   lora_kind: $("chKind").value, trigger: $("chTrig").value.trim(), subject: $("chSubj").value.trim(),
                   overwrite: $("chOver").checked };
    try {
        const r = await call("/api/jobs", { method: "POST", body: JSON.stringify(body) });
        L.sel = r.id;
        switchTab("trainings");
    } catch (e) { err(`Couldn't start the helper: ${e.message}`); }
}

// ── the captioning models: what's on the list, and adding one ────────────────
// One panel, shown in the caption helper and on Config. Adding checks first
// and says why not; nothing is downloaded until the check passes.
function captioners() { return ((L.overview || {}).image || {}).captioners || []; }
function captionerOptions() {
    return captioners().map(c => `<option value="${escapeHtml(c.id)}">${escapeHtml(c.name)}${c.on_box ? "" : c.fetching ? " (downloading)" : " (not here yet)"}</option>`).join("");
}
function captionerRows() {
    return captioners().map(c => {
        const f = c.fetching;
        const where = c.on_box ? `<span class="ui-pill m-hot">on this box</span>`
            : f ? `<span class="ui-pill m-info">downloading${f.total_bytes ? ` ${Math.round(100 * (f.got_bytes || 0) / f.total_bytes)}%` : ""}</span>` : `<span class="ui-pill">not here yet</span>`;
        return `<div class="cm-row"><div class="cm-what"><div><b>${escapeHtml(c.name)}</b> ${where}</div>
            <div class="muted small">${escapeHtml(c.id)}${c.gb ? ` · ${c.gb} GB` : ""}${c.say ? ` · ${escapeHtml(c.say)}` : ""}</div></div>
            ${!c.on_box && !f ? `<button class="btn ghost small-btn" data-id="${escapeHtml(c.id)}" onclick="getCaptioner(this)">Download</button>` : ""}
            ${c.from === "yours" && !f ? `<button class="btn ghost small-btn" data-id="${escapeHtml(c.id)}" onclick="dropCaptioner(this)">Remove</button>` : ""}</div>`;
    }).join("");
}
function captionersHtml() {
    return `<div class="cm-rows">${captionerRows()}</div>
        <div class="cm-add"><input class="cm-id" spellcheck="false" placeholder="owner/model-name, its Hugging Face page, or a folder on this box"
            onkeydown="if (event.key === 'Enter') checkCaptioner(this)" />
            <button class="btn small-btn" onclick="checkCaptioner(this)">Check it</button></div>
        <div class="cm-said"></div>
        <div class="muted small">Any vision model that can be given instructions. It's checked before anything downloads.
            <a href="https://huggingface.co/models?pipeline_tag=image-text-to-text&sort=trending" target="_blank" rel="noopener">Browse them on Hugging Face</a></div>`;
}
function captionersCard() {
    const ok = ((L.overview.backends || []).find(b => b.name === "local") || {}).image || {};
    return ok.captions ? `<div class="box-card"><div class="bc-h"><i class="ui-lamp m-ok"></i>Captioning models</div>
        <p>What the caption helper looks at pictures with.</p><div class="cap-models">${captionersHtml()}</div></div>` : "";
}
// the lists and the picker, in place: what's typed in a box stays typed
async function refreshCaptioners() {
    await loadOverview();
    document.querySelectorAll(".cap-models .cm-rows").forEach(e => { e.innerHTML = captionerRows(); });
    const sel = $("chModel");
    if (sel) {
        const was = sel.value;
        sel.innerHTML = captionerOptions();
        if (captioners().some(c => c.id === was)) sel.value = was;
    }
    watchFetches();
}
function watchFetches() {
    clearTimeout(L.fetchTimer);
    if (!captioners().some(c => c.fetching)) return;
    L.fetchTimer = setTimeout(() => {
        const seen = ["box", "datasets"].some(id => $(id).classList.contains("active"));
        (seen ? refreshCaptioners().catch(() => {}) : Promise.resolve()).then(() => { if (!seen) watchFetches(); });
    }, 4000);
}
async function checkCaptioner(el) {
    const box = el.closest(".cap-models"), id = box.querySelector(".cm-id").value.trim(), said = box.querySelector(".cm-said");
    if (!id) return;
    said.innerHTML = `<div class="muted">Asking about it…</div>`;
    let r;
    try { r = await call("/api/captioners/check", { method: "POST", body: JSON.stringify({ id }) }); }
    catch (e) { said.innerHTML = `<div class="ui-banner m-bad">${escapeHtml(e.message)}</div>`; return; }
    if (!r.ok) { said.innerHTML = `<div class="warnbox"><b>${escapeHtml(r.id)}</b> won't work: ${escapeHtml(r.why)}.</div>`; return; }
    const have = captioners().find(c => c.id === r.id);
    if (have) { said.innerHTML = `<div class="found"><b>${escapeHtml(r.id)}</b> is already on the list.</div>`; return; }
    const local = /^([\/~]|[A-Za-z]:)/.test(r.id);
    said.innerHTML = `<div class="found"><b>${escapeHtml(r.id)}</b> can do it${r.gb ? `: ${r.gb} GB` : ""}.
        ${r.warnings.map(w => `<div class="warn">${escapeHtml(w)}</div>`).join("")}
        <div class="add-go"><button class="btn primary small-btn" data-id="${escapeHtml(r.id)}" onclick="addCaptioner(this)">${local ? "Add it" : "Add and download"}</button></div></div>`;
}
async function addCaptioner(el) {
    const box = el.closest(".cap-models"), said = box.querySelector(".cm-said");
    el.disabled = true;
    try {
        const r = await call("/api/captioners", { method: "POST", body: JSON.stringify({ id: el.dataset.id }) });
        box.querySelector(".cm-id").value = "";
        said.innerHTML = `<div class="found"><b>${escapeHtml(r.captioner.name)}</b> is on the list${r.job ? ", and on its way: the download is under Trainings too" : ""}.</div>`;
        await refreshCaptioners();
        if ($("chModel")) $("chModel").value = r.captioner.id;
    } catch (e) { said.innerHTML = `<div class="ui-banner m-bad">${escapeHtml(e.message)}</div>`; }
}
async function getCaptioner(el) {
    el.disabled = true;
    try { await call("/api/captioners/fetch", { method: "POST", body: JSON.stringify({ id: el.dataset.id }) }); await refreshCaptioners(); }
    catch (e) { err(e.message); el.disabled = false; }
}
async function dropCaptioner(el) {
    if (!confirm("Take it off the list? Its files stay on this box, in Hugging Face's folder.")) return;
    try { await call(`/api/captioners/${el.dataset.id.split("/").map(encodeURIComponent).join("/")}`, { method: "DELETE" }); await refreshCaptioners(); }
    catch (e) { err(e.message); }
}
function renderFetchJob(j) {
    const st = j.status || {}, sp = j.spec || {}, live = LIVE.includes(st.state);
    const host = $("jobDetail"), box = host.querySelector(".logbox"), open = L.job && L.job.id === j.id && box ? box.open : st.state === "failed";
    L.job = j;
    host.innerHTML = `
        <div class="jd-head"><div><h2>${escapeHtml(sp.name)}</h2><div class="muted small">${escapeHtml(j.id)} · a download</div></div>
            <div class="jd-actions">${st.state === "running" ? `<span class="ui-pill m-hot"><i class="ui-lamp live"></i>downloading</span>` : stateChip(st)}
                ${live ? `<button class="btn danger" onclick="stopJob('${j.id}')" ${j.stop_requested ? "disabled" : ""}>${j.stop_requested ? "Stopping…" : "Stop"}</button>`
                       : `<button class="btn ghost" onclick="forgetJob('${j.id}')">Forget</button>`}</div></div>
        <div class="now-say ${st.state}">${escapeHtml(st.message || "")}</div>
        <div class="ui-bar big"><i style="width:${Math.round(jobProgress(st) * 100)}%"></i></div>
        <dl class="facts"><dt>Model</dt><dd>${escapeHtml(sp.base_model)}</dd><dt>For</dt><dd>the caption helper</dd>
            ${st.total_bytes ? `<dt>Size</dt><dd>${human(st.total_bytes)}</dd>` : ""}</dl>
        <details class="logbox" ${open ? "open" : ""}><summary>The log</summary><pre>${logHtml(j.log || [])}</pre></details>`;
}

// last, so every constant above is set before the first render
heartbeat();
boot();
