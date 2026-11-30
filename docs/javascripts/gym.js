/* Coding Gym del campus: ejercicios de Python en vivo, validados en el navegador (Pyodide).
 *
 * - Sin backend: el código se ejecuta en un Web Worker con Pyodide; el progreso vive en localStorage.
 * - Móvil y PC: editor propio (textarea + resaltado) con barra de símbolos y auto-indentado.
 * - Pistas escalonadas: 3 / 4 / 5 intentos fallidos desbloquean pista 1 / pista 2 / solución (config.json).
 * - Datos generados por tools/gym_web.py en ai_infra_bootcamp/01_coding_gym/web/.
 * También hace interactiva la página ai_infra_bootcamp/PROGRESS.md (checklist con localStorage).
 */
(() => {
  "use strict";
  const SCRIPT_URL = document.currentScript && document.currentScript.src;
  if (!SCRIPT_URL) return;
  const SITE = new URL("../../", SCRIPT_URL);
  const WEB = new URL("ai_infra_bootcamp/01_coding_gym/web/", SITE);
  const WORKER_URL = new URL("gym_worker.js", SCRIPT_URL).href;

  const KEY = "ai_infra_bootcamp_gym_v1";
  const DRAFT_KEY = "ai_infra_bootcamp_gym_drafts_v1";
  const PREF_KEY = "ai_infra_bootcamp_gym_prefs_v1";
  const CHECK_KEY = "ai_infra_bootcamp_checklist_v1";

  // ------------------------------------------------------------------ utilidades
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const ICON_DIFF = { easy: "🟢", medium: "🟡", hard: "🔴" };
  const NAME_DIFF = { easy: "fácil", medium: "media", hard: "difícil" };
  const ICON_STATUS = { todo: "⬜", wip: "🔄", clean: "✅", assisted: "🟠" };

  const store = (() => {
    try {
      localStorage.setItem("_gym_t", "1");
      localStorage.removeItem("_gym_t");
      return localStorage;
    } catch (_) {
      const mem = {};
      return { getItem: (k) => (k in mem ? mem[k] : null), setItem: (k, v) => { mem[k] = String(v); }, removeItem: (k) => { delete mem[k]; } };
    }
  })();
  const readJSON = (k, dflt) => { try { const v = JSON.parse(store.getItem(k)); return v == null ? dflt : v; } catch (_) { return dflt; } };
  const writeJSON = (k, v) => store.setItem(k, JSON.stringify(v));

  const jsonCache = new Map();
  function getJSON(rel) {
    if (!jsonCache.has(rel)) {
      const p = fetch(new URL(rel, WEB)).then((r) => {
        if (!r.ok) throw new Error(`${rel}: HTTP ${r.status}`);
        return r.json();
      });
      p.catch(() => jsonCache.delete(rel));
      jsonCache.set(rel, p);
    }
    return jsonCache.get(rel);
  }

  // ------------------------------------------------------------------ estado (mismo esquema que el CLI: .gym_state.json)
  let state = readJSON(KEY, null);
  if (!state || !state.problems) state = { version: 1, problems: {}, sessions: [] };
  state.sessions = state.sessions || [];
  const saveState = () => { state.updated = new Date().toISOString(); writeJSON(KEY, state); };
  const pst = (slug) => (state.problems[slug] = state.problems[slug] || { attempts: 0, fails: 0, solved: false, clean: false, hints: 0, peeked: false });
  const statusOf = (slug) => {
    const s = state.problems[slug];
    if (!s) return "todo";
    if (s.solved) return s.clean ? "clean" : "assisted";
    return s.attempts ? "wip" : "todo";
  };
  const drafts = () => readJSON(DRAFT_KEY, {});
  const getDraft = (slug) => drafts()[slug];
  const setDraft = (slug, code) => { const d = drafts(); d[slug] = code; writeJSON(DRAFT_KEY, d); };
  const prefs = readJSON(PREF_KEY, { highlight: true, timerMin: 25 });
  const savePrefs = () => writeJSON(PREF_KEY, prefs);

  function mergeProgress(incoming) {
    let n = 0;
    for (const [slug, inc] of Object.entries(incoming.problems || {})) {
      const cur = pst(slug);
      if ((inc.solved && !cur.solved) || (inc.attempts || 0) > cur.attempts) { Object.assign(cur, inc); n++; }
    }
    const seen = new Set(state.sessions.map((s) => `${s.date}|${s.minutes}|${s.problem}`));
    for (const s of incoming.sessions || []) if (!seen.has(`${s.date}|${s.minutes}|${s.problem}`)) state.sessions.push(s);
    saveState();
    return n;
  }

  // ------------------------------------------------------------------ motor Python (Pyodide en un worker)
  class PyRunner {
    constructor() { this.worker = null; this.readyP = null; this.pending = null; this.status = "idle"; this.text = ""; this.listeners = new Set(); this.seq = 0; }
    setStatus(status, text) { this.status = status; this.text = text || ""; this.listeners.forEach((f) => f(status, this.text)); }
    boot() {
      if (this.readyP) return this.readyP;
      this.setStatus("loading", "Cargando el motor Python…");
      this.readyP = (async () => {
        const [cfg, runtime] = await Promise.all([getJSON("config.json"), getJSON("runtime.json")]);
        await new Promise((resolve, reject) => {
          const w = new Worker(WORKER_URL);
          this.worker = w;
          w.onmessage = (e) => this.onMessage(e.data, resolve, reject);
          w.onerror = (e) => reject(new Error(e.message || "el worker falló al arrancar"));
          w.postMessage({ type: "init", base: `https://cdn.jsdelivr.net/pyodide/v${cfg.pyodide}/full/`, runtime });
        });
      })().catch((err) => {
        this.reset();
        this.setStatus("error", `No se pudo cargar el motor Python (¿sin conexión?): ${err.message}`);
        throw err;
      });
      return this.readyP;
    }
    onMessage(raw, resolveReady, rejectReady) {
      const d = typeof raw === "string" ? JSON.parse(raw) : raw;
      const p = this.pending;
      switch (d.type) {
        case "status": this.setStatus("loading", d.text); break;
        case "ready": this.setStatus("ready", "Motor Python listo"); resolveReady(); break;
        case "initfail": rejectReady(new Error(d.message)); break;
        case "ev": if (p) { if (d.ev.type === "start") p.running = d.ev.name; if (p.onEvent) p.onEvent(d.ev); } break;
        case "done": if (p) { clearTimeout(p.timer); this.pending = null; p.resolve(d.result); } break;
        case "fail": if (p) { clearTimeout(p.timer); this.pending = null; p.reject(new Error(d.message)); } break;
        default: break;
      }
    }
    reset() { if (this.worker) this.worker.terminate(); this.worker = null; this.readyP = null; this.pending = null; }
    async run(job, onEvent, timeoutS) {
      await this.boot();
      this.setStatus("busy", "Ejecutando…");
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          const running = this.pending ? this.pending.running : "";
          this.reset();
          this.setStatus("idle", "Motor reiniciado tras exceder el tiempo máximo");
          resolve({ timeout: true, running });
        }, timeoutS * 1000);
        this.pending = { resolve, reject, timer, running: "", onEvent };
        this.worker.postMessage({ type: "run", id: ++this.seq, ...job });
      }).finally(() => { if (this.status === "busy") this.setStatus("ready", "Motor Python listo"); });
    }
  }
  const runner = new PyRunner();
  function shouldPreload() {
    const c = navigator.connection;
    return !(c && (c.saveData || c.type === "cellular" || /(^|-)2g|3g/.test(c.effectiveType || "")));
  }

  // ------------------------------------------------------------------ editor (textarea + resaltado)
  const KW = new Set("and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield None True False".split(" "));
  const BUILTIN = new Set("self cls print len range enumerate zip map filter sorted reversed sum min max abs any all list dict set tuple str int float bool bytes isinstance super iter next type".split(" "));
  const TOKEN = /("""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$))|("(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?)|(#[^\n]*)|(\b\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|([A-Za-z_]\w*)/g;
  function highlight(src) {
    let out = "", last = 0, m, prev = "";
    TOKEN.lastIndex = 0;
    while ((m = TOKEN.exec(src))) {
      out += esc(src.slice(last, m.index));
      last = TOKEN.lastIndex;
      const t = m[0];
      if (m[1] || m[2]) { out += `<span class="tk-s">${esc(t)}</span>`; prev = ""; }
      else if (m[3]) { out += `<span class="tk-c">${esc(t)}</span>`; prev = ""; }
      else if (m[4]) { out += `<span class="tk-n">${esc(t)}</span>`; prev = ""; }
      else {
        const cls = KW.has(t) ? "tk-k" : prev === "def" || prev === "class" ? "tk-f" : BUILTIN.has(t) ? "tk-b" : "";
        out += cls ? `<span class="${cls}">${esc(t)}</span>` : esc(t);
        prev = t;
      }
    }
    return out + esc(src.slice(last)) + "\n";
  }

  // Barra de símbolos para teclados móviles: {l: etiqueta, s: texto, back: retroceso del cursor, k: acción especial}
  const SYMBOLS = [
    { l: "⇥", k: "tab", t: "Sangría (Tab)" }, { l: "⇤", k: "dedent", t: "Quitar sangría" }, { l: ":", s: ":" },
    { l: "( )", s: "()", back: 1 }, { l: "[ ]", s: "[]", back: 1 }, { l: "{ }", s: "{}", back: 1 }, { l: "\" \"", s: "\"\"", back: 1 }, { l: "' '", s: "''", back: 1 },
    { l: "=", s: "=" }, { l: "_", s: "_" }, { l: "#", s: "#" }, { l: ".", s: "." }, { l: ",", s: "," }, { l: "<", s: "<" }, { l: ">", s: ">" },
    { l: "!", s: "!" }, { l: "+", s: "+" }, { l: "-", s: "-" }, { l: "*", s: "*" }, { l: "/", s: "/" }, { l: "%", s: "%" },
    { l: "&", s: "&" }, { l: "|", s: "|" }, { l: "\\", s: "\\" }, { l: "@", s: "@" },
  ];

  function createEditor(host, { value, onChange, onRun }) {
    host.innerHTML = `
      <div class="gym-symbols" role="toolbar" aria-label="Símbolos rápidos">${SYMBOLS.map((y, i) =>
        `<button type="button" data-sym="${i}" title="${esc(y.t || "Insertar " + y.s)}">${esc(y.l)}</button>`).join("")}</div>
      <div class="gym-editor" data-hl="${prefs.highlight ? "on" : "off"}">
        <div class="gym-gutter" aria-hidden="true"><div class="gym-gutter-in"></div></div>
        <div class="gym-codewrap">
          <pre class="gym-hl" aria-hidden="true"><code></code></pre>
          <textarea class="gym-ta" spellcheck="false" autocapitalize="off" autocomplete="off" autocorrect="off" wrap="off" aria-label="Editor de código Python"></textarea>
        </div>
      </div>`;
    const ta = $("textarea", host), code = $("code", host), pre = $("pre", host), gutter = $(".gym-gutter-in", host), box = $(".gym-editor", host);
    let trapTab = true;

    const sync = () => { pre.scrollTop = ta.scrollTop; pre.scrollLeft = ta.scrollLeft; gutter.style.transform = `translateY(${-ta.scrollTop}px)`; };
    const refresh = () => {
      code.innerHTML = highlight(ta.value);
      const n = ta.value.split("\n").length;
      gutter.innerHTML = Array.from({ length: n }, (_, i) => i + 1).join("\n");
      sync();
    };
    const insert = (text) => {
      ta.focus();
      let ok = false;
      try { ok = document.execCommand("insertText", false, text); } catch (_) { ok = false; }
      if (!ok) { ta.setRangeText(text, ta.selectionStart, ta.selectionEnd, "end"); ta.dispatchEvent(new Event("input", { bubbles: true })); }
    };
    const replaceRange = (start, end, text, selStart, selEnd) => {
      ta.focus();
      ta.setSelectionRange(start, end);
      let ok = false;
      try { ok = document.execCommand("insertText", false, text); } catch (_) { ok = false; }
      if (!ok) { ta.setRangeText(text, start, end, "end"); ta.dispatchEvent(new Event("input", { bubbles: true })); }
      ta.setSelectionRange(selStart, selEnd);
    };
    const indentLines = (dedent) => {
      const v = ta.value;
      let s = ta.selectionStart, e = ta.selectionEnd;
      if (!dedent && s === e) { insert("    "); return; }
      const from = v.lastIndexOf("\n", s - 1) + 1;
      const to = e > s && v[e - 1] === "\n" ? e - 1 : e;
      const lines = v.slice(from, to).split("\n");
      let delta0 = 0, deltaAll = 0;
      const out = lines.map((ln, i) => {
        if (!dedent) { deltaAll += 4; if (i === 0) delta0 = 4; return "    " + ln; }
        const k = Math.min(4, (ln.match(/^ */) || [""])[0].length);
        deltaAll -= k; if (i === 0) delta0 = -k;
        return ln.slice(k);
      });
      replaceRange(from, to, out.join("\n"), Math.max(from, s + delta0), e + deltaAll);
    };
    const newline = () => {
      const v = ta.value, s = ta.selectionStart;
      const line = v.slice(v.lastIndexOf("\n", s - 1) + 1, s);
      const indent = (line.match(/^[ \t]*/) || [""])[0];
      insert("\n" + indent + (/:\s*$/.test(line) ? "    " : ""));
    };

    ta.addEventListener("input", () => { refresh(); onChange(ta.value); });
    ta.addEventListener("scroll", sync);
    ta.addEventListener("beforeinput", (e) => {
      if ((e.inputType === "insertLineBreak" || e.inputType === "insertParagraph") && ta.selectionStart === ta.selectionEnd) { e.preventDefault(); newline(); }
    });
    ta.addEventListener("keydown", (e) => {
      if (e.key === "Tab" && trapTab && !e.ctrlKey && !e.altKey && !e.metaKey) { e.preventDefault(); indentLines(e.shiftKey); }
      else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); onRun(); }
      else if (e.key === "Escape") { trapTab = false; }
      else if (e.key !== "Shift" && e.key !== "Tab") { trapTab = true; }
    });
    const bar = $(".gym-symbols", host);
    bar.addEventListener("mousedown", (e) => e.preventDefault());
    bar.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-sym]");
      if (!btn) return;
      const y = SYMBOLS[Number(btn.dataset.sym)];
      if (y.k === "dedent") indentLines(true);
      else if (y.k === "tab") indentLines(false);
      else {
        insert(y.s);
        if (y.back) ta.setSelectionRange(ta.selectionStart - y.back, ta.selectionStart - y.back);
      }
    });

    ta.value = value;
    refresh();
    return {
      get value() { return ta.value; },
      set value(v) { ta.value = v; refresh(); onChange(v); },
      setHighlight(on) { box.dataset.hl = on ? "on" : "off"; },
      focus() { ta.focus(); },
    };
  }

  // ------------------------------------------------------------------ cronómetro (bloques de 25 min)
  const timer = { running: false, endAt: 0, startedAt: 0, handle: null, slug: null };
  function timerLabel() {
    if (!timer.running) return `⏱ ${prefs.timerMin}:00`;
    const left = Math.max(0, Math.round((timer.endAt - Date.now()) / 1000));
    return `⏱ ${String(Math.floor(left / 60)).padStart(2, "0")}:${String(left % 60).padStart(2, "0")}`;
  }
  function logSession() {
    const minutes = Math.max(1, Math.round((Date.now() - timer.startedAt) / 60000));
    state.sessions.push({ date: new Date().toISOString().slice(0, 10), minutes, problem: timer.slug || null });
    saveState();
  }
  function stopTimer(log) {
    if (timer.running && log) logSession();
    timer.running = false;
    clearInterval(timer.handle);
    paintTimer();
  }
  function startTimer(slug) {
    timer.running = true; timer.startedAt = Date.now(); timer.endAt = Date.now() + prefs.timerMin * 60000; timer.slug = slug || null;
    clearInterval(timer.handle);
    timer.handle = setInterval(() => {
      if (Date.now() >= timer.endAt) {
        stopTimer(true);
        if (navigator.vibrate) navigator.vibrate([300, 150, 300]);
        const n = $("#gym-notice"); if (n) n.innerHTML = "⏰ <strong>¡Tiempo!</strong> Valida lo que tengas y anota qué te bloqueó.";
      } else paintTimer();
    }, 1000);
    paintTimer();
  }
  function paintTimer() {
    $$("[data-timer-label]").forEach((n) => { n.textContent = timerLabel(); });
    $$("[data-act=timer]").forEach((b) => { b.textContent = timer.running ? "■ Parar" : "▶ Bloque"; });
  }
  const timerHTML = () => `<span class="gym-timer"><span data-timer-label>${timerLabel()}</span>
      <select data-act="timer-min" aria-label="Minutos del bloque">${[15, 20, 25, 45].map((m) => `<option ${m === prefs.timerMin ? "selected" : ""}>${m}</option>`).join("")}</select>
      <button type="button" class="gym-btn" data-act="timer">${timer.running ? "■ Parar" : "▶ Bloque"}</button></span>`;

  // ------------------------------------------------------------------ vistas
  let app = null, catalog = [], config = { unlock: { hint1: 3, hint2: 4, solution: 5 }, run_timeout_s: 40 }, route = "";
  const isNarrow = () => window.matchMedia("(max-width: 1099px)").matches;

  function renderList() {
    const total = catalog.length;
    const by = { clean: 0, assisted: 0, wip: 0, todo: 0 };
    catalog.forEach((p) => { by[statusOf(p.slug)]++; });
    const solved = by.clean + by.assisted;
    const minutes = state.sessions.reduce((a, s) => a + (s.minutes || 0), 0);
    const filter = (app.dataset.filter || "all");
    const groups = [];
    catalog.forEach((p) => {
      if (filter === "A" && p.block !== "A") return;
      if (filter === "B" && p.block !== "B") return;
      if (filter === "todo" && ["clean", "assisted"].includes(statusOf(p.slug))) return;
      let g = groups[groups.length - 1];
      if (!g || g.topic !== p.topic) { g = { topic: p.topic, block: p.block, items: [] }; groups.push(g); }
      g.items.push(p);
    });
    app.innerHTML = `
      <div class="gym-head">
        <div class="gym-stats">
          <div><strong>${solved}/${total}</strong><span>resueltos</span></div>
          <div><strong>${by.clean}</strong><span>sin ayuda ✅</span></div>
          <div><strong>${by.assisted}</strong><span>con ayuda 🟠</span></div>
          <div><strong>${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")}</strong><span>de foco</span></div>
        </div>
        <div class="gym-progress" title="${solved}/${total}"><div style="width:${(100 * by.clean) / Math.max(total, 1)}%"></div><div class="assisted" style="width:${(100 * by.assisted) / Math.max(total, 1)}%"></div></div>
        <div class="gym-actions">
          <span class="gym-filters">${[["all", "Todos"], ["A", "Bloque A"], ["B", "Bloque B"], ["todo", "Pendientes"]].map(([k, l]) =>
            `<button type="button" class="gym-chip${filter === k ? " on" : ""}" data-act="filter" data-v="${k}">${l}</button>`).join("")}</span>
          ${timerHTML()}
        </div>
        <div id="gym-notice" class="gym-notice" role="status"></div>
      </div>
      ${groups.map((g) => `
        <h3 class="gym-topic"><span class="gym-blk">${g.block}</span> ${esc(g.topic)}</h3>
        <ul class="gym-list">${g.items.map((p) => { const st = statusOf(p.slug); return `
          <li><a class="gym-row" href="#/${p.id}"><span class="gym-st" title="${st}">${ICON_STATUS[st]}</span>
            <span class="gym-id">${p.id}</span><span class="gym-ti">${esc(p.title)}</span>
            <span class="gym-meta">${ICON_DIFF[p.difficulty]} ${NAME_DIFF[p.difficulty]} · ${p.minutes} min</span></a></li>`; }).join("")}</ul>`).join("")}
      <details class="gym-tools"><summary>Progreso: exportar / importar / reiniciar</summary>
        <p>El progreso se guarda <strong>en este navegador</strong>. Para pasarlo del móvil al PC (o a <code>PROGRESS.md</code> con
        <code>python3 run_gym.py --import-progress fichero.json</code>) exporta e importa el fichero.</p>
        <button type="button" class="gym-btn" data-act="export">⬇ Exportar</button>
        <button type="button" class="gym-btn" data-act="import">⬆ Importar</button>
        <button type="button" class="gym-btn danger" data-act="reset">🗑 Reiniciar todo</button>
        <input type="file" accept="application/json,.json" hidden data-file="import"></details>`;
    paintTimer();
  }

  async function getLocked(slug) {
    const raw = await getJSON(`l/${slug}.json`);
    const bytes = Uint8Array.from(atob(raw.b64), (c) => c.charCodeAt(0));
    return JSON.parse(new TextDecoder().decode(bytes));
  }

  async function renderProblem(id) {
    const entry = catalog.find((p) => p.id === id || p.slug === id);
    if (!entry) { app.innerHTML = `<p>No existe el problema <code>${esc(id)}</code>. <a href="#/">Volver a la lista</a></p>`; return; }
    const token = (renderProblem.token = (renderProblem.token || 0) + 1);
    app.innerHTML = `<p class="gym-loading">Cargando ${esc(entry.title)}…</p>`;
    let data;
    try { data = await getJSON(`p/${entry.slug}.json`); }
    catch (err) { app.innerHTML = `<p class="gym-error">No se pudo cargar el ejercicio (${esc(err.message)}). <a href="#/">Volver</a></p>`; return; }
    if (token !== renderProblem.token) return;

    const idx = catalog.indexOf(entry);
    const prev = catalog[idx - 1], next = catalog[idx + 1];
    const slug = entry.slug;
    const unlock = config.unlock;
    app.innerHTML = `
      <div class="gym-topbar">
        <a class="gym-btn" href="#/">← Lista</a>
        <div class="gym-title"><span class="gym-id">${entry.id}</span> ${esc(entry.title)}
          <span class="gym-meta">${ICON_DIFF[entry.difficulty]} ${NAME_DIFF[entry.difficulty]} · ~${entry.minutes} min · <span data-status>${ICON_STATUS[statusOf(slug)]}</span></span></div>
        <div class="gym-nav">${prev ? `<a class="gym-btn" href="#/${prev.id}" title="${esc(prev.title)}">◀</a>` : ""}${next ? `<a class="gym-btn" href="#/${next.id}" title="${esc(next.title)}">▶</a>` : ""}</div>
      </div>
      <div id="gym-notice" class="gym-notice" role="status"></div>
      <div class="gym-tabs" role="tablist">
        <button type="button" data-tab="statement" class="on">📄 Enunciado</button>
        <button type="button" data-tab="code">⌨️ Código</button>
        <button type="button" data-tab="results">✅ Resultados<span class="gym-dot" hidden></span></button>
      </div>
      <div class="gym-layout" data-active="statement">
        <section class="gym-pane gym-p-statement">
          <div class="gym-statement">${data.statement_html}</div>
          <p class="gym-cx"><strong>Complejidad objetivo:</strong> ${esc(entry.complexity)}</p>
          <div class="gym-docs"><strong>📚 Documentación oficial</strong> (sin salir a Google)
            <ul>${entry.docs.map((d) => `<li><a href="${esc(d.url)}" target="_blank" rel="noopener noreferrer">${esc(d.title)}</a></li>`).join("")}</ul></div>
        </section>
        <section class="gym-pane gym-p-code">
          <div class="gym-codebar">
            <span class="gym-engine" data-engine>⚙️ Motor Python: sin cargar</span>
            <span class="gym-codebar-r">${timerHTML()}
              <label class="gym-hlchk"><input type="checkbox" data-act="hl" ${prefs.highlight ? "checked" : ""}> color</label></span>
          </div>
          <div data-editor></div>
          <div class="gym-docs-chips">${entry.docs.slice(0, 4).map((d) => `<a href="${esc(d.url)}" target="_blank" rel="noopener noreferrer">📚 ${esc(d.title.split(" · ")[0] === "Python" ? d.title.replace("Python · ", "") : d.title.split(" · ")[0])}</a>`).join("")}</div>
          <div class="gym-buttons">
            <button type="button" class="gym-btn primary" data-act="validate">✅ Validar</button>
            <button type="button" class="gym-btn" data-act="exec" title="Ejecuta tu archivo tal cual (útil con print)">▶ Ejecutar</button>
            <button type="button" class="gym-btn" data-act="reset-code">↺ Restablecer</button>
            <small>Ctrl/⌘+Enter valida</small>
          </div>
        </section>
        <section class="gym-pane gym-p-results">
          <div data-results class="gym-results"><p class="gym-muted">Pulsa <strong>Validar</strong> para ejecutar los tests. Primero lee el enunciado y piensa el algoritmo: aquí no hay IA.</p></div>
          <div data-help class="gym-help"></div>
        </section>
      </div>`;

    const layout = $(".gym-layout", app);
    const showTab = (name) => {
      layout.dataset.active = name;
      $$(".gym-tabs button", app).forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
      if (name === "results") $(".gym-dot", app).hidden = true;
    };
    $(".gym-tabs", app).addEventListener("click", (e) => { const b = e.target.closest("button[data-tab]"); if (b) showTab(b.dataset.tab); });

    // -- editor
    let dirty = false;
    const editor = createEditor($("[data-editor]", app), {
      value: getDraft(slug) != null ? getDraft(slug) : data.starter,
      onChange: (v) => { dirty = true; clearTimeout(editor._t); editor._t = setTimeout(() => setDraft(slug, v), 400); },
      onRun: () => validate(),
    });
    dirty = false;

    // -- motor
    const engine = $("[data-engine]", app);
    const paintEngine = (status, text) => {
      engine.className = `gym-engine ${status}`;
      engine.textContent = { idle: "⚙️ Motor Python: sin cargar", loading: "⏳ " + text, ready: "🟢 Motor Python listo", busy: "🔵 Ejecutando…", error: "🔴 " + text }[status] || text;
    };
    const onStatus = (s, t) => { if (document.body.contains(engine)) paintEngine(s, t); else runner.listeners.delete(onStatus); };
    runner.listeners.add(onStatus);
    paintEngine(runner.status, runner.text);
    if (runner.status === "idle") {
      if (shouldPreload()) runner.boot().catch(() => {});
      else engine.textContent = "⚙️ Motor Python: se cargará al validar (modo ahorro de datos)";
    }

    // -- resultados
    const resBox = $("[data-results]", app);
    const rowHTML = (r) => {
      const icon = { pass: "✅", fail: "❌", error: "💥", skip: "⏭️", run: "⏳" }[r.status];
      const msg = r.message ? `<pre class="gym-msg">${esc(r.message)}${r.where ? `\n↳ ${esc(r.where)}` : ""}</pre>` : "";
      const out = r.stdout ? `<details><summary>salida (print)</summary><pre class="gym-msg">${esc(r.stdout)}</pre></details>` : "";
      return `<li class="gym-t ${r.status}"><span class="gym-ti">${icon} <code>${esc(r.name)}</code> <small>${r.ms != null ? r.ms + " ms" : ""}</small></span>
        <div class="gym-tdoc">${esc(r.doc || "")}</div>${msg}${out}</li>`;
    };

    const finishAttempt = (summary, timeout) => {
      const st = pst(slug);
      const code = editor.value;
      const ran = summary && summary.results ? summary.results.filter((r) => r.status !== "skip") : [];
      const untouched = ran.length > 0 && ran.every((r) => r.status === "error" && r.message.startsWith("NotImplementedError"));
      let banner = "";
      if (!timeout && summary.ok) {
        st.attempts++;
        if (!st.solved) { st.solved = true; st.clean = st.hints === 0 && !st.peeked; st.solved_at = new Date().toISOString(); }
        banner = `<div class="gym-banner ok">🎉 <strong>¡Correcto!</strong> ${st.clean ? "Resuelto sin ayuda." : "Marcado como «con ayuda» (usaste pista o solución)."}
          ${next ? `<a class="gym-btn primary" href="#/${next.id}">Siguiente: ${esc(next.title)} ▶</a>` : ""}</div>`;
      } else if (!timeout && summary.load_error) {
        banner = `<div class="gym-banner bad">⛔ ${esc(summary.load_error)}</div>`;
      } else {
        if (!untouched && code !== data.starter) { st.attempts++; st.fails++; }
        banner = timeout
          ? `<div class="gym-banner bad">⏱ <strong>Tiempo excedido</strong> (${config.run_timeout_s} s) en <code>${esc(timeout.running || "la carga")}</code>. Probable bucle infinito o complejidad insuficiente: revisa «Complejidad objetivo».</div>`
          : `<div class="gym-banner bad">❌ <strong>${summary.failed + summary.errors}</strong> de ${summary.total - (summary.skipped || 0)} tests fallan${untouched ? " (aún sin implementar)" : ""}. Intentos fallidos: <strong>${st.fails}</strong>.</div>`;
      }
      saveState();
      $("[data-status]", app).textContent = ICON_STATUS[statusOf(slug)];
      return banner;
    };

    let busy = false;
    async function validate() {
      if (busy) return;
      busy = true;
      $$("[data-act=validate],[data-act=exec]", app).forEach((b) => { b.disabled = true; });
      const rows = [];
      resBox.innerHTML = `<p class="gym-muted">⏳ Ejecutando tests…</p><ul class="gym-tests"></ul>`;
      if (isNarrow()) showTab("results");
      const ul = $(".gym-tests", resBox);
      const paint = () => { ul.innerHTML = rows.map(rowHTML).join(""); };
      let result;
      try {
        result = await runner.run({ mode: "tests", slug, code: editor.value, testFile: data.test_file, testSrc: data.test_src },
          (ev) => {
            if (ev.type === "start") { rows.push({ name: ev.name, status: "run", doc: "" }); paint(); }
            else if (ev.type === "result") { const i = rows.findIndex((r) => r.name === ev.name && r.status === "run"); if (i >= 0) rows[i] = ev; else rows.push(ev); paint(); }
          }, config.run_timeout_s);
      } catch (err) {
        resBox.innerHTML = `<div class="gym-banner bad">No se pudo ejecutar: ${esc(err.message)}</div>`;
        busy = false; $$("[data-act=validate],[data-act=exec]", app).forEach((b) => { b.disabled = false; });
        return;
      }
      const timeout = result.timeout ? result : null;
      const banner = finishAttempt(result, timeout);
      const skipped = !timeout && result.skipped ? `<p class="gym-muted">⏭️ ${result.skipped} test(s) omitidos: necesitan hilos reales y solo corren en local (<code>python3 run_gym.py --test ${entry.id}</code>).</p>` : "";
      const finalRows = timeout ? rows.map((r) => (r.status === "run" ? { ...r, status: "fail", message: "interrumpido por tiempo máximo" } : r)) : (result.results || rows);
      resBox.innerHTML = `${banner}${result.load_error ? "" : `<ul class="gym-tests">${finalRows.map(rowHTML).join("")}</ul>`}${skipped}`;
      if (isNarrow() && layout.dataset.active !== "results") $(".gym-dot", app).hidden = false;
      renderHelp();
      busy = false; $$("[data-act=validate],[data-act=exec]", app).forEach((b) => { b.disabled = false; });
    }

    async function execFile() {
      if (busy) return;
      busy = true;
      $$("[data-act=validate],[data-act=exec]", app).forEach((b) => { b.disabled = true; });
      resBox.innerHTML = `<p class="gym-muted">⏳ Ejecutando tu archivo…</p>`;
      if (isNarrow()) showTab("results");
      try {
        const r = await runner.run({ mode: "exec", slug, code: editor.value, testFile: data.test_file, testSrc: data.test_src }, null, config.run_timeout_s);
        resBox.innerHTML = r.timeout
          ? `<div class="gym-banner bad">⏱ Tiempo excedido (${config.run_timeout_s} s).</div>`
          : `<div class="gym-banner ${r.ok ? "ok" : "bad"}">${r.ok ? "Ejecución terminada" : "Error de ejecución"}</div><pre class="gym-msg">${esc(r.output || "(sin salida: añade prints o un bloque if __name__ == \"__main__\":)")}</pre>`;
      } catch (err) { resBox.innerHTML = `<div class="gym-banner bad">${esc(err.message)}</div>`; }
      busy = false; $$("[data-act=validate],[data-act=exec]", app).forEach((b) => { b.disabled = false; });
    }

    // -- ayuda: pistas y solución
    const helpBox = $("[data-help]", app);
    async function renderHelp() {
      const st = pst(slug);
      const lockHint = (n) => {
        const need = unlock[`hint${n}`];
        if (n === 2 && st.hints < 1) return "Primero la pista 1";
        return st.fails >= need ? "" : `${st.fails}/${need} intentos fallidos`;
      };
      const solLock = st.hints < 2 ? "Primero las dos pistas" : st.fails >= unlock.solution ? "" : `${st.fails}/${unlock.solution} intentos fallidos`;
      let shown = "";
      if (st.hints > 0 || st.peeked) {
        try {
          const L = await getLocked(slug);
          for (let i = 0; i < st.hints; i++) shown += `<details open class="gym-hint"><summary>💡 Pista ${i + 1}</summary>${L.hints[i]}</details>`;
          if (st.peeked) shown += `<details open class="gym-hint sol"><summary>📖 Solución</summary>${L.solution_html}
            <pre class="gym-sol"><code>${esc(L.solution_code)}</code></pre>
            <button type="button" class="gym-btn" data-act="copy-sol">📋 Copiar</button>
            <button type="button" class="gym-btn" data-act="load-sol">⤵ Cargar en el editor</button></details>`;
          helpBox._locked = L;
        } catch (err) { shown = `<p class="gym-error">No se pudo cargar la ayuda: ${esc(err.message)}</p>`; }
      }
      const btn = (act, label, lock, done) => `<button type="button" class="gym-btn" data-act="${act}" ${lock || done ? "disabled" : ""}>${label}</button>${done ? "" : lock ? ` <small class="gym-muted">🔒 ${lock}</small>` : ""}`;
      helpBox.innerHTML = `<h4>🆘 Ayuda <small>(intentos fallidos: ${st.fails})</small></h4>
        <p class="gym-muted">Intenta primero sin ayuda: en la entrevista no la tendrás. Tras ${unlock.hint1} fallos se desbloquea la pista 1, y luego la pista 2 y la solución.</p>
        <div class="gym-helpbtns">
          ${btn("hint1", "💡 Pista 1", lockHint(1), st.hints >= 1)}
          ${btn("hint2", "💡 Pista 2", lockHint(2) || (st.hints < 1 ? "x" : ""), st.hints >= 2)}
          ${btn("solution", "📖 Ver solución", solLock, st.peeked)}
        </div>${shown}`;
    }
    renderHelp();

    // -- delegación de eventos de la vista
    app.onclick = async (e) => {
      const b = e.target.closest("[data-act]");
      if (!b) return;
      const st = pst(slug);
      switch (b.dataset.act) {
        case "validate": validate(); break;
        case "exec": execFile(); break;
        case "reset-code": if (confirm("¿Restablecer el código inicial? Se pierde tu borrador de este ejercicio.")) { editor.value = data.starter; setDraft(slug, data.starter); } break;
        case "hint1": case "hint2": {
          const n = b.dataset.act === "hint1" ? 1 : 2;
          if (st.hints >= n || st.fails < unlock[`hint${n}`] || st.hints < n - 1) break;
          st.hints = n; saveState(); await renderHelp(); break;
        }
        case "solution":
          if (st.peeked || st.hints < 2 || st.fails < unlock.solution) break;
          if (confirm("Ver la solución marcará este ejercicio como «con ayuda». ¿Seguro? (Recomendado: dormir sobre el problema y reintentar mañana.)")) { st.peeked = true; saveState(); await renderHelp(); $("[data-status]", app).textContent = ICON_STATUS[statusOf(slug)]; }
          break;
        case "copy-sol": try { await navigator.clipboard.writeText(helpBox._locked.solution_code); b.textContent = "✔ Copiado"; } catch (_) { b.textContent = "No se pudo copiar"; } break;
        case "load-sol": if (confirm("Esto sustituye el código del editor por la solución. ¿Continuar?")) { editor.value = helpBox._locked.solution_code; showTab("code"); } break;
        case "timer": timer.running ? stopTimer(true) : startTimer(slug); break;
        case "hl": prefs.highlight = b.checked; savePrefs(); editor.setHighlight(b.checked); break;
        default: break;
      }
    };
    app.onchange = (e) => { if (e.target.matches("[data-act=timer-min]")) { prefs.timerMin = Number(e.target.value); savePrefs(); paintTimer(); } };
    paintTimer();
  }

  // ------------------------------------------------------------------ montaje y rutas
  function listHandlers() {
    app.onclick = (e) => {
      const b = e.target.closest("[data-act]");
      if (!b) return;
      switch (b.dataset.act) {
        case "filter": app.dataset.filter = b.dataset.v; renderList(); listHandlers(); break;
        case "timer": timer.running ? stopTimer(true) : startTimer(null); break;
        case "export": {
          const url = URL.createObjectURL(new Blob([JSON.stringify(state, null, 1)], { type: "application/json" }));
          const a = Object.assign(document.createElement("a"), { href: url, download: `gym_progress_${new Date().toISOString().slice(0, 10)}.json` });
          document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url); break;
        }
        case "import": $("[data-file=import]", app).click(); break;
        case "reset":
          if (confirm("¿Borrar TODO tu progreso y borradores de este navegador? (Exporta antes si dudas.)")) {
            state = { version: 1, problems: {}, sessions: [] }; saveState(); store.removeItem(DRAFT_KEY); renderList(); listHandlers();
          }
          break;
        default: break;
      }
    };
    app.onchange = async (e) => {
      if (e.target.matches("[data-act=timer-min]")) { prefs.timerMin = Number(e.target.value); savePrefs(); paintTimer(); }
      if (e.target.matches("[data-file=import]") && e.target.files[0]) {
        try {
          const n = mergeProgress(JSON.parse(await e.target.files[0].text()));
          renderList(); listHandlers();
          const note = $("#gym-notice"); if (note) note.textContent = `Importado: ${n} ejercicios actualizados.`;
        } catch (err) { alert("Fichero no válido: " + err.message); }
      }
    };
  }

  async function renderRoute() {
    if (!app || !document.body.contains(app)) return;
    const id = (location.hash.match(/^#\/(p\d+[\w-]*)/) || [])[1];
    route = id || "";
    app.classList.toggle("is-problem", !!id);
    document.documentElement.classList.toggle("gym-in-problem", !!id); // oculta la intro de la página (más espacio en móvil)
    if (id) await renderProblem(id);
    else { renderList(); listHandlers(); window.scrollTo(0, 0); }
  }

  async function initGym() {
    const host = $("#gym-app");
    document.documentElement.classList.toggle("gym-wide", !!host);
    if (!host) { app = null; document.documentElement.classList.remove("gym-in-problem"); return; }
    app = host;
    app.innerHTML = `<p class="gym-loading">Cargando el catálogo…</p>`;
    try {
      const [cat, cfg] = await Promise.all([getJSON("catalog.json"), getJSON("config.json")]);
      catalog = cat.problems; config = { ...config, ...cfg };
    } catch (err) {
      app.innerHTML = `<p class="gym-error">No se pudo cargar el catálogo del Coding Gym (${esc(err.message)}). Este panel funciona en el sitio publicado (GitHub Pages) o con <code>python -m http.server</code> sobre <code>site/</code>.</p>`;
      return;
    }
    paintTimer();
    await renderRoute();
  }
  window.addEventListener("hashchange", () => { if (app && document.body.contains(app)) renderRoute(); });

  // ------------------------------------------------------------------ PROGRESS.md interactivo
  function initChecklist() {
    const marker = $("[data-bootcamp-progress]");
    if (!marker) return;
    const saved = readJSON(CHECK_KEY, {});
    const items = $$(".md-content .task-list-item");
    const keyOf = (li) => li.textContent.replace(/\s+/g, " ").trim().slice(0, 140);
    const summary = () => {
      const done = items.filter((li) => $("input", li).checked).length;
      const gymSolved = Object.values(state.problems).filter((p) => p.solved).length;
      const gymClean = Object.values(state.problems).filter((p) => p.solved && p.clean).length;
      const gymTotal = catalog.length || 38;
      const minutes = state.sessions.reduce((a, s) => a + (s.minutes || 0), 0);
      marker.innerHTML = `<div class="gym-stats">
        <div><strong>${done}/${items.length}</strong><span>tareas del checklist</span></div>
        <div><strong>${gymSolved}/${gymTotal}</strong><span>Coding Gym (${gymClean} sin ayuda)</span></div>
        <div><strong>${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")}</strong><span>de foco registrado</span></div></div>
        <div class="gym-progress"><div style="width:${(100 * done) / Math.max(items.length, 1)}%"></div></div>
        <p class="gym-muted">Estos datos viven en <strong>este navegador</strong> (localStorage). Marca una casilla y se guarda sola.</p>`;
    };
    items.forEach((li) => {
      const input = $("input", li);
      if (!input) return;
      input.disabled = false;
      const k = keyOf(li);
      if (k in saved) input.checked = !!saved[k];
      input.addEventListener("change", () => { saved[k] = input.checked; writeJSON(CHECK_KEY, saved); summary(); });
    });
    summary();
  }

  // ------------------------------------------------------------------ arranque (compatible con navigation.instant de Material)
  const boot = () => { initGym(); initChecklist(); };
  if (typeof document$ !== "undefined") document$.subscribe(boot);
  else document.addEventListener("DOMContentLoaded", boot);
})();
