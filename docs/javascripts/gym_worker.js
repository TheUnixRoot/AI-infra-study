/* Worker de Pyodide del Coding Gym (campus web).
 *
 * Corre fuera del hilo de la UI: así un bucle infinito del alumno se aborta con worker.terminate().
 * main → worker : {type:"init", base, runtime}  ·  {type:"run", id, mode:"tests"|"exec", slug, code, testFile, testSrc}
 * worker → main : {type:"status", text} · {type:"ready"} · {type:"initfail", message}
 *                 "<json>" (string, emitida desde Python: {type:"ev", ev}) · {type:"done", id, result} · {type:"fail", id, message}
 */
"use strict";

let pyodide = null;

const BOOT = `
import sys, json, js, io, contextlib, traceback, runpy, importlib
sys.dont_write_bytecode = True
sys.path.insert(0, "/gym/01_coding_gym")
import gym_runner

async def _gym_go(slug):
    def emit(ev):
        js.postMessage(json.dumps({"type": "ev", "ev": ev}))
    summary = await gym_runner.arun_problem(slug, "problems", emit)
    return json.dumps(summary)

def _gym_exec(path):
    buf = io.StringIO()
    ok = True
    importlib.invalidate_caches()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            runpy.run_path(path, run_name="__main__")
        except SystemExit:
            pass
        except BaseException:
            ok = False
            traceback.print_exc()
    return json.dumps({"ok": ok, "output": buf.getvalue()[-6000:]})
`;

async function init(m) {
  self.postMessage({ type: "status", text: "Descargando el motor Python (Pyodide, ~10 MB la primera vez)…" });
  importScripts(m.base + "pyodide.js");
  pyodide = await loadPyodide({ indexURL: m.base });
  self.postMessage({ type: "status", text: "Preparando el runtime del gimnasio…" });
  const FS = pyodide.FS;
  for (const d of ["/gym/01_coding_gym/tests", "/gym/01_coding_gym/problems", "/gym/99_solutions_locked/coding"]) {
    FS.mkdirTree(d);
  }
  FS.writeFile("/gym/01_coding_gym/gym_runner.py", m.runtime["gym_runner.py"]);
  FS.writeFile("/gym/01_coding_gym/tests/_gym.py", m.runtime["_gym.py"]);
  await pyodide.runPythonAsync(BOOT);
  self.postMessage({ type: "ready" });
}

async function run(m) {
  const FS = pyodide.FS;
  const path = `/gym/01_coding_gym/problems/${m.slug}.py`;
  FS.writeFile(path, m.code);
  FS.writeFile(`/gym/01_coding_gym/tests/${m.testFile}`, m.testSrc);
  let out;
  if (m.mode === "exec") {
    pyodide.globals.set("_gym_path", path);
    out = await pyodide.runPythonAsync("_gym_exec(_gym_path)");
  } else {
    pyodide.globals.set("_gym_slug", m.slug);
    out = await pyodide.runPythonAsync("await _gym_go(_gym_slug)");
  }
  self.postMessage({ type: "done", id: m.id, result: JSON.parse(out) });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "init") await init(m);
    else if (m.type === "run") await run(m);
  } catch (err) {
    const message = String((err && err.message) || err);
    self.postMessage(m.type === "init" ? { type: "initfail", message } : { type: "fail", id: m.id, message });
  }
};
