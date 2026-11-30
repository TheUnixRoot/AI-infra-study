"""Smoke test del laboratorio B5.6 (lo llama run.sh). Escribe ../artifacts/b5_6_smoke.json (y b5_6_full.json con --full).

Smoke (< 30 s en el portátil de referencia):
  1. dependencias y versiones · 2. py_compile (lab + solución) · 3. YAML
  4. tests contra la SOLUCIÓN (incluye el e2e real: 2 procesos DDP gloo, fallo en el paso 12, reintento y reanudación)
     y contra la PLANTILLA (deben fallar solo con NotImplementedError), en paralelo.
--full añade (minutos): torchrun --max-restarts=1 con fallo + ejecución limpia para comparar, y Ray Train con
FailureConfig(max_failures=1) si Ray está instalado.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import py_compile
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
SOLUTIONS = ROOT / "ai_infra_bootcamp" / "99_solutions_locked" / "platform"
ARTIFACTS = ROOT / "artifacts"


def say(msg: str) -> None:
    print(msg, flush=True)


def version(mod: str) -> str | None:
    if importlib.util.find_spec(mod) is None:
        return None
    try:
        from importlib.metadata import version as v
        return v({"yaml": "PyYAML"}.get(mod, mod))
    except Exception:  # noqa: BLE001
        return "?"


def env_for(target: str, **extra) -> dict:
    return {**os.environ, "MLP_TARGET": target, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", **extra}


def run_tests(target: str, extra_env: dict | None = None) -> dict:
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=LAB,
                       env=env_for(target, **(extra_env or {})), capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=240)
    out = r.stderr + r.stdout

    def num(pat):
        m = re.search(pat, out)
        return int(m.group(1)) if m else 0
    ran = num(r"Ran (\d+) tests?")
    return {"target": target, "returncode": r.returncode, "ran": ran,
            "ok": len(re.findall(r"\.\.\. ok$", out, re.M)), "failures": num(r"failures=(\d+)"),
            "errors": num(r"errors=(\d+)"), "skipped": num(r"skipped=(\d+)"),
            "not_implemented_failures": len(re.findall(r"AssertionError: NotImplementedError: ", out)),
            "skipped_reasons": sorted(set(re.findall(r"skipped '([^']+)'", out))),
            "seconds": round(time.perf_counter() - t0, 2), "_out": out}


def smoke(report: dict) -> bool:
    steps = report["steps"]
    # 1) dependencias
    deps = {m: version(m) for m in ("torch", "pydantic", "fastapi", "httpx", "uvicorn", "yaml", "ray", "flytekit")}
    steps["deps"] = deps
    say("[deps] " + " ".join(f"{k}={v or 'NO'}" for k, v in deps.items()))
    missing = [m for m in ("pydantic", "yaml") if not deps[m]]
    if missing:
        say(f"[ERROR] faltan {missing}: pip install --no-cache-dir pydantic pyyaml fastapi httpx uvicorn")
        return False

    # 2) py_compile
    t0 = time.perf_counter()
    files = sorted(p for p in list(LAB.rglob("*.py")) + list(SOLUTIONS.rglob("*.py"))
                   if "__pycache__" not in p.parts and ".runs" not in p.parts)
    bad = []
    with tempfile.TemporaryDirectory(prefix="b56_pyc_") as td:
        for i, f in enumerate(files):
            try:
                py_compile.compile(str(f), cfile=str(Path(td) / f"{i}.pyc"), doraise=True)
            except py_compile.PyCompileError as e:
                bad.append(f"{f.relative_to(ROOT).as_posix()}: {e.msg}")
    steps["py_compile"] = {"ok": not bad, "files": len(files), "errors": bad, "seconds": round(time.perf_counter() - t0, 2)}
    say(f"[py_compile] {len(files)} ficheros, {len(bad)} errores")

    # 3) YAML
    import yaml
    ys = sorted(p for p in LAB.rglob("*.y*ml") if ".runs" not in p.parts)
    ybad = []
    for f in ys:
        try:
            list(yaml.safe_load_all(f.read_text(encoding="utf-8")))
        except yaml.YAMLError as e:
            ybad.append(f"{f.name}: {e}")
    steps["yaml"] = {"ok": not ybad, "files": len(ys), "errors": ybad}
    say(f"[yaml] {len(ys)} ficheros, {len(ybad)} errores")

    # 4) tests: solución (con e2e real) y plantilla, en paralelo
    say("[tests] solución (con e2e DDP real) y plantilla, en paralelo ...")
    with tempfile.TemporaryDirectory(prefix="b56_e2e_out_") as td:
        e2e_out = Path(td) / "e2e.json"
        with ThreadPoolExecutor(2) as pool:
            fs = pool.submit(run_tests, "solutions", {"B56_E2E_OUT": str(e2e_out)})
            ft = pool.submit(run_tests, "template")
            sol, tpl = fs.result(), ft.result()
        e2e = json.loads(e2e_out.read_text(encoding="utf-8")) if e2e_out.exists() else None
    for name, res in (("solutions", sol), ("template", tpl)):
        out = res.pop("_out")
        say(f"[tests:{name}] ran={res['ran']} ok={res['ok']} failures={res['failures']} errors={res['errors']} "
            f"skipped={res['skipped']} NotImplementedError={res['not_implemented_failures']} ({res['seconds']} s)")
        if name == "solutions" and res["returncode"] != 0:
            say(out[-4000:])
    sol["passed_all"] = sol["returncode"] == 0 and sol["failures"] == 0 and sol["errors"] == 0
    # La plantilla debe fallar SOLO por TODOs pendientes (o pasar entera si ya resolviste los ejercicios).
    tpl["only_todo_failures"] = tpl["errors"] == 0 and tpl["failures"] == tpl["not_implemented_failures"]
    steps["tests_solutions"], steps["tests_template"] = sol, tpl
    steps["e2e_local_ddp"] = e2e or {"ok": False, "note": "el test e2e no escribió resultados (¿se saltó?)"}
    if e2e:
        say(f"[e2e] {e2e['job_state']} en {e2e['attempts']} intentos; reanudado desde el paso "
            f"{e2e['attempt_starts'][-1]['resumed_from_step']}; loss {e2e['first_loss']:.4f} -> {e2e['final_loss']:.4f} "
            f"({e2e['seconds']} s)")

    # 5) partes que no se ejecutan en el smoke
    report["not_run_in_smoke"] = {
        "ray": (f"Ray {deps['ray']} instalado: ray/train_ray.py se ejecuta con ./run.sh --full (> 30 s)" if deps["ray"]
                else "Ray no instalado: ray/ no se ejecuta (requiere 'pip install ray[train]')"),
        "flyte": "flyte/wf_train.py: no ejecutado en local (requiere flytekit y un backend de Flyte); solo py_compile",
        "k8s": "k8s/: solo manifiestos (YAML validado); aplicar en el clúster kind de b5_4 (LAB_EXERCISES, ejercicio 6)",
    }
    for v in report["not_run_in_smoke"].values():
        say(f"[skip] {v}")
    return (steps["py_compile"]["ok"] and steps["yaml"]["ok"] and sol["passed_all"] and tpl["only_todo_failures"]
            and bool(e2e) and e2e.get("job_state") == "SUCCEEDED")


def run_tree(args: list[str], log: Path, timeout: float) -> int | None:
    """Ejecuta con salida a fichero y, si vence el plazo, mata el ÁRBOL de procesos (torchrun/Ray dejan nietos).

    Con ``subprocess.run(capture_output=True, timeout=...)`` no basta: tras matar al hijo, ``communicate`` espera a que
    se cierren las tuberías, y los workers huérfanos las mantienen abiertas (bloqueo indefinido). Devuelve None si vence.
    """
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen(args, cwd=LAB, env=env_for("solutions"), stdout=f, stderr=subprocess.STDOUT)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                p.kill()
            p.wait()
            return None


def run_torchrun(ckpt_dir: Path, crash: bool, timeout: float = 150) -> dict:
    args = [sys.executable, "training/torchrun_win.py", "--standalone", "--nproc-per-node=2",
            f"--max-restarts={1 if crash else 0}", "--monitor-interval=0.2", "training/train_ddp.py",
            "--steps", "30", "--ckpt-every", "5", "--checkpoint-dir", str(ckpt_dir), "--pg-timeout", "5"]
    if crash:
        args += ["--crash-at-step", "12", "--crash-rank", "1", "--crash-kind", "infra"]
    t0 = time.perf_counter()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rc = run_tree(args, ckpt_dir.parent / f"{ckpt_dir.name}.log", timeout)
    res = json.loads((ckpt_dir / "result.json").read_text(encoding="utf-8")) if (ckpt_dir / "result.json").exists() else {}
    ev = [json.loads(x) for x in (ckpt_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (ckpt_dir / "events.jsonl").exists() else []
    return {"returncode": rc, "timed_out": rc is None, "seconds": round(time.perf_counter() - t0, 1),
            "starts": [{k: e[k] for k in ("torchelastic_restart_count", "resumed_from_step")} for e in ev if e["event"] == "start"],
            "crash": next(({k: e[k] for k in ("step", "rank", "kind")} for e in ev if e["event"] == "crash"), None),
            "final_step": res.get("final_step"), "final_loss": res.get("final_loss"), "losses": res.get("losses")}


def full(report: dict) -> bool:
    ok = True
    with tempfile.TemporaryDirectory(prefix="b56_full_") as td:
        say("[full] torchrun --max-restarts=1 con fallo en el paso 12 (rank 1) ...")
        crash = run_torchrun(Path(td) / "crash", crash=True)
        timeouts = 0
        if crash["timed_out"]:
            # Visto en Windows: a veces el reinicio del grupo se queda colgado tras el rendezvous. Se reintenta una
            # vez desde cero y se deja constancia en el artefacto (no se oculta).
            timeouts += 1
            say(f"[full]   torchrun colgado tras {crash['seconds']} s (reinicio en Windows); repito una vez ...")
            crash = run_torchrun(Path(td) / "crash2", crash=True)
        crash["previous_timeouts"] = timeouts
        say(f"[full]   rc={crash['returncode']} arranques={crash['starts']} loss final={crash['final_loss']} ({crash['seconds']} s)")
        say("[full] torchrun sin fallo (referencia) ...")
        clean = run_torchrun(Path(td) / "clean", crash=False)
        say(f"[full]   rc={clean['returncode']} loss final={clean['final_loss']} ({clean['seconds']} s)")
        same = crash["losses"] is not None and crash["losses"] == clean["losses"]
        report["steps"]["torchrun_elastic"] = {"crash_run": crash, "clean_run": {k: clean[k] for k in
                                               ("returncode", "seconds", "final_loss")},
                                               "resume_reproduces_clean_run": same}
        for r in (crash, clean):
            r.pop("losses", None)
        say(f"[full]   ¿la reanudación reproduce la ejecución limpia (pérdidas idénticas paso a paso)? {same}")
        ok &= crash["returncode"] == 0 and clean["returncode"] == 0 and same

        if version("ray"):
            say("[full] Ray Train: TorchTrainer 2 workers, FailureConfig(max_failures=1), fallo en la época 3 ...")
            out, log = Path(td) / "ray.json", Path(td) / "ray.log"
            rc = run_tree([sys.executable, "ray/train_ray.py", "--storage", str(Path(td) / "ray"), "--name",
                           "b56-full", "--max-failures", "1", "--crash-epoch", "3", "--out", str(out)], log, 300)
            ray_res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {
                "ok": False, "returncode": rc,      # sin rutas absolutas locales en el artefacto (AGENTS.md §6)
                "tail": re.sub(r"[A-Za-z]:[\\/][^\s'\"]*", "<ruta>", log.read_text(encoding="utf-8", errors="replace")[-500:])}
            report["steps"]["ray_train"] = ray_res
            say(f"[full]   ok={ray_res.get('ok')} métricas={ray_res.get('metrics')} ({ray_res.get('seconds')} s)")
            ok &= bool(ray_res.get("ok"))
        else:
            report["steps"]["ray_train"] = {"skipped": "Ray no instalado"}
            say("[skip] Ray no instalado: no se ejecuta ray/train_ray.py")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    report = {"lab": "b5_6_ml_platform_lab", "unit": "B5.6", "mode": "smoke-test",
              "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "python": platform.python_version(), "platform": platform.system(), "steps": {}}
    ok = smoke(report)
    report["ok"] = ok
    report["seconds"] = round(time.perf_counter() - t0, 1)
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "b5_6_smoke.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8", newline="\n")
    say(f"[smoke] {'OK' if ok else 'FALLO'} en {report['seconds']} s -> artifacts/b5_6_smoke.json")
    if not a.full or not ok:
        return 0 if ok else 1
    t1 = time.perf_counter()
    full_report = {k: report[k] for k in ("lab", "unit", "generated_at", "python", "platform")}
    full_report.update({"mode": "full", "steps": {}})
    fok = full(full_report)
    full_report["ok"], full_report["seconds"] = fok, round(time.perf_counter() - t1, 1)
    (ARTIFACTS / "b5_6_full.json").write_text(json.dumps(full_report, indent=2, ensure_ascii=False, default=str) + "\n",
                                              encoding="utf-8", newline="\n")
    say(f"[full] {'OK' if fok else 'FALLO'} en {full_report['seconds']} s -> artifacts/b5_6_full.json")
    return 0 if fok else 1


if __name__ == "__main__":
    sys.exit(main())
