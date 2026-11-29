#!/usr/bin/env python3
"""Smoke test offline del laboratorio B5.4 (sin clúster, < 30 s). Lo llama ``run.sh --smoke-test``.

Pasos: py_compile de todo el Python (lab + solución) -> validación de manifiestos -> exporter real en un puerto
libre + inyección de XID 79 (fichero de estado) y de ECC DBE / thermal (API HTTP) -> tests del controlador contra la
solución (deben pasar al 100 %) y contra la plantilla (deben fallar todos con NotImplementedError).

Escribe ``artifacts/b5_4_smoke.json`` (sin rutas absolutas).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import py_compile
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
SOLUTION = REPO / "ai_infra_bootcamp" / "99_solutions_locked" / "k8s" / "remediation_controller.py"
SIM = LAB / "gpu_fault_simulator"
sys.path.insert(0, str(LAB / "tools"))
sys.path.insert(0, str(LAB / "remediation_controller"))
sys.path.insert(0, str(SIM))

import check_manifests  # noqa: E402
from remediation_common import parse_prometheus_text  # noqa: E402


def step(name: str):
    print(f"[smoke] {name} ...", flush=True)
    return time.perf_counter()


def done(t0: float) -> float:
    return round(time.perf_counter() - t0, 3)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=3) as r:
        return r.read().decode("utf-8")


def find(samples, name, **labels):
    return [s for s in samples if s.name == name and all(s.labels.get(k) == v for k, v in labels.items())]


def check_exposition(text: str) -> list[str]:
    """Cada muestra pertenece a una familia con # TYPE declarada antes; sin familias duplicadas."""
    problems, declared, seen_type = [], set(), set()
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            fam = line.split()[2]
            if fam in seen_type:
                problems.append(f"familia duplicada {fam}")
            seen_type.add(fam)
            declared.add(fam)
        elif line and not line.startswith("#"):
            name = re.match(r"[a-zA-Z_:][a-zA-Z0-9_:]*", line).group(0)
            if name not in declared:
                problems.append(f"muestra sin # TYPE previo: {name}")
    return problems


def run_exporter_e2e(tmpdir: Path) -> dict:
    port = free_port()
    state = tmpdir / "faults.json"
    base = f"http://127.0.0.1:{port}"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.Popen([sys.executable, str(SIM / "exporter.py"), "--port", str(port), "--state-file", str(state),
                             "--tick-seconds", "0", "--seed", "42"], cwd=str(SIM), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    checks: dict[str, bool] = {}
    info: dict = {"port": "ephemeral"}
    try:
        for _ in range(100):
            try:
                if http_get(base + "/healthz").strip() == "ok":
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("el exporter no respondió en /healthz en 10 s")

        def inject(*args: str) -> None:
            r = subprocess.run([sys.executable, str(SIM / "inject_fault.py"), *args], cwd=str(SIM), env=env,
                               capture_output=True, text=True, timeout=15)
            if r.returncode != 0:
                raise RuntimeError(f"inject_fault {' '.join(args)} -> rc={r.returncode}: {r.stderr.strip()}")

        text0 = http_get(base + "/metrics")
        s0 = parse_prometheus_text(text0)
        checks["exposition_format_valid"] = not check_exposition(text0)
        checks["48_gpus_reported"] = len(find(s0, "DCGM_FI_DEV_GPU_TEMP_CELSIUS")) == 48
        checks["labels_like_dcgm_exporter"] = all(
            {"gpu", "UUID", "pci_bus_id", "device", "modelName", "hostname"} <= set(s.labels) for s in s0
            if s.name.startswith("DCGM_FI_"))
        checks["baseline_no_xid"] = all(s.value == 0 for s in find(s0, "DCGM_FI_DEV_XID_ERROR"))

        # 1) XID 79 vía fichero de estado (modo local)
        inject("--state-file", str(state), "--node", "kwok-h100-02", "--xid", "79")
        s1 = parse_prometheus_text(http_get(base + "/metrics"))
        xid = find(s1, "DCGM_FI_DEV_XID_ERROR", hostname="kwok-h100-02", gpu="0")
        checks["xid79_gauge"] = len(xid) == 1 and xid[0].value == 79 and xid[0].labels.get("err_code") == "79"
        tot = find(s1, "DCGM_EXP_XID_ERRORS_TOTAL", hostname="kwok-h100-02", gpu="0", xid="79")
        checks["xid79_total_counter"] = len(tot) == 1 and tot[0].value == 1
        checks["xid79_gpu_readings_disappear"] = not find(s1, "DCGM_FI_DEV_GPU_TEMP_CELSIUS", hostname="kwok-h100-02", gpu="0")
        checks["other_gpus_unaffected"] = all(s.value == 0 for s in find(s1, "DCGM_FI_DEV_XID_ERROR")
                                              if not (s.labels["hostname"] == "kwok-h100-02" and s.labels["gpu"] == "0"))
        info["schema"] = "current (dcgm-exporter 4.9.0)"
        info["xid79_sample"] = {"metric": "DCGM_FI_DEV_XID_ERROR", "hostname": "kwok-h100-02", "gpu": "0",
                                "value": xid[0].value if xid else None,
                                "err_msg": xid[0].labels.get("err_msg") if xid else None}

        # 2) ECC DBE y thermal vía API HTTP (modo clúster, tras port-forward)
        inject("--url", base, "--node", "kwok-h100-03", "--gpu", "5", "--ecc-dbe")
        inject("--url", base, "--node", "kwok-l40s-01", "--gpu", "2", "--thermal-throttle")
        s2 = parse_prometheus_text(http_get(base + "/metrics"))
        dbe = find(s2, "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", hostname="kwok-h100-03", gpu="5")
        checks["ecc_dbe_counter"] = len(dbe) == 1 and dbe[0].value == 1
        checks["ecc_dbe_sets_xid48"] = [s.value for s in find(s2, "DCGM_FI_DEV_XID_ERROR", hostname="kwok-h100-03", gpu="5")] == [48]
        temp = find(s2, "DCGM_FI_DEV_GPU_TEMP_CELSIUS", hostname="kwok-l40s-01", gpu="2")
        ev = find(s2, "DCGM_EXP_CLOCK_EVENTS_COUNT", hostname="kwok-l40s-01", gpu="2", clock_event="hw_thermal")
        checks["thermal_throttle_visible"] = len(temp) == 1 and temp[0].value >= 90 and len(ev) == 1 and ev[0].value > 0

        # 3) Petición inválida -> error claro, sin tocar el estado
        bad = subprocess.run([sys.executable, str(SIM / "inject_fault.py"), "--url", base, "--node", "kwok-h100-09",
                              "--xid", "79"], cwd=str(SIM), env=env, capture_output=True, text=True, timeout=15)
        checks["invalid_node_rejected"] = bad.returncode != 0 and "desconocido" in bad.stderr

        # 4) Limpieza
        inject("--url", base, "--clear-all")
        s3 = parse_prometheus_text(http_get(base + "/metrics"))
        checks["clear_all_resets_gauges"] = all(s.value == 0 for s in find(s3, "DCGM_FI_DEV_XID_ERROR")) and \
            len(find(s3, "DCGM_FI_DEV_GPU_TEMP_CELSIUS")) == 48
        checks["xid_total_kept_after_clear"] = len(find(s3, "DCGM_EXP_XID_ERRORS_TOTAL")) == 2
        info["series_per_scrape"] = len(s0)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    # Esquema legacy (dcgm-exporter <= 4.8.4, flag --legacy-names): render en proceso
    import exporter
    import faultstate
    st = faultstate.apply_fault(faultstate.empty_state(), "kwok-h100-02", 0, "xid", xid=79, now=0)
    sl = parse_prometheus_text(exporter.render_metrics(st, now=1.0, schema="legacy"))
    names_l = {s.name for s in sl}
    checks["legacy_schema_names"] = {"DCGM_FI_DEV_GPU_UTIL", "DCGM_FI_DEV_XID_ERRORS", "DCGM_FI_DEV_GPU_TEMP",
                                     "DCGM_FI_DEV_SM_CLOCK"} <= names_l and "DCGM_FI_DEV_GPU_UTIL_RATIO" not in names_l
    checks["legacy_schema_percent_units"] = any(s.value > 1 for s in sl if s.name == "DCGM_FI_DEV_GPU_UTIL")
    checks["current_schema_ratio_units"] = all(0 <= s.value <= 1 for s in s0 if s.name == "DCGM_FI_DEV_GPU_UTIL_RATIO")
    return {"ok": all(checks.values()), "checks": checks, **info}


def run_tests(target: str) -> dict:
    env = {**os.environ, "K8S_LAB_TARGET": target, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "remediation_controller/tests", "-v"],
                       cwd=str(LAB), env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)
    out = r.stderr + r.stdout
    ran = int(re.search(r"Ran (\d+) tests?", out).group(1)) if re.search(r"Ran (\d+) tests?", out) else 0
    fails = int(re.search(r"failures=(\d+)", out).group(1)) if re.search(r"failures=(\d+)", out) else 0
    errs = int(re.search(r"errors=(\d+)", out).group(1)) if re.search(r"errors=(\d+)", out) else 0
    controller_tests = len(re.findall(r"(?m)^\w+ \(test_controller\.[^)]*\) \.\.\.", out))
    nie = len(re.findall(r"AssertionError: NotImplementedError: ", out))
    return {"target": target, "returncode": r.returncode, "ran": ran, "failures": fails, "errors": errs,
            "passed": ran - fails - errs, "controller_tests": controller_tests,
            "not_implemented_failures": nie, "tail": out.strip().splitlines()[-1] if out.strip() else ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bash-files", type=int, default=0)
    ap.add_argument("--bash-failed", default="", help="lista separada por comas de scripts con error de bash -n")
    ap.add_argument("--out", default=str(LAB / "artifacts" / "b5_4_smoke.json"))
    args = ap.parse_args()
    t_start = time.perf_counter()
    report: dict = {
        "lab": "b5_4_k8s_gpu_lab", "unit": "B5.4", "mode": "smoke-test (sin clúster)",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(), "platform": platform.system(),
        "steps": {},
    }

    # 1) py_compile
    t0 = step("py_compile")
    py_files = sorted(p for p in LAB.rglob("*.py") if "__pycache__" not in p.parts) + [SOLUTION]
    bad = []
    with tempfile.TemporaryDirectory(prefix="b54_pyc_") as td:
        for i, f in enumerate(py_files):
            try:
                py_compile.compile(str(f), cfile=str(Path(td) / f"{i}.pyc"), doraise=True)
            except py_compile.PyCompileError as e:
                bad.append(f"{f.name}: {e.msg}")
    report["steps"]["py_compile"] = {"ok": not bad, "files": len(py_files), "errors": bad, "seconds": done(t0)}

    # 2) bash -n (lo ejecuta run.sh y pasa el resultado)
    failed_sh = [x for x in args.bash_failed.split(",") if x]
    report["steps"]["bash_syntax"] = {"ok": args.bash_files > 0 and not failed_sh, "files": args.bash_files, "errors": failed_sh}

    # 3) manifiestos
    t0 = step("manifiestos YAML")
    m = check_manifests.check_all()
    m["seconds"] = done(t0)
    report["steps"]["manifests"] = m

    # 4) exporter + inyección
    t0 = step("exporter + inject_fault (XID 79, ECC DBE, thermal)")
    with tempfile.TemporaryDirectory(prefix="b54_sim_") as td:
        try:
            e2e = run_exporter_e2e(Path(td))
        except Exception as e:  # noqa: BLE001
            e2e = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    e2e["seconds"] = done(t0)
    report["steps"]["exporter_e2e"] = e2e

    # 5) tests del controlador
    t0 = step("tests del controlador (solución = auditoría, plantilla = anti-spoiler)")
    sol = run_tests("solutions")
    tpl = run_tests("template")
    sol_ok = sol["returncode"] == 0 and sol["ran"] > 0 and sol["failures"] == 0 and sol["errors"] == 0
    tpl_ok = (tpl["returncode"] != 0 and tpl["errors"] == 0
              and tpl["failures"] == tpl["not_implemented_failures"] == tpl["controller_tests"] > 0)
    report["steps"]["controller_tests"] = {"ok": sol_ok and tpl_ok, "solutions": sol, "template": tpl,
                                           "expectation": "solución 100 % verde; plantilla: todos los tests de "
                                                          "lógica fallan con NotImplementedError (0 errores)",
                                           "seconds": done(t0)}

    report["duration_s"] = round(time.perf_counter() - t_start, 2)
    report["ok"] = all(s.get("ok") for s in report["steps"].values())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    for p in {str(LAB), str(REPO), str(LAB).replace("\\", "/"), str(REPO).replace("\\", "/")}:
        if p in text:
            raise SystemExit(f"[ERROR] el informe contiene una ruta absoluta local ({p}); no se escribe")
    out.write_text(text, encoding="utf-8", newline="\n")

    for name, s in report["steps"].items():
        print(f"  {'OK ' if s.get('ok') else 'KO '} {name}")
    print(f"  solución : {sol['passed']}/{sol['ran']} tests OK")
    print(f"  plantilla: {tpl['not_implemented_failures']} fallos NotImplementedError, {tpl['passed']} OK "
          f"(tests de fontanería común), {tpl['errors']} errores")
    if not report["ok"]:
        for name, s in report["steps"].items():
            if not s.get("ok"):
                print(f"[ERROR] {name}: {json.dumps(s, ensure_ascii=False)[:1500]}", file=sys.stderr)
    print(f"[smoke] {'VERDE' if report['ok'] else 'ROJO'} en {report['duration_s']} s -> "
          f"{out.relative_to(LAB).as_posix() if out.is_relative_to(LAB) else out.name}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
