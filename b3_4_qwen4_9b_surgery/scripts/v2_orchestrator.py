#!/usr/bin/env python
"""Autonomous Rama B / v2 loop: deterministic pipeline + OBJECTIVE gates + bounded Sonnet agents.

Design (lessons from v1: the agent declared 'all_passed' on garbage and the auditor lost its verdict):
  * Long compute (PLE stream, 35B mirror + statistics, E1/E2, BF16 write, GGUF, battery) is plain Python/subprocess: it burns
    no tokens while waiting and resumes after crashes (--resume everywhere, pipeline.json state).
  * Verdicts come from CODE (gates over measured JSON), never from an LLM.
  * Sonnet is used in two bounded roles only:
      Engineer  - when a step keeps failing after automatic retries: reads the log, patches scripts, reruns (<= 2 attempts, per-incident cap);
      Analyst   - when a quality gate fails: proposes new expert-selection formulas (restricted numpy expressions over the stored
                  statistics); the orchestrator evaluates them with E1/E2 (cheap) and decides by the same gates.
  * New 30 EUR ledger in .sonnet_room_v2/spend.json (soft stop 27, hard kill 29.1). It stops at convergence, not at budget exhaustion.
  * Never touches v1, never pushes, no Scaleway, no terraform. Deletions only inside the v2 temporary set (see GUARD).

  python v2_orchestrator.py --dry-run          # plan, gates, budget, guard test; no API calls, no subprocess
  python v2_orchestrator.py --resume           # live run (needs ANTHROPIC_API_KEY in env or repo .env; only used on incidents/analysis)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent
TMP = ROOT / ".tmp"
ART = ROOT / "artifacts"
STATE = ROOT / ".sonnet_room_v2"
LOGS = STATE / "logs"
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

MAX_EUR, SOFT, HARD = 30.0, 0.90, 0.97
MAX_CYCLES = 3                 # analyst cycles after the first full evaluation
INCIDENT_CAP_EUR = 2.5         # max Sonnet spend per step incident
RESERVE_EUR = 2.0              # kept for the final report / quantisation incidents
GATES = {
    "improve_ratio_vs_v1": 0.70,       # winner all16 PPL (compact PLE) <= 0.70 x V1 in the SAME harness
    "teacher_ratio_base8_max": 2.5,    # winner base8 PPL <= 2.5 x teacher PPL
    "consistency_tol": 0.05,           # written v2 BF16 PPL within 5% of E2 prediction (catches writer bugs)
    "battery_correct_min": 8,          # of 12 factual/format prompts (or >= preview reference if lower)
    "battery_loops_max": 2,            # of 12 outputs flagged as repetition loops
    "q4_gib": (4.5, 6.5),
}

# ------------------------------------------------------------------------------------------------ guard
FORBIDDEN_CMD = re.compile(
    r"(terraform|\bscw\b|git\s+(push|commit|reset|checkout|clean)|docker|Invoke-WebRequest|\bcurl\b|\bwget\b|pip\s+install|"
    r"huggingface-cli|hf\s+upload|upload_file|upload_folder|\.env\b|ANTHROPIC|HF_TOKEN|Set-ExecutionPolicy|Stop-Computer|"
    r"Restart-Computer|shutdown|Format-Volume|bcdedit|reg\s+add|netsh)", re.I)
DELETE_VERBS = re.compile(r"(Remove-Item|\brm\b|\bdel\b|\berase\b|\brmdir\b|\brd\b|rmtree|os\.remove|\.unlink\(|shutil\.move|Move-Item)", re.I)
DELETE_ALLOWED_ROOTS = ("mirror35", ".tmp/e2", ".tmp\\e2", ".tmp/phase_a", ".tmp\\phase_a", ".tmp/write_v2_dry", ".tmp\\write_v2_dry",
                        "Qwen4-9B-v2-q8_0.gguf", ".tmp/ple_stream_ckpt_v2", ".tmp\\ple_stream_ckpt_v2", ".tmp/corpus_v2_pool", ".tmp\\corpus_v2_pool")
DELETE_PROTECTED = ("Qwen4-9B-BF16", "models", ".sonnet_room", "data_v2", "data/", "data\\", "artifacts", "scripts", "stats_v2",
                    "Qwen4-9B-v2-BF16", "Q4_K_M", "ple_compact", "minimap", "out\\gguf\\Qwen4-9B-v2", "bin-qwen4", "bin-prism", "b3_1", "b3_3", "C:\\", "~", "..")


def guard_command(cmd: str) -> str | None:
    """Return an error string if the agent command is not allowed, else None."""
    m = FORBIDDEN_CMD.search(cmd)
    if m:
        return f"ERROR: command blocked by v2 guard (forbidden token '{m.group(0)}')."
    if DELETE_VERBS.search(cmd):
        if not any(r.lower() in cmd.lower() for r in DELETE_ALLOWED_ROOTS):
            return "ERROR: deletion blocked: target must be inside the v2 temporary set (mirror35, .tmp/e2, .tmp/phase_a, v2 q8_0 gguf)."
        bad = [p for p in DELETE_PROTECTED if p.lower() in cmd.lower() and p.lower() not in ("data/", "data\\")]
        if bad:
            return f"ERROR: deletion blocked: command mentions protected path '{bad[0]}'."
    return None


# ------------------------------------------------------------------------------------------------ small utils
def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "orchestrator.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def jload(p: Path, default=None):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else default


def jsave(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def free_gib() -> float:
    return shutil.disk_usage(str(ROOT)).free / 2**30


def child_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TMP=str(TMP), TEMP=str(TMP), TMPDIR=str(TMP),
               HF_HOME=str(TMP / "hf_cache"), HF_HUB_CACHE=str(TMP / "hf_cache"), HF_DATASETS_CACHE=str(TMP / "hf_cache" / "datasets"))
    if not env.get("HF_TOKEN"):
        try:  # user-level Windows env var; never printed
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                env["HF_TOKEN"] = winreg.QueryValueEx(k, "HF_TOKEN")[0]
        except Exception:
            pass
    env.pop("ANTHROPIC_API_KEY", None)
    return env


def run_cmd(name: str, args: list[str], timeout: int | None = None) -> tuple[int, str]:
    """Run a deterministic step script; stream to logs/<name>.log; returns (rc, tail)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    lp = LOGS / f"{name}.log"
    log(f"RUN {name}: {' '.join(a if a != PY else 'python' for a in args)}")
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%F %T')} {' '.join(args)}\n")
        p = subprocess.run(args, stdout=fh, stderr=subprocess.STDOUT, env=child_env(), cwd=str(REPO), timeout=timeout)
    tail = "\n".join(lp.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
    log(f"END {name}: rc={p.returncode}")
    return p.returncode, tail


S = lambda n: str(HERE / n)  # noqa: E731

# ------------------------------------------------------------------------------------------------ gates (all objective)
def gate_phase_b() -> tuple[bool, str]:
    rep = jload(TMP / "ple_extract_report_v2.json")
    ok = bool(rep and rep.get("padding_rows_all_zero") and rep.get("compact_bytes") == 303_562_752 and (TMP / "ple_calib_minimap_v2.pt").is_file())
    return ok, json.dumps(rep) if rep else "sin informe"


def gate_phase_a() -> tuple[bool, str]:
    n = len(list((ROOT / "stats_v2").glob("layer_[0-9][0-9].npz")))
    t = jload(ART / "teacher_eval_v2.json")
    ok = n == 40 and bool(t) and 1 < t["global_ppl"] < 60
    return ok, f"capas con estadisticas {n}/40; teacher={t and t.get('global_ppl')}"


def gate_e1() -> tuple[bool, str]:
    e = jload(ART / "e1_v2.json")
    if not e:
        return False, "sin e1_v2.json"
    c = e["criteria"]
    mean = lambda k: sum(c[k]["held_out_top8_retained_pct"][d] for d in ("en", "es", "code", "think")) / 4  # noqa: E731
    ok = mean("C1") > mean("C0")
    return ok, f"retencion held-out media: C0={mean('C0'):.1f} C1={mean('C1'):.1f}"


def pick_candidates() -> list[str]:
    e = jload(ART / "e1_v2.json")["criteria"]
    mean = lambda k: sum(e[k]["held_out_top8_retained_pct"][d] for d in ("en", "es", "code", "think")) / 4  # noqa: E731
    c3 = max(("C3a", "C3b"), key=mean)
    c4 = max(("C4a", "C4b"), key=lambda k: (e[k]["lodo_min_pct"] or 0) + mean(k) * 0.001)
    return list(dict.fromkeys(["C1", c3, c4, "C0"]))


def decide() -> dict:
    e2 = jload(ART / "e2_v2.json")
    cands = {k: v for k, v in e2["candidates"].items() if k.endswith("|compact") and not k.startswith("V1")}
    v1 = e2["candidates"]["V1|compact"]["ppl"]["all16"]
    win = min(cands, key=lambda k: (cands[k]["ppl"]["all16"], cands[k]["kld_mean"]))
    w = cands[win]
    out = {"winner": win.split("|")[0], "all16": w["ppl"]["all16"], "v1_all16": v1, "ratio_vs_v1": round(w["ppl"]["all16"] / v1, 3),
           "base8": w["ppl"]["base8"], "teacher_base8": e2["teacher"]["base8"], "ratio_to_teacher_base8": w["ratio_to_teacher_base8"],
           "exact_ple_all16": e2["candidates"].get(win.split("|")[0] + "|exact", {}).get("ppl", {}).get("all16"),
           "gate_improve": w["ppl"]["all16"] <= GATES["improve_ratio_vs_v1"] * v1}
    jsave(ART / "decision_v2.json", out)
    return out


# ------------------------------------------------------------------------------------------------ analyst: restricted expressions
SAFE_EXPR = re.compile(r"^[A-Za-z0-9_\.\+\-\*/\(\)\[\]\,\:\s<>=]*$")
SAFE_FUNCS = {"sum", "log", "log1p", "sqrt", "maximum", "minimum", "where", "exp", "power", "clip", "mean", "std", "abs", "median"}


def eval_expr(expr: str, stats: dict[str, Any], l: int):
    import numpy as np
    if not SAFE_EXPR.match(expr) or "__" in expr or "import" in expr:
        raise ValueError("expresion no permitida")
    for fn in re.findall(r"np\.([A-Za-z_0-9]+)", expr):
        if fn not in SAFE_FUNCS:
            raise ValueError(f"np.{fn} no permitido")
    env = {k: stats[k][l] for k in ("hits", "gsum", "reap", "fnorm", "mass")}   # arrays [5 domains, 256]
    env.update(h=env["hits"], g=env["gsum"], r=env["reap"], fn=env["fnorm"], m=env["mass"], tokens=stats["tokens"][l], np=np)
    # numpy internals need __import__; the expression itself cannot reach it (regex forbids '__' and 'import')
    safe_builtins = {"__import__": __import__, "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "range": range, "float": float}
    v = np.asarray(eval(expr, {"__builtins__": safe_builtins}, env), dtype=float)  # noqa: S307  (whitelisted grammar above)
    if v.shape != (256,) or not np.isfinite(v).all():
        raise ValueError(f"la expresion debe devolver un vector finito [256], devolvio {v.shape}")
    return v


def build_custom_keep(name: str, expr: str) -> Path:
    import numpy as np
    from e1_select_v2 import load, top
    st = load(ROOT / "stats_v2")
    layers = [[int(x) for x in top(eval_expr(expr, st, l))] for l in range(st["hits"].shape[0])]
    p = ROOT / "stats_v2" / f"keep_{name}.json"
    jsave(p, {"criterion": name, "expr": expr, "k": 48, "layers": layers})
    return p


# ------------------------------------------------------------------------------------------------ agents (bounded)
class Agents:
    def __init__(self, dry: bool):
        self.dry, self.client, self.ledger = dry, None, None
        self.R = None

    def _init(self):
        if self.client is not None or self.dry:
            return
        import sonnet_room_runner as R
        self.R = R
        orig = R.execute_tool

        def guarded(name, inp, ledger, allow_writes):
            if name == "run_command":
                err = guard_command(str(inp.get("command", "")))
                if err:
                    return err
            return orig(name, inp, ledger, allow_writes)

        R.execute_tool = guarded
        R.ALLOWED_WRITE_PREFIXES = ("b3_4_qwen4_9b_surgery/", "artifacts/")
        self.client = R.build_anthropic_client()
        self.ledger = R.BudgetLedger(spend_path=STATE / "spend.json", max_eur=MAX_EUR, usd_per_eur=1.05, soft_stop_ratio=SOFT, hard_kill_ratio=HARD)

    @property
    def spent(self) -> float:
        if self.dry:
            return 0.0
        j = jload(STATE / "spend.json")
        return float(j["total_eur"]) if j else 0.0

    def can_spend(self, need: float) -> bool:
        return self.spent + need <= MAX_EUR * SOFT

    def _run(self, role: str, system: str, prompt: str, max_turns: int, cap: float, effort: str) -> str:
        self._init()
        start = self.spent
        R = self.R
        status, text = R.run_agent_loop(
            client=self.client, model=R.DEFAULT_MODEL, system_prompt=system, user_prompt=prompt, tools=R.TOOLS_ENGINEER, ledger=self.ledger,
            log_path=STATE / "chatroom.jsonl", role=role, milestone="V2", max_turns=max_turns, max_output_tokens=12000, effort=effort,
            allow_writes=True, final_json_prompt=R.FINAL_JSON_PROMPT + " Include the key \"verdict\" with your outcome word.")
        log(f"AGENT {role}: status={status} gasto_incidente={self.spent - start:.3f} EUR total={self.spent:.3f}")
        return text

    def engineer(self, step: str, tail: str) -> bool:
        if not self.can_spend(RESERVE_EUR + 0.5):
            log("presupuesto insuficiente para un incidente; se detiene")
            return False
        sysmsg = ("You are the Engineer of an autonomous Qwen4-9B v2 surgery pipeline (Windows, 16 GB RAM, CPU only, 0 EUR compute). "
                  "A deterministic step failed after automatic retries. Diagnose from the log, patch ONLY the scripts under b3_4_qwen4_9b_surgery/scripts "
                  "(v2 scripts: stream_stats_v2, e1_select_v2, e2_eval_v2, write_v2, extract_ple_v2, build_calib_v2, quantize_v2, battery_v2), "
                  "run a small check, and report. Hard rules: never touch out/Qwen4-9B-BF16 (v1), models/, data/, .sonnet_room*; no network downloads of "
                  "other models, no git, no cloud, no pip install; keep every cache on D:. Do not weaken a gate to make it pass. Be concise. "
                  "Finish with JSON {\"verdict\":\"FIXED\"|\"UNFIXED\",\"summary\":\"...\"}.")
        t = self._run("engineer", sysmsg, f"Step '{step}' failed. Log tail:\n{tail[-6000:]}", max_turns=24, cap=INCIDENT_CAP_EUR, effort="medium")
        return '"FIXED"' in t and '"UNFIXED"' not in t

    def analyst(self, context: dict) -> list[dict]:
        if not self.can_spend(RESERVE_EUR + 1.0):
            return []
        sysmsg = ("You are the Analyst of the Qwen4-9B v2 expert-selection research loop. The 48-of-256 experts per layer must keep as much of the "
                  "teacher's behaviour as possible. Statistics per layer (stored arrays, shape [5 domains (en,es,code,think,chat), 256 experts]): "
                  "h=hits (top-8 counts), g=sum of gate weights, r=sum of g*||f||2 (REAP total), fn=sum ||f||2, m=full-softmax mass; tokens=[5]. "
                  "Propose up to 3 NEW selection formulas as numpy expressions returning a [256] score (higher = keep). Allowed: h,g,r,fn,m,tokens,np.sum/log/log1p/"
                  "sqrt/maximum/minimum/where/exp/power/clip/mean/std/abs/median, arithmetic, indexing like h[0], sum over axis=0. Use the measured E1/E2 results "
                  "to justify (domain balance, gate-weighted usage, norm weighting, shrinkage for rare experts...). You may read files with the tools but do not "
                  "run heavy jobs: the orchestrator evaluates your formulas. Finish with JSON "
                  "{\"verdict\":\"PROPOSE\",\"hypothesis\":\"...\",\"candidates\":[{\"name\":\"X1\",\"expr\":\"...\"}]}.")
        t = self._run("analyst", sysmsg, json.dumps(context, indent=1)[:12000], max_turns=10, cap=2.0, effort="high")
        v = self.R.parse_verdict(t) or {}
        out = []
        for c in (v.get("candidates") or [])[:3]:
            if isinstance(c, dict) and re.fullmatch(r"X[0-9A-Za-z_]{1,8}", str(c.get("name", ""))) and c.get("expr"):
                out.append({"name": c["name"], "expr": str(c["expr"])})
        return out


# ------------------------------------------------------------------------------------------------ pipeline
def proc_alive(pattern: str) -> bool:
    ps = ("(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          f"Where-Object {{ $_.CommandLine -match '{pattern}' -and $_.ProcessId -ne {os.getpid()} }} | Measure-Object).Count")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    return r.stdout.strip().isdigit() and int(r.stdout.strip()) > 0


def step_with_retries(ag: Agents, name: str, args: list[str], gate, timeout: int | None = None, auto_retries: int = 3,
                      skip_if_ok: bool = False, wait_pattern: str | None = None) -> bool:
    while wait_pattern and proc_alive(wait_pattern):  # never start a second copy of a job that is already running
        log(f"{name}: ya hay un proceso en curso ({wait_pattern}); espero")
        time.sleep(120)
    if skip_if_ok:
        ok, info = gate()
        if ok:
            log(f"{name}: gate ya cumplido ({info[:120]}); se omite")
            return True
    for attempt in range(1, auto_retries + 1):
        rc, tail = run_cmd(name, args, timeout)
        ok, info = gate()
        log(f"GATE {name}: {'PASS' if ok else 'FAIL'} :: {info}")
        if rc == 0 and ok:
            return True
        log(f"{name}: intento automatico {attempt}/{auto_retries} fallido (rc={rc})")
        time.sleep(5)
    if ag.engineer(name, tail):
        rc, tail = run_cmd(name, args, timeout)
        ok, info = gate()
        log(f"GATE {name} (tras Engineer): {'PASS' if ok else 'FAIL'} :: {info}")
        return rc == 0 and ok
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    st = jload(STATE / "pipeline.json", {"done": [], "cycle": 0, "history": []})
    ag = Agents(a.dry_run)

    if a.dry_run:
        print("== PLAN (sin llamadas al API ni subprocesos) ==")
        for i, s in enumerate(["corpus (hecho)", "phase_b PLE v2 (red 41 GB)", "phase_a espejo 35B + estadisticas + teacher held-out", "e1 criterios offline",
                               "e2 candidatos desde el espejo", "decide (gates)", "write BF16 v2", "verify (PPL consistente con E2)",
                               "quantize q8_0 -> S1b -> Q4_K_M", "battery 12 prompts", "final (gates de coherencia)"], 1):
            print(f"  {i:2d}. {s}")
        print("== GATES ==", json.dumps(GATES, indent=1))
        print(f"== PRESUPUESTO == ledger nuevo {STATE / 'spend.json'}: max {MAX_EUR} EUR (soft {MAX_EUR*SOFT:.1f}, hard {MAX_EUR*HARD:.1f}); incidente <= {INCIDENT_CAP_EUR}; reserva {RESERVE_EUR}; ciclos analista <= {MAX_CYCLES}")
        tests = [("Remove-Item -Recurse mirror35", None), ("Remove-Item out\\Qwen4-9B-BF16\\x", "ERROR"), ("git push origin main", "ERROR"),
                 ("terraform apply", "ERROR"), ("python scripts/e1_select_v2.py", None), ("Remove-Item .tmp\\e2\\ckpt.pt", None),
                 ("Remove-Item models\\Qwen4-9B-Preview.gguf", "ERROR"), ("Get-Content .env", "ERROR")]
        bad = 0
        for cmd, exp in tests:
            r = guard_command(cmd)
            okk = (r is None) == (exp is None)
            bad += not okk
            print(f"  guard {'OK ' if okk else 'MAL'} {cmd!r} -> {r or 'permitido'}")
        import numpy as np
        fake = {k: np.random.default_rng(0).random((2, 5, 256)) for k in ("hits", "gsum", "reap", "fnorm", "mass")}
        fake["tokens"] = np.ones((2, 5))
        good = eval_expr("h.sum(axis=0) * np.log1p(g.sum(axis=0))", fake, 0)
        for badx in ("__import__('os').system('x')", "np.load('x')", "h[0]; x=1"):
            try:
                eval_expr(badx, fake, 0); bad += 1; print("  expr MAL (aceptada):", badx)
            except Exception:
                print("  expr OK (rechazada):", badx)
        print("  expr valida ->", good.shape)
        print("key en .env:", bool((REPO / ".env").is_file()), "| ledger actual:", ag.spent)
        print("DRY-RUN", "OK" if bad == 0 else f"CON {bad} FALLOS")
        return 0 if bad == 0 else 1

    def done(n):
        return n in st["done"]

    def mark(n):
        st["done"].append(n) if n not in st["done"] else None
        jsave(STATE / "pipeline.json", st)

    if not done("phase_b"):
        if not step_with_retries(ag, "phase_b", [PY, S("run_phase_b_ple.py")], gate_phase_b, skip_if_ok=True, wait_pattern="run_phase_b_ple|extract_ple_v2"):
            log("FASE B no completada: parada"); return 2
        mark("phase_b")
    if not done("phase_a"):
        if not step_with_retries(ag, "phase_a", [PY, S("stream_stats_v2.py"), "--resume"], gate_phase_a, skip_if_ok=True, wait_pattern="stream_stats_v2"):
            log("FASE A no completada: parada"); return 2
        mark("phase_a")

    for cycle in range(0, MAX_CYCLES + 1):
        st["cycle"] = cycle
        if not done(f"e1_c{cycle}"):
            if not step_with_retries(ag, "e1", [PY, S("e1_select_v2.py")], gate_e1):
                log("E1: la premisa (hits > masa en retencion) no se cumple o falla: parada para revision"); return 3
            mark(f"e1_c{cycle}")
        cands = pick_candidates() + [c["name"] for c in st.get("custom", [])]
        if not done(f"e2_c{cycle}"):
            gate = lambda: (bool(jload(ART / "e2_v2.json")), "e2_v2.json")  # noqa: E731
            e2 = [PY, S("e2_eval_v2.py"), "--candidates", *list(dict.fromkeys(cands)), "--variants", "compact", "exact"]
            if not step_with_retries(ag, "e2", e2, gate, auto_retries=2):
                log("E2 fallo: parada"); return 4
            mark(f"e2_c{cycle}")
        d = decide()
        st["history"].append({"cycle": cycle, **d}); jsave(STATE / "pipeline.json", st)
        log(f"DECISION ciclo {cycle}: ganador {d['winner']} all16={d['all16']} (V1 {d['v1_all16']}, ratio {d['ratio_vs_v1']}; PLE exacto {d['exact_ple_all16']}) -> gate_improve={d['gate_improve']}")
        if d["gate_improve"] and d["ratio_to_teacher_base8"] <= GATES["teacher_ratio_base8_max"] * 1.5:
            break
        if cycle == MAX_CYCLES:
            log("ciclos agotados sin superar el gate de mejora: se continua con el mejor ganador y se informa")
            break
        ctx = {"cycle": cycle, "decision": d, "e1": jload(ART / "e1_v2.json"), "e2": jload(ART / "e2_v2.json"), "gates": GATES,
               "note": "V1 = seleccion v1 (masa softmax) evaluada en el mismo arnes; |exact = PLE exacto del teacher (cota superior de arreglar el PLE)"}
        props = ag.analyst(ctx)
        if not props:
            log("el analista no propuso candidatos validos o no hay presupuesto: se continua con el ganador actual"); break
        st.setdefault("custom", [])
        for pr in props:
            try:
                build_custom_keep(pr["name"], pr["expr"])
                st["custom"].append(pr); log(f"candidato propuesto {pr['name']}: {pr['expr']}")
            except Exception as ex:
                log(f"candidato {pr['name']} rechazado: {ex}")
        jsave(STATE / "pipeline.json", st)
        for k in (f"e1_c{cycle + 1}", f"e2_c{cycle + 1}"):
            st["done"] = [x for x in st["done"] if x != k]

    d = decide()
    keep_p = ROOT / "stats_v2" / f"keep_{d['winner']}.json"
    out_dir = ROOT / "out" / "Qwen4-9B-v2-BF16"
    if not done("write"):
        gate = lambda: (len(list(out_dir.glob("model-0000*-of-00005.safetensors"))) == 5 and (out_dir / "model.safetensors.index.json").is_file(), "5 shards + index")  # noqa: E731
        if not step_with_retries(ag, "write", [PY, S("write_v2.py"), "--keep", str(keep_p), "--force"], gate, auto_retries=2, skip_if_ok=True):
            return 5
        mark("write")
    if not done("verify"):
        def gate_v():
            r = jload(ART / "eval_v2_bf16.json")
            if not r:
                return False, "sin eval_v2_bf16.json"
            e2 = jload(ART / "e2_v2.json")["candidates"][d["winner"] + "|compact"]["ppl"]["base8"]
            got = r["ppl"]["global_ppl"]
            return abs(got - e2) / e2 <= GATES["consistency_tol"], f"PPL base8 v2 escrito={got} vs E2={e2}"
        if not step_with_retries(ag, "verify", [PY, S("eval_9b_local.py"), "--model-dir", str(out_dir), "--skip-gen", "--out", str(ART / "eval_v2_bf16.json")], gate_v, auto_retries=1):
            return 6
        mark("verify")
    if not done("quantize"):
        if free_gib() < 21:
            # v2 BF16 is written and verified, the winner is final: free the v2 temporary set (explicitly authorised).
            for d in (TMP / "e2", TMP / "phase_a", ROOT / "mirror35"):
                if d.exists() and free_gib() < 21:
                    log(f"liberando {d.name} para cuantizar (D: libre {free_gib():.1f} GiB). Un nuevo ciclo exigiria re-descargar el espejo (~3,3 h de red)")
                    shutil.rmtree(d, ignore_errors=True)
            if free_gib() < 21:
                log(f"DISK_MARGIN_PAUSE: D: libre {free_gib():.1f} GiB tras liberar temporales v2; parada sin borrar nada mas")
                return 7
        gate = lambda: (bool(jload(ART / "quantize_v2.json", {}).get("ok")), "quantize_v2.json")  # noqa: E731
        if not step_with_retries(ag, "quantize", [PY, S("quantize_v2.py")], gate, auto_retries=2, skip_if_ok=True):
            return 7
        mark("quantize")
    if not done("battery"):
        gate = lambda: (bool(jload(ART / "battery_v2_q4km.json")), "battery")  # noqa: E731
        q4 = ROOT / "out" / "gguf" / "Qwen4-9B-v2-Q4_K_M.gguf"
        if not step_with_retries(ag, "battery", [PY, S("battery_v2.py"), "--model", str(q4), "--tag", "v2_q4km"], gate, auto_retries=2, skip_if_ok=True):
            return 8
        mark("battery")

    # ------------------ final objective verdict (code, not LLM)
    b = jload(ART / "battery_v2_q4km.json")
    pv = jload(ART / "battery_preview_iq1s.json", {"correct": 0})
    dec = jload(ART / "decision_v2.json")
    need = min(GATES["battery_correct_min"], max(pv.get("correct", 0), 1))
    verdict = {"bf16_ratio_to_teacher_base8": dec["ratio_to_teacher_base8"], "gate_teacher_ratio": dec["ratio_to_teacher_base8"] <= GATES["teacher_ratio_base8_max"],
               "battery_correct": b["correct"], "battery_loops": b["loops"], "battery_needed": need,
               "gate_battery": b["correct"] >= need and b["loops"] <= GATES["battery_loops_max"],
               "improve_vs_v1": dec["ratio_vs_v1"], "spend_eur": ag.spent}
    verdict["COHERENT"] = bool(verdict["gate_teacher_ratio"] and verdict["gate_battery"])
    jsave(ART / "final_verdict_v2.json", verdict)
    log("VEREDICTO FINAL " + json.dumps(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
