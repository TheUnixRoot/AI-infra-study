#!/usr/bin/env python3
"""Runner generico de workers API (Anthropic) con auditor interno, reutilizando `sonnet_room_runner.py`.

No modifica el runner original: lo importa y reconfigura sus globales (alcance de escritura, directorio de cache,
prompts, hitos) por worker. Tope de gasto duro por worker en `<dir>/.worker_room/spend.json`.

    python research_chatroom/worker_room.py --worker w1 --milestones A1 --max-eur 20 [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "b3_4_qwen4_9b_surgery" / "scripts"))

import sonnet_room_runner as R  # noqa: E402  (solo se lee; no se modifica en disco)
from research_chatroom.orchestrator import BudgetLedger, DEFAULT_MODEL, build_anthropic_client  # noqa: E402
from research_chatroom.worker_specs import WORKERS  # noqa: E402

# Comandos que ningun worker puede lanzar (el orquestador ejecuta todo lo pesado).
DENY_CMD = re.compile(
    r"\bdocker\b|\bscw\b|\bterraform\b|\bnvidia-smi\b|git\s+(push|commit|add|reset|checkout|clean|stash)|"
    r"\bgh\s+|Remove-Item\s+.*(b3_4_qwen4|b3_3_qwen35|b3_5_bonsai|infra)|"
    r"\brm\s+-rf\b|\bdel\s+/|[A-Za-z]:\\\\?(Users|Windows|Temp)\b|\bC:[\\/]",
    re.IGNORECASE,
)
PROTECTED_WRITE = ("b3_4_qwen4_9b_surgery/", "b3_3_qwen35_4b_mix/", "b3_5_bonsai_lora_agents/", "infra/", "docs/", ".github/")


def configure(name: str) -> dict:
    spec = WORKERS[name]
    workdir = spec["dir"]
    test_file = spec["test_file"]
    R.SURGERY_DIR = REPO_ROOT / workdir          # _tool_env() y disco usan este directorio (.tmp, hf_cache)
    R.ALLOWED_WRITE_PREFIXES = (f"{workdir}/", test_file)
    R.ENGINEER_SYSTEM_PROMPT = spec["system"].replace("{workdir}", workdir).replace("{test_file}", test_file)
    R.AUDITOR_SYSTEM_PROMPT = spec["auditor_system"]
    R.MILESTONE_SPECS = spec["milestones"]
    for t in R.TOOLS_ENGINEER:
        if t["name"] == "write_file":
            t["description"] = f"Create or overwrite a file under {workdir}/ or {test_file} (UTF-8, LF)."
        if t["name"] == "run_command":
            t["description"] = f"Run a PowerShell/Python command in repo root; caches in {workdir}/.tmp. No docker/GPU/git-write/scw."

    def _check_write_allowed(rel: str) -> Path:
        norm = R._normalize_rel(rel)
        p = R._safe_repo_path(norm)
        if norm.startswith(f"{workdir}/.worker_room"):
            raise PermissionError("Cannot modify protected worker state directory")
        if any(norm.startswith(x) for x in PROTECTED_WRITE) or norm == "docs/pdf/sections/ext/c3_e4_ext.typ":
            raise PermissionError(f"Forbidden path: {norm}")
        if not any(norm == pref or norm.startswith(pref) for pref in R.ALLOWED_WRITE_PREFIXES):
            raise PermissionError(f"Write outside allowed scope: {norm}")
        return p

    R._check_write_allowed = _check_write_allowed

    orig_exec = R.execute_tool

    def execute_tool(tool: str, inp: dict, ledger, allow_writes: bool) -> str:
        if tool == "run_command":
            cmd = str(inp.get("command", ""))
            if DENY_CMD.search(cmd):
                return "ERROR: command denied by policy (docker/GPU/scw/terraform/git-write/gh/C: path/destructive). Ask the orchestrator."
        return orig_exec(tool, inp, ledger, allow_writes)

    R.execute_tool = execute_tool
    return spec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=sorted(WORKERS))
    ap.add_argument("--milestones", nargs="+", required=True)
    ap.add_argument("--max-eur", type=float, required=True, help="tope duro acumulado en EUR para este worker")
    ap.add_argument("--usd-per-eur", type=float, default=1.05)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--engineer-effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--auditor-effort", choices=["low", "medium", "high"], default="high")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    spec = configure(a.worker)
    for m in a.milestones:
        if m not in spec["milestones"]:
            sys.exit(f"milestone desconocido para {a.worker}: {m} (hay {sorted(spec['milestones'])})")
    state_dir = REPO_ROOT / spec["dir"] / ".worker_room"
    state_dir.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / spec["dir"] / ".tmp").mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(spend_path=state_dir / "spend.json", max_eur=a.max_eur, usd_per_eur=a.usd_per_eur,
                          soft_stop_ratio=0.90, hard_kill_ratio=0.97)
    client = build_anthropic_client()
    if a.dry_run:
        print(json.dumps({"worker": a.worker, "dir": spec["dir"], "model": a.model, "max_eur": ledger.max_eur,
                          "hard_kill_eur": round(ledger.max_eur * 0.97, 2), "spent_eur": round(ledger.total_eur, 4),
                          "d_free_gib": round(shutil.disk_usage(REPO_ROOT).free / 2**30, 1),
                          "milestones": a.milestones, "write_scope": list(R.ALLOWED_WRITE_PREFIXES),
                          "client_ready": client is not None}, indent=1))
        return 0
    rc = 0
    for mid in a.milestones:
        ck = state_dir / f"milestone_{mid}.json"
        if ck.is_file() and json.loads(ck.read_text(encoding="utf-8")).get("status") == "APPROVED":
            print(f"[{mid}] ya APPROVED, se omite", flush=True)
            continue
        print(f"=== {a.worker} {mid}: {spec['milestones'][mid]['title']} ===", flush=True)
        res = R.run_milestone(mid, client=client, model=a.model, ledger=ledger, state_dir=state_dir,
                              engineer_effort=a.engineer_effort, auditor_effort=a.auditor_effort, max_retries=a.max_retries)
        print(f"=== {a.worker} {mid} -> {res['status']} (gasto {ledger.total_eur:.4f}/{ledger.max_eur:.2f} EUR) ===", flush=True)
        if res["status"] != "APPROVED":
            rc = 1
            break
    return rc


if __name__ == "__main__":
    sys.exit(main())
