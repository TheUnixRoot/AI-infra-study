#!/usr/bin/env python3
"""De los resultados de la Tanda 1 del Qwen3.5-4B a la carpeta de HF LISTA (sin publicar). 0 EUR, todo local, todo en D:.

    python b3_1_hadamard_bonsai/finalize_qwen4b.py status
    python b3_1_hadamard_bonsai/finalize_qwen4b.py export   --results infra/scaleway-train/results/klqat4b/klqat    # pack -> F16 rotado (RAM acotada, cero fugas)
    python b3_1_hadamard_bonsai/finalize_qwen4b.py quantize                                                          # llama-quantize PQ2_0 (Docker); borra el F16 rotado
    python b3_1_hadamard_bonsai/finalize_qwen4b.py eval                                                              # PPL/KLD/SameTop (32 chunks vs Q8_0 ref) + tg128 + 10 prompts (Docker, GTX 1050)
    python b3_1_hadamard_bonsai/finalize_qwen4b.py stage    --results ...                                            # hf_stage/ + model card (tools/hf_deliverables.py)

Misma filosofia que `b3_2_gemma4_edge/finalize_gemma4.py`: comprueba el espacio ANTES de cada etapa, nunca borra nada por su cuenta salvo sus propios intermedios, reanudable. Sin red ni GPU de pago.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WORK = HERE / ".tmp" / "final4b"
STAGE_IN = HERE / "models" / "qwen35_4b_n3a1_stage"
TEMPLATE = STAGE_IN / "S_rot.gguf"
F16ROT = WORK / "Qwen3.5-4B-KLQAT-F16-rot.gguf"
PQ2 = HERE / "models" / "Qwen3.5-4B-N3A1-KLQAT-PQ2_0.gguf"
PACK = WORK / "Qwen3.5-4B-N3A1-KLQAT-pack.safetensors"
TAG = "klqat4b_c32"
EVAL_JSON = HERE / ".tmp" / "eval" / TAG / "measurements.json"
ART = REPO / "artifacts" / "b3_1_qwen35_4b_n3a1"
GiB = 2 ** 30
IMAGE = "ai-infra-study:llama-cuda12.6"


def free_gib() -> float:
    return shutil.disk_usage(HERE).free / GiB


def need(gib: float, what: str) -> None:
    f = free_gib()
    if f < gib:
        raise SystemExit(f"ESPACIO INSUFICIENTE para {what}: hacen falta ~{gib:.1f} GiB libres en D: y hay {f:.1f}. No se borra nada solo: libera espacio (o dime que regenerables borrar).")
    print(f"[disco] {f:.1f} GiB libres, {what} necesita ~{gib:.1f} GiB", flush=True)


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    print("[run]", " ".join(str(c) for c in cmd)[:260], flush=True)
    r = subprocess.run([str(c) for c in cmd], **kw)
    if r.returncode != 0:
        raise SystemExit(f"fallo (rc={r.returncode}): {' '.join(str(c) for c in cmd)[:200]}")
    return r


def rel(p: Path) -> str:
    return p.resolve().relative_to(REPO).as_posix()


def cmd_status(a) -> int:
    print(json.dumps({"free_gib": round(free_gib(), 1), "template": TEMPLATE.exists(), "pack": PACK.exists(), "f16_rot": F16ROT.exists(), "pq2": PQ2.exists(), "eval": EVAL_JSON.exists()}, indent=1))
    return 0


def pick_pack(res: Path) -> Path:
    fin = json.loads((res / "final.json").read_text(encoding="utf-8"))
    if fin.get("rule") == "divergence" or fin.get("exit_code") not in (0, 4):
        raise SystemExit(f"final.json no marca una corrida exportable: {fin.get('rule')} exit_code={fin.get('exit_code')}")
    which = fin.get("export") or "last"
    if which == "none":
        raise SystemExit("final.json: export = none (no hay pack exportado)")
    # el trainer guarda pack_best solo si el mejor KL coincide con una evaluacion COMPLETA; si no, cae a pack_last (los pesos finales): se usa el que EXISTE, y se dice cual
    cands = [res / f"pack_{which}.safetensors", res / "pack_best.safetensors", res / "pack_last.safetensors"]
    p = next((c for c in cands if c.exists()), None)
    if p is None:
        raise SystemExit(f"no hay ningun pack_*.safetensors en {res} (run.ps1 -Fetch baja el pack exportado)")
    if p.name != f"pack_{which}.safetensors":
        print(f"[aviso] final.json dice export={which!r} pero ese pack no existe; se usa {p.name} (pesos del paso {fin.get('step')} si es pack_last)", flush=True)
    return p


def cmd_export(a) -> int:
    src = pick_pack(Path(a.results))
    WORK.mkdir(parents=True, exist_ok=True)
    if not PACK.exists():
        shutil.copy2(src, PACK) if a.copy else os.link(src, PACK)
    if F16ROT.exists():
        print("[ok] ya existe", F16ROT)
        return 0
    need(a.need_gib, "exportar el F16 rotado del 4B")
    rep = WORK / "export_report.json"
    run([sys.executable, REPO / "tools" / "qwen_export_lowmem.py", "--pack", PACK, "--template-gguf", TEMPLATE, "--out", F16ROT, "--report", rep])
    ART.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rep, ART / "export_report_klqat4b.json")
    print("[ok] F16 rotado:", F16ROT, f"{F16ROT.stat().st_size / GiB:.2f} GiB")
    return 0


def cmd_quantize(a) -> int:
    if PQ2.exists():
        print("[ok] ya existe", PQ2)
        return 0
    if not F16ROT.exists():
        raise SystemExit("falta el F16 rotado: ejecuta `export`")
    need(1.6, "cuantizar a PQ2_0")
    binp = "/work/b3_1_hadamard_bonsai/.build/bin-prism"
    run(["docker", "run", "--rm", "--gpus", "all", "-e", f"LD_LIBRARY_PATH={binp}", "-v", f"{REPO}:/work", IMAGE, f"{binp}/llama-quantize", "--output-tensor-type", "pq2_0",
         "--token-embedding-type", "pq2_0", "--tensor-type", "ssm_alpha=f32", "--tensor-type", "ssm_beta=f32", f"/work/{rel(F16ROT)}", f"/work/{rel(PQ2)}", "PQ2_0"])
    print("[ok] PQ2_0:", PQ2, f"{PQ2.stat().st_size / 2 ** 20:.1f} MiB")
    if not a.keep_f16:
        F16ROT.unlink()
        print("[ok] borrado el F16 rotado intermedio (se regenera con `export`)")
    return 0


def cmd_eval(a) -> int:
    if not PQ2.exists():
        raise SystemExit("falta el PQ2_0: ejecuta `quantize`")
    if EVAL_JSON.exists():
        print("[ok] ya existe", EVAL_JSON)
        return 0
    run(["docker", "run", "--rm", "--gpus", "all", "-v", f"{REPO}:/work", IMAGE, "python3", "-u", "/work/b3_1_hadamard_bonsai/eval_pq2_model.py", "run", "--gguf", rel(PQ2),
         "--tag", TAG, "--chunks", "32", "--model-size", "4b_q8ref"])
    print("[ok]", EVAL_JSON)
    return 0


def cmd_stage(a) -> int:
    for p in (PQ2, PACK, EVAL_JSON):
        if not p.exists():
            raise SystemExit(f"falta {p}")
    run([sys.executable, REPO / "tools" / "hf_deliverables.py", "build", "--model", "qwen4b", "--gguf", PQ2, "--pack", PACK, "--results", a.results, "--eval", EVAL_JSON])
    run([sys.executable, REPO / "tools" / "hf_deliverables.py", "check", "--model", "qwen4b", "--stage", REPO / "hf_stage" / "Qwen3.5-4B-KLQAT-PQ2_0"])
    print("[ok] carpeta lista en hf_stage/Qwen3.5-4B-KLQAT-PQ2_0 (SIN publicar)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    e = sub.add_parser("export")
    e.add_argument("--results", type=Path, required=True)
    e.add_argument("--need-gib", type=float, default=9.5)
    e.add_argument("--copy", action="store_true")
    q = sub.add_parser("quantize")
    q.add_argument("--keep-f16", action="store_true")
    sub.add_parser("eval")
    s = sub.add_parser("stage")
    s.add_argument("--results", type=Path, required=True)
    a = ap.parse_args()
    return {"status": cmd_status, "export": cmd_export, "quantize": cmd_quantize, "eval": cmd_eval, "stage": cmd_stage}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
