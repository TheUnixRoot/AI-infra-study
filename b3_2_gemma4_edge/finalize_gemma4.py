#!/usr/bin/env python3
"""De los resultados de la Tanda 1 de Gemma 4 E2B a la carpeta de HF LISTA (sin publicar). 0 EUR, todo local, todo en D:.

    python b3_2_gemma4_edge/finalize_gemma4.py status
    python b3_2_gemma4_edge/finalize_gemma4.py export    --results infra/scaleway-train/results/klqatgemma4/klqat          # pack -> F16 rotado (streaming fp16, cero fugas)
    python b3_2_gemma4_edge/finalize_gemma4.py quantize                                                                   # F16 rotado -> PQ2_0 (+Q6_K protegidos), auditado; borra el F16 rotado
    python b3_2_gemma4_edge/finalize_gemma4.py eval                                                                       # PPL/KLD/SameTop vs F16 (32 chunks, ctx 512) en Docker
    python b3_2_gemma4_edge/finalize_gemma4.py smoke                                                                      # velocidad + 10 prompts en Docker (GTX 1050)
    python b3_2_gemma4_edge/finalize_gemma4.py stage     --results ...                                                    # carpeta hf_stage/ + model card (tools/hf_deliverables.py)

Cada etapa comprueba el espacio libre ANTES y se detiene explicando que falta (nunca borra nada por su cuenta salvo sus propios intermedios). Reanudable: las salidas existentes se reutilizan.
Sin red, sin GPU de pago, sin publicar. Los comandos de Docker usan la imagen `ai-infra-study:llama-cuda12.6` y un solo contenedor CUDA a la vez.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MODELS = HERE / "models"
WORK = HERE / ".tmp" / "final"
ART = HERE / "artifacts"
TEACHER = MODELS / "gemma-4-E2B-it-qat.F16.gguf"
F16ROT = WORK / "Gemma-4-E2B-KLQAT-F16-rot.gguf"
PQ2 = MODELS / "gemma-4-E2B-it-KLQAT-PQ2_0.gguf"
PACK = WORK / "gemma-4-E2B-it-KLQAT-pack.safetensors"
EVAL_JSON = ART / "kld_eval_gemma4_e2b_klqat.json"
SMOKE_JSON = ART / "smoke_gemma4_e2b_klqat.json"
SEED = 42                                                # la semilla con la que se roto el warm start (manifest N3A15)
GiB = 2 ** 30
IMAGE = "ai-infra-study:llama-cuda12.6"


def free_gib() -> float:
    return shutil.disk_usage(HERE).free / GiB


def need(gib: float, what: str) -> None:
    f = free_gib()
    if f < gib:
        raise SystemExit(f"ESPACIO INSUFICIENTE para {what}: hacen falta ~{gib:.1f} GiB libres en D: y hay {f:.1f}. No se borra nada solo: libera espacio (o dime que regenerables borrar).")
    print(f"[disco] {f:.1f} GiB libres, {what} necesita ~{gib:.1f} GiB", flush=True)


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("[run]", " ".join(str(c) for c in cmd)[:260], flush=True)
    r = subprocess.run([str(c) for c in cmd], **kw)
    if r.returncode != 0:
        raise SystemExit(f"fallo (rc={r.returncode}): {' '.join(str(c) for c in cmd)[:200]}")
    return r


def cmd_status(a) -> int:
    print(json.dumps({"free_gib": round(free_gib(), 1), "teacher": TEACHER.exists(), "pack": PACK.exists(), "f16_rot": F16ROT.exists(), "pq2": PQ2.exists(),
                      "eval": EVAL_JSON.exists(), "smoke": SMOKE_JSON.exists()}, indent=1))
    return 0


def pick_pack(res: Path) -> Path:
    fin = json.loads((res / "final.json").read_text(encoding="utf-8"))
    if fin.get("rule") in ("divergence",) or not fin.get("exit_code") == 0:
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
    res = Path(a.results)
    src = pick_pack(res)
    WORK.mkdir(parents=True, exist_ok=True)
    if not PACK.exists():
        shutil.copy2(src, PACK) if a.copy else __import__("os").link(src, PACK)
    if F16ROT.exists():
        print("[ok] ya existe", F16ROT)
        return 0
    need(a.need_gib, "exportar el F16 rotado (pack + temporales fp16 + F16 de salida)")
    rep = WORK / "export_report.json"
    run([sys.executable, HERE / "gemma4_export.py", "--pack", PACK, "--original", TEACHER, "--out", F16ROT, "--seed", str(SEED), "--report", rep])
    shutil.copy2(rep, ART / "export_report_gemma4_e2b_klqat.json")
    print("[ok] F16 rotado:", F16ROT, f"{F16ROT.stat().st_size / GiB:.2f} GiB")
    return 0


def cmd_quantize(a) -> int:
    if PQ2.exists():
        print("[ok] ya existe", PQ2)
        return 0
    if not F16ROT.exists():
        raise SystemExit("falta el F16 rotado: ejecuta `export`")
    need(3.5, "cuantizar a PQ2_0")
    run([sys.executable, HERE / "pq2_guard.py", "quantize", "-i", F16ROT, "-o", PQ2])
    audit = subprocess.run([sys.executable, str(HERE / "pq2_guard.py"), "verify", str(PQ2)], capture_output=True, text=True)
    if audit.returncode != 0:
        raise SystemExit("la auditoria de layout PQ2_0 FALLO:\n" + audit.stdout[-800:] + audit.stderr[-800:])
    (ART / "pq2_layout_audit_gemma4_e2b_klqat.json").write_text(audit.stdout, encoding="utf-8")
    print("[ok] PQ2_0:", PQ2, f"{PQ2.stat().st_size / 2 ** 20:.1f} MiB (auditado)")
    if not a.keep_f16:
        F16ROT.unlink()
        print("[ok] borrado el F16 rotado intermedio (se regenera con `export`)")
    return 0


def docker(args: list[str]) -> list[str]:
    return ["docker", "run", "--rm", "--gpus", "all", "-v", f"{REPO}:/work", IMAGE, *args]


def rel(p: Path) -> str:
    return p.resolve().relative_to(REPO).as_posix()


def cmd_eval(a) -> int:
    if not PQ2.exists():
        raise SystemExit("falta el PQ2_0: ejecuta `quantize`")
    if EVAL_JSON.exists():
        print("[ok] ya existe", EVAL_JSON)
        return 0
    need(5.5, "los logits base del F16 (32 chunks x 512, vocab 262.144)")
    run([sys.executable, HERE / "kld_eval.py", "--base", TEACHER, "--cand", f"klqat={PQ2}:99", "--chunks", "32", "--ctx", "512", "--out", EVAL_JSON])
    print("[ok]", EVAL_JSON)
    return 0


def cmd_smoke(a) -> int:
    if not PQ2.exists():
        raise SystemExit("falta el PQ2_0: ejecuta `quantize`")
    if SMOKE_JSON.exists():
        print("[ok] ya existe", SMOKE_JSON)
        return 0
    run(docker(["python3", "-u", "/work/b3_2_gemma4_edge/smoke_gemma4.py", "--gguf", rel(PQ2), "--out", f"/work/{rel(SMOKE_JSON)}"]))
    print("[ok]", SMOKE_JSON)
    return 0


def cmd_stage(a) -> int:
    for p in (PQ2, PACK, EVAL_JSON):
        if not p.exists():
            raise SystemExit(f"falta {p}")
    cmd = [sys.executable, REPO / "tools" / "hf_deliverables.py", "build", "--model", "gemma4", "--gguf", PQ2, "--pack", PACK, "--results", a.results, "--eval", EVAL_JSON, "--cand", "klqat"]
    if SMOKE_JSON.exists():
        cmd += ["--smoke", SMOKE_JSON]
        sm = json.loads(SMOKE_JSON.read_text(encoding="utf-8"))
        if sm.get("bench"):
            b = sm["bench"]
            bench = {"text": f"the model decodes at **{b['tg128_tok_s']:.1f} tokens/s** (`llama-bench` `tg128`, `-ngl 99`) with prompt processing at {b['pp512_tok_s']:.0f} tokens/s (`pp512`); peak VRAM {b['peak_vram_mib']:.0f} MiB."}
            bp = WORK / "bench.json"
            bp.write_text(json.dumps(bench), encoding="utf-8")
            cmd += ["--bench", bp]
    run(cmd)
    run([sys.executable, REPO / "tools" / "hf_deliverables.py", "check", "--model", "gemma4", "--stage", REPO / "hf_stage" / "Gemma-4-E2B-KLQAT-PQ2_0"])
    print("[ok] carpeta lista en hf_stage/Gemma-4-E2B-KLQAT-PQ2_0 (SIN publicar)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    e = sub.add_parser("export")
    e.add_argument("--results", type=Path, required=True)
    e.add_argument("--need-gib", type=float, default=14.5)
    e.add_argument("--copy", action="store_true", help="copia el pack en vez de enlazarlo")
    q = sub.add_parser("quantize")
    q.add_argument("--keep-f16", action="store_true")
    sub.add_parser("eval")
    sub.add_parser("smoke")
    s = sub.add_parser("stage")
    s.add_argument("--results", type=Path, required=True)
    a = ap.parse_args()
    return {"status": cmd_status, "export": cmd_export, "quantize": cmd_quantize, "eval": cmd_eval, "smoke": cmd_smoke, "stage": cmd_stage}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
