#!/usr/bin/env python3
"""Fase 0 nocturna (local, 0 €): datos → paso único por la tabla PLE → pasada A (estadísticas C5) → E1/C5 por K×α → 1a (G-PLE)
→ 1b (G-K). Cada etapa deja .tmp/night/<etapa>.done y el orquestador reanuda desde la primera sin marca. Si una etapa falla, escribe
.tmp/night/STOPPED con el motivo y sale (no reintenta a ciegas). Nada de pago.

  python scripts/run_night.py            # lanzado como proceso independiente (Start-Process), log en .tmp/night/night.log
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
B34 = HERE.parent / "b3_4_qwen4_9b_surgery"
PY = sys.executable
TOK = r"D:\apps\ai-infra-study\b3_4_qwen4_9b_surgery\models\qwen4_35b_meta"
GW = HERE.parents[1] / "topology-moe-gateway"
DATA = HERE / "data" / "ladder"
ART = HERE / "artifacts"
NIGHT = HERE / ".tmp" / "night"
TMP34 = B34 / ".tmp"
STATS = TMP34 / "stats_ladder"
KEEPS = HERE / "data" / "keeps"
G = json.loads((HERE / "gates.json").read_text(encoding="utf-8"))["gates"]
BASES, TAUS = G["G-PLE"]["params"]["bases"], G["G-PLE"]["params"]["taus"]
KS, ALPHAS = [128, 144, 96, 80], [0.15, 0.25]
DOMS = "CIENCIA,CODIFICACION,DEPORTE,ESCRITURA,FINANZAS,LEGAL,LONGEVIDAD,NUTRICION,clean_syntax_backbone"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(NIGHT / "night.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(stage: str, cmd: list[str], cwd: Path = HERE) -> None:
    done = NIGHT / f"{stage}.done"
    if done.is_file():
        log(f"[{stage}] ya hecho")
        return
    log(f"[{stage}] inicio: {' '.join(str(c) for c in cmd)}")
    t0 = time.time()
    with open(NIGHT / f"{stage}.log", "a", encoding="utf-8") as fh:
        rc = subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        (NIGHT / "STOPPED").write_text(f"{stage} rc={rc}; ver {stage}.log\n", encoding="utf-8")
        log(f"[{stage}] FALLO rc={rc} tras {time.time() - t0:.0f}s: parada")
        sys.exit(rc)
    done.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"), encoding="utf-8")
    log(f"[{stage}] OK en {(time.time() - t0) / 60:.1f} min")


def minimap_any() -> Path:
    """Todas las configuraciones del barrido comparten calib/eval: sus minimapas tienen las mismas filas exactas del teacher."""
    return TMP34 / f"ple_calib_minimap_v2_l_b{BASES[0]}_t{TAUS[0]}.pt"


def main() -> int:
    NIGHT.mkdir(parents=True, exist_ok=True)
    (NIGHT / "STOPPED").unlink(missing_ok=True)
    s = HERE / "scripts"
    # 1. datos (red; revisiones fijadas)
    run("data", [PY, s / "build_ladder_data.py", "--tokenizer", TOK, "--gateway", GW, "--out", DATA])
    shutil.copy2(DATA / "report.json", ART / "ladder_data_report.json")
    # 2. paso único por la tabla PLE del 35B (red, ~41 GB por rangos) y finalize de las 15 configuraciones
    run("ple_extract", [PY, s / "ple_sweep_extract.py", "--corpus", DATA / "ple_corpus.txt", "--calib-ids", DATA / "calib_ids.npy",
                        "--eval-ids", DATA / "eval_ids.npy"])
    # 3. pasada A del 35B: estadísticas por dominio + backbone sobre router_cal (CPU, activaciones en disco)
    run("pass_a", [PY, B34 / "scripts" / "stream_stats_v2.py", "--resume", "--domains", DOMS, "--calib-ids", DATA / "calib_ids.npy",
                   "--calib-meta", DATA / "calib_meta.json", "--stats-dir", STATS, "--minimap", minimap_any(),
                   "--eval-ids", DATA / "eval_ids.npy", "--eval-meta", DATA / "eval_meta.json", "--art-out", ART / "pass_a",
                   "--threads", "4", "--act-mode", "disk"], cwd=B34)
    # 4. E1/C5 para cada K×α (selección en CPU, segundos) y elección de α por retención top-8 LODO en la CALIBRACIÓN
    KEEPS.mkdir(parents=True, exist_ok=True)
    if not (NIGHT / "e1.done").is_file():
        res = {}
        for k in KS:
            for al in ALPHAS:
                tag = f"k{k}_a{int(al * 100):03d}"
                kd = KEEPS / tag
                kd.mkdir(parents=True, exist_ok=True)
                run(f"e1_{tag}", [PY, B34 / "scripts" / "e1_select_v2.py", "--stats-dir", STATS, "--k", k, "--alpha", al,
                                  "--eval-meta", DATA / "eval_meta.json", "--keep-dir", kd, "--out", ART / f"e1_ladder_{tag}.json"], cwd=B34)
                shutil.copy2(kd / "keep_C5.json", KEEPS / f"keep_C5_{tag}.json")
                res[tag] = json.loads((ART / f"e1_ladder_{tag}.json").read_text(encoding="utf-8"))["criteria"]["C5"]
        best = max(ALPHAS, key=lambda al: res[f"k128_a{int(al * 100):03d}"]["lodo_mean_pct"])
        choice = {"alpha": best, "rule": "α con mayor retención top-8 leave-one-domain-out sobre router_cal (calibración) en K=128; "
                  "decidido antes de medir KL (no toca el hold-out)",
                  "lodo_mean_pct_k128": {str(al): res[f"k128_a{int(al * 100):03d}"]["lodo_mean_pct"] for al in ALPHAS}}
        (ART / "c5_alpha_choice.json").write_text(json.dumps(choice, indent=1, ensure_ascii=False), encoding="utf-8")
        (NIGHT / "e1.done").write_text("ok")
        log(f"[e1] α elegido = {best} ({choice['lodo_mean_pct_k128']})")
    alpha = json.loads((ART / "c5_alpha_choice.json").read_text(encoding="utf-8"))["alpha"]
    # 5. 1a: 15 corrientes (256 expertos, tabla compacta b×τ) → G-PLE
    spec_dir = HERE / "data" / "specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec1a = {"streams": [{"name": f"ple_b{b}_t{t}", "keep": "ALL",
                           "ple": {"bin": str(TMP34 / f"ple_compact_v2_l_b{b}_t{t}_bf16.bin"), "base": b}} for b in BASES for t in TAUS]}
    # En tandas de BATCH corrientes: 16 corrientes fp32 + la capa del 35B en fp32 no caben en 16 GB con otros procesos vivos
    # (OOM al cargar la capa 0, 2026-12-17). La caché top-64 del teacher sale de la primera tanda.
    BATCH = 5
    streams_1a = spec1a["streams"]
    for i in range(0, len(streams_1a), BATCH):
        part = i // BATCH
        sp = spec_dir / f"1a_p{part}.json"
        sp.write_text(json.dumps({"streams": streams_1a[i:i + BATCH]}, indent=1), encoding="utf-8")
        cmd = [PY, s / "ladder_eval.py", "--spec", sp, "--eval-ids", DATA / "eval_ids.npy", "--eval-meta", DATA / "eval_meta.json",
               "--minimap", minimap_any(), "--out", ART / f"ladder_eval_1a_p{part}.json", "--measure-prefix", "kl.1a",
               "--threads", "4"]
        if part == 0:
            cmd += ["--topk-cache", HERE / ".tmp" / "logits_top64_35b.npz"]
        run(f"eval_1a_p{part}", cmd)
    run("gates_1a", [PY, s / "eval_gates.py", "--measurements", ART / "measurements.json", "--out", ART / "gate_verdicts.json"])
    v = json.loads((ART / "gate_verdicts.json").read_text(encoding="utf-8"))["G-PLE"]
    if v.get("status") != "decided":
        (NIGHT / "STOPPED").write_text(f"G-PLE sin decidir: {v}\n", encoding="utf-8")
        log(f"G-PLE sin decidir: {v}")
        return 3
    win = v["winner"]
    b, t = int(win["base"]), int(win["tau"])
    log(f"G-PLE → base {b}, τ {t}")
    # 6. 1b: C5 con el α elegido para K∈{128,144,96,80} (+ el otro α como referencia) con la PLE ganadora → G-K
    a_tag = f"a{int(alpha * 100):03d}"
    other = [al for al in ALPHAS if al != alpha][0]
    o_tag = f"a{int(other * 100):03d}"
    ple = {"bin": str(TMP34 / f"ple_compact_v2_l_b{b}_t{t}_bf16.bin"), "base": b}
    streams = [{"name": f"1b_k{k}", "keep": str(KEEPS / f"keep_C5_k{k}_{a_tag}.json"), "ple": ple} for k in KS]
    streams += [{"name": f"1b_k{k}_{o_tag}", "keep": str(KEEPS / f"keep_C5_k{k}_{o_tag}.json"), "ple": ple} for k in (128, 144)]
    (spec_dir / "1b.json").write_text(json.dumps({"streams": streams}, indent=1), encoding="utf-8")
    run("eval_1b", [PY, s / "ladder_eval.py", "--spec", spec_dir / "1b.json", "--eval-ids", DATA / "eval_ids.npy",
                    "--eval-meta", DATA / "eval_meta.json", "--minimap", minimap_any(), "--out", ART / "ladder_eval_1b.json",
                    "--measure-prefix", "kl", "--threads", "4"])
    run("gates_1b", [PY, s / "eval_gates.py", "--measurements", ART / "measurements.json", "--out", ART / "gate_verdicts.json"])
    log("NOCHE COMPLETA")
    (NIGHT / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
