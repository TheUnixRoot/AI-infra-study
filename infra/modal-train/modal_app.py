"""App de Modal para los pasos de pago de B3.5 (entrenamiento, evaluación generativa y sondas de motor).

    python infra/modal-train/preflight_modal.py --job m0_smoke          # gratis, obligatorio
    modal run infra/modal-train/modal_app.py --job m0_smoke              # solo con OK explícito del usuario

Cada job (jobs/<nombre>.json) se ejecuta en un contenedor con la GPU del job, `timeout` = max_minutes y el Volume `qwen4-ladder`
montado en /vol. Las GPU de Modal son interrumpibles: el comando del job escribe checkpoints en /vol/jobs/<nombre>/ y se relanza con
reanudación (`retries`). Un hilo hace `commit` del Volume cada 5 min y al terminar, para no perder estado.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

APP_NAME = "qwen4-ladder"
VOLUME_NAME = "qwen4-ladder"
MNT = "/vol"
# Imagen ya usada en Scaleway para el healing de b3_4 (torch 2.14.1+cu126, triton 3.8.0). `python` es el de Conda (lección 5).
TRAIN_IMAGE = "pytorch/pytorch@sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56"
HERE = Path(__file__).resolve().parent
# En el contenedor este fichero vive en /root/modal_app.py: no hay repo detrás (incidente M0, 2026-12-16). Las rutas locales
# solo se usan para construir la imagen en el cliente; dentro, el código está en /bundle.
REPO = HERE.parents[1] if len(HERE.parents) > 1 and (HERE.parents[1] / "b3_5_qwen4_ladder").is_dir() else Path("/bundle")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    # Python 3.12 del sistema (PEP 668): mismos exports que los run_*.sh de Scaleway (lección prt0, 2026-12-13)
    .env({"PIP_BREAK_SYSTEM_PACKAGES": "1", "PIP_ROOT_USER_ACTION": "ignore", "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
    .add_local_file(str(HERE / "constraints.txt"), "/constraints.txt", copy=True)
    .pip_install_from_requirements(str(REPO / "b3_4_qwen4_9b_surgery" / "train" / "requirements.txt"),
                                   extra_options="-c /constraints.txt")
    .env({"USE_HUB_KERNELS": "NO", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "HF_HOME": f"{MNT}/hf",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(REPO / "b3_4_qwen4_9b_surgery" / "train"), "/bundle/b3_4_qwen4_9b_surgery/train")
    .add_local_dir(str(REPO / "b3_5_qwen4_ladder" / "ladder"), "/bundle/b3_5_qwen4_ladder/ladder")
    .add_local_dir(str(REPO / "b3_5_qwen4_ladder" / "train"), "/bundle/b3_5_qwen4_ladder/train", ignore=["__pycache__"])
    .add_local_dir(str(HERE), "/bundle/infra/modal-train", ignore=["preflight_ok.json", "ledger.jsonl", "__pycache__"])
)

# Motores de servido (S0-probe, B2.2, carril generativo): imágenes oficiales con soporte Qwen4, fijadas por digest (x86_64).
VLLM_IMAGE = "vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"   # tag qwen4-x86_64-cu132
SGLANG_IMAGE = "lmsysorg/sglang@sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f"  # tag qwen4-amd64
# llama.cpp oficial con CUDA (llama-perplexity en /app), por digest: control previo y frontera FQ del 4B (b4_ctl_4b).
LLAMACPP_IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:67f2d234d7efed074cd924128366795463cd83febb77fee9722108e9bc04b978"   # tag full-cuda, 2026-12-21
_ENGINE_ENV = {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "HF_HOME": f"{MNT}/hf", "PIP_BREAK_SYSTEM_PACKAGES": "1"}


# `modal run` construye las imágenes de TODAS las funciones del app. Las de los motores pesan decenas de GB, así que solo se
# define el runner del motor pedido con LADDER_ENGINE (variable que también va dentro de su imagen para que el contenedor
# vea la misma función). Incidente S0: la imagen de SGLang se construía al lanzar vLLM y Modal la cortó.
ENGINE = os.environ.get("LADDER_ENGINE", "")


def _engine_image(ref: str, engine: str) -> modal.Image:
    # Modal detecta la versión con `python`; estas imágenes solo traen `python3` (ConflictError en el primer S0, 2026-12-16)
    return (modal.Image.from_registry(ref).entrypoint([])
            .dockerfile_commands(["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version"])
            .env({**_ENGINE_ENV, "LADDER_ENGINE": engine})
            .add_local_dir(str(HERE), "/bundle/infra/modal-train", ignore=["preflight_ok.json", "ledger.jsonl", "__pycache__"]))



COMMON = dict(image=image, volumes={MNT: vol}, timeout=24 * 3600, retries=modal.Retries(max_retries=2, initial_delay=10.0),
              max_containers=1)


def _committer(stop: threading.Event, every_s: int = 300) -> None:
    while not stop.wait(every_s):
        try:
            vol.commit()
            print(f"[modal] volume commit {time.strftime('%H:%M:%S')}", flush=True)
        except Exception as e:                      # un commit fallido no debe matar el entrenamiento
            print(f"[modal] commit fallido: {e}", flush=True)


def _run_job(job: dict) -> dict:
    jobdir = Path(MNT) / "jobs" / job["name"]
    jobdir.mkdir(parents=True, exist_ok=True)
    vol.reload()
    env = dict(os.environ, JOB_DIR=str(jobdir), VOL=MNT, MAX_MINUTES=str(job["max_minutes"]))
    stop = threading.Event()
    t = threading.Thread(target=_committer, args=(stop,), daemon=True)
    t.start()
    t0 = time.time()
    with open(jobdir / "worker.log", "a", encoding="utf-8") as log:   # stdout+stderr siempre a disco (lección 5)
        log.write(f"\n=== intento {time.strftime('%Y-%m-%dT%H:%M:%S')} ===\n")
        log.flush()
        proc = subprocess.run(job["cmd"], cwd="/bundle", env=env, stdout=log, stderr=subprocess.STDOUT,
                              timeout=job["max_minutes"] * 60)
    stop.set()
    vol.commit()
    res = {"job": job["name"], "rc": proc.returncode, "minutes": round((time.time() - t0) / 60, 2)}
    if proc.returncode != 0:
        raise RuntimeError(f"job {job['name']} rc={proc.returncode}: ver /vol/jobs/{job['name']}/worker.log")
    return res


@app.function(gpu="L4", **COMMON)
def run_l4(job: dict) -> dict:
    return _run_job(job)


@app.function(gpu="L40S", **COMMON)
def run_l40s(job: dict) -> dict:
    return _run_job(job)


@app.function(gpu="H100", **COMMON)
def run_h100(job: dict) -> dict:
    return _run_job(job)


@app.function(gpu="H200", memory=98304, **COMMON)      # 0+: 35B BF16 en GPU + PLE exacta (41 GB) congelada en RAM del host
def run_h200(job: dict) -> dict:
    return _run_job(job)


ENGINE_COMMON = dict(volumes={MNT: vol}, timeout=3 * 3600, memory=49152, retries=0,  # sondas sin estado: un fallo no se repite a ciegas
                     max_containers=1)


@app.function(cpu=2.0, memory=4096, image=image, volumes={MNT: vol}, timeout=20 * 60, retries=0, max_containers=1)
def run_cpu(job: dict) -> dict:                     # sin GPU: verificaciones y conversiones sobre el Volume
    return _run_job(job)


@app.function(cpu=4.0, memory=16384, image=image, volumes={MNT: vol}, timeout=90 * 60, retries=0, max_containers=1)
def run_cpu_big(job: dict) -> dict:                 # CPU 16 GiB: materializacion BF16 del 20B desde HF sobre /vol
    return _run_job(job)


RUNNERS = {"L4": run_l4, "L40S": run_l40s, "H100": run_h100, "H200": run_h200, "CPU": run_cpu, "CPU-16G": run_cpu_big}

if ENGINE == "vllm":
    @app.function(gpu="L40S", image=_engine_image(VLLM_IMAGE, "vllm"), **ENGINE_COMMON)
    def run_l40s_vllm(job: dict) -> dict:
        return _run_job(job)

    @app.function(gpu="H200", image=_engine_image(VLLM_IMAGE, "vllm"), volumes={MNT: vol}, timeout=3 * 3600,
                  memory=98304, retries=0, max_containers=1)
    def run_h200_vllm(job: dict) -> dict:
        return _run_job(job)

    RUNNERS["L40S:vllm"] = run_l40s_vllm
    RUNNERS["H200:vllm"] = run_h200_vllm
elif ENGINE == "llamacpp":
    @app.function(gpu="L4", image=_engine_image(LLAMACPP_IMAGE, "llamacpp"), volumes={MNT: vol}, timeout=2 * 3600, memory=32768,
                  retries=0, max_containers=1)         # medición sin estado: un fallo no se repite a ciegas
    def run_l4_llamacpp(job: dict) -> dict:
        return _run_job(job)

    RUNNERS["L4:llamacpp"] = run_l4_llamacpp

    # Variante grande (exp-prelude S1/S2): el contenedor normal ve nproc=1 y convertir/cuantizar un 9B no acaba en un tiempo razonable.
    # Coste extra reservado = 8 cores x 0,0472 $/core-h + 48 GiB x 0,0080 $/GiB-h ~= 0,76 $/h (catalogo de Modal, NO verificado hoy;
    # los jobs declaran extra_rate_usd_h = 0,8 y se calibra con el panel tras S1a).
    @app.function(gpu="L4", image=_engine_image(LLAMACPP_IMAGE, "llamacpp"), volumes={MNT: vol}, timeout=3 * 3600, cpu=8.0,
                  memory=49152, retries=0, max_containers=1)
    def run_l4_llamacpp_big(job: dict) -> dict:
        return _run_job(job)

    RUNNERS["L4:llamacpp:big"] = run_l4_llamacpp_big
elif ENGINE == "sglang":
    @app.function(gpu="L40S", image=_engine_image(SGLANG_IMAGE, "sglang"), **ENGINE_COMMON)
    def run_l40s_sglang(job: dict) -> dict:
        return _run_job(job)

    RUNNERS["L40S:sglang"] = run_l40s_sglang


@app.local_entrypoint()
def main(job: str):
    sys.path.insert(0, str(HERE))
    import datetime as dt

    import modal_budget as B

    spec = B.load_job(job)
    errs = B.validate_job(spec) + B.preflight_matches(spec) + B.credit_check(spec, B.month_key())
    if errs:
        raise SystemExit("NO SE LANZA:\n  - " + "\n  - ".join(errs))
    B.ledger_append({"month": B.month_key(), "job": spec["name"], "gpu": spec["gpu"],
                     "worst_case_usd": B.worst_case_usd(spec),
                     "launched": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                     "note": "Anotar actual_usd con el gasto real del panel de Modal al terminar."})
    if spec.get("engine") and spec["engine"] != ENGINE:
        raise SystemExit(f"NO SE LANZA: el job usa {spec['engine']}; lanza con LADDER_ENGINE={spec['engine']} modal run ...")
    key = spec["gpu"] + (f":{spec['engine']}" if spec.get("engine") else "") + (f":{spec['variant']}" if spec.get("variant") else "")
    if key not in RUNNERS:
        raise SystemExit(f"NO SE LANZA: no hay runner para {key}")
    print(RUNNERS[key].remote(spec))
