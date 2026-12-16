#!/usr/bin/env python
"""S0-probe (B3.5, Mes 1): ¿aplica el motor un LoRA a cada clase de módulo de Qwen4, carga la PLE compacta y deja KV suficiente?

Se ejecuta DENTRO de la imagen del motor (vllm/vllm-openai:qwen4 o lmsysorg/sglang:qwen4) en una L40S de Modal:

  1. Descarga el modelo de HF a /vol/hf (revisión fijada) y lee las formas de sus tensores de los headers de safetensors.
  2. Genera adaptadores PEFT de sonda por clase de módulo, en modo zero (B=0) y noise (B grande):
       attn      self_attn.{q,k,v,o}_proj (capas full) + linear_attn.{in_proj_qkv,in_proj_z,out_proj} (capas lineales)
       exps      expertos por separado, mlp.experts.{e}.{gate_proj,up_proj,down_proj} (formato PEFT por experto)
       shared    mlp.shared_expert.{gate,up,down}_proj (control: Linear normal dentro del bloque MoE)
       mlp_gate  mlp.gate (router)
     Regla: aplicado <=> zero == base y noise != base. Ignorado en silencio <=> noise == base. Error <=> el motor lo rechaza.
  3. Arranca el motor con --quantization fp8 (sin LoRA y después con los 8 adaptadores), mide VRAM y KV libre del log,
     y genera con temperatura 0 sobre prompts fijos.
  4. Escribe /vol/jobs/<job>/s0_probe_<engine>.json. No inventa nada: lo que no se pudo medir queda como null con el motivo.

  python s0_probe.py --engine vllm --model Theunixroot/Qwen4-9B-A3B --revision <sha>
  python s0_probe.py --selftest      # genera los adaptadores con formas sintéticas (CPU, sin red ni motor)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

PROMPTS = [
    "Explica en dos frases qué es la fotosíntesis.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "¿Cuál es la capital de Francia y por qué es importante?",
    "List three prime numbers greater than 100.",
]
MAX_TOKENS = 32
RANK = 8
CLASSES = ("attn", "exps", "shared", "mlp_gate")
PORT = 8000
# El backend por defecto de SGLang (FlashAttention CuTe) no compila en L40S/sm_89 con Qwen4: MLIRError en pack_gqa.store_O al
# capturar el CUDA graph de decode (S0 SGLang, 2026-12-16). Triton es el backend portátil.
SGLANG_ATTN = "triton"


# ------------------------------------------------------------------ adaptadores
def read_shapes(model_dir: Path) -> dict[str, list[int]]:
    """Formas de todos los tensores desde los headers de safetensors (sin cargar pesos)."""
    shapes = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                shapes[k] = v["shape"]
    return shapes


def lora_targets(shapes: dict[str, list[int]], cls: str) -> dict[str, tuple[int, int]]:
    """Módulo PEFT (sin prefijo base_model.model.) -> (out_features, in_features)."""
    out = {}
    for k, s in shapes.items():
        if not k.endswith(".weight") and not k.endswith("experts.gate_up_proj") and not k.endswith("experts.down_proj"):
            continue
        if cls == "attn" and re.search(r"\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))\.weight$", k):
            out[k[:-len(".weight")]] = (s[0], s[1])
        elif cls == "shared" and re.search(r"\.mlp\.shared_expert\.(gate|up|down)_proj\.weight$", k):
            out[k[:-len(".weight")]] = (s[0], s[1])
        elif cls == "mlp_gate" and re.search(r"\.mlp\.gate\.weight$", k):
            out[k[:-len(".weight")]] = (s[0], s[1])
        elif cls == "exps" and k.endswith("mlp.experts.gate_up_proj"):     # [E, 2I, H] -> gate/up por experto
            e, two_i, h = s
            base = k[:-len(".gate_up_proj")]
            for i in range(e):
                out[f"{base}.{i}.gate_proj"] = (two_i // 2, h)
                out[f"{base}.{i}.up_proj"] = (two_i // 2, h)
        elif cls == "exps" and k.endswith("mlp.experts.down_proj"):        # [E, H, I]
            e, h, i_ = s
            base = k[:-len(".down_proj")]
            for i in range(e):
                out[f"{base}.{i}.down_proj"] = (h, i_)
    return out


def write_adapter(out_dir: Path, targets: dict[str, tuple[int, int]], mode: str, base_model: str, seed: int = 1,
                  b_sigma: float = 0.5) -> int:
    from safetensors.numpy import save_file
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = {}
    for name, (o, i) in sorted(targets.items()):
        t[f"base_model.model.{name}.lora_A.weight"] = (rng.standard_normal((RANK, i)) * 0.02).astype(np.float16)
        b = rng.standard_normal((o, RANK)) * b_sigma if mode == "noise" else np.zeros((o, RANK))
        t[f"base_model.model.{name}.lora_B.weight"] = b.astype(np.float16)
    save_file(t, str(out_dir / "adapter_model.safetensors"))
    mods = sorted({n.rsplit(".", 1)[-1] for n in targets})
    (out_dir / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model, "r": RANK,
        "lora_alpha": 2 * RANK, "lora_dropout": 0.0, "bias": "none", "target_modules": mods, "fan_in_fan_out": False,
        "inference_mode": True}, indent=1))
    return len(targets)


# ------------------------------------------------------------------ formato oficial
def official_config(ours: dict, official: dict) -> dict:
    """Config de servido: la oficial del 35B (qwen4_moe / Qwen4MoeForConditionalGeneration) con NUESTRO text_config y solo texto.
    Los checkpoints de la cirugía salen como qwen4_moe_text / Qwen4MoeForCausalLM, que vLLM no reconoce (S0, 2026-12-16)."""
    cfg = json.loads(json.dumps(official))
    tc = dict(cfg["text_config"])
    for k, v in ours.items():
        if k not in ("architectures", "model_type", "transformers_version", "auto_map"):
            tc[k] = v
    cfg["text_config"] = tc
    cfg["language_model_only"] = True
    cfg["tie_word_embeddings"] = ours.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
    return cfg


def official_name(k: str) -> str:
    if k == "lm_head.weight" or k.startswith("model.language_model."):
        return k
    if k.startswith("model."):
        return "model.language_model." + k[len("model."):]
    raise ValueError(f"tensor inesperado: {k}")


def export_served(model_dir: Path, out_dir: Path, official_repo: str, official_rev: str) -> Path:
    """Copia el checkpoint al formato oficial en out_dir (idempotente: si existe DONE, lo reutiliza)."""
    import shutil
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file
    done = out_dir / "DONE"
    if done.is_file():
        _official_aux(out_dir, official_repo, official_rev)
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    off = json.loads(Path(hf_hub_download(official_repo, "config.json", revision=official_rev)).read_text(encoding="utf-8"))
    ours = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    (out_dir / "config.json").write_text(json.dumps(official_config(ours, off), indent=2), encoding="utf-8")
    wm = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        t = load_file(str(f))
        t = {official_name(k): v for k, v in t.items()}
        save_file(t, str(out_dir / f.name), metadata={"format": "pt"})
        wm.update({k: f.name for k in t})
        del t
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    idx["weight_map"] = dict(sorted(wm.items()))
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
    for f in model_dir.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy2(f, out_dir / f.name)
        elif f.is_dir():
            shutil.copytree(f, out_dir / f.name, dirs_exist_ok=True)
    _official_aux(out_dir, official_repo, official_rev)
    done.write_text(json.dumps({"source": str(model_dir), "official": f"{official_repo}@{official_rev}"}))
    return out_dir


# Ficheros del procesador que la clase oficial (ConditionalGeneration) carga aunque language_model_only=true (S0, 2026-12-16)
OFFICIAL_AUX = ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json", "processing_qwen4.py",
                "qwen4_detector.py", "configuration.json", "LICENSE")


def _official_aux(out_dir: Path, repo: str, rev: str) -> None:
    import shutil
    from huggingface_hub import hf_hub_download
    for f in OFFICIAL_AUX:
        if not (out_dir / f).is_file():
            shutil.copy2(hf_hub_download(repo, f, revision=rev), out_dir / f)


# ------------------------------------------------------------------ motor
def engine_cmd(engine: str, model_dir: Path, adapters: dict[str, Path], max_len: int) -> list[str]:
    if engine == "vllm":
        cmd = ["vllm", "serve", str(model_dir), "--port", str(PORT), "--quantization", "fp8", "--trust-remote-code",
               "--max-model-len", str(max_len), "--gpu-memory-utilization", "0.90", "--served-model-name", "base"]
        if adapters:
            cmd += ["--enable-lora", "--max-loras", "4", "--max-lora-rank", str(max(RANK, 16)), "--lora-modules"]
            cmd += [f"{n}={p}" for n, p in adapters.items()]
        return cmd
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(model_dir), "--port", str(PORT),
           "--quantization", "fp8", "--trust-remote-code", "--context-length", str(max_len), "--mem-fraction-static", "0.85",
           "--served-model-name", "base", "--attention-backend", SGLANG_ATTN]
    if adapters:
        cmd += ["--enable-lora", "--max-lora-rank", str(max(RANK, 16)), "--lora-paths"]
        cmd += [f"{n}={p}" for n, p in adapters.items()]
    return cmd


def http(path: str, body: dict | None = None, timeout: float = 120) -> tuple[int, dict | str]:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            try:
                return r.status, json.loads(raw)
            except json.JSONDecodeError:
                return r.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:800]
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        return -1, str(e)


def gpu_mem_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


KV_PATTERNS = [
    (r"Available KV cache memory:\s*([\d.]+)\s*GiB", "kv_gib"),
    (r"GPU KV cache size:\s*([\d,]+)\s*tokens", "kv_tokens"),
    (r"max_total_num_tokens=(\d+)", "kv_tokens"),
    (r"KV Cache is allocated\.?.*?#tokens:\s*(\d+).*?K size:\s*([\d.]+)\s*GB.*?V size:\s*([\d.]+)\s*GB", "sglang_kv"),
]


def parse_kv(log: str) -> dict:
    res = {}
    for pat, key in KV_PATTERNS:
        m = re.search(pat, log, re.S)
        if not m:
            continue
        if key == "sglang_kv":
            res["kv_tokens"] = int(m.group(1))
            res["kv_gib"] = round(float(m.group(2)) + float(m.group(3)), 3)
        elif key == "kv_tokens":
            res.setdefault("kv_tokens", int(m.group(1).replace(",", "")))
        else:
            res.setdefault(key, float(m.group(1)))
    return res


class Server:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log_path = log_path
        self.fh = open(log_path, "w", encoding="utf-8")
        self.p = subprocess.Popen(cmd, stdout=self.fh, stderr=subprocess.STDOUT, start_new_session=True)

    def wait_ready(self, timeout_s: int) -> tuple[bool, str]:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.p.poll() is not None:
                return False, f"el motor salió con rc={self.p.returncode}"
            code, _ = http("/v1/models", timeout=5)
            if code == 200:
                return True, f"listo en {time.time() - t0:.0f}s"
            time.sleep(5)
        return False, f"timeout de arranque ({timeout_s}s)"

    def log(self) -> str:
        self.fh.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def stop(self):
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
        self.fh.close()


def generate(model: str) -> list[str] | str:
    outs = []
    for p in PROMPTS:
        code, r = http("/v1/completions", {"model": model, "prompt": p, "max_tokens": MAX_TOKENS, "temperature": 0.0, "seed": 0})
        if code != 200 or not isinstance(r, dict):
            return f"HTTP {code}: {str(r)[:400]}"
        outs.append(r["choices"][0]["text"])
    return outs


def verdict(base, zero, noise) -> str:
    if isinstance(zero, str) or isinstance(noise, str):
        return "error"
    if noise == base:
        return "ignored"
    return "applied" if zero == base else "applied_but_zero_differs"


# ------------------------------------------------------------------ main
def run(a) -> dict:
    from huggingface_hub import snapshot_download
    job_dir = Path(os.environ.get("JOB_DIR", "/tmp/s0"))
    job_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(snapshot_download(a.model, revision=a.revision, allow_patterns=["*.json", "*.safetensors", "*.py",
                                                                                    "*.model", "*.jinja", "*.txt"]))
    served = export_served(model_dir, Path(os.environ.get("VOL", "/tmp")) / "served" / f"{a.model.replace('/', '--')}@{a.revision[:12]}",
                           a.official, a.official_revision)
    shapes = read_shapes(model_dir)          # nombres originales -> los adaptadores usan los del checkpoint servido abajo
    shapes = {official_name(k): v for k, v in shapes.items()}
    model_dir = served
    res = {"engine": a.engine, "engine_flags": {"sglang_attention_backend": SGLANG_ATTN} if a.engine == "sglang" else {}, "model": a.model, "revision": a.revision, "quantization": "fp8", "max_model_len": a.max_len,
           "rank": RANK, "prompts": PROMPTS, "max_tokens": MAX_TOKENS, "classes": {}, "ple": {}, "vram": {}}
    ple = {k: v for k, v in shapes.items() if ".ple." in k}
    res["ple"]["tensors"] = {k: v for k, v in ple.items() if "shard" in k or "vocab_sizes" in k}

    # 1) sin LoRA: arranque (carga de la PLE compacta), VRAM y KV
    srv = Server(engine_cmd(a.engine, model_dir, {}, a.max_len), job_dir / f"{a.engine}_base.log")
    ok, why = srv.wait_ready(a.start_timeout)
    log = srv.log()
    res["ple"]["base_load_ok"], res["ple"]["base_load_msg"] = ok, why
    res["vram"]["base"] = {"used_mib": gpu_mem_mib(), **parse_kv(log)}
    base_out = generate("base") if ok else f"no arrancó: {why}"
    res["base_outputs"] = base_out
    srv.stop()
    if not ok:
        res["log_tail_base"] = log[-3000:]
        return res

    # 2) con los adaptadores de sonda
    adapters = {}
    for cls in CLASSES:
        tg = lora_targets(shapes, cls)
        res["classes"][cls] = {"n_modules": len(tg)}
        if not tg:
            res["classes"][cls]["verdict"] = "sin_modulos"
            continue
        for mode in ("zero", "noise"):
            d = job_dir / "adapters" / f"{cls}_{mode}"
            write_adapter(d, tg, mode, a.model)
            adapters[f"{cls}_{mode}"] = d
    srv = Server(engine_cmd(a.engine, model_dir, adapters, a.max_len), job_dir / f"{a.engine}_lora.log")
    ok, why = srv.wait_ready(a.start_timeout)
    log = srv.log()
    res["lora_server"] = {"ok": ok, "msg": why}
    res["vram"]["lora"] = {"used_mib": gpu_mem_mib(), **parse_kv(log)}
    if ok:
        res["base_outputs_lora_server"] = generate("base")
        for cls in CLASSES:
            if f"{cls}_zero" not in adapters:
                continue
            z, n = generate(f"{cls}_zero"), generate(f"{cls}_noise")
            res["classes"][cls].update(zero=z, noise=n, verdict=verdict(res["base_outputs_lora_server"], z, n))
    else:
        res["log_tail_lora"] = log[-3000:]
    srv.stop()
    kv = res["vram"]["base"].get("kv_gib")
    res["gate_inputs"] = {
        "ple_compact_loads": res["ple"]["base_load_ok"],
        "kv_gib_fp8": kv,
        "kv_ge_8gib": None if kv is None else kv >= 8.0,
        "lora_applied": {c: res["classes"][c].get("verdict") for c in CLASSES},
    }
    return res


def selftest() -> int:
    import tempfile
    shapes = {
        "model.layers.3.self_attn.q_proj.weight": [64, 32], "model.layers.3.self_attn.o_proj.weight": [32, 32],
        "model.layers.0.linear_attn.in_proj_qkv.weight": [96, 32], "model.layers.0.linear_attn.A_log": [4],
        "model.layers.3.mlp.experts.gate_up_proj": [4, 16, 32], "model.layers.3.mlp.experts.down_proj": [4, 32, 8],
        "model.layers.3.mlp.gate.weight": [4, 32], "model.layers.3.mlp.shared_expert.up_proj.weight": [8, 32],
    }
    ok = True
    with tempfile.TemporaryDirectory() as t:
        for cls, n_exp in (("attn", 3), ("exps", 12), ("shared", 1), ("mlp_gate", 1)):
            tg = lora_targets(shapes, cls)
            ok &= len(tg) == n_exp
            write_adapter(Path(t) / cls, tg, "zero", "x")
            from safetensors.numpy import load_file
            w = load_file(str(Path(t) / cls / "adapter_model.safetensors"))
            ok &= all(not v.any() for k, v in w.items() if "lora_B" in k)
        ok &= lora_targets(shapes, "exps")["model.layers.3.mlp.experts.1.gate_proj"] == (8, 32)
        ok &= lora_targets(shapes, "exps")["model.layers.3.mlp.experts.2.down_proj"] == (32, 8)
    ok &= parse_kv("Available KV cache memory: 12.5 GiB\nGPU KV cache size: 1,234 tokens") == {"kv_gib": 12.5, "kv_tokens": 1234}
    ok &= verdict(["a"], ["a"], ["b"]) == "applied" and verdict(["a"], ["a"], ["a"]) == "ignored"
    ok &= official_name("model.layers.3.mlp.gate.weight") == "model.language_model.layers.3.mlp.gate.weight"
    ok &= official_name("lm_head.weight") == "lm_head.weight"
    cfg = official_config({"model_type": "qwen4_moe_text", "num_experts": 48, "architectures": ["X"]},
                          {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
                           "text_config": {"model_type": "qwen4_moe_text", "num_experts": 256}, "language_model_only": False})
    ok &= cfg["text_config"]["num_experts"] == 48 and cfg["language_model_only"] and cfg["model_type"] == "qwen4_moe"
    print("SELFTEST-S0", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--engine", choices=["vllm", "sglang"])
    ap.add_argument("--model", default="Theunixroot/Qwen4-9B-A3B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--official", default="Qwen/Qwen4-35B-A3B", help="repo cuya config oficial se usa para servir")
    ap.add_argument("--official-revision", default="c93e56b88723044caa5fb44d752795e41f7a0cc8")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--start-timeout", type=int, default=900)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.engine or not a.revision:
        ap.error("--engine y --revision son obligatorios (revisión fijada)")
    res = run(a)
    out = Path(os.environ.get("JOB_DIR", "/tmp/s0")) / f"s0_probe_{a.engine}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res.get("gate_inputs", {"ple": res["ple"]}), ensure_ascii=False))
    # rc != 0 si el motor no arrancó: así `modal run` y el monitor lo ven como fallo (antes salía rc=0 y pasaba inadvertido)
    return 0 if res["ple"].get("base_load_ok") and (res.get("lora_server") or {}).get("ok") else 3


if __name__ == "__main__":
    sys.exit(main())
