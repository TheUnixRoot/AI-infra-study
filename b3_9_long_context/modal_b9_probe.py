"""B3.9 Fases 2-3: sonda aislada de ventana larga para Qwen3.5-4B + Multi-LoRA en 1x L4 (vLLM serve, mismos flags que producción).

    python b3_9_long_context/modal_b9_probe.py --job b9_phase2_32k

Aislamiento (PLAN.md §4 Fase 2):
  - App propia `b3-9-long-context-probe`: deploy explícito -> llamadas -> `modal app stop` al terminar (también si falla).
    Nunca toca la app de producción `qwen4-vllm` ni su snapshot.
  - Misma imagen por digest y mismos flags que `build_vllm_cmd` del gateway, salvo `--max-model-len` (y `--kv-cache-dtype`).
  - Escrituras en el Volume solo bajo /vol/b3_9/ (caché de compilación propia); los pesos se leen de /vol/b3_6/.
  - Se niega a lanzar sin `infra/modal-train/preflight_ok.json` para este job y este bundle (AGENTS.md §5.10) y anota el
    lanzamiento en `infra/modal-train/ledger.jsonl`.

Mide (claves de gates.json): cold_boot_s.W, kv_tokens.W, snapshot_restore_s.W, gpu_snapshot_supported.W,
top1_agree.8k_vs_W, mean_abs_dlogprob.8k_vs_W, lora_differs.W, ttft_p95_s.warm.L.arm, itl_p50_ms.L.arm, itl_p95_ms.L.arm,
ttft_p95_s.prefix_hit.L.base, prefix_hit_ratio.W. Más diagnóstico: concurrencia {1,2,4} a 16k.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "b3-9-long-context-probe"
VOLUME_NAME = "qwen4-ladder"
MNT = "/vol"
MODEL_DIR = f"{MNT}/b3_6/models/Qwen3.5-4B"
LORA_DIR = f"{MNT}/b3_6/loras"
HF_HOME_DIR = f"{MNT}/b3_6/hf"
CACHE_DIR = f"{MNT}/b3_9/vllm_cache"
ACTIVE_LORAS = ["lora_finanzas_sft", "lora_ciencia"]
SERVED_MODEL_NAMES = ["base", "qwen35-4b"]
PORT = 8000
VLLM_IMAGE = "vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"  # qwen4-x86_64-cu132
VLLM_LOG = "/tmp/vllm_serve.log"
OUT_TOKENS = 256
PROMPT_MARGIN = OUT_TOKENS + 16  # un prompt "de L" mide L - 272 tokens para que quepan los 256 de salida
SUFFIX_HIT = 2048  # delta nuevo en ttft_p95_s.prefix_hit (definición de gates.json)
SUFFIX_PREFIX_RATIO = 64  # sufijo de prefix_hit_ratio (definición de gates.json)
# Prompt de paridad de los LoRA (b3_6/modal_b_snapshot_probe.py, criterio de lora_differs).
FIN_PROMPT = "Revenue grew from 100 to 125. Compute exact % growth and write ONLY the number on the last line."

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WINDOW = int(os.environ.get("B9_WINDOW", "32768"))
KV_DTYPE = os.environ.get("B9_KV_DTYPE", "auto")
VARIANT = os.environ.get("B9_VARIANT", "")  # Fase 3: variante elegida en 3-pre ("" = flags de la Fase 2)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .dockerfile_commands(['RUN ln -sf "$(command -v python3)" /usr/local/bin/python && python --version'])
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONUTF8": "1",
            "HF_HOME": HF_HOME_DIR,
            "VLLM_CACHE_ROOT": CACHE_DIR,
            "TORCHINDUCTOR_CACHE_DIR": f"{CACHE_DIR}/inductor",
            "TRITON_CACHE_DIR": f"{CACHE_DIR}/triton",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
            "B9_WINDOW": str(WINDOW),
            "B9_KV_DTYPE": KV_DTYPE,
            "B9_VARIANT": VARIANT,
        }
    )
)


# ---------------------------------------------------------------- utilidades puras (tests/test_b3_9_probe.py)
def build_cmd(api_key: str, window: int, kv_dtype: str = "auto", loras: list[str] | None = None, retention: int | None = None,
              extra: list[str] | None = None) -> list[str]:
    """Copia de `build_vllm_cmd` del gateway (serving/modal_vllm.py) con la ventana como parámetro."""
    cmd = ["vllm", "serve", MODEL_DIR, "--served-model-name", *SERVED_MODEL_NAMES, "--host", "0.0.0.0", "--port", str(PORT),
           "--api-key", api_key, "--quantization", "fp8", "--gpu-memory-utilization", "0.90", "--enable-prefix-caching",
           "--max-model-len", str(window), "--limit-mm-per-prompt", '{"image":0,"video":0}', "--trust-remote-code"]
    if kv_dtype != "auto":
        cmd += ["--kv-cache-dtype", kv_dtype]
    if retention:
        cmd += ["--prefix-cache-retention-interval", str(retention)]
    if loras:
        cmd += ["--enable-lora", "--max-loras", "4", "--max-lora-rank", "32", "--lora-modules", *[f"{n}={LORA_DIR}/{n}" for n in loras]]
    return cmd + list(extra or [])


# Variantes del planificador (Fase 3-pre, PLAN.md §13 "Fase 3"). Todas con la ventana del job. MEASURE_FLAGS solo añade
# usage.prompt_tokens_details (cached_tokens) a la respuesta: no cambia el cómputo.
MEASURE_FLAGS = ["--enable-prompt-tokens-details"]
SCHED_VARIANTS: dict[str, dict] = {
    "prod": {"retention": 2304, "extra": []},
    "mnbt8k": {"retention": 2304, "extra": ["--max-num-batched-tokens", "8192"]},
    "fair": {"retention": 2304, "extra": ["--max-num-batched-tokens", "8192", "--long-prefill-token-threshold", "2048",
                                          "--long-prefill-token-threshold-adaptive"]},
    "junction": {"retention": None, "extra": ["--enable-mamba-shared-prefix-checkpoint"]},
    # Fase 3-pre2: troceo intercalado alineado al bloque (el estado de GDN se escribe al final de cada trozo; scheduler.py,
    # _mamba_block_aligned_split). Sin modo adaptativo, que recalcula el trozo y lo desalinea. 2304 es múltiplo de los
    # candidatos a bloque (768 / 1152 / 2304).
    "fair-a2304": {"retention": 2304, "extra": ["--max-num-batched-tokens", "9216", "--long-prefill-token-threshold", "2304"]},
    "fair-a4608": {"retention": 2304, "extra": ["--max-num-batched-tokens", "9216", "--long-prefill-token-threshold", "4608"]},
    # Con KV fp8 la página de atención se reduce a la mitad y vLLM sube el bloque a 1.088 tokens (probe_128k_fp8_try1:
    # "multiple of scheduler_block_size (1088)"). Mismo diseño que fair-a2304 en múltiplos de 1.088: 2 / 2 / 8 bloques.
    # Opción a) del operador (2026-12-20): presupuesto de 4.608 (8 bloques) para que una petición sola deje puntos de
    # control de GDN cada 4.608 en lugar de cada 9.216 (la 1.ª hermana a 128k tardó 5,04 s con fair-a2304).
    "fair-b4608": {"retention": 2304, "extra": ["--max-num-batched-tokens", "4608", "--long-prefill-token-threshold", "2304"]},
    # Fase 3e (B): decodificación en bf16 sobre fair-b4608. MTP: la capa mtp.* del checkpoint (mtp_num_hidden_layers = 1).
    "dec-ctl": {"retention": 2304, "extra": ["--max-num-batched-tokens", "4608", "--long-prefill-token-threshold", "2304"]},
    "dec-mtp1": {"retention": 2304, "extra": ["--max-num-batched-tokens", "4608", "--long-prefill-token-threshold", "2304",
                                              "--speculative-config", '{"method":"mtp","num_speculative_tokens":1}']},
    "dec-mtp2": {"retention": 2304, "extra": ["--max-num-batched-tokens", "4608", "--long-prefill-token-threshold", "2304",
                                              "--speculative-config", '{"method":"mtp","num_speculative_tokens":2}']},
    "dec-replay": {"retention": 2304, "extra": ["--max-num-batched-tokens", "4608", "--long-prefill-token-threshold", "2304",
                                                "--use-replayssm"]},
    # Fase 3f: fp8 con el mismo diseño que fair-b4608 en bloques de 1.088 (presupuesto 4 bloques, trozo y retención 2).
    "fp8-b4352": {"retention": 2176, "extra": ["--max-num-batched-tokens", "4352", "--long-prefill-token-threshold", "2176",
                                               "--kv-cache-dtype", "fp8"]},
    "fair-fp8": {"retention": 2176, "extra": ["--max-num-batched-tokens", "8704", "--long-prefill-token-threshold", "2176"]},
}


def choose_variant(res: dict[str, dict]) -> dict:
    """Regla preregistrada (PLAN.md §13 Fase 3): elegibles = ITL p50 a 8k <= 40 ms y hermanas p95 <= 1 s; se elige la de
    menor TTFT p95 de chat bajo carga; si otra queda a <10 % de esa, desempata el menor TTFT p95 de 4 agentes distintos."""
    ok = {k: v for k, v in res.items() if v.get("itl_p50_ms_8k") is not None and v["itl_p50_ms_8k"] <= 40
          and v.get("sibling_p95_s") is not None and v["sibling_p95_s"] <= 1 and v.get("chat_under_load_p95_s") is not None}
    if not ok:
        return {"chosen": None, "eligible": []}
    best = min(v["chat_under_load_p95_s"] for v in ok.values())
    near = [k for k, v in ok.items() if v["chat_under_load_p95_s"] <= best * 1.10]
    chosen = min(near, key=lambda k: (ok[k].get("distinct4_p95_s") or float("inf"), k))
    return {"chosen": chosen, "eligible": sorted(ok), "near_best": sorted(near)}


def per_token_itl(stamps: list[float], cum_tokens: list[int | None]) -> list[float]:
    """Latencia entre tokens en ms, por token. Con decodificación especulativa un trozo SSE trae varios tokens: el hueco
    entre trozos se reparte entre los tokens nuevos (usage.completion_tokens acumulado). Sin conteo, 1 token por trozo."""
    out: list[float] = []
    for i in range(1, len(stamps)):
        a, b = cum_tokens[i - 1], cum_tokens[i]
        n = (b - a) if (a is not None and b is not None and b > a) else 1
        out += [(stamps[i] - stamps[i - 1]) * 1000 / n] * n
    return out


def parse_kv_tokens(log: str) -> int | None:
    m = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log)
    return int(m[-1].replace(",", "")) if m else None


def fix_retention(log: str, requested: int) -> int | None:
    """Si vLLM rechaza el intervalo (no múltiplo del bloque del planificador), el múltiplo inmediatamente superior."""
    m = re.search(r"multiple of scheduler_block_size \((\d+)\)", log)
    if not m:
        return None
    b = int(m.group(1))
    return -(-requested // b) * b


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    f = math.floor(k)
    return s[f] + (s[min(f + 1, len(s) - 1)] - s[f]) * (k - f)


def parity(a: list[dict], b: list[dict]) -> dict:
    """top1_agree y mean_abs_dlogprob de A frente a B (mismos prompts). Si el top-1 de A no está en el top-20 de B, se
    toma el menor logprob del top-20 de B (cota inferior conservadora de |Δ|)."""
    agree, diffs = 0, []
    for x, y in zip(a, b, strict=True):
        agree += int(x["top1"] == y["top1"])
        lp_b = y["top"].get(x["top1"], min(y["top"].values()))
        diffs.append(abs(x["top1_logprob"] - lp_b))
    return {"top1_agree": agree / len(a), "mean_abs_dlogprob": sum(diffs) / len(diffs), "n": len(a)}


def lora_differs(top5: dict[str, dict]) -> int:
    """1 si el top-5 (token, logprob) de cada LoRA activo difiere del de base en FIN_PROMPT."""
    base = top5["base"]
    return int(all(top5[n] != base for n in ACTIVE_LORAS if n in top5) and all(n in top5 for n in ACTIVE_LORAS))


# ---------------------------------------------------------------- en el contenedor
WORDS = ("el la los las un una de del en con por para sobre entre datos sistema modelo tiempo valor medida proceso "
         "resultado parte forma caso grupo nivel punto lugar trabajo estudio analisis serie tabla capitulo seccion "
         "informe camino rio monte ciudad historia lengua obra ciencia arte musica viaje campo mar luz noche dia "
         "verano invierno antiguo nuevo grande breve largo claro oscuro primero ultimo segun mientras aunque luego").split()


class Runner:
    def __init__(self) -> None:
        self.key = secrets.token_hex(16)
        self.proc: subprocess.Popen | None = None
        self.tok = None

    def start(self, window: int, kv_dtype: str, retention: int | None = None, extra: list[str] | None = None) -> dict:
        from transformers import AutoTokenizer

        vol.reload()
        for sub in (CACHE_DIR, f"{CACHE_DIR}/inductor", f"{CACHE_DIR}/triton"):
            Path(sub).mkdir(parents=True, exist_ok=True)
        loras = [n for n in ACTIVE_LORAS if (Path(LORA_DIR) / n).is_dir()]
        cmd = build_cmd(self.key, window, kv_dtype, loras, retention, extra)
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, stdout=open(VLLM_LOG, "w"), stderr=subprocess.STDOUT)
        self._wait_health(900)
        boot = time.perf_counter() - t0
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        for m in ["base", *loras]:
            self.complete(self.chat_ids("Responde OK"), m, max_tokens=4)
        try:
            vol.commit()
        except Exception as e:  # la caché de compilación es un extra; no invalida la medida
            print(f"[warn] vol.commit: {e}", flush=True)
        log = Path(VLLM_LOG).read_text(errors="replace")
        return {"cold_boot_s": round(boot, 2), "kv_tokens": parse_kv_tokens(log), "loras": loras,
                "cmd_flags": [c for c in cmd if c != self.key],
                "kv_log_lines": [l for l in log.splitlines() if "KV cache" in l or "concurrency" in l.lower()][-6:],
                "block_log_lines": [l[-300:] for l in log.splitlines() if re.search(r"block.size|block_size|chunked", l, re.I)][-8:]}

    def _wait_health(self, timeout_s: float) -> None:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                log = Path(VLLM_LOG).read_text(errors="replace")
                causes = [l for l in log.splitlines() if re.search(r"(Error|Exception):", l)]
                raise RuntimeError("vllm serve terminó antes de tiempo. Causas:\n" + "\n".join(causes[-20:]) + "\n--- cola del log:\n" + log[-4000:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2.0) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(1.0)
        raise TimeoutError(f"/health no respondió en {timeout_s}s")

    # -- prompts
    def chat_ids(self, text: str) -> list[int]:
        s = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        return self.tok.encode(s, add_special_tokens=False)

    def filler(self, n_tokens: int, seed: int) -> list[int]:
        """Texto neutro determinista de exactamente n_tokens (sin plantilla); seed distinta => primer token distinto."""
        rng = random.Random(seed)
        ids: list[int] = self.tok.encode(f"[doc {seed}] ", add_special_tokens=False)
        while len(ids) < n_tokens:
            sent = " ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 18))).capitalize() + ". "
            ids += self.tok.encode(sent, add_special_tokens=False)
        return ids[:n_tokens]

    def long_prompt(self, total: int, seed: int) -> list[int]:
        head = self.tok.encode("<|im_start|>user\n", add_special_tokens=False)
        tail = self.tok.encode("\nResume el texto anterior.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                               add_special_tokens=False)
        return head + self.filler(total - len(head) - len(tail), seed) + tail

    # -- peticiones
    def complete(self, prompt_ids: list[int], model: str, max_tokens: int = 1, logprobs: int | None = None) -> dict:
        body = {"model": model, "prompt": prompt_ids, "max_tokens": max_tokens, "temperature": 0.0}
        if logprobs:
            body["logprobs"] = logprobs
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def stream(self, prompt_ids: list[int], model: str, max_tokens: int = OUT_TOKENS) -> dict:
        """TTFT y latencias entre tokens desde el envío (streaming SSE, ignore_eos => exactamente max_tokens)."""
        body = {"model": model, "prompt": prompt_ids, "max_tokens": max_tokens, "temperature": 0.0, "ignore_eos": True,
                "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        t0 = time.perf_counter()
        stamps, ntoks, usage, text = [], [], None, []
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("choices") and ev["choices"][0].get("text"):
                    stamps.append(time.perf_counter())
                    ntoks.append((ev.get("usage") or {}).get("completion_tokens"))
                    text.append(ev["choices"][0]["text"])
        itl = per_token_itl(stamps, ntoks)
        return {"ttft_s": stamps[0] - t0 if stamps else None, "itl_ms": itl, "chunks": len(stamps),
                "prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": (usage or {}).get("completion_tokens"),
                "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                "text": "".join(text),
                "total_s": time.perf_counter() - t0}

    # -- bloques de medida
    def parity_outputs(self, prompts: list[list[dict]]) -> list[dict]:
        out = []
        for msgs in prompts:
            s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            r = self.complete(self.tok.encode(s, add_special_tokens=False), "base", max_tokens=1, logprobs=20)
            lp = r["choices"][0]["logprobs"]
            top = lp["top_logprobs"][0]
            out.append({"top1": lp["tokens"][0], "top1_logprob": lp["token_logprobs"][0], "top": top})
        return out

    def lora_top5(self) -> dict:
        ids = self.chat_ids(FIN_PROMPT)
        res = {}
        for m in ["base", *ACTIVE_LORAS]:
            r = self.complete(ids, m, max_tokens=1, logprobs=5)
            res[m] = {k: round(v, 4) for k, v in r["choices"][0]["logprobs"]["top_logprobs"][0].items()}
        return res

    def latency(self, lengths: dict[str, int], arms: dict[str, str], reps: int = 5) -> dict:
        res: dict[str, Any] = {}
        seed = 1000
        for lname, L in lengths.items():
            for arm, model in arms.items():
                runs = []
                for _ in range(reps):
                    seed += 1
                    runs.append(self.stream(self.long_prompt(L - PROMPT_MARGIN, seed), model))
                kept = runs[1:]  # se descarta la 1.ª (PLAN §4 Fase 2)
                ttft = [r["ttft_s"] for r in kept]
                itl = [x for r in kept for x in r["itl_ms"]]
                res[f"{lname}.{arm}"] = {
                    "ttft_p50_s": pct(ttft, .5), "ttft_p95_s": pct(ttft, .95), "itl_p50_ms": pct(itl, .5),
                    "itl_p95_ms": pct(itl, .95), "prompt_tokens": kept[0]["prompt_tokens"],
                    "prefill_tok_s": (kept[0]["prompt_tokens"] or 0) / pct(ttft, .5) if ttft else None,
                    "decode_tok_s": 1000.0 / pct(itl, .5) if itl else None,
                    "runs": [{k: v for k, v in r.items() if k not in ("itl_ms", "text")} for r in runs]}
                print(f"[lat] {lname}.{arm} ttft_p95={res[f'{lname}.{arm}']['ttft_p95_s']:.2f}s "
                      f"itl_p50={res[f'{lname}.{arm}']['itl_p50_ms']:.1f}ms", flush=True)
        return res

    def turns(self, L: int, model: str, seed: int, n: int = 5, step: int = 2048) -> dict:
        """Agente/chat que crece: carga ~L-n·step tokens y luego n turnos que extienden el prompt anterior con step nuevos."""
        base = L - PROMPT_MARGIN - n * step
        prompt = self.filler(base, seed)
        pop = self.stream(prompt, model, max_tokens=8)
        tt, cached = [], []
        for i in range(n):
            prompt = prompt + self.filler(step, seed + 1 + i)
            h = self.stream(prompt, model, max_tokens=16)
            tt.append(h["ttft_s"]); cached.append(h.get("cached_tokens"))
        return {"L": L, "ttft_load_s": pop["ttft_s"], "ttft_turns_s": tt, "cached_tokens": cached, "itl_ms_last": h.get("itl_ms")}

    def sibL(self, L: int, seed: int) -> dict:
        total = L - PROMPT_MARGIN - SUFFIX_HIT
        p = self.filler(total, seed)
        pop = self.stream(p + self.filler(SUFFIX_HIT, seed + 1), "base", max_tokens=8)
        hits = [self.stream(p + self.filler(SUFFIX_HIT, seed + 100 + i), "base", max_tokens=8) for i in range(5)]
        return {"ttft_populate_s": pop["ttft_s"], "ttft_hits_s": [h["ttft_s"] for h in hits], "cached_tokens": [h.get("cached_tokens") for h in hits]}

    def sib80(self, seed: int = 990001, profile: bool = False) -> dict:
        """Fase 3h: hermanas a 80k con caché vacía y semillas propias (sin contaminación por otras pruebas)."""
        total = 80000 - PROMPT_MARGIN - SUFFIX_HIT
        p = self.filler(total, seed)
        pop = self.stream(p + self.filler(SUFFIX_HIT, seed + 1), "base", max_tokens=8)
        hits = [self.stream(p + self.filler(SUFFIX_HIT, seed + 100 + i), "base", max_tokens=8) for i in range(5)]
        out = {"ttft_populate_s": pop["ttft_s"], "ttft_hits_s": [h["ttft_s"] for h in hits],
               "cached_tokens": [h.get("cached_tokens") for h in hits]}
        if profile:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/start_profile", method="POST"), timeout=60)
            h = self.stream(p + self.filler(SUFFIX_HIT, seed + 200), "base", max_tokens=2)
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/stop_profile", method="POST"), timeout=600)
            time.sleep(5)
            out["profiled_hit"] = {"ttft_s": h["ttft_s"], "cached_tokens": h.get("cached_tokens")}
            tables = sorted(Path("/tmp/prof").glob("*profiler_out*.txt"))
            out["profile_tables"] = {t.name: t.read_text(errors="replace")[:12000] for t in tables}
        return out

    def prefix(self, L: int) -> dict:
        """G2-PREFIX (sufijo de 64) y ttft_p95_s.prefix_hit (sufijo de 2.048 tras una petición que puebla la caché)."""
        total = L - PROMPT_MARGIN
        p1 = self.filler(total - SUFFIX_PREFIX_RATIO, 777001)
        a = self.stream(p1 + self.filler(SUFFIX_PREFIX_RATIO, 777002), "base", max_tokens=8)
        b = self.stream(p1 + self.filler(SUFFIX_PREFIX_RATIO, 777003), "base", max_tokens=8)
        p2 = self.filler(total - SUFFIX_HIT, 888001)
        populate = self.stream(p2 + self.filler(SUFFIX_HIT, 888002), "base", max_tokens=8)
        hits = [self.stream(p2 + self.filler(SUFFIX_HIT, 888100 + i), "base", max_tokens=8) for i in range(5)]
        ttft_hits = [h["ttft_s"] for h in hits]
        return {"prefix_hit_ratio": b["ttft_s"] / a["ttft_s"], "ttft_first_s": a["ttft_s"], "ttft_second_s": b["ttft_s"],
                "ttft_populate_s": populate["ttft_s"], "ttft_hits_s": ttft_hits, "ttft_hit_p95_s": pct(ttft_hits, .95)}

    def concurrency(self, L: int, levels=(1, 2, 4), rounds: int = 2) -> dict:
        res, seed = {}, 5000
        for c in levels:
            ttfts, toks, wall = [], 0, 0.0
            for _ in range(rounds):
                outs: list[dict] = []
                prompts = []
                for _ in range(c):
                    seed += 1
                    prompts.append(self.long_prompt(L - PROMPT_MARGIN, seed))
                th = [threading.Thread(target=lambda p=p: outs.append(self.stream(p, "base"))) for p in prompts]
                t0 = time.perf_counter()
                [t.start() for t in th]
                [t.join() for t in th]
                wall += time.perf_counter() - t0
                ttfts += [o["ttft_s"] for o in outs]
                toks += sum(o["completion_tokens"] or 0 for o in outs)
            res[str(c)] = {"ttft_p95_s": pct(ttfts, .95), "agg_out_tok_s": toks / wall}
            print(f"[conc] c={c} ttft_p95={res[str(c)]['ttft_p95_s']:.2f}s agg={res[str(c)]['agg_out_tok_s']:.1f} tok/s", flush=True)
        return res

    def chat_stream(self, messages: list[dict], max_tokens: int) -> dict:
        """/v1/chat/completions en streaming con la plantilla de producción (enable_thinking=false)."""
        body = {"model": "base", "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
                "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        t0 = time.perf_counter()
        first, text, usage = None, [], None
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                if ev.get("usage"):
                    usage = ev["usage"]
                ch = ev.get("choices") or []
                if ch and ch[0].get("delta", {}).get("content"):
                    first = first or time.perf_counter()
                    text.append(ch[0]["delta"]["content"])
        return {"ttft_s": (first - t0) if first else None, "text": "".join(text),
                "prompt_tokens": (usage or {}).get("prompt_tokens"),
                "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")}

    def chat_turns(self, n_conv: int = 5) -> dict:
        """G2-CHAT: system ~2k + documento ~24k en el turno 1; turnos 2 y 3 con la respuesta real y ~200 tokens nuevos."""
        convs = []
        for c in range(n_conv):
            base = 990000 + 100 * c
            msgs = [{"role": "system", "content": self.tok.decode(self.filler(2000, base))},
                    {"role": "user", "content": self.tok.decode(self.filler(24000, base + 1)) + "\n\nResume el documento."}]
            turns = []
            for t in range(3):
                r = self.chat_stream(msgs, 128)
                turns.append({k: v for k, v in r.items() if k != "text"})
                msgs = msgs + [{"role": "assistant", "content": r["text"]},
                               {"role": "user", "content": self.tok.decode(self.filler(200, base + 10 + t)) + " ¿Y esto?"}]
            convs.append(turns)
            print(f"[chat] conv {c}: ttft " + " / ".join(f"{x['ttft_s']:.2f}" for x in turns), flush=True)
        later = [t["ttft_s"] for conv in convs for t in conv[1:]]
        return {"conversations": convs, "ttft_turn1": [conv[0]["ttft_s"] for conv in convs], "ttft_later": later,
                "ttft_p95_later_s": pct(later, .95)}

    def siblings(self, L: int) -> dict:
        total = L - PROMPT_MARGIN
        p2 = self.filler(total - SUFFIX_HIT, 888001)
        populate = self.stream(p2 + self.filler(SUFFIX_HIT, 888002), "base", max_tokens=8)
        hits = [self.stream(p2 + self.filler(SUFFIX_HIT, 888100 + i), "base", max_tokens=8) for i in range(5)]
        t = [h["ttft_s"] for h in hits]
        print("[siblings] " + " / ".join(f"{x:.2f}" for x in t), flush=True)
        return {"ttft_populate_s": populate["ttft_s"], "ttft_hits_s": t, "ttft_hit_p95_s": pct(t, .95)}

    # -- Fase 3: crecimiento incremental y planificador
    def turn_ids(self, text_ids: list[int], role: str) -> list[int]:
        return self.tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False) + text_ids + \
            self.tok.encode("<|im_end|>\n", add_special_tokens=False)

    def gen_tail(self) -> list[int]:
        return self.tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    def grow(self, target: int, step: int = 4096, n_conv: int = 2) -> dict:
        """Conversación de agente que crece: turno 1 = system 2k + tarea 6k (fallo de caché); cada turno siguiente añade
        una respuesta de 64 tokens y una observación de herramienta nueva de `step` tokens, hasta `target` - margen."""
        convs = []
        for c in range(n_conv):
            s0 = 4_000_000 + 1000 * c
            ctx = self.turn_ids(self.filler(2000, s0), "system") + self.turn_ids(self.filler(6000, s0 + 1), "user")
            turns, t = [], 0
            while len(ctx) + len(self.gen_tail()) + 16 <= target - PROMPT_MARGIN:
                r = self.stream(ctx + self.gen_tail(), "base", max_tokens=16)
                turns.append({"prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"], "ttft_s": r["ttft_s"]})
                t += 1
                ctx = ctx + self.turn_ids(self.filler(64, s0 + 100 + t), "assistant") + \
                    self.turn_ids(self.filler(step, s0 + 200 + t), "user")
            convs.append(turns)
            print(f"[grow] conv {c}: {len(turns)} turnos, último {turns[-1]['prompt_tokens']} tok ttft {turns[-1]['ttft_s']:.2f}s", flush=True)
        later = [x for conv in convs for x in conv[1:]]
        ttft = [x["ttft_s"] for x in later]
        ratios = [x["cached_tokens"] / x["prompt_tokens"] for x in later if x["cached_tokens"] is not None and x["prompt_tokens"]]
        return {"conversations": convs, "ttft_p50_s": pct(ttft, .5), "ttft_p95_s": pct(ttft, .95), "ttft_max_s": max(ttft) if ttft else None,
                "cached_ratio_mean": sum(ratios) / len(ratios) if len(ratios) == len(later) and ratios else None,
                "max_prompt_tokens": max(x["prompt_tokens"] or 0 for x in later) if later else None}

    def _parallel(self, jobs: list[tuple[list[int], str, int, float]]) -> list[dict]:
        """Lanza (prompt, modelo, max_tokens, retraso_s) en hilos a la vez; devuelve en el orden de entrada."""
        outs: list[dict | None] = [None] * len(jobs)

        def run(i: int, p: list[int], m: str, mt: int, d: float) -> None:
            time.sleep(d)
            try:
                outs[i] = self.stream(p, m, max_tokens=mt)
            except Exception as e:  # una petición caída no tumba el escenario
                outs[i] = {"error": repr(e)[:300], "ttft_s": None}
        th = [threading.Thread(target=run, args=(i, *j)) for i, j in enumerate(jobs)]
        [t.start() for t in th]
        [t.join() for t in th]
        return outs  # type: ignore[return-value]

    def sched_scenarios(self, rounds: int = 2) -> dict:
        res: dict[str, Any] = {}
        seed = 6_000_000
        # Prefill en solitario (32k) e ITL a 8k
        single = self.stream(self.long_prompt(32768 - PROMPT_MARGIN, seed), "base", max_tokens=64)
        lat8 = [self.stream(self.long_prompt(8192 - PROMPT_MARGIN, seed + i + 1), "base") for i in range(3)]
        res["single_32k_ttft_s"] = single["ttft_s"]
        res["itl_p50_ms_8k"] = pct([x for r in lat8[1:] for x in r["itl_ms"]], .5)
        res["itl_p95_ms_8k"] = pct([x for r in lat8[1:] for x in r["itl_ms"]], .95)
        sib = self.siblings(32768)
        res["sibling_p95_s"] = sib["ttft_hit_p95_s"]
        res["sibling_hits_s"] = sib["ttft_hits_s"]
        d4, s4, cul, mix, mix_itl = [], [], [], {}, {}
        for r in range(rounds):
            seed += 100
            # S1: 4 agentes distintos de 24k a la vez
            o = self._parallel([(self.long_prompt(24576, seed + i), "base", 16, 0.0) for i in range(4)])
            d4 += [x["ttft_s"] for x in o if x.get("ttft_s") is not None]
            # S2: 4 agentes con 16k compartidos (frío) + 8k propios, a la vez
            shared = self.turn_ids(self.filler(16384, seed + 10), "system")
            o = self._parallel([(shared + self.turn_ids(self.filler(8192, seed + 20 + i), "user") + self.gen_tail(), "base", 16, 0.0)
                                for i in range(4)])
            s4.append([{"ttft_s": x.get("ttft_s"), "cached_tokens": x.get("cached_tokens"), "prompt_tokens": x.get("prompt_tokens")} for x in o])
            # S3: 3 chats calientes (24k) reciben un turno mientras entra un agente frío de 48k
            chats = [self.turn_ids(self.filler(24576, seed + 30 + i), "user") for i in range(3)]
            self._parallel([(c + self.gen_tail(), "base", 4, 0.0) for c in chats])  # poblar
            nxt = [c + self.turn_ids(self.filler(64, seed + 40 + i), "assistant") + self.turn_ids(self.filler(200, seed + 50 + i), "user")
                   + self.gen_tail() for i, c in enumerate(chats)]
            o = self._parallel([(self.long_prompt(49152, seed + 60), "base", 16, 0.0)] + [(p, "base", 16, 0.5) for p in nxt])
            cul += [x["ttft_s"] for x in o[1:] if x.get("ttft_s") is not None]
            res.setdefault("cold48k_under_chats_s", []).append(o[0].get("ttft_s"))
            # S4: Multi-LoRA mezclado, 16k distintos por brazo, a la vez
            arms = ["base", *ACTIVE_LORAS]
            o = self._parallel([(self.long_prompt(16384 - PROMPT_MARGIN, seed + 70 + i), m, 128, 0.0) for i, m in enumerate(arms)])
            for m, x in zip(arms, o):
                mix.setdefault(m, []).append(x.get("ttft_s"))
                mix_itl.setdefault(m, []).extend(x.get("itl_ms") or [])
        res["distinct4_p95_s"] = pct(d4, .95)
        res["distinct4_ttfts_s"] = d4
        res["shared4"] = s4
        res["shared4_p95_s"] = pct([x["ttft_s"] for rr in s4 for x in rr if x["ttft_s"] is not None], .95)
        res["chat_under_load_p95_s"] = pct(cul, .95)
        res["chat_under_load_s"] = cul
        res["lora_mix_ttft_s"] = mix
        res["lora_mix_itl_p50_ms"] = {m: pct(v, .5) for m, v in mix_itl.items()}
        print("[sched] " + json.dumps({k: res[k] for k in ("single_32k_ttft_s", "itl_p50_ms_8k", "sibling_p95_s", "distinct4_p95_s",
                                                            "shared4_p95_s", "chat_under_load_p95_s")}), flush=True)
        return res

    def answers(self, items: list[dict], workers: int = 16) -> list[str]:
        """Respuestas de los ítems MC cortos (chat, T=0, sin thinking, 32 tokens), en el orden de entrada."""
        from concurrent.futures import ThreadPoolExecutor

        def one(it: dict) -> str:
            body = {"model": "base", "messages": it["messages"], "max_tokens": 32, "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False}}
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"] or ""
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(one, items))

    def ping(self) -> dict:
        t0 = time.perf_counter()
        r = self.complete(self.chat_ids(FIN_PROMPT), "base", max_tokens=1, logprobs=5)
        lp = r["choices"][0]["logprobs"]["token_logprobs"][0]
        return {"server_1tok_s": round(time.perf_counter() - t0, 4), "nan": int(not math.isfinite(lp))}

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


LEN_ALL = {"8k": 8192, "16k": 16384, "32k": 32768, "64k": 65536, "128k": 131072, "262k": 262144}


@app.cls(image=image, volumes={MNT: vol}, gpu="L4", enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True},
         single_use_containers=True, max_containers=1, startup_timeout=900, timeout=3000)
class WindowProbe:
    @modal.enter(snap=True)
    def boot(self) -> None:
        self.task_snap = os.environ.get("MODAL_TASK_ID", "")
        self.r = Runner()
        v = SCHED_VARIANTS.get(VARIANT)
        self.boot_info = self.r.start(WINDOW, KV_DTYPE, v["retention"] if v else None, (v["extra"] + MEASURE_FLAGS) if v else None)
        self.boot_info["variant"] = VARIANT

    @modal.enter(snap=False)
    def restored(self) -> None:
        self.t_restore = time.perf_counter()

    @modal.method()
    def measure(self, parity_prompts: list[list[dict]]) -> dict:
        r = self.r
        lengths = {k: v for k, v in LEN_ALL.items() if v <= WINDOW and k in ("8k", "16k", "32k", "64k", "128k", "262k")}
        wname = [k for k, v in LEN_ALL.items() if v == WINDOW][0]
        out = {"window": WINDOW, "kv_dtype": KV_DTYPE, "task_id": os.environ.get("MODAL_TASK_ID", ""), "boot": self.boot_info}
        out["parity"] = r.parity_outputs(parity_prompts)
        out["lora_top5"] = r.lora_top5()
        out["latency"] = r.latency(lengths, {"base": "base", "lora": "lora_finanzas_sft"})
        out["prefix"] = r.prefix(WINDOW)
        if WINDOW >= 131072:
            out["prefix_80k"] = r.prefix(80000 + PROMPT_MARGIN)
        out["concurrency_16k"] = r.concurrency(16384)
        if VARIANT:
            out["grow"] = r.grow(WINDOW)
        out["wname"] = wname
        return out

    @modal.method()
    def restore_ping(self) -> dict:
        res = self.r.ping()
        res["enter_to_first_tok_s"] = round(time.perf_counter() - self.t_restore, 3)
        res["task_id"] = os.environ.get("MODAL_TASK_ID", "")
        res["snap_task_id"] = self.task_snap
        res["restored_from_snapshot"] = bool(res["task_id"] and res["task_id"] != self.task_snap)
        return res

    @modal.exit()
    def bye(self) -> None:
        self.r.stop()


@app.function(image=image, volumes={MNT: vol}, gpu="L4", timeout=1500, max_containers=1)
def reference_8k(parity_prompts: list[list[dict]]) -> dict:
    """Referencia de paridad: mismos flags a --max-model-len 8192 (la ventana de producción), sin snapshot."""
    r = Runner()
    try:
        boot = r.start(8192, "auto")
        return {"boot": boot, "parity": r.parity_outputs(parity_prompts), "lora_top5": r.lora_top5()}
    finally:
        r.stop()


@app.function(image=image, volumes={MNT: vol}, gpu="L4", timeout=1800, max_containers=2)
def cache_probe(retention: int) -> dict:
    """Fase 2b. retention=0: configuración de producción (chat multiturno + hermanas). retention>0: hermanas con
    checkpoints periódicos de GDN; si vLLM rechaza el intervalo, se reintenta una vez con el múltiplo del bloque."""
    r = Runner()
    out: dict[str, Any] = {"retention_requested": retention}
    try:
        try:
            out["boot"] = r.start(WINDOW, KV_DTYPE, retention or None)
            out["retention"] = retention
        except RuntimeError as e:
            fixed = fix_retention(str(e), retention) if retention else None
            if not fixed:
                raise
            r.stop()
            out["first_boot_error"] = str(e)[-600:]
            r = Runner()
            out["boot"] = r.start(WINDOW, KV_DTYPE, fixed)
            out["retention"] = fixed
        if retention == 0:
            out["chat"] = r.chat_turns()
        out["siblings"] = r.siblings(WINDOW)
        return out
    finally:
        r.stop()


@app.function(image=image, volumes={MNT: vol}, gpu="L4", timeout=900, max_containers=4)
def sched_probe(variant: str) -> dict:
    """Fase 3-pre: una variante del planificador, escenarios de concurrencia, hermanas y Multi-LoRA mezclado."""
    v = SCHED_VARIANTS[variant]
    r = Runner()
    out: dict[str, Any] = {"variant": variant}
    try:
        try:
            out["boot"] = r.start(WINDOW, KV_DTYPE, v["retention"], v["extra"] + MEASURE_FLAGS)
        except RuntimeError as e:
            fixed = fix_retention(str(e), v["retention"]) if v["retention"] else None
            if not fixed:
                raise
            r.stop()
            out["first_boot_error"] = str(e)[-600:]
            r = Runner()
            out["boot"] = r.start(WINDOW, KV_DTYPE, fixed, v["extra"] + MEASURE_FLAGS)
        out["scen"] = r.sched_scenarios()
        return out
    finally:
        r.stop()


@app.function(image=image, volumes={MNT: vol}, gpu="L4", timeout=1800, max_containers=2)
def fp8_probe(kv_dtype: str, window: int, items: list[dict], parity_prompts: list[list[dict]], full: bool) -> dict:
    """Fase 3c: misma variante (fair-a2304) en bf16 ('auto') y fp8. full=True añade latencia a `window`, prefijo a 32k
    y a 80k y hermanas (solo el brazo fp8)."""
    vname = "fair-fp8" if kv_dtype == "fp8" else "fair-a2304"
    v = SCHED_VARIANTS[vname]
    r = Runner()
    out: dict[str, Any] = {"kv_dtype": kv_dtype, "window": window, "variant": vname}
    try:
        out["boot"] = r.start(window, kv_dtype, v["retention"], v["extra"] + MEASURE_FLAGS)
        log = Path(VLLM_LOG).read_text(errors="replace")
        out["warn_lines"] = warn_lines(log)
        out["parity"] = r.parity_outputs(parity_prompts)
        out["lora_top5"] = r.lora_top5()
        t0 = time.perf_counter()
        out["answers"] = r.answers(items)
        out["answers_s"] = round(time.perf_counter() - t0, 1)
        if full:
            wname = [k for k, val in LEN_ALL.items() if val == window][0]
            out["prefix_32k"] = r.prefix(32768)
            out["prefix_80k"] = r.prefix(80000 + PROMPT_MARGIN)
            out["latency"] = r.latency({wname: window}, {"base": "base", "lora": "lora_finanzas_sft"})
        return out
    finally:
        r.stop()


@app.function(image=image, volumes={MNT: vol}, gpu="L4", timeout=1500, max_containers=1)
def sib_probe(variant: str) -> dict:
    """Opción a): hermanas a 128k y a 32k, más los escenarios del planificador (1 ronda) a 131072."""
    v = SCHED_VARIANTS[variant]
    r = Runner()
    out: dict[str, Any] = {"variant": variant}
    try:
        out["boot"] = r.start(131072, "auto", v["retention"], v["extra"] + MEASURE_FLAGS)
        out["sib_128k"] = r.siblings(131072)
        out["scen"] = r.sched_scenarios(rounds=1)
        return out
    finally:
        r.stop()


def run_sib(job: dict, launched: str, variant: str) -> int:
    art = HERE / "artifacts"
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "mode": "sib", "variant": variant}
    t_wall = time.perf_counter()
    rc = 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        report["res"] = modal.Function.from_name(APP_NAME, "sib_probe").remote(variant)
        s = report["res"]["scen"]
        report["measurements"] = {"sibling1_s.128k": report["res"]["sib_128k"]["ttft_hits_s"][0],
                                  "sibling_p95_s.128k": report["res"]["sib_128k"]["ttft_hit_p95_s"],
                                  "chat_under_load_p95_s": s["chat_under_load_p95_s"], "single_32k_ttft_s": s["single_32k_ttft_s"],
                                  "itl_p50_ms_8k": s["itl_p50_ms_8k"], "sibling_p95_s.32k": s["sibling_p95_s"],
                                  "kv_tokens": report["res"]["boot"]["kv_tokens"]}
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = art / f"probe_sib_{variant}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
        print(json.dumps(report.get("measurements"), indent=1))
    return rc


DEC_ARMS = ["dec-ctl", "dec-mtp1", "dec-mtp2", "dec-replay"]
ACC_ARMS = ["dec-ctl", "fp8-b4352", "dec-mtp2"]

# Fase 3g: backend de atención con KV fp8 en sm_89 (auditoría en PLAN.md). Parche local superpuesto en la imagen.
PATCH_DIR = HERE / "patches" / "v2"  # copia versionada del parche (entra en el bundle y en su sha)
VLLM_PKG = "/usr/local/lib/python3.14/dist-packages/vllm"
BE_ARMS = {"fp8-fi": {"extra": [], "env": {}},
           "fp8-triton": {"extra": ["--attention-backend", "TRITON_ATTN"], "env": {}},
           "fp8-patch": {"extra": [], "env": {"VLLM_SM89_FP8KV_PREFILL_FA2": "1"}}}
image_patch = image
if (PATCH_DIR / "flashinfer.py").exists():
    image_patch = image.add_local_file(PATCH_DIR / "flashinfer.py", f"{VLLM_PKG}/v1/attention/backends/flashinfer.py", copy=True)
    if (PATCH_DIR / "test_sm89_fp8_prefill.py").exists():
        image_patch = image_patch.add_local_file(PATCH_DIR / "test_sm89_fp8_prefill.py", "/root/test_sm89_fp8_prefill.py", copy=True)


def _be_measure(arm: str, parity_prompts: list[list[dict]]) -> dict:
    v, cfg = SCHED_VARIANTS["fp8-b4352"], BE_ARMS[arm]
    os.environ.update(cfg["env"])
    out: dict[str, Any] = {"arm": arm}
    if arm == "fp8-patch" and "VLLM_SM89_FP8KV_PREFILL_FA2" not in Path(f"{VLLM_PKG}/v1/attention/backends/flashinfer.py").read_text():
        return {"arm": arm, "error": "la imagen no lleva el parche superpuesto"}
    if arm == "fp8-patch" and Path("/root/test_sm89_fp8_prefill.py").exists():
        t = subprocess.run([sys.executable, "/root/test_sm89_fp8_prefill.py"], capture_output=True, text=True, timeout=600)
        out["unit_test"] = {"rc": t.returncode, "tail": (t.stdout + t.stderr)[-3000:]}
        if t.returncode != 0:
            return out  # no se sirve un parche que no pasa su test
    r = Runner()
    try:
        out["boot"] = r.start(131072, "fp8", v["retention"], [x for x in v["extra"] if x not in ("--kv-cache-dtype", "fp8")]
                              + cfg["extra"] + MEASURE_FLAGS)
        log = Path(VLLM_LOG).read_text(errors="replace")
        out["backend_log_lines"] = [l[-300:] for l in log.splitlines() if re.search(r"(backend|FLASHINFER|TRITON_ATTN|FLASH_ATTN|SM89|dtype)", l)
                                    and "Route:" not in l][-15:]
        out["parity"] = r.parity_outputs(parity_prompts)
        out["prefix_80k"] = r.prefix(80000 + PROMPT_MARGIN)
        out["latency"] = r.latency({"128k": 131072}, {"base": "base", "lora": "lora_finanzas_sft"}, reps=4)
        return out
    finally:
        r.stop()


@app.function(image=image, volumes={MNT: vol}, gpu="L4", timeout=1500, max_containers=2)
def be_probe(arm: str, parity_prompts: list[list[dict]]) -> dict:
    return _be_measure(arm, parity_prompts)


@app.function(image=image_patch, volumes={MNT: vol}, gpu="L4", timeout=1500, max_containers=1)
def be_probe_patch(parity_prompts: list[list[dict]]) -> dict:
    return _be_measure("fp8-patch", parity_prompts)


AB_ARMS = {
    "bf16": {"var": "fair-b4608", "kv": "auto", "extra": [], "env": {}, "profile": True},
    "fp8": {"var": "fp8-b4352", "kv": "fp8", "extra": [], "env": {}, "profile": True},
    "fp8-pmu": {"var": "fp8-b4352", "kv": "fp8", "extra": ["--prefix-match-unit", "64", "--enable-mamba-shared-prefix-checkpoint"],
                "env": {}, "profile": False},
    "fp8-pmu-patch": {"var": "fp8-b4352", "kv": "fp8", "extra": ["--prefix-match-unit", "64", "--enable-mamba-shared-prefix-checkpoint",
                      "--gpu-memory-utilization", "0.87"], "env": {"VLLM_SM89_FP8KV_PREFILL_FA2": "1"}, "profile": False},
}
PROF_FLAGS = ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": "/tmp/prof", "torch_profiler_with_stack": False,
                                               "torch_profiler_use_gzip": True, "active_iterations": 3})]


def _ab_measure(arm: str, parity_prompts: list[list[dict]]) -> dict:
    cfg = AB_ARMS[arm]
    v = SCHED_VARIANTS[cfg["var"]]
    os.environ.update(cfg["env"])
    out: dict[str, Any] = {"arm": arm}
    if cfg["env"]:
        if "VLLM_SM89_FP8KV_PREFILL_FA2" not in Path(f"{VLLM_PKG}/v1/attention/backends/flashinfer.py").read_text():
            return {"arm": arm, "error": "la imagen no lleva el parche superpuesto"}
        t = subprocess.run([sys.executable, "/root/test_sm89_fp8_prefill.py"], capture_output=True, text=True, timeout=900)
        out["unit_test"] = {"rc": t.returncode, "tail": (t.stdout + t.stderr)[-4000:]}
        if t.returncode != 0:
            return out
    extra = [x for x in v["extra"] if x not in ("--kv-cache-dtype", "fp8")] + cfg["extra"] + MEASURE_FLAGS
    if cfg["profile"]:
        extra += PROF_FLAGS
    r = Runner()
    try:
        out["boot"] = r.start(131072, cfg["kv"], v["retention"], extra)
        log = Path(VLLM_LOG).read_text(errors="replace")
        out["log_lines"] = [l[-300:] for l in log.splitlines() if re.search(r"(FlashInfer resolved|block size|prefix.match|SM89|shared.prefix)", l)][-12:]
        out["sib80"] = r.sib80(profile=False)
        out["parity"] = r.parity_outputs(parity_prompts)
        out["latency"] = r.latency({"128k": 131072}, {"base": "base", "lora": "lora_finanzas_sft"}, reps=3)
        if cfg["profile"]:
            out["sib80_prof"] = r.sib80(seed=995001, profile=True)
        return out
    finally:
        r.stop()


@app.function(image=image, volumes={MNT: vol}, gpu="L4", timeout=1800, max_containers=3)
def ab_probe(arm: str, parity_prompts: list[list[dict]]) -> dict:
    return _ab_measure(arm, parity_prompts)


@app.function(image=image_patch, volumes={MNT: vol}, gpu="L4", timeout=1800, max_containers=1)
def ab_probe_patch(parity_prompts: list[list[dict]]) -> dict:
    return _ab_measure("fp8-pmu-patch", parity_prompts)


# Fase 3i: parches GDN (scheduler.py) y kernel Triton (flashinfer.py con v2 dentro)
GDN_DIR, TRI_DIR = HERE / "patches" / "gdn_ckpt", HERE / "patches" / "triton_attn"
image_3i = image
if (GDN_DIR / "scheduler.py").exists() and (TRI_DIR / "flashinfer.py").exists():
    image_3i = (image.add_local_file(GDN_DIR / "scheduler.py", f"{VLLM_PKG}/v1/core/sched/scheduler.py", copy=True)
                .add_local_file(TRI_DIR / "flashinfer.py", f"{VLLM_PKG}/v1/attention/backends/flashinfer.py", copy=True)
                .add_local_file(TRI_DIR / "test_sm89_fp8_triton_prefill.py", "/root/test_sm89_fp8_triton_prefill.py", copy=True)
                .add_local_file(TRI_DIR / "run_sweep.py", "/root/run_sweep.py", copy=True))
CKPT3i = ["--prefix-match-unit", "64", "--enable-mamba-shared-prefix-checkpoint", "--gpu-memory-utilization", "0.87"]
ARMS_3i = {
    "A": {"ret": 2176, "env": {"VLLM_SM89_FP8KV_PREFILL_FA2": "1"}},
    "B": {"ret": 2176, "env": {"VLLM_SM89_FP8KV_PREFILL_FA2": "1", "VLLM_GDN_CKPT_INTERVAL": "-1"}},
    "C": {"ret": 1088, "env": {"VLLM_SM89_FP8KV_PREFILL_FA2": "1", "VLLM_GDN_CKPT_INTERVAL": "1088"}},
    "D": {"ret": 2176, "env": {"VLLM_SM89_FP8KV_PREFILL_FA2": "1", "VLLM_GDN_CKPT_INTERVAL": "-1", "VLLM_SM89_FP8KV_PREFILL_TRITON": "1"},
          "unit": True},
}


@app.function(image=image_3i, volumes={MNT: vol}, gpu="L4", timeout=2100, max_containers=4)
def i_probe(arm: str, parity_prompts: list[list[dict]]) -> dict:
    cfg = ARMS_3i[arm]
    out: dict[str, Any] = {"arm": arm}
    src = Path(f"{VLLM_PKG}/v1/core/sched/scheduler.py").read_text() + Path(f"{VLLM_PKG}/v1/attention/backends/flashinfer.py").read_text()
    if not all(t in src for t in ("VLLM_GDN_CKPT_INTERVAL", "VLLM_SM89_FP8KV_PREFILL_FA2", "VLLM_SM89_FP8KV_PREFILL_TRITON")):
        return {"arm": arm, "error": "la imagen no lleva los parches"}
    if cfg.get("unit"):
        t = subprocess.run([sys.executable, "/root/run_sweep.py"], capture_output=True, text=True, timeout=1200)
        txt = t.stdout + t.stderr
        out["unit_test"] = {"rc": t.returncode, "tail": txt[-6000:],
                            "kernel_stats": next((l[13:] for l in txt.splitlines() if l.startswith("KERNEL_STATS ")), None)}
        if t.returncode != 0:
            return out
    os.environ.update(cfg["env"])
    v = SCHED_VARIANTS["fp8-b4352"]
    extra = [x for x in v["extra"] if x not in ("--kv-cache-dtype", "fp8")] + CKPT3i + MEASURE_FLAGS
    r = Runner()
    try:
        out["boot"] = r.start(131072, "fp8", cfg["ret"], extra)
        out["sib80"] = r.sib80()
        out["parity"] = r.parity_outputs(parity_prompts)
        out["latency"] = r.latency({"128k": 131072}, {"base": "base", "lora": "lora_finanzas_sft"}, reps=3)
        return out
    finally:
        r.stop()


def i_measurements(res: dict[str, dict]) -> dict:
    m = ab_measurements(res)
    for arm, v in res.items():
        if "sib80" in v:
            m[f"cached_sib1.80k.{arm}"] = v["sib80"]["cached_tokens"][0]
            m[f"ttft_p95_s.prefix_hit.80k.{arm}"] = round(pct(v["sib80"]["ttft_hits_s"], .95), 4)
        if arm != "A" and "sib80" in v and "sib80" in res.get("A", {}):
            par = parity(v["parity"], res["A"]["parity"])
            m[f"top1_agree.{arm}_vs_A"] = par["top1_agree"]
            m[f"mean_abs_dlogprob.{arm}_vs_A"] = round(par["mean_abs_dlogprob"], 4)
            m[f"dttft_cold_s.128k.{arm}_vs_A"] = round(m[f"ttft_p95_s.warm.128k.{arm}.base"] - m["ttft_p95_s.warm.128k.A.base"], 4)
    return m


def run_3i(job: dict, launched: str, arms: list[str]) -> int:
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "mode": "3i", "arms": arms}
    t_wall, rc = time.perf_counter(), 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        prompts = _parity_prompts()
        f = modal.Function.from_name(APP_NAME, "i_probe")
        calls = {a: f.spawn(a, prompts) for a in arms}
        for a, c in calls.items():
            try:
                report[a] = c.get(timeout=2200)
            except Exception:
                import traceback

                report[a] = {"error": traceback.format_exc()[-3000:]}
                rc = 1
        report["measurements"] = i_measurements({a: report[a] for a in arms if isinstance(report.get(a), dict)})
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = HERE / "artifacts" / "probe_3i.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
    return rc


FINAL_ENV = {"VLLM_SM89_FP8KV_PREFILL_FA2": "1", "VLLM_GDN_CKPT_INTERVAL": "-1"}
FINAL_LENS = {"80k": 80000, "128k": 131072, "262k": 262144}


@app.function(image=image_3i, volumes={MNT: vol}, gpu="L4", timeout=3000, max_containers=2)
def final_probe(model_arm: str) -> dict:
    os.environ.update(FINAL_ENV)
    v = SCHED_VARIANTS["fp8-b4352"]
    extra = [x for x in v["extra"] if x not in ("--kv-cache-dtype", "fp8")] + CKPT3i + MEASURE_FLAGS
    model = "base" if model_arm == "base" else "lora_finanzas_sft"
    out: dict[str, Any] = {"arm": model_arm}
    r = Runner()
    try:
        out["boot"] = r.start(262144, "fp8", 2176, extra)
        out["turns"] = {k: r.turns(L, model, seed=700000 + 1000 * i + (0 if model_arm == "base" else 500))
                        for i, (k, L) in enumerate(FINAL_LENS.items())}
        if model_arm == "base":
            out["sib"] = {k: r.sibL(L, 800000 + 1000 * i) for i, (k, L) in enumerate(FINAL_LENS.items())}
        out["latency"] = r.latency({"262k": 262144}, {model_arm: model}, reps=2)
        return out
    finally:
        r.stop()


def slo_turn(L: int) -> float:
    return 0.4 + 0.6 * L / 100000


def final_measurements(res: dict[str, dict]) -> dict:
    m: dict[str, Any] = {}
    for arm, v in res.items():
        if "turns" not in v:
            continue
        m[f"kv_tokens.{arm}"] = v["boot"]["kv_tokens"]
        for k, t in v["turns"].items():
            m[f"ttft_turn_p50_s.{k}.{arm}"] = pct(t["ttft_turns_s"], .5)
            m[f"ttft_turn_max_s.{k}.{arm}"] = max(t["ttft_turns_s"])
            m[f"turn_margin_s.{k}.{arm}"] = slo_turn(FINAL_LENS[k]) - pct(t["ttft_turns_s"], .5)
        for k, sb in v.get("sib", {}).items():
            m[f"ttft_sib_median_s.{k}.{arm}"] = pct(sb["ttft_hits_s"][1:], .5)
            m[f"ttft_sib1_s.{k}.{arm}"] = sb["ttft_hits_s"][0]
            m[f"sib1_margin_s.{k}.{arm}"] = 2 * slo_turn(FINAL_LENS[k]) - sb["ttft_hits_s"][0]
        lat = next(iter(v["latency"].values()))
        m[f"ttft_cold_s.262k.{arm}"] = lat["ttft_p95_s"]
        m[f"itl_p50_ms.262k.{arm}"] = lat["itl_p50_ms"]
        m[f"itl_p95_ms.262k.{arm}"] = lat["itl_p95_ms"]
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in m.items()}


def run_final(job: dict, launched: str) -> int:
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "mode": "final", "env": FINAL_ENV}
    t_wall, rc = time.perf_counter(), 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        f = modal.Function.from_name(APP_NAME, "final_probe")
        calls = {a: f.spawn(a) for a in ("base", "lora")}
        for a, c in calls.items():
            try:
                report[a] = c.get(timeout=3100)
            except Exception:
                import traceback

                report[a] = {"error": traceback.format_exc()[-3000:]}
                rc = 1
        report["measurements"] = final_measurements({a: report[a] for a in ("base", "lora") if isinstance(report.get(a), dict)})
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = HERE / "artifacts" / "probe_final_262k.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
    return rc


NIAH_LENS = {"8k": 8192, "32k": 32768, "128k": 131072, "262k": 262144}
NIAH_ARMS = {"base": "base", "fin": "lora_finanzas_sft", "cie": "lora_ciencia"}
NIAH_N = 20
NIAH_NAMES = ("Alcor Brisa Cedro Duna Ebro Faro Gamo Hiedra Iris Jara Kilo Lince Mirto Nube Olmo Pino Quejigo Roble Sauce Tejo").split()


def niah_case(r: "Runner", L: int, seed: int) -> dict:
    """Pajar de L tokens con NIAH_N agujas a profundidades (i+0,5)/N; prefijo común y pregunta distinta al final."""
    rng = random.Random(seed)
    codes = [str(rng.randint(1000000, 9999999)) for _ in range(NIAH_N)]
    head = r.tok.encode("<|im_start|>user\nLee el registro siguiente.\n", add_special_tokens=False)
    needles = [r.tok.encode(f"\nDato de registro: el código del expediente {n} es {c}.\n", add_special_tokens=False)
               for n, c in zip(NIAH_NAMES, codes)]
    qtails = [r.tok.encode(f"\n\nPregunta: ¿cuál es el código del expediente {n}? Responde solo con el número.<|im_end|>\n"
                           "<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False) for n in NIAH_NAMES]
    n_fill = L - 64 - len(head) - max(map(len, qtails)) - sum(map(len, needles))
    fill = r.filler(n_fill, seed)
    hay, last = list(head), 0
    for i, nd in enumerate(needles):
        pos = int(n_fill * (i + 0.5) / NIAH_N)
        hay += fill[last:pos] + nd
        last = pos
    hay += fill[last:]
    return {"hay": hay, "codes": codes, "qtails": qtails}


@app.function(image=image_3i, volumes={MNT: vol}, gpu="L4", timeout=3000, max_containers=1)
def niah_probe() -> dict:
    os.environ.update(FINAL_ENV)
    v = SCHED_VARIANTS["fp8-b4352"]
    extra = [x for x in v["extra"] if x not in ("--kv-cache-dtype", "fp8")] + CKPT3i + MEASURE_FLAGS
    out: dict[str, Any] = {}
    r = Runner()
    try:
        out["boot"] = r.start(262144, "fp8", 2176, extra)
        res: dict[str, Any] = {}
        for i, (lname, L) in enumerate(NIAH_LENS.items()):
            case = niah_case(r, L, 960000 + i)
            for arm, model in NIAH_ARMS.items():
                rows = []
                for q, code in zip(case["qtails"], case["codes"]):
                    ids = case["hay"] + q
                    assert len(ids) <= L - 32, (lname, len(ids))
                    t0 = time.perf_counter()
                    txt = r.complete(ids, model, max_tokens=24)["choices"][0]["text"]
                    rows.append({"ok": int(code in re.sub(r"\D", "", txt)), "s": round(time.perf_counter() - t0, 2), "text": txt[:60]})
                res[f"{lname}.{arm}"] = {"prompt_tokens": len(case["hay"]) + len(case["qtails"][0]), "rows": rows,
                                         "acc": sum(x["ok"] for x in rows) / len(rows)}
                print(f"[niah] {lname} {arm} acc={res[f'{lname}.{arm}']['acc']:.2f}", flush=True)
        out["niah"] = res
        return out
    finally:
        r.stop()


def niah_measurements(res: dict) -> dict:
    m: dict[str, Any] = {}
    for key, v in res.items():
        m[f"niah_acc.{key}"] = v["acc"]
    for lname in NIAH_LENS:
        for arm in ("fin", "cie"):
            if f"{lname}.{arm}" in res and f"{lname}.base" in res:
                m[f"niah_margin.{lname}.{arm}"] = round(res[f"{lname}.{arm}"]["acc"] - res[f"{lname}.base"]["acc"] + 0.10, 4)
    return m


def run_niah(job: dict, launched: str) -> int:
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "mode": "lora", "env": FINAL_ENV}
    t_wall, rc = time.perf_counter(), 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        report["raw"] = modal.Function.from_name(APP_NAME, "niah_probe").remote()
        report["measurements"] = niah_measurements(report["raw"]["niah"])
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = HERE / "artifacts" / "probe_lora_long.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
    return rc


def ab_measurements(res: dict[str, dict]) -> dict:
    m: dict[str, Any] = {}
    for arm, v in res.items():
        if "sib80" not in v:
            continue
        h = v["sib80"]["ttft_hits_s"]
        m[f"ttft_sib1_s.80k.{arm}"] = h[0]
        m[f"ttft_hit_median_s.80k.{arm}"] = pct(h[1:], .5)
        m[f"ttft_p95_s.prefix_hit.80k.{arm}"] = pct(h, .95)
        m[f"kv_tokens.128k.{arm}"] = v["boot"]["kv_tokens"]
        for key, lat in v["latency"].items():
            lname, a = key.split(".")
            m[f"ttft_p95_s.warm.{lname}.{arm}.{a}"] = lat["ttft_p95_s"]
            m[f"itl_p50_ms.{lname}.{arm}.{a}"] = lat["itl_p50_ms"]
        if arm.startswith("fp8-") and "sib80" in res.get("fp8", {}):
            par = parity(v["parity"], res["fp8"]["parity"])
            m[f"top1_agree.{arm}_vs_fp8"] = par["top1_agree"]
            m[f"mean_abs_dlogprob.{arm}_vs_fp8"] = par["mean_abs_dlogprob"]
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in m.items()}


def run_ab(job: dict, launched: str, arms: list[str]) -> int:
    art = HERE / "artifacts"
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "mode": "ab", "arms": arms}
    t_wall = time.perf_counter()
    rc = 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        prompts = _parity_prompts()
        calls = {a: (modal.Function.from_name(APP_NAME, "ab_probe_patch").spawn(prompts) if a == "fp8-pmu-patch"
                     else modal.Function.from_name(APP_NAME, "ab_probe").spawn(a, prompts)) for a in arms}
        for a, c in calls.items():
            try:
                report[a] = c.get(timeout=1900)
            except Exception:
                import traceback

                report[a] = {"error": traceback.format_exc()[-3000:]}
                rc = 1
        report["measurements"] = ab_measurements({a: report[a] for a in arms if isinstance(report.get(a), dict)})
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = art / "probe_ab_80k.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
    return rc


def be_measurements(res: dict[str, dict]) -> dict:
    ctl = res["fp8-fi"]
    m: dict[str, Any] = {}
    for arm, v in res.items():
        if "latency" not in v:
            continue
        m[f"kv_tokens.128k.{arm}"] = v["boot"]["kv_tokens"]
        m[f"ttft_p95_s.prefix_hit.80k.{arm}.base"] = v["prefix_80k"]["ttft_hit_p95_s"]
        m[f"ttft_hit_median_s.80k.{arm}"] = pct(v["prefix_80k"]["ttft_hits_s"], .5)
        if arm != "fp8-fi":
            par = parity(v["parity"], ctl["parity"])
            m[f"top1_agree.{arm}_vs_fp8fi"] = par["top1_agree"]
            m[f"mean_abs_dlogprob.{arm}_vs_fp8fi"] = par["mean_abs_dlogprob"]
        for key, lat in v["latency"].items():
            lname, a = key.split(".")
            m[f"ttft_p95_s.warm.{lname}.{arm}.{a}"] = lat["ttft_p95_s"]
            m[f"itl_p50_ms.{lname}.{arm}.{a}"] = lat["itl_p50_ms"]
            m[f"itl_p95_ms.{lname}.{arm}.{a}"] = lat["itl_p95_ms"]
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in m.items()}


def choose_be(m: dict) -> dict:
    """Regla preregistrada de G3-128K-FP8-BE: entre fp8-triton y fp8-patch que pasan todos los checks, el de menor TTFT p95
    con caché a 80k."""
    ok = []
    for arm in ("fp8-triton", "fp8-patch"):
        try:
            if (m[f"ttft_p95_s.prefix_hit.80k.{arm}.base"] <= 1 and m[f"itl_p50_ms.128k.{arm}.base"] <= 40
                    and m[f"itl_p95_ms.128k.{arm}.base"] <= 100 and m[f"ttft_p95_s.warm.128k.{arm}.base"] <= 60
                    and m[f"ttft_p95_s.warm.128k.{arm}.lora"] <= 60 and m[f"kv_tokens.128k.{arm}"] >= 262144
                    and m[f"top1_agree.{arm}_vs_fp8fi"] >= 0.97 and m[f"mean_abs_dlogprob.{arm}_vs_fp8fi"] <= 0.1):
                ok.append(arm)
        except KeyError:
            continue
    return {"passed": ok, "chosen": min(ok, key=lambda a: m[f"ttft_p95_s.prefix_hit.80k.{a}.base"]) if ok else None}


def run_be(job: dict, launched: str, arms: list[str]) -> int:
    art = HERE / "artifacts"
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "mode": "be", "arms": arms}
    t_wall = time.perf_counter()
    rc = 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        prompts = _parity_prompts()
        calls = {}
        for a in arms:
            if a == "fp8-patch":
                calls[a] = modal.Function.from_name(APP_NAME, "be_probe_patch").spawn(prompts)
            else:
                calls[a] = modal.Function.from_name(APP_NAME, "be_probe").spawn(a, prompts)
        for a, c in calls.items():
            try:
                report[a] = c.get(timeout=1600)
            except Exception:
                import traceback

                report[a] = {"error": traceback.format_exc()[-3000:]}
                rc = 1
        if "latency" in report.get("fp8-fi", {}):
            report["measurements"] = be_measurements({a: report[a] for a in arms if isinstance(report.get(a), dict)})
            report["choice"] = choose_be(report["measurements"])
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = art / "probe_fp8_backend.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
        print(json.dumps(report.get("choice"), indent=1))
    return rc


def new800(seed: int = 1234) -> list[dict]:
    """Ítems MC de gen_pack NO usados en short400: los 400 restantes de headqa_es + medmcqa y los 400 de mmlu_prox_es."""
    used = {it["id"] for it in short400(seed)}
    rows = [json.loads(l) for l in (REPO / "b3_5_qwen4_ladder" / "data" / "gen_pack.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return sorted((r for r in rows if r["kind"] == "mc" and r["suite"] in ("headqa_es", "medmcqa", "mmlu_prox_es") and r["id"] not in used),
                  key=lambda r: r["id"])


def decode_load(r: "Runner", levels=(1, 4, 8), L: int = 8192) -> dict:
    """Decodificación concurrente: c peticiones de L tokens distintos a la vez, 256 tokens cada una. ITL por token y usuario
    (p50/p95) y tokens/s agregados de decodificación (tokens tras el 1.er token / ventana desde el 1.er token más temprano)."""
    res, seed = {}, 7_000_000
    for c in levels:
        seed += 100
        jobs = [(r.long_prompt(L - PROMPT_MARGIN, seed + i), "base", OUT_TOKENS, 0.0) for i in range(c)]
        t0 = time.perf_counter()
        outs = r._parallel(jobs)
        itl = [x for o in outs for x in (o.get("itl_ms") or [])]
        firsts = [t0 + o["ttft_s"] for o in outs if o.get("ttft_s") is not None]
        ends = [t0 + o["total_s"] for o in outs if o.get("total_s") is not None]
        toks = sum((o.get("completion_tokens") or 1) - 1 for o in outs)
        res[str(c)] = {"itl_p50_ms": pct(itl, .5), "itl_p95_ms": pct(itl, .95),
                       "agg_decode_tok_s": toks / (max(ends) - min(firsts)) if firsts and ends else None}
        print(f"[load] c={c} " + json.dumps(res[str(c)]), flush=True)
    return res


@app.function(image=image, volumes={MNT: vol}, gpu="L4", timeout=1500, max_containers=3)
def acc_probe(variant: str, items: list[dict], parity_prompts: list[list[dict]]) -> dict:
    """Fase 3f: 800 ítems nuevos; fp8 añade latencia a 128k y chat a 80k; ctl y MTP 2 añaden decodificación concurrente."""
    v = SCHED_VARIANTS[variant]
    r = Runner()
    out: dict[str, Any] = {"variant": variant}
    try:
        out["boot"] = r.start(131072, "auto", v["retention"], v["extra"] + MEASURE_FLAGS)
        out["parity"] = r.parity_outputs(parity_prompts)
        t0 = time.perf_counter()
        out["answers"] = r.answers(items)
        out["answers_s"] = round(time.perf_counter() - t0, 1)
        if variant.startswith("fp8"):
            out["prefix_80k"] = r.prefix(80000 + PROMPT_MARGIN)
            out["latency"] = r.latency({"128k": 131072}, {"base": "base", "lora": "lora_finanzas_sft"}, reps=4)
        else:
            out["load"] = decode_load(r)
        return out
    finally:
        r.stop()


def acc_delta(items: list[dict], a: list[str], b: list[str]) -> dict:
    sys.path.insert(0, str(REPO / "b3_5_qwen4_ladder"))
    sys.path.insert(0, str(REPO / "b3_5_qwen4_ladder" / "scripts"))
    import numpy as np
    from ladder.paired_stats import paired_bootstrap_macro
    from score_gen import extract_mc_letter

    def sc(ans: list[str]) -> dict:
        o: dict[str, list[int]] = {}
        for it, x in zip(items, ans, strict=True):
            o.setdefault(it["suite"], []).append(int(extract_mc_letter(x, it["extra"].get("n_options", 10)) == it["gold"]))
        return {k: np.array(v) for k, v in o.items()}
    sa, sb = sc(a), sc(b)
    bt = paired_bootstrap_macro(sa, sb)
    return {"delta": bt["delta"], "ci_low": bt["ci_low"], "ci_high": bt["ci_high"],
            "acc_a": 100.0 * float(np.mean(np.concatenate(list(sa.values())))),
            "acc_b": 100.0 * float(np.mean(np.concatenate(list(sb.values()))))}


def acc_measurements(res: dict[str, dict], items: list[dict]) -> dict:
    ctl, f8, mtp = res["dec-ctl"], res["fp8-b4352"], res["dec-mtp2"]
    m: dict[str, Any] = {}
    for name, arm in (("fp8", f8), ("mtp2", mtp)):
        if "answers" not in arm:
            continue
        d = acc_delta(items, arm["answers"], ctl["answers"])
        m[f"delta_acc_ci95_low.{name}-bf16.new800"] = d["ci_low"]
        m[f"delta_acc.{name}-bf16.new800"] = d["delta"]
        m[f"acc.new800.{name}"] = d["acc_a"]
        m["acc.new800.bf16"] = d["acc_b"]
    if "latency" in f8:
        m["kv_tokens.128k.fp8"] = f8["boot"]["kv_tokens"]
        m["ttft_p95_s.prefix_hit.80k.fp8.base"] = f8["prefix_80k"]["ttft_hit_p95_s"]
        for key, lat in f8["latency"].items():
            lname, a = key.split(".")
            m[f"ttft_p95_s.warm.{lname}.fp8.{a}"] = lat["ttft_p95_s"]
            m[f"itl_p50_ms.{lname}.fp8.{a}"] = lat["itl_p50_ms"]
            m[f"itl_p95_ms.{lname}.fp8.{a}"] = lat["itl_p95_ms"]
    for name, arm in (("ctl", ctl), ("mtp2", mtp)):
        for c, x in (arm.get("load") or {}).items():
            m[f"itl_p50_ms.c{c}.8k.{name}"] = x["itl_p50_ms"]
            m[f"itl_p95_ms.c{c}.8k.{name}"] = x["itl_p95_ms"]
            m[f"agg_decode_tok_s.c{c}.8k.{name}"] = x["agg_decode_tok_s"]
    if "agg_decode_tok_s.c8.8k.mtp2" in m and m.get("agg_decode_tok_s.c8.8k.ctl"):
        m["agg_decode_ratio.c8.mtp2_vs_ctl"] = m["agg_decode_tok_s.c8.8k.mtp2"] / m["agg_decode_tok_s.c8.8k.ctl"]
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in m.items()}


def run_acc(job: dict, launched: str) -> int:
    art = HERE / "artifacts"
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "mode": "acc"}
    t_wall = time.perf_counter()
    rc = 0
    items = new800()
    report["items_ids"] = [it["id"] for it in items]
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        fn = modal.Function.from_name(APP_NAME, "acc_probe")
        prompts = _parity_prompts()
        calls = {a: fn.spawn(a, items, prompts) for a in ACC_ARMS}
        for a, c in calls.items():
            try:
                report[a] = c.get(timeout=1600)
            except Exception:
                import traceback

                report[a] = {"error": traceback.format_exc()[-3000:]}
                rc = 1
        if "answers" in report.get("dec-ctl", {}):
            report["measurements"] = acc_measurements({a: report[a] for a in ACC_ARMS}, items)
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = art / "probe_acc_new800.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
        print(json.dumps(report.get("measurements"), indent=1))
    return rc


@app.function(image=image, volumes={MNT: vol}, gpu="L4", timeout=1500, max_containers=4)
def dec_probe(variant: str, parity_prompts: list[list[dict]]) -> dict:
    """Fase 3e: latencia a 8k/32k/128k (base y LoRA, ITL por token), paridad del 1.er token y salidas voraces de 128 tokens."""
    v = SCHED_VARIANTS[variant]
    r = Runner()
    out: dict[str, Any] = {"variant": variant}
    try:
        out["boot"] = r.start(131072, "auto", v["retention"], v["extra"] + MEASURE_FLAGS)
        log = Path(VLLM_LOG).read_text(errors="replace")
        out["spec_log_lines"] = [l[-300:] for l in log.splitlines() if re.search(r"(specul|mtp|replayssm|acceptance)", l, re.I)][-12:]
        out["parity"] = r.parity_outputs(parity_prompts)
        out["greedy"] = []
        for msgs in parity_prompts[:20]:
            s_ = r.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            out["greedy"].append(r.stream(r.tok.encode(s_, add_special_tokens=False), "base", max_tokens=128)["text"])
        out["latency"] = r.latency({"8k": 8192, "32k": 32768, "128k": 131072}, {"base": "base", "lora": "lora_finanzas_sft"}, reps=4)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10) as m:
                out["spec_metrics"] = [l for l in m.read().decode().splitlines() if "spec_decode" in l and not l.startswith("#")][:20]
        except Exception as e:
            out["spec_metrics"] = [repr(e)]
        return out
    finally:
        r.stop()


def dec_measurements(res: dict[str, dict]) -> dict:
    ctl = res["dec-ctl"]
    m: dict[str, Any] = {}
    for arm, v in res.items():
        if "latency" not in v:
            continue
        par = parity(ctl["parity"], v["parity"])
        m[f"greedy_match.{arm}_vs_ctl"] = sum(a == b for a, b in zip(ctl["greedy"], v["greedy"])) / len(ctl["greedy"])
        m[f"top1_agree.{arm}_vs_ctl"] = par["top1_agree"]
        for key, lat in v["latency"].items():
            lname, a = key.split(".")
            m[f"ttft_p95_s.warm.{lname}.{arm}.{a}"] = lat["ttft_p95_s"]
            m[f"itl_p50_ms.{lname}.{arm}.{a}"] = lat["itl_p50_ms"]
            m[f"itl_p95_ms.{lname}.{arm}.{a}"] = lat["itl_p95_ms"]
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in m.items()}


def choose_dec(m: dict) -> dict:
    """Regla preregistrada de G3-128K-DEC (PLAN.md): entre los brazos no control que pasan todos los checks, el de menor ITL p50
    a 128k base."""
    ok = []
    for arm in DEC_ARMS[1:]:
        try:
            if (m[f"itl_p50_ms.128k.{arm}.base"] <= 40 and m[f"itl_p95_ms.128k.{arm}.base"] <= 100
                    and m[f"itl_p50_ms.128k.{arm}.lora"] <= 50 and m[f"ttft_p95_s.warm.128k.{arm}.base"] <= 60
                    and m[f"ttft_p95_s.warm.128k.{arm}.lora"] <= 60 and m[f"top1_agree.{arm}_vs_ctl"] >= 0.97
                    and m[f"greedy_match.{arm}_vs_ctl"] >= 0.9):
                ok.append(arm)
        except KeyError:
            continue
    best = min(ok, key=lambda a: m[f"itl_p50_ms.128k.{a}.base"]) if ok else None
    return {"passed": ok, "chosen": best}


def run_dec(job: dict, launched: str) -> int:
    art = HERE / "artifacts"
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "mode": "dec"}
    t_wall = time.perf_counter()
    rc = 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        fn = modal.Function.from_name(APP_NAME, "dec_probe")
        prompts = _parity_prompts()
        calls = {a: fn.spawn(a, prompts) for a in DEC_ARMS}
        for a, c in calls.items():
            try:
                report[a] = c.get(timeout=1600)
            except Exception:
                import traceback

                report[a] = {"error": traceback.format_exc()[-3000:]}
                rc = 1
        if "latency" in report.get("dec-ctl", {}):
            report["measurements"] = dec_measurements({a: report[a] for a in DEC_ARMS})
            report["choice"] = choose_dec(report["measurements"])
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = art / "probe_dec_128k.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
        print(json.dumps(report.get("choice"), indent=1))
    return rc


def warn_lines(log: str) -> list[str]:
    """Avisos de que LoRA, la caché de prefijo o el KV fp8 quedan desactivados o no soportados (definición de fp8_boot_ok).
    Ignora las rutas HTTP desactivadas y otros avisos ajenos a las tres opciones."""
    bad = re.compile(r"(disabl|not supported|unsupported|fall(ing)? back|ignor)", re.I)
    topic = re.compile(r"(lora|prefix.cach|kv.cache.dtype|fp8)", re.I)
    return [l[-300:] for l in log.splitlines() if bad.search(l) and topic.search(l) and "Route:" not in l][-20:]


def short400(seed: int = 1234) -> list[dict]:
    """400 ítems cortos fijos de headqa_es + medmcqa (gen_pack de B3.5, semilla 1234): definición de gates.json."""
    rows = [json.loads(l) for l in (REPO / "b3_5_qwen4_ladder" / "data" / "gen_pack.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pool = [r for r in rows if r["suite"] in ("headqa_es", "medmcqa")]
    return sorted(random.Random(seed).sample(pool, 400), key=lambda r: r["id"])


def fp8_measurements(bf: dict, f8: dict, items: list[dict]) -> dict:
    sys.path.insert(0, str(REPO / "b3_5_qwen4_ladder"))
    sys.path.insert(0, str(REPO / "b3_5_qwen4_ladder" / "scripts"))
    import numpy as np
    from ladder.paired_stats import paired_bootstrap_macro
    from score_gen import extract_mc_letter

    def scores(ans: list[str]) -> dict:
        out: dict[str, list[int]] = {}
        for it, a in zip(items, ans, strict=True):
            out.setdefault(it["suite"], []).append(int(extract_mc_letter(a, it["extra"].get("n_options", 10)) == it["gold"]))
        return {k: np.array(v) for k, v in out.items()}
    s8, sb = scores(f8["answers"]), scores(bf["answers"])
    boot = paired_bootstrap_macro(s8, sb)
    par = parity(f8["parity"], bf["parity"])
    w = [k for k, v in LEN_ALL.items() if v == f8["window"]][0]
    m = {"fp8_boot_ok": int(bool(f8["boot"].get("kv_tokens")) and not f8["warn_lines"]),
         "prefix_caching_active.fp8": int(f8["prefix_32k"]["prefix_hit_ratio"] <= 0.25),
         "lora_differs.fp8": lora_differs(f8["lora_top5"]),
         "top1_agree.fp8_vs_bf16": par["top1_agree"], "mean_abs_dlogprob.fp8_vs_bf16": par["mean_abs_dlogprob"],
         "delta_acc_ci95_low.fp8-bf16.short400": boot["ci_low"], "delta_acc.fp8-bf16.short400": boot["delta"],
         "acc.short400.fp8": 100.0 * float(np.mean(np.concatenate(list(s8.values())))),
         "acc.short400.bf16": 100.0 * float(np.mean(np.concatenate(list(sb.values())))),
         f"kv_tokens.{w}.fp8": f8["boot"]["kv_tokens"], f"kv_tokens.{w}.bf16_same_day": bf["boot"]["kv_tokens"],
         f"cold_boot_s.{w}.fp8": f8["boot"]["cold_boot_s"],
         "prefix_hit_ratio.32k.fp8": f8["prefix_32k"]["prefix_hit_ratio"],
         "ttft_p95_s.prefix_hit.80k.fp8.base": f8["prefix_80k"]["ttft_hit_p95_s"]}
    for key, v in f8["latency"].items():
        lname, arm = key.split(".")
        m[f"ttft_p95_s.warm.{lname}.fp8.{arm}"] = v["ttft_p95_s"]
        m[f"itl_p50_ms.{lname}.fp8.{arm}"] = v["itl_p50_ms"]
        m[f"itl_p95_ms.{lname}.fp8.{arm}"] = v["itl_p95_ms"]
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}


def run_fp8(job: dict, launched: str, only_fp8: bool = False) -> int:
    art = HERE / "artifacts"
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "mode": "fp8", "variant": "fair-a2304"}
    t_wall = time.perf_counter()
    rc = 0
    items, prompts = short400(), _parity_prompts()
    report["items_ids"] = [it["id"] for it in items]
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        fn = modal.Function.from_name(APP_NAME, "fp8_probe")
        prev = art / "probe_128k_fp8_try1.json"
        reuse = only_fp8 and prev.exists() and "answers" in json.loads(prev.read_text(encoding="utf-8")).get("bf16", {})
        if reuse:  # el brazo bf16 del mismo día ya está medido: no se repite
            report["bf16"] = json.loads(prev.read_text(encoding="utf-8"))["bf16"]
            report["bf16_from"] = prev.name
        calls = {} if reuse else {"bf16": fn.spawn("auto", 131072, items, prompts, False)}
        calls["fp8"] = fn.spawn("fp8", 131072, items, prompts, True)
        for k, c in calls.items():
            try:
                report[k] = c.get(timeout=1900)
            except Exception:
                import traceback

                report[k] = {"error": traceback.format_exc()[-3000:]}
                rc = 1
        if "answers" in report.get("bf16", {}) and "latency" in report.get("fp8", {}):
            report["measurements"] = fp8_measurements(report["bf16"], report["fp8"], items)
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = art / "probe_128k_fp8.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
        print(json.dumps(report.get("measurements"), indent=1))
    return rc


# ---------------------------------------------------------------- cliente local
def _parity_prompts(n: int = 50, seed: int = 1234) -> list[list[dict]]:
    rows = [json.loads(l) for l in (REPO / "b3_5_qwen4_ladder" / "data" / "gen_pack.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    short = [r for r in rows if len(r["messages"][0]["content"]) < 2000]
    return [r["messages"] for r in random.Random(seed).sample(short, n)]


def measurements(m: dict, ref: dict, restores: list[dict]) -> dict:
    w = m["wname"]
    par = parity(ref["parity"], m["parity"])
    out = {f"cold_boot_s.{w}": m["boot"]["cold_boot_s"], f"kv_tokens.{w}": m["boot"]["kv_tokens"],
           f"top1_agree.8k_vs_{w}": par["top1_agree"], f"mean_abs_dlogprob.8k_vs_{w}": par["mean_abs_dlogprob"],
           f"lora_differs.{w}": lora_differs(m["lora_top5"]), f"prefix_hit_ratio.{w}": m["prefix"]["prefix_hit_ratio"],
           f"ttft_p95_s.prefix_hit.{w}.base": m["prefix"]["ttft_hit_p95_s"], "kv_tokens.8k": ref["boot"]["kv_tokens"]}
    if "prefix_80k" in m:
        out["ttft_p95_s.prefix_hit.80k.base"] = m["prefix_80k"]["ttft_hit_p95_s"]
    if "grow" in m:
        out[f"ttft_p95_s.grow.{w}.base"] = m["grow"]["ttft_p95_s"]
        out[f"cached_ratio.grow.{w}"] = m["grow"]["cached_ratio_mean"]
    for key, v in m["latency"].items():
        lname, arm = key.split(".")
        out[f"ttft_p95_s.warm.{lname}.{arm}"] = v["ttft_p95_s"]
        out[f"itl_p50_ms.{lname}.{arm}"] = v["itl_p50_ms"]
        out[f"itl_p95_ms.{lname}.{arm}"] = v["itl_p95_ms"]
    ok_restores = [r for r in restores if r.get("restored_from_snapshot") and not r.get("nan")]
    out[f"gpu_snapshot_supported.{w}"] = int(len(ok_restores) == 3 and len({r["task_id"] for r in restores}) == 3)
    if restores:
        out[f"snapshot_restore_s.{w}"] = sum(r["client_s"] for r in restores) / len(restores)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--mode", choices=["window", "cache", "sched", "fp8", "sib", "dec", "acc", "be", "ab", "3i", "final", "lora"], default="window")
    ap.add_argument("--retention", type=int, default=2048)
    ap.add_argument("--only-retention", action="store_true", help="solo el brazo con retention interval (reintento)")
    ap.add_argument("--variants", default="", help="modo sched: variantes separadas por comas")
    ap.add_argument("--out", default="probe_sched.json")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / "infra" / "modal-train"))
    import modal_budget as B

    job = B.load_job(a.job)
    errs = B.validate_job(job) + B.preflight_matches(job) + B.credit_check(job, B.month_key())
    if errs:
        print("NO SE LANZA:\n  " + "\n  ".join(errs))
        return 2
    if (int(job["env"]["B9_WINDOW"]) != WINDOW or job["env"].get("B9_KV_DTYPE", "auto") != KV_DTYPE
            or job["env"].get("B9_VARIANT", "") != VARIANT):
        print(f"NO SE LANZA: exporta B9_WINDOW={job['env']['B9_WINDOW']} B9_KV_DTYPE={job['env'].get('B9_KV_DTYPE', 'auto')} "
              f"B9_VARIANT={job['env'].get('B9_VARIANT', '')} (el job lo exige)")
        return 2
    launched = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    B.ledger_append({"month": B.month_key(), "job": job["name"], "gpu": job["gpu"], "worst_case_usd": B.worst_case_usd(job),
                     "launched": launched, "note": "B3.9 sonda aislada; actual_usd pendiente del panel"})
    art = HERE / "artifacts"
    art.mkdir(exist_ok=True)
    if a.mode == "cache":
        return run_cache(job, launched, a.retention, a.only_retention)
    if a.mode == "lora":
        return run_niah(job, launched)
    if a.mode == "final":
        return run_final(job, launched)
    if a.mode == "3i":
        return run_3i(job, launched, [v for v in a.variants.split(",") if v] or list(ARMS_3i))
    if a.mode == "ab":
        return run_ab(job, launched, [v for v in a.variants.split(",") if v] or list(AB_ARMS))
    if a.mode == "be":
        return run_be(job, launched, [v for v in a.variants.split(",") if v] or ["fp8-fi", "fp8-triton", "fp8-patch"])
    if a.mode == "acc":
        return run_acc(job, launched)
    if a.mode == "dec":
        return run_dec(job, launched)
    if a.mode == "sib":
        return run_sib(job, launched, a.variants or "fair-b4608")
    if a.mode == "fp8":
        return run_fp8(job, launched, a.only_retention)
    if a.mode == "sched":
        return run_sched(job, launched, [v for v in a.variants.split(",") if v] or None, a.out)
    prompts = _parity_prompts()
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "window": WINDOW, "kv_dtype": KV_DTYPE}
    t_wall = time.perf_counter()
    rc = 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        ref_call = modal.Function.from_name(APP_NAME, "reference_8k").spawn(prompts)
        probe = modal.Cls.from_name(APP_NAME, "WindowProbe")()
        t0 = time.perf_counter()
        m = probe.measure.remote(prompts)
        report["measure_call_s"] = round(time.perf_counter() - t0, 1)
        report["raw"] = m
        restores = []
        for i in range(3):
            time.sleep(5)
            t0 = time.perf_counter()
            r = probe.restore_ping.remote()
            r["client_s"] = round(time.perf_counter() - t0, 3)
            restores.append(r)
            print(f"[restore {i + 1}] client_s={r['client_s']} restored={r['restored_from_snapshot']} nan={r['nan']}", flush=True)
        report["restores"] = restores
        ref = ref_call.get(timeout=1500)
        report["reference_8k"] = ref
        report["measurements"] = measurements(m, ref, restores)
    except Exception as e:  # parar tras un fallo (AGENTS.md §5.10): se guarda lo que haya y se para la app
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = art / f"probe_{[k for k, v in LEN_ALL.items() if v == WINDOW][0]}{'_fp8' if KV_DTYPE != 'auto' else ''}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
        if "measurements" in report:
            print(json.dumps(report["measurements"], indent=1))
    return rc


def run_cache(job: dict, launched: str, retention: int, only_retention: bool = False) -> int:
    art = HERE / "artifacts"
    art.mkdir(exist_ok=True)
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "window": WINDOW, "mode": "cache"}
    t_wall = time.perf_counter()
    rc = 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        fn = modal.Function.from_name(APP_NAME, "cache_probe")
        calls = {"retention": fn.spawn(retention)} if only_retention else {"default": fn.spawn(0), "retention": fn.spawn(retention)}
        for k, c in calls.items():
            try:
                report[k] = c.get(timeout=1800)
            except Exception:
                import traceback

                report[k] = {"error": traceback.format_exc()}
                rc = 1
        d, rt = report.get("default", {}), report["retention"]
        meas = {}
        if "chat" in d:
            meas["ttft_p95_s.chat_turn.32k.base"] = d["chat"]["ttft_p95_later_s"]
            meas["ttft_p95_s.sibling.32k.base.default"] = d["siblings"]["ttft_hit_p95_s"]
            meas["kv_tokens.32k"] = d["boot"]["kv_tokens"]
        if "siblings" in rt:
            meas["ttft_p95_s.sibling.32k.base.ret"] = rt["siblings"]["ttft_hit_p95_s"]
            meas["kv_tokens.32k.ret"] = rt["boot"]["kv_tokens"]
            meas["retention_interval"] = rt["retention"]
        report["measurements"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in meas.items()}
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = art / ("probe_32k_retention.json" if only_retention else "probe_32k_cache.json")
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
        print(json.dumps(report.get("measurements"), indent=1))
    return rc


def run_sched(job: dict, launched: str, variants: list[str] | None = None, out_name: str = "probe_sched.json") -> int:
    art = HERE / "artifacts"
    report: dict[str, Any] = {"job": job["name"], "launched": launched, "app": APP_NAME, "window": WINDOW, "mode": "sched"}
    t_wall = time.perf_counter()
    rc = 0
    try:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
        fn = modal.Function.from_name(APP_NAME, "sched_probe")
        calls = {k: fn.spawn(k) for k in (variants or ["prod", "mnbt8k", "fair", "junction"])}
        res = {}
        for k, c in calls.items():
            try:
                report[k] = c.get(timeout=1000)
                res[k] = report[k]["scen"]
            except Exception:
                import traceback

                report[k] = {"error": traceback.format_exc()[-3000:]}
                rc = 1
        report["choice"] = choose_variant(res)
    except Exception:
        import traceback

        report["error"] = traceback.format_exc()
        rc = 1
        print(report["error"], flush=True)
    finally:
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)
        report["client_wall_s"] = round(time.perf_counter() - t_wall, 1)
        out = art / out_name
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"artefacto: {out.relative_to(REPO)}")
        print(json.dumps(report.get("choice"), indent=1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
