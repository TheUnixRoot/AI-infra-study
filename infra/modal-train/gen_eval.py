#!/usr/bin/env python3
"""Harness unificado del carril generativo (B3.5 PLAN §2): vLLM offline FP8 sobre data/gen_pack.jsonl.

Mismo motor (vLLM imagen fijada), misma cuantizacion (--quantization fp8) y mismo muestreo por `kind` (gen_pack_header.json)
en todos los peldanos (0, 1b, 1c, 2, 0+, 3A, 3B, control). Reanudable por id si hay preemption en Modal.

Prechecks obligatorios antes de generar (s0_context.json / jobs/gen_eval_1b.json):
  - KV-20B: mide KV libre del motor y aborta (rc=4) si < --kv-min-gib (gate G-S0-vllm exige >= 8 GiB).
  - PLE-RAM: registra memoria del host (/proc/meminfo) antes/despues de cargar el modelo.
  - VISION: intenta limit_mm_per_prompt={"image":0,"video":0} y registra si redujo memoria / fue aceptado.

  python gen_eval.py --model <hf_o_vol> --rung 1b --pack /vol/data/gen_pack.jsonl --header /vol/data/gen_pack_header.json
  python gen_eval.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

KV_PATTERNS = [
    (r"Available KV cache memory:\s*([\d.]+)\s*GiB", "kv_gib"),
    (r"GPU KV cache size:\s*([\d,]+)\s*tokens", "kv_tokens"),
]


def parse_kv_from_log(log_text: str) -> dict:
    res: dict = {}
    for pat, key in KV_PATTERNS:
        m = re.search(pat, log_text)
        if not m:
            continue
        if key == "kv_tokens":
            res["kv_tokens"] = int(m.group(1).replace(",", ""))
        else:
            res[key] = float(m.group(1))
    return res


def meminfo_mib() -> dict[str, int]:
    p = Path("/proc/meminfo")
    if not p.is_file():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:")):
            k, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                out[k] = int(parts[0]) // 1024
    return out


def gpu_mem_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def load_pack(pack_path: Path, header_path: Path) -> tuple[list[dict], dict]:
    header = json.loads(header_path.read_text(encoding="utf-8"))
    raw_bytes = pack_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    expected = header.get("pack_sha256")
    if expected and sha != expected:
        raise SystemExit(f"pack_sha256 no coincide: {sha[:12]} != {expected[:12]}")
    items = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    if header.get("items") is not None and len(items) != int(header["items"]):
        raise SystemExit(f"numero de items {len(items)} != {header['items']}")
    return items, header


def load_done_ids(out_path: Path) -> set[str]:
    if not out_path.is_file():
        return set()
    done: set[str] = set()
    with open(out_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["id"])
            except Exception:  # noqa: BLE001
                continue
    return done


def group_by_profile(items: list[dict], header: dict) -> list[tuple[str, dict, list[dict]]]:
    by_kind = header["sampling_by_kind"]
    profiles = header["sampling"]
    buckets: dict[str, list[dict]] = {}
    for it in items:
        prof = by_kind[it["kind"]]
        buckets.setdefault(prof, []).append(it)
    return [(prof, profiles[prof], buckets[prof]) for prof in sorted(buckets)]


class _LogTee(logging.Handler):
    def __init__(self, buf: io.StringIO):
        super().__init__()
        self.buf = buf

    def emit(self, record: logging.LogRecord) -> None:
        self.buf.write(self.format(record) + "\n")


class _FdTee:
    """Captura fd 1 y 2 (incluye subprocesos EngineCore de vLLM V1) manteniendo la salida en vivo sin fugas de fd."""

    def __init__(self):
        self.chunks: list[bytes] = []
        self._saved: dict[int, int] = {}
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._closed = False

    def __enter__(self):
        for fd in (1, 2):
            try:
                orig = os.dup(fd)
                r_fd, w_fd = os.pipe()
                os.dup2(w_fd, fd)
                os.close(w_fd)
                self._saved[fd] = orig

                def _pump(rf=r_fd, std_fd=fd, dst=orig):
                    try:
                        while True:
                            data = os.read(rf, 4096)
                            if not data:
                                break
                            self.chunks.append(data)
                            with self._lock:
                                target = std_fd if self._closed else dst
                                try:
                                    os.write(target, data)
                                except OSError:
                                    pass
                    except OSError:
                        pass
                    finally:
                        os.close(rf)

                t = threading.Thread(target=_pump, daemon=True)
                t.start()
                self._threads.append(t)
            except OSError:
                pass
        return self

    def __exit__(self, *_):
        sys.stdout.flush()
        sys.stderr.flush()
        with self._lock:
            self._closed = True
            for fd, orig in self._saved.items():
                try:
                    os.dup2(orig, fd)
                    os.close(orig)
                except OSError:
                    pass
        for t in self._threads:
            t.join(timeout=0.5)

    def text(self) -> str:
        return b"".join(self.chunks).decode("utf-8", errors="replace")


def _kv_from_engine(llm) -> dict:
    """Fallback si el log de vLLM no capturo la linea de KV libre."""
    try:
        eng = getattr(llm, "llm_engine", None)
        vcfg = getattr(eng, "vllm_config", None) if eng is not None else None
        ccfg = getattr(vcfg, "cache_config", None) if vcfg is not None else None
        mcfg = getattr(vcfg, "model_config", None) if vcfg is not None else None
        if ccfg is None:
            return {}
        out: dict = {}
        n_blocks = getattr(ccfg, "num_gpu_blocks", None)
        bsize = getattr(ccfg, "block_size", None)
        if n_blocks and bsize:
            out["kv_tokens"] = int(n_blocks) * int(bsize)
        cache_bytes = getattr(ccfg, "cache_size_bytes", None) or getattr(eng, "cache_size_bytes", None)
        if cache_bytes:
            out["kv_gib"] = round(float(cache_bytes) / (1 << 30), 3)
        elif mcfg is not None and "kv_tokens" in out:
            n_layers = getattr(mcfg, "get_num_layers", lambda *_: 0)(getattr(vcfg, "parallel_config", None))
            n_kv = getattr(mcfg, "get_num_kv_heads", lambda *_: 0)(getattr(vcfg, "parallel_config", None))
            hdim = getattr(mcfg, "get_head_size", lambda: 0)()
            if n_layers and n_kv and hdim:
                elem_bytes = 1 if str(getattr(ccfg, "cache_dtype", "auto")).startswith("fp8") else 2
                out["kv_gib_est"] = round(out["kv_tokens"] * 2 * n_layers * n_kv * hdim * elem_bytes / (1 << 30), 3)
        return out
    except Exception:  # noqa: BLE001
        return {}


def filter_pack_suites(items: list[dict], suites_csv: str | None) -> list[dict]:
    if not suites_csv:
        return items
    wanted = {s.strip() for s in suites_csv.split(",") if s.strip()}
    return [it for it in items if it.get("suite") in wanted]


def run_vllm(args: argparse.Namespace) -> int:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    items, header = load_pack(args.pack, args.header)
    items = filter_pack_suites(items, args.suites)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(args.out)
    pending = [it for it in items if it["id"] not in done]
    print(f"[gen_eval] rung={args.rung} total={len(items)} ya_hechos={len(done)} pendientes={len(pending)}", flush=True)

    mm_limit = None
    if args.limit_mm_per_prompt and args.limit_mm_per_prompt.lower() != "none":
        mm_limit = json.loads(args.limit_mm_per_prompt)

    lora_req = None
    lora_kwargs: dict = {}
    if args.lora:
        name, _, path = args.lora.partition("=")
        if not path:
            name, path = "adapter", name
        lora_req = LoRARequest(name, 1, path)
        lora_kwargs = {"enable_lora": True, "max_loras": 1, "max_lora_rank": args.max_lora_rank}

    mem_before = meminfo_mib()
    vram_before = gpu_mem_mib()
    log_buf = io.StringIO()
    handler = _LogTee(log_buf)
    vllm_logger = logging.getLogger("vllm")
    vllm_logger.addHandler(handler)
    t_load = time.perf_counter()
    llm_kw: dict = {
        "model": args.model,
        "quantization": args.quantization,
        "trust_remote_code": True,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        **lora_kwargs,
    }
    if args.revision:
        llm_kw["revision"] = args.revision
    limit_mm_applied = False
    with _FdTee() as fd_cap:
        if mm_limit is not None:
            try:
                llm = LLM(**llm_kw, limit_mm_per_prompt=mm_limit)
                limit_mm_applied = True
            except (TypeError, ValueError, RuntimeError) as exc:
                print(f"[gen_eval] limit_mm_per_prompt rechazado ({exc}); reintentando sin flag", flush=True)
                llm = LLM(**llm_kw)
        else:
            llm = LLM(**llm_kw)
    load_s = round(time.perf_counter() - t_load, 2)
    vllm_logger.removeHandler(handler)

    mem_after = meminfo_mib()
    vram_after = gpu_mem_mib()
    kv_info = parse_kv_from_log(log_buf.getvalue() + "\n" + fd_cap.text())
    if "kv_gib" not in kv_info:
        kv_info.update({k: v for k, v in _kv_from_engine(llm).items() if k not in kv_info})
    kv_gib = kv_info.get("kv_gib")
    if kv_gib is None and "kv_gib_est" in kv_info:
        kv_gib = kv_info["kv_gib_est"]
    meta_p = args.out.with_name(args.out.stem + "_meta.json")
    meta = {
        "rung": args.rung,
        "model": args.model,
        "revision": args.revision,
        "lora": args.lora,
        "quantization": args.quantization,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "limit_mm_per_prompt": mm_limit if limit_mm_applied else None,
        "limit_mm_applied": limit_mm_applied,
        "pack_sha256": header.get("pack_sha256"),
        "load_s": load_s,
        "kv": kv_info,
        "kv_free_gb": kv_gib,
        "kv_min_gib": args.kv_min_gib,
        "vram_before_mib": vram_before,
        "vram_after_mib": vram_after,
        "host_mem_before_mib": mem_before,
        "host_mem_after_mib": mem_after,
        "host_mem_delta_mib": (mem_before["MemAvailable"] - mem_after["MemAvailable"])
        if ("MemAvailable" in mem_before and "MemAvailable" in mem_after) else None,
        "vllm_version": sys.modules["vllm"].__version__ if "vllm" in sys.modules else None,
    }
    meta_p.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[gen_eval] precheck KV={kv_gib} GiB (min {args.kv_min_gib}) host_mem_delta_mib={meta['host_mem_delta_mib']}", flush=True)
    if args.kv_min_gib > 0 and (kv_gib is None or kv_gib < args.kv_min_gib):
        raise SystemExit(f"PRECHECK KV FALLIDO: kv_free_gb={kv_gib} < {args.kv_min_gib} GiB (ver {meta_p})")

    t_gen = time.perf_counter()
    with open(args.out, "a", encoding="utf-8", newline="\n") as fh:
        for prof, scfg, group in group_by_profile(pending, header):
            sp = SamplingParams(
                temperature=float(scfg["temperature"]),
                top_p=float(scfg["top_p"]),
                seed=int(scfg["seed"]),
                max_tokens=int(scfg["max_tokens"]),
            )
            ct_kw = {"enable_thinking": bool(scfg.get("enable_thinking", False))}
            for i0 in range(0, len(group), args.batch_size):
                batch = group[i0:i0 + args.batch_size]
                t0 = time.perf_counter()
                outs = llm.chat(
                    [it["messages"] for it in batch],
                    sampling_params=sp,
                    chat_template_kwargs=ct_kw,
                    lora_request=lora_req,
                    use_tqdm=False,
                )
                dt = round(time.perf_counter() - t0, 3)
                for it, o in zip(batch, outs):
                    cand = o.outputs[0]
                    rec = {
                        "id": it["id"],
                        "suite": it["suite"],
                        "kind": it["kind"],
                        "lang": it["lang"],
                        "domain": it["domain"],
                        "rung": args.rung,
                        "profile": prof,
                        "text": cand.text,
                        "finish_reason": cand.finish_reason,
                        "prompt_tokens": len(o.prompt_token_ids or []),
                        "completion_tokens": len(cand.token_ids or []),
                        "batch_s": dt,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                print(f"[gen_eval] {prof}: +{len(batch)} ({i0 + len(batch)}/{len(group)}) {dt:.1f}s", flush=True)
    meta["gen_s"] = round(time.perf_counter() - t_gen, 2)
    meta["generated_this_run"] = len(pending)
    meta_p.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


def selftest() -> int:
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        items = [
            {"id": "a1", "suite": "headqa_es", "kind": "mc", "lang": "es", "domain": "CIENCIA",
             "messages": [{"role": "user", "content": "Q1"}], "gold": "A", "extra": {}},
            {"id": "w1", "suite": "escritura", "kind": "writing", "lang": "es", "domain": "ESCRITURA",
             "messages": [{"role": "user", "content": "W1"}], "gold": "", "extra": {}},
            {"id": "c1", "suite": "humaneval", "kind": "code_humaneval", "lang": "en", "domain": "CODIFICACION",
             "messages": [{"role": "user", "content": "C1"}], "gold": "", "extra": {}},
        ]
        pack = t / "pack.jsonl"
        pack.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
        head = {
            "pack_sha256": hashlib.sha256(pack.read_bytes()).hexdigest(),
            "items": 3,
            "sampling": {
                "default": {"temperature": 0.0, "top_p": 1.0, "seed": 1234, "max_tokens": 384, "enable_thinking": False},
                "code": {"temperature": 0.0, "top_p": 1.0, "seed": 1234, "max_tokens": 768, "enable_thinking": False},
                "writing": {"temperature": 0.7, "top_p": 0.95, "seed": 1234, "max_tokens": 512, "enable_thinking": False},
            },
            "sampling_by_kind": {"mc": "default", "code_humaneval": "code", "writing": "writing"},
        }
        hp = t / "head.json"
        hp.write_text(json.dumps(head), encoding="utf-8")
        loaded, h = load_pack(pack, hp)
        assert len(loaded) == 3 and h["items"] == 3
        out = t / "out.jsonl"
        out.write_text(json.dumps({"id": "a1", "text": "A"}) + "\n", encoding="utf-8")
        done = load_done_ids(out)
        assert done == {"a1"}
        pend = [it for it in loaded if it["id"] not in done]
        grp = group_by_profile(pend, h)
        assert [g[0] for g in grp] == ["code", "writing"]
        kv = parse_kv_from_log("Available KV cache memory: 19.42 GiB\nGPU KV cache size: 120,000 tokens\n")
        assert kv == {"kv_gib": 19.42, "kv_tokens": 120000}
    print("SELFTEST-GEN-EVAL PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--rung", default="1b")
    ap.add_argument("--pack", type=Path, default=Path("/vol/data/gen_pack.jsonl"))
    ap.add_argument("--header", type=Path, default=Path("/vol/data/gen_pack_header.json"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--lora", default=None, help="opcional: nombre=ruta_adaptador")
    ap.add_argument("--max-lora-rank", type=int, default=32)
    ap.add_argument("--quantization", default="fp8")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--kv-min-gib", type=float, default=8.0)
    ap.add_argument("--limit-mm-per-prompt", default='{"image":0,"video":0}')
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--suites", default=None, help="opcional: lista separada por comas para evaluar solo un subconjunto (ej. humaneval,mbpp,finqa)")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.model:
        raise SystemExit("--model requerido")
    if a.out is None:
        a.out = Path(os.environ.get("JOB_DIR", ".")) / f"gen_{a.rung}.jsonl"
    return run_vllm(a)


if __name__ == "__main__":
    sys.exit(main())
