"""Isolated Modal GPU Memory Snapshot Probe for Option B Phase 3 Block 5 (B1 Multi-LoRA on 1x L4).

Strict isolation rules:
- App name: b3-6-micro-llm-snapshot-probe (explicit deploy -> cold restores -> modal app stop on exit; Tasks = 0).
- Volume mount: qwen4-ladder -> /vol; WRITES ONLY under /vol/b3_6/vllm_cache/.
- Zero writes outside AI-infra-study/b3_6_micro_llm_distill/.
"""

import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

APP_NAME = "b3-6-micro-llm-snapshot-probe"
VOLUME_NAME = "qwen4-ladder"
MNT = "/vol"
HF_HOME_B36 = "/vol/b3_6/hf"
VLLM_CACHE_B36 = "/vol/b3_6/vllm_cache"
STUDENT_LOCAL_DIR = "/vol/b3_6/models/Qwen3.5-4B"
LORAS_DIR_B36 = "/vol/b3_6/loras"
RATE_L4_USD_H = 0.74

VLLM_IMAGE_TAG = (
    "vllm/vllm-openai@sha256:"
    "5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"
)

SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACTS_LOCAL = SCRIPT_DIR / "artifacts"
LEDGER_LOCAL = SCRIPT_DIR / "ledger_b.jsonl"
ROUTING_STRICT = ARTIFACTS_LOCAL / "b4_routing_v2.json"
ROUTING_DOMAIN = ARTIFACTS_LOCAL / "b4_routing_v2_domain.json"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

snap_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .dockerfile_commands(
        ['RUN ln -sf "$(command -v python3)" /usr/local/bin/python && python --version']
    )
    .env(
        {
            "HF_HOME": HF_HOME_B36,
            "VLLM_CACHE_ROOT": VLLM_CACHE_B36,
            "TORCHINDUCTOR_CACHE_DIR": f"{VLLM_CACHE_B36}/inductor",
            "TRITON_CACHE_DIR": f"{VLLM_CACHE_B36}/triton",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
            "B36_ACTIVE_LORAS": "lora_finanzas_sft,lora_ciencia,lora_nutricion",
        }
    )
)


def _init_engine_and_warmup(active_loras: list[str], use_sleep: bool = False) -> dict[str, Any]:
    import inspect
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    vol.reload()
    Path(VLLM_CACHE_B36).mkdir(parents=True, exist_ok=True)
    Path(f"{VLLM_CACHE_B36}/inductor").mkdir(parents=True, exist_ok=True)
    Path(f"{VLLM_CACHE_B36}/triton").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(STUDENT_LOCAL_DIR, trust_remote_code=False)
    llm_kwargs: dict[str, Any] = dict(
        model=STUDENT_LOCAL_DIR,
        tokenizer=STUDENT_LOCAL_DIR,
        trust_remote_code=True,
        quantization="fp8",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_lora=True,
        max_loras=max(4, len(active_loras)),
        max_lora_rank=32,
    )
    sig = inspect.signature(LLM.__init__)
    if "limit_mm_per_prompt" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    if use_sleep and ("enable_sleep_mode" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )):
        llm_kwargs["enable_sleep_mode"] = True

    llm = LLM(**llm_kwargs)
    engine_load_s = round(time.perf_counter() - t0, 3)

    reqs = {}
    for idx_a, aname in enumerate(active_loras, start=1):
        apath = str(Path(LORAS_DIR_B36) / aname)
        assert Path(apath, "adapter_model.safetensors").is_file(), f"Missing adapter {apath}"
        reqs[aname] = LoRARequest(aname, idx_a, apath)

    # Warmup base + each LoRA so Triton LoRA kernels & inductor caches populate /vol/b3_6/vllm_cache/
    t_w = time.perf_counter()
    sp = SamplingParams(temperature=0.0, max_tokens=4)
    p_warm = tok.apply_chat_template(
        [{"role": "user", "content": "Responde en una palabra: 2+2="}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    _ = llm.generate([p_warm], sampling_params=sp, use_tqdm=False)
    for aname, req in reqs.items():
        _ = llm.generate([p_warm], sampling_params=sp, lora_request=[req], use_tqdm=False)
    warmup_s = round(time.perf_counter() - t_w, 3)

    vol.commit()

    sleep_s = 0.0
    slept = False
    if use_sleep and hasattr(llm, "sleep"):
        t_sl = time.perf_counter()
        llm.sleep(level=1)
        sleep_s = round(time.perf_counter() - t_sl, 3)
        slept = True

    return {
        "llm": llm,
        "tok": tok,
        "reqs": reqs,
        "engine_load_s": engine_load_s,
        "warmup_s": warmup_s,
        "sleep_s": sleep_s,
        "slept": slept,
        "snap_total_s": round(time.perf_counter() - t0, 3),
        "torch_version": torch.__version__,
    }


def _run_parity_and_ttft(state: dict[str, Any], active_loras: list[str], post_enter_ts: float) -> dict[str, Any]:
    from vllm import SamplingParams

    llm = state["llm"]
    tok = state["tok"]
    reqs = state["reqs"]

    wake_s = 0.0
    if state.get("slept") and hasattr(llm, "wake_up"):
        t_wk = time.perf_counter()
        llm.wake_up()
        wake_s = round(time.perf_counter() - t_wk, 3)
        state["slept"] = False

    fin_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Revenue grew from 100 to 125. Compute exact % growth and write ONLY the number on the last line."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, logprobs=5)
    t_ttft_start = time.perf_counter()
    o_base1 = llm.generate([fin_prompt], sampling_params=sp_1, use_tqdm=False)[0]
    gen_ttft_s = round(time.perf_counter() - t_ttft_start, 4)
    server_cold_to_first_tok_s = round(time.perf_counter() - post_enter_ts, 3)

    sp_short = SamplingParams(temperature=0.0, max_tokens=32, logprobs=5)
    adapters_out: dict[str, Any] = {}
    base_lp = o_base1.outputs[0].logprobs[0] if o_base1.outputs[0].logprobs else {}
    base_top1 = max(base_lp.values(), key=lambda x: x.logprob).decoded_token if base_lp else ""
    base_top1_val = max(x.logprob for x in base_lp.values()) if base_lp else float("nan")
    nan_count = 0 if math.isfinite(base_top1_val) else 1
    adapters_out["base"] = {
        "t0_token": base_top1,
        "t0_logprob": round(float(base_top1_val), 5),
        "sample_32tok": llm.generate([fin_prompt], sampling_params=sp_short, use_tqdm=False)[0].outputs[0].text,
    }

    for aname in active_loras:
        o_a1 = llm.generate([fin_prompt], sampling_params=sp_1, lora_request=[reqs[aname]], use_tqdm=False)[0]
        alp = o_a1.outputs[0].logprobs[0] if o_a1.outputs[0].logprobs else {}
        a_top1 = max(alp.values(), key=lambda x: x.logprob).decoded_token if alp else ""
        a_top1_val = max(x.logprob for x in alp.values()) if alp else float("nan")
        if not math.isfinite(a_top1_val):
            nan_count += 1
        base_id = o_base1.outputs[0].token_ids[0]
        a_logprob_at_base_tok = alp[base_id].logprob if base_id in alp else None
        adapters_out[aname] = {
            "t0_token": a_top1,
            "t0_logprob": round(float(a_top1_val), 5),
            "logprob_shift_on_base_top1": (
                round(float(a_logprob_at_base_tok - base_top1_val), 5)
                if a_logprob_at_base_tok is not None
                else "top5_changed"
            ),
            "sample_32tok": llm.generate([fin_prompt], sampling_params=sp_short, lora_request=[reqs[aname]], use_tqdm=False)[0].outputs[0].text,
        }

    logit_changed = any(
        (adapters_out[a]["t0_token"] != base_top1)
        or (adapters_out[a]["logprob_shift_on_base_top1"] != 0.0)
        for a in active_loras
    )
    return {
        "modal_task_id": os.environ.get("MODAL_TASK_ID", ""),
        "wake_s": wake_s,
        "gen_1tok_s": gen_ttft_s,
        "server_enter_to_first_tok_s": server_cold_to_first_tok_s,
        "nan_count": nan_count,
        "lora_logits_differ_from_base": logit_changed,
        "parity_outputs": adapters_out,
        "snap_init_stats": {
            "engine_load_s": state["engine_load_s"],
            "warmup_s": state["warmup_s"],
            "sleep_s": state["sleep_s"],
            "snap_total_s": state["snap_total_s"],
        },
    }


@app.cls(
    image=snap_image,
    volumes={MNT: vol},
    gpu="L4",
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    single_use_containers=True,
    max_containers=1,
    startup_timeout=600,
    timeout=600,
)
class SnapshotProbeServer:
    @modal.enter(snap=True)
    def build_snapshot(self) -> None:
        raw_l = os.environ.get("B36_ACTIVE_LORAS", "lora_finanzas_sft,lora_ciencia,lora_nutricion")
        self.loras = [x.strip() for x in raw_l.split(",") if x.strip()]
        self.snap_build_task_id = os.environ.get("MODAL_TASK_ID", "")
        self.state = _init_engine_and_warmup(self.loras, use_sleep=False)

    @modal.enter(snap=False)
    def after_restore(self) -> None:
        self.post_enter_ts = time.perf_counter()

    @modal.method()
    def probe(self, call_tag: str) -> dict[str, Any]:
        res = _run_parity_and_ttft(self.state, self.loras, self.post_enter_ts)
        res["call_tag"] = call_tag
        res["mode"] = "gpu_memory_snapshot"
        res["snap_build_task_id"] = getattr(self, "snap_build_task_id", "")
        res["restored_from_snapshot"] = bool(res["modal_task_id"] and res["snap_build_task_id"] != res["modal_task_id"])
        return res


@app.cls(
    image=snap_image,
    volumes={MNT: vol},
    gpu="L4",
    enable_memory_snapshot=False,
    single_use_containers=True,
    max_containers=1,
    startup_timeout=600,
    timeout=600,
)
class ColdCacheFallbackServer:
    @modal.enter()
    def cold_boot(self) -> None:
        self.t_boot_enter = time.perf_counter()
        raw_l = os.environ.get("B36_ACTIVE_LORAS", "lora_finanzas_sft,lora_ciencia,lora_nutricion")
        self.loras = [x.strip() for x in raw_l.split(",") if x.strip()]
        self.state = _init_engine_and_warmup(self.loras, use_sleep=False)

    @modal.method()
    def probe(self, call_tag: str) -> dict[str, Any]:
        res = _run_parity_and_ttft(self.state, self.loras, self.t_boot_enter)
        res["call_tag"] = call_tag
        res["mode"] = "fallback_warm_volume_compile_cache"
        return res


def _append_ledger(entry: dict[str, Any]) -> None:
    LEDGER_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    cum = 0.0
    if LEDGER_LOCAL.exists():
        for line in LEDGER_LOCAL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    cum += float(json.loads(line).get("est_usd", 0.0))
                except Exception:
                    pass
    entry["cum_usd"] = round(cum + float(entry.get("est_usd", 0.0)), 4)
    with LEDGER_LOCAL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _compute_8usd_economics(cold_start_s: float, label: str) -> dict[str, Any]:
    # L4 rate = $0.74/h = $0.00020556/s; scaledown_window = 90s adds $0.0185 idle tail/session
    rate_s = RATE_L4_USD_H / 3600.0
    wake_cost = cold_start_s * rate_s
    tail_90s_cost = 90.0 * rate_s
    wakes_only_8usd = 8.0 / max(wake_cost, 1e-6)
    # Typical interactive session: wake + 90s scaledown tail + 30s active inference
    session_120s_cost = wake_cost + tail_90s_cost + 30.0 * rate_s
    sessions_8usd = 8.0 / max(session_120s_cost, 1e-6)
    return {
        "regime": label,
        "cold_start_s": round(cold_start_s, 2),
        "usd_per_cold_wake": round(wake_cost, 4),
        "usd_per_session_with_90s_scaledown": round(session_120s_cost, 4),
        "max_cold_wakes_per_8usd": round(wakes_only_8usd, 1),
        "interactive_sessions_per_8usd": round(sessions_8usd, 1),
        "l4_active_hours_per_8usd": round(8.0 / RATE_L4_USD_H, 2),
    }


def main_runner(loras_csv: str) -> int:
    ARTIFACTS_LOCAL.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": "b3_6.snapshot_probe_b1.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": "L4",
        "rate_usd_h": RATE_L4_USD_H,
        "active_loras": [x.strip() for x in loras_csv.split(",") if x.strip()],
        "gpu_snapshot_supported": False,
        "gpu_snapshot_error": None,
        "snapshot_runs": [],
        "fallback_runs": [],
    }

    t_probe_wall = time.perf_counter()
    print(f"[snapshot_probe] Deploying {APP_NAME} with active LoRAs={report['active_loras']}...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())],
        check=True,
    )

    try:
        try:
            cls_snap = modal.Cls.from_name(APP_NAME, "SnapshotProbeServer")()
            for tag in ("snapshot_build_call0", "cold_restore_1", "cold_restore_2"):
                t0 = time.perf_counter()
                res = cls_snap.probe.remote(tag)
                res["client_wall_ttft_s"] = round(time.perf_counter() - t0, 3)
                report["snapshot_runs"].append(res)
                print(
                    f"[{tag}] task={res['modal_task_id']} restored={res.get('restored_from_snapshot')} "
                    f"client_s={res['client_wall_ttft_s']} server_restore_s={res['server_enter_to_first_tok_s']} "
                    f"nan={res['nan_count']} diff={res['lora_logits_differ_from_base']}",
                    flush=True,
                )
                time.sleep(25 if tag == "snapshot_build_call0" else 5)
            # Confirm distinct container IDs and true snapshot restore across both cold restores
            c_ids = [r["modal_task_id"] for r in report["snapshot_runs"]]
            report["gpu_snapshot_supported"] = (
                len(set(c_ids)) == 3
                and all(r.get("restored_from_snapshot") for r in report["snapshot_runs"][1:])
                and all(r["nan_count"] == 0 and r["lora_logits_differ_from_base"] for r in report["snapshot_runs"])
            )
        except Exception as exc:
            report["gpu_snapshot_supported"] = False
            report["gpu_snapshot_error"] = traceback.format_exc()
            print(f"[snapshot_probe] GPU snapshot failed, running warm-cache fallback:\n{exc}", flush=True)

            cls_fb = modal.Cls.from_name(APP_NAME, "ColdCacheFallbackServer")()
            for tag in ("fallback_cold_1", "fallback_cold_2"):
                t0 = time.perf_counter()
                res = cls_fb.probe.remote(tag)
                res["client_wall_ttft_s"] = round(time.perf_counter() - t0, 3)
                report["fallback_runs"].append(res)
                print(
                    f"[{tag}] task={res['modal_task_id']} client_s={res['client_wall_ttft_s']} "
                    f"load_s={res['snap_init_stats']['engine_load_s']} nan={res['nan_count']} "
                    f"diff={res['lora_logits_differ_from_base']}",
                    flush=True,
                )
                time.sleep(3)
    finally:
        print(f"[snapshot_probe] Stopping Modal app {APP_NAME}...", flush=True)
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"], check=False)

    # Estimate Modal billing across container durations
    gpu_s = 0.0
    for r in report["snapshot_runs"]:
        gpu_s += r["snap_init_stats"]["snap_total_s"] if r["call_tag"] == "snapshot_build_call0" else r["client_wall_ttft_s"]
    for r in report["fallback_runs"]:
        gpu_s += r["client_wall_ttft_s"]
    est_usd = round((max(gpu_s, time.perf_counter() - t_probe_wall) / 3600.0) * RATE_L4_USD_H, 4)

    # Calculate $8/mo economics comparing No-Snapshot (280s Phase 2 baseline) vs Measured Cold Start
    restores = report["snapshot_runs"][1:] if report["gpu_snapshot_supported"] else report["fallback_runs"]
    cold_ttfts = [r["client_wall_ttft_s"] for r in restores] if restores else [280.0]
    mean_cold_s = sum(cold_ttfts) / len(cold_ttfts)

    # 20B-A3B L40S baseline ($1.99/h) for comparison: ~95s load or ~280s without snapshot
    report["summary"] = {
        "mean_cold_restore_client_s": round(mean_cold_s, 3),
        "cold_restore_client_s_runs": cold_ttfts,
        "speedup_vs_280s_baseline": round(280.0 / max(mean_cold_s, 0.1), 2),
        "economics_8usd_per_month": {
            "b1_measured": _compute_8usd_economics(mean_cold_s, "GPU Snapshot" if report["gpu_snapshot_supported"] else "Warm Volume+Cache Fallback"),
            "b1_phase2_no_snapshot_280s": _compute_8usd_economics(280.0, "Phase 2 Cold Load (no cache/snapshot)"),
            "option_a_20b_l40s_ref": {
                "gpu": "L40S",
                "rate_usd_h": 1.99,
                "active_hours_per_8usd": round(8.0 / 1.99, 2),
            },
        },
        "total_probe_est_usd": est_usd,
    }
    out_p = ARTIFACTS_LOCAL / "snapshot_probe_b1.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _append_ledger(
        {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "phase3_b5_snapshot_probe",
            "gpu": "L4",
            "rate_usd_h": RATE_L4_USD_H,
            "wall_s": round(gpu_s, 2),
            "est_usd": est_usd,
            "status": "ok_gpu_snap" if report["gpu_snapshot_supported"] else "ok_fallback",
            "notes": f"gpu_snap={report['gpu_snapshot_supported']}, mean_cold_s={round(mean_cold_s,2)}, loras={report['active_loras']}",
        }
    )
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    # Default: load the active domain adapters discovered in Phase 3 (or override via CLI arg)
    loras_arg = sys.argv[1] if len(sys.argv) > 1 else "lora_finanzas_sft,lora_ciencia,lora_nutricion"
    raise SystemExit(main_runner(loras_arg))
