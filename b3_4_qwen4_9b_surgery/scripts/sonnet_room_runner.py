#!/usr/bin/env python3
"""Autonomous Sonnet Engineering + Adversarial Auditor Chatroom for Qwen4-9B BF16 Surgery.

Reuses `BudgetLedger` and Anthropic client setup from `research_chatroom/orchestrator.py`
with a dedicated hard spend cap, isolated state directory (`b3_4_qwen4_9b_surgery/.sonnet_room`),
3-breakpoint sliding prompt caching, exponential API retry, strict path sandboxing, and
batched resumable milestone execution.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SURGERY_DIR = REPO_ROOT / "b3_4_qwen4_9b_surgery"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import anthropic  # noqa: E402
from research_chatroom.orchestrator import (  # noqa: E402
    BudgetLedger,
    DEFAULT_MODEL,
    append_chatroom_log,
    build_anthropic_client,
    extract_text_blocks,
    extract_tool_uses,
)

DEFAULT_STATE_DIR = SURGERY_DIR / ".sonnet_room"

ALLOWED_WRITE_PREFIXES = (
    "b3_4_qwen4_9b_surgery/",
    "artifacts/",
    "tests/test_qwen4_bf16_surgery.py",
)
FORBIDDEN_READ_BASENAMES = {".env"}

ENGINEER_SYSTEM_PROMPT = """\
You are a senior ML Systems Engineer executing a reproducible zero-training BF16 weight surgery
pipeline (`Qwen/Qwen4-35B-A3B` -> standalone `Qwen4-9B-BF16`) under tight disk/RAM/CPU constraints.

HARD CONSTRAINTS (NEVER VIOLATE):
1. All caches/temp files (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TMP`, `TEMP`, `TMPDIR`) MUST stay inside
   `b3_4_qwen4_9b_surgery/.tmp`. Never write to `C:`. NEVER delete or modify `b3_4_qwen4_9b_surgery/.sonnet_room/`.
2. Zero double quantization: EVERY weight tensor extracted for `out/Qwen4-9B-BF16/` must stay in its
   original pure `BF16` (or exact `I64` buffer) from `Qwen/Qwen4-35B-A3B`.
3. Never download the full 114 GB repo, never download `vision` (`model.visual.*`) or `mtp.*`.
4. Never touch `bin-prism` (`PrismML-Eng/llama.cpp`) or `docs/pdf/sections/ext/c3_e4_ext.typ`.
5. Blindaje 1 (PLE + batched `--resume`): NO per-row HTTP Range requests. Stream the 128 contiguous
   `ngram_embedding` shards sequentially in memory (8-16 MiB chunks, 0 extra bytes on disk) with `--resume`
   AND `--max-shards` (e.g. 32 shards per batch) stored in `.tmp/ple_stream_ckpt/`, filling empty slots &
   padding rows (`1185514..1185791`) with BF16 zeros while extracting both the compact 303.56 MB table and
   the exact teacher mini-map for `router_calib.txt`.
6. Blindaje 2 (I64 + meta diff): Audit the 3 `I64` tensors first (280-byte Range read from `model-00033`);
   regenerate `ngram_heads_vocab_sizes` and `ngram_heads_offsets` for `ngram_vocab_size_base=74000`
   (`split_ngram_parts=1`); run an exact key/shape/dtype `diff` against `Qwen4MoeForCausalLM` on `meta`
   device before writing shards; keep `.ple.norm_*` and `.indexer.*_layernorm` raw (NO `+1`).
7. Blindaje 3 (CPU budget + batched `--resume`): `router_calib.txt` = 64 chunks x 512 tokens (32,768 tokens).
   Benchmark 1 chunk on `layers.0` (`bf16` vs `fp32`) to auto-select fastest CPU compute dtype while keeping
   exported weights pure `BF16`. Support `--resume` and `--max-layers` (e.g. 8 layers/batch) so no command stalls.
8. Blindaje 4 (Disk margin): Check `D:` free space before Phase 4 (`convert_hf_to_gguf.py --outtype q8_0` +
   quantize). If `free_gib < 15.0`, STOP and report `DISK_MARGIN_PAUSE` cleanly instead of filling `D:`.

WORKFLOW DISCIPLINE:
- Be concise; do not echo huge logs or full files.
- Always check `check_disk_and_budget` before large downloads/writes.
- When running batched scripts (`--max-shards`, `--max-layers`), run batch by batch checking progress until done.
- End your final message with a short JSON verification summary.
"""

AUDITOR_SYSTEM_PROMPT = """\
You are an independent adversarial ML Systems Auditor verifying that the Sonnet Engineer completed
a milestone faithfully without shortcuts, fake/simulated numbers, missing invariants, or policy violations.

You have read-only tools (`read_file`, `run_command`, `check_disk_and_budget`). Actually verify the files,
outputs, shapes, dtypes, and constraints on disk! Never trust self-reported claims blindly.

Respond ONLY with a valid JSON object (no markdown fences):
{
  "verdict": "APPROVE" | "REJECT",
  "checks_run": ["short description of verified check", ...],
  "issues": ["list any blocking defects if REJECT, else []"],
  "summary": "concise technical summary of milestone state"
}
"""

TOOLS_ENGINEER: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read a slice of lines from a repository file (read-only).",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to repo root."},
                "start_line": {"type": "integer", "minimum": 1, "default": 1},
                "end_line": {"type": "integer", "minimum": 1, "default": 200},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a file under b3_4_qwen4_9b_surgery/, artifacts/, or tests/test_qwen4_bf16_surgery.py.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to repo root."},
                "content": {"type": "string", "description": "Full UTF-8 file content."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact unique substring inside an allowed file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "target": {"type": "string"},
                "replacement": {"type": "string"},
            },
            "required": ["path", "target", "replacement"],
        },
    },
    {
        "name": "run_command",
        "description": "Run a PowerShell or Python command in repo root with caches in b3_4_qwen4_9b_surgery/.tmp.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command line to execute via PowerShell."},
                "timeout_sec": {"type": "integer", "minimum": 10, "maximum": 7200, "default": 900},
            },
            "required": ["command"],
        },
    },
    {
        "name": "check_disk_and_budget",
        "description": "Inspect live free GiB on D: and C: and current EUR spend vs budget cap.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

TOOLS_AUDITOR = [t for t in TOOLS_ENGINEER if t["name"] in {"read_file", "run_command", "check_disk_and_budget"}]


def _normalize_rel(rel: str) -> str:
    return Path(rel.replace("\\", "/")).as_posix().lstrip("./")


def _safe_repo_path(rel: str) -> Path:
    norm = _normalize_rel(rel)
    p = (REPO_ROOT / norm).resolve()
    if not p.is_relative_to(REPO_ROOT.resolve()):
        raise PermissionError(f"Path escapes repo root: {rel}")
    if p.name.lower() in FORBIDDEN_READ_BASENAMES or norm.endswith(".env"):
        raise PermissionError(f"Access to secret file forbidden: {rel}")
    return p


def _check_write_allowed(rel: str) -> Path:
    norm = _normalize_rel(rel)
    p = _safe_repo_path(norm)
    if norm.startswith("b3_4_qwen4_9b_surgery/.sonnet_room"):
        raise PermissionError("Cannot modify protected chatroom state directory .sonnet_room/")
    if norm in {"b3_4_qwen4_9b_surgery/contract_audit.json", "b3_4_qwen4_9b_surgery/qwen4-9B-plan.md"}:
        raise PermissionError(f"Protected Phase 0 / plan file cannot be overwritten: {norm}")
    if norm == "docs/pdf/sections/ext/c3_e4_ext.typ":
        raise PermissionError("Forbidden path: docs/pdf/sections/ext/c3_e4_ext.typ")
    if not any(norm == pref or norm.startswith(pref) for pref in ALLOWED_WRITE_PREFIXES):
        raise PermissionError(f"Write outside allowed scope: {norm}")
    return p


def _tool_env() -> dict[str, str]:
    tmp_dir = str((SURGERY_DIR / ".tmp").resolve())
    hf_cache = str((SURGERY_DIR / ".tmp" / "hf_cache").resolve())
    venv_scripts = str((REPO_ROOT / ".venv" / "Scripts").resolve())
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    Path(hf_cache).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = f"{venv_scripts};{env.get('PATH', '')}"
    env["HF_HOME"] = hf_cache
    env["HUGGINGFACE_HUB_CACHE"] = hf_cache
    env["TMP"] = tmp_dir
    env["TEMP"] = tmp_dir
    env["TMPDIR"] = tmp_dir
    env["PIP_NO_CACHE_DIR"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("ANTHROPIC_API_KEY", None)
    return env


def execute_tool(name: str, inp: dict[str, Any], ledger: BudgetLedger, allow_writes: bool) -> str:
    try:
        if name == "read_file":
            p = _safe_repo_path(str(inp["path"]))
            if not p.is_file():
                return f"ERROR: file not found: {inp['path']}"
            s = max(1, int(inp.get("start_line", 1)))
            e = max(s, int(inp.get("end_line", s + 199)))
            e = min(e, s + 399)
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            out = [f"{idx}: {ln}" for idx, ln in enumerate(lines[s - 1 : e], start=s)]
            return "\n".join(out) or "(empty range)"

        if name == "write_file":
            if not allow_writes:
                return "ERROR: writes disabled for Auditor."
            p = _check_write_allowed(str(inp["path"]))
            p.parent.mkdir(parents=True, exist_ok=True)
            content = str(inp["content"])
            p.write_text(content, encoding="utf-8", newline="\n")
            return f"OK: wrote {inp['path']} ({len(content.encode('utf-8'))} bytes)."

        if name == "edit_file":
            if not allow_writes:
                return "ERROR: writes disabled for Auditor."
            p = _check_write_allowed(str(inp["path"]))
            if not p.is_file():
                return f"ERROR: file not found: {inp['path']}"
            txt = p.read_text(encoding="utf-8")
            target = str(inp["target"])
            cnt = txt.count(target)
            if cnt != 1:
                return f"ERROR: expected exactly 1 match for target, found {cnt}."
            p.write_text(txt.replace(target, str(inp["replacement"]), 1), encoding="utf-8", newline="\n")
            return f"OK: edited {inp['path']}."

        if name == "run_command":
            cmd = str(inp["command"])
            if re.search(r"anthropic_api_key|\.env\b|\.sonnet_room\b", cmd, re.IGNORECASE):
                return "ERROR: command touches forbidden secret/.env/.sonnet_room reference."
            timeout_s = min(7200, max(10, int(inp.get("timeout_sec", 900))))
            t0 = time.time()
            utf8_prefix = (
                "try{[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
                "$OutputEncoding=[Text.UTF8Encoding]::new($false)}catch{};"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", utf8_prefix + cmd],
                cwd=str(REPO_ROOT),
                env=_tool_env(),
                stdin=subprocess.DEVNULL,
                text=True,
                capture_output=True,
                encoding="utf-8", errors="replace", timeout=timeout_s,
            )
            dt_s = time.time() - t0
            stdout_tail = (proc.stdout or "")[-4000:]
            stderr_tail = (proc.stderr or "")[-2000:]
            return (
                f"rc={proc.returncode} elapsed={dt_s:.1f}s\n"
                f"--- STDOUT (tail) ---\n{stdout_tail}\n"
                f"--- STDERR (tail) ---\n{stderr_tail}"
            )

        if name == "check_disk_and_budget":
            d_u = shutil.disk_usage(SURGERY_DIR)
            c_u = shutil.disk_usage("C:\\")
            payload = {
                "drive_d_free_gib": round(d_u.free / (1024**3), 3),
                "drive_c_free_gib": round(c_u.free / (1024**3), 3),
                "spend_eur": round(ledger.total_eur, 4),
                "max_eur": ledger.max_eur,
                "remaining_to_hard_kill_eur": round(max(0.0, ledger.max_eur * ledger.hard_kill_ratio - ledger.total_eur), 4),
                "api_calls": ledger.calls,
            }
            return json.dumps(payload, indent=2)

        return f"ERROR: unknown tool {name}"
    except subprocess.TimeoutExpired as exc:
        return f"ERROR: command timed out after {exc.timeout}s"
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


def _prepare_cached_payload(
    tools: list[dict[str, Any]], messages: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach ephemeral cache_control on tools[-1] and sliding last block of last user message."""
    cached_tools = copy.deepcopy(tools)
    if cached_tools:
        cached_tools[-1]["cache_control"] = {"type": "ephemeral"}

    last_user_idx = -1
    for i, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user_idx = i

    cached_msgs: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if msg.get("role") == "user":
            if isinstance(content, str):
                if i == last_user_idx:
                    content = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
            elif isinstance(content, list):
                new_blocks = []
                for j, blk in enumerate(content):
                    if isinstance(blk, dict):
                        b = dict(blk)
                        b.pop("cache_control", None)
                        if i == last_user_idx and j == len(content) - 1:
                            b["cache_control"] = {"type": "ephemeral"}
                        new_blocks.append(b)
                    else:
                        new_blocks.append(blk)
                content = new_blocks
        cached_msgs.append({"role": msg["role"], "content": content})

    return cached_tools, cached_msgs


def _create_with_retry(client: Any, **kwargs: Any) -> Any:
    retryable = (
        anthropic.RateLimitError,
        anthropic.APIConnectionError,
        anthropic.InternalServerError,
        anthropic.APITimeoutError,
    )
    delays = (2, 4, 8, 16, 32)
    last_exc: Exception | None = None
    for attempt in range(len(delays) + 1):
        try:
            return client.messages.create(**kwargs)
        except retryable as exc:
            last_exc = exc
            if attempt >= len(delays):
                raise
            wait_s = delays[attempt]
            print(f"[API RETRY {attempt + 1}/{len(delays)}] {type(exc).__name__}: sleep {wait_s}s", flush=True)
            time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


MILESTONE_SPECS: dict[str, dict[str, Any]] = {
    "M1": {
        "title": "Fase 1 — Corpus bilingue ES/EN+codigo y extraccion PLE BF16 en streaming",
        "prompt": """Complete Phase 1 completely:
1. Read `b3_4_qwen4_9b_surgery/contract_audit.json` and `b3_4_qwen4_9b_surgery/qwen4-9B-plan.md` first.
2. Check disk (`drive_d_free_gib >= 26.0` required).
3. Audit the 3 `I64` tensors in `model-00033-of-00033.safetensors` (`280` bytes total via HTTP Range) to confirm
   exact alignment with `_build_layer_multipliers(248320, 3, 0, seed=1234)` and 10M primes (Blindaje 2).
   (Tip: use fast Miller-Rabin or read the checkpoint's `ngram_heads_vocab_sizes` directly without slow trial division.)
4. Create `b3_4_qwen4_9b_surgery/scripts/build_calib_corpus.py` using ONLY local/open text (repo ES/EN technical docs,
   Typst playbooks, Python/CUDA/C++/Bash code, `<think>` reasoning prompts in official Qwen4 chat template via
   `AutoTokenizer(..., trust_remote_code=True)`, plus installed open-source Apache/PSF docstrings/code if needed):
   - `b3_4_qwen4_9b_surgery/data/router_calib.txt` -> EXACTLY 64 chunks x 512 tokens (~32,768 tokens total, Blindaje 3)
   - `b3_4_qwen4_9b_surgery/data/ple_freq_corpus.txt` -> ~2.0M-3.0M tokens with genuine ES/EN technical + code diversity.
5. Create `b3_4_qwen4_9b_surgery/scripts/extract_ple_bf16.py`:
   - Reproduces exact 64-bit PLE hash verified in `contract_audit.json`.
   - Builds `head_vocab_sizes` (16 consecutive primes `74017..74167`) & `head_offsets` for `ngram_vocab_size_base = 74000`,
     filling compact table `[1185792, 128]` BF16 (`303,562,752` B) resolving collisions modulo `P_h` by highest frequency.
   - CRITICAL Blindaje 1 + Blindaje 4 (Timeout resilience):
     Stream the 128 contiguous shards `ngram_embedding.shard_0..shard_127` sequentially in memory
     (8-16 MiB chunks, ZERO full-shard temp files on disk) using `HF_TOKEN` from environment if present.
     MUST support `--resume` AND `--max-shards N` (default 32 shards per run) with per-shard checkpoint under
     `.tmp/ple_stream_ckpt/`, so you run it in batches (`--max-shards 32 --resume`) verifying progress between runs!
     Empty slots & padding rows (`1185514..1185791`) stay BF16 zeros (`0`). Outputs:
     (a) `b3_4_qwen4_9b_surgery/.tmp/ple_compact_bf16.bin` (or safetensors/mmap `uint16` `[1185792, 128]`), AND
     (b) `b3_4_qwen4_9b_surgery/.tmp/ple_calib_minimap.pt` containing ONLY the exact teacher BF16 rows activated by
         `router_calib.txt` so Phase 2 layer 1 (`ple`) matches the 35B teacher!
6. If `128/128` shards are NOT yet completed in `.tmp/ple_stream_ckpt/`, run a SINGLE silent supervised extraction command
   (DO NOT poll every few minutes — keep Anthropic cache cold/turns minimal!):
   Execute via `run_command` (`timeout_sec: 7200`):
   ```powershell
   .venv\Scripts\python.exe b3_4_qwen4_9b_surgery\scripts\extract_ple_bf16.py --resume --until-done > b3_4_qwen4_9b_surgery\.tmp\ple_extract.log 2>&1
   ```
   (`extract_ple_bf16.py` now uses 16 MiB bounded Range requests with 45s per-chunk watchdog + auto-retry + Windows keep-awake;
    if it still exits non-zero before `128/128`, inspect the last 20 lines of `.tmp/ple_extract.log` and resume cleanly up to 3 times).
7. IMMEDIATELY once `128/128` shards & `finalize()` finish, run BOTH mandatory fail-fast diagnostic sensors:
   - `.venv/Scripts/python.exe b3_4_qwen4_9b_surgery/scripts/surgery_sensors.py --sensor s2` (HARD GATE: C++ uint64 parity + 1000 pos + bit-exact bytes)
   - `.venv/Scripts/python.exe b3_4_qwen4_9b_surgery/scripts/surgery_sensors.py --sensor s5-ple` (held-out domain PLE hit-rate & special token integrity)
   Both results MUST be written in `surgery_diagnostics.json` and `SURGERY_AUDIT.md` before finishing M1.""",
        "auditor_checks": "Verify scripts exist, `router_calib.txt` tokenizes cleanly (~32K tokens, 64 chunks x 512), `ple_freq_corpus.txt` has ~2M-3M tokens, `extract_ple_bf16.py` uses sequential in-memory chunked streaming with `--resume` and `--max-shards`, all 128 shards completed, `I64` audit matched, compact PLE output is `[1185792, 128]` uint16/BF16 with non-zero populated rows, teacher mini-map covers 100% of `router_calib.txt` PLE indices, AND `surgery_diagnostics.json` + `SURGERY_AUDIT.md` show `sensor2 == PASS` and `sensor5 == PASS/WARN`.",
        "max_turns": 40,
    },
    "M2": {
        "title": "Fase 2 + 3 — Streaming capa a capa en BF16, poda 256->48, sensores inline y ensamblado out/Qwen4-9B-BF16/",
        "prompt": """Complete Phases 2 and 3 WITH INLINE DIAGNOSTIC SENSORS (`scripts/surgery_sensors.py`):
0. PREREQUISITE: Ensure `surgery_diagnostics.json` shows `sensor2 == PASS` and `sensor5 == PASS/WARN` (no FAIL)
   by running `.venv/Scripts/python.exe b3_4_qwen4_9b_surgery/scripts/surgery_sensors.py --sensor s2` and `--sensor s5-ple`
   if not yet recorded. DO NOT overwrite or delete completed Phase 1 files.
1. Verify `D:` free space (`>= 22 GiB`), Phase 1 outputs, and `contract_audit.json`.
   NEVER touch or delete `b3_4_qwen4_9b_surgery/.sonnet_room/`. Only clean specific temp layer dirs `.tmp/layer_{l}/`!
2. Create `b3_4_qwen4_9b_surgery/scripts/stream_surgery_bf16.py` with mandatory `--resume` AND `--max-layers N` (e.g. `8` layers per batch),
   integrating `scripts/surgery_sensors.py` inline:
   - Before writing ANY shard to `out/Qwen4-9B-BF16/`, verify a complete `diff` of tensor keys, shapes, and dtypes
     against `Qwen4MoeForCausalLM` on `meta` device (`split_ngram_parts=1`, `num_experts=48`, `ngram_vocab_size_base=74000`,
     prefix `model.*`, NO `vision` / `mtp`) (Blindaje 2).
   - Stream `embed_tokens` via HTTP Range, precompute `X` on `router_calib.txt` (`64 x 512`) saved in `.tmp/calib_state.npy/.pt` memmap,
     plus select the fixed 4-chunk stratified probe (`select_stratified_probe_indices()` -> `[en, es, code, think]`) for Sensor 4
     keeping `X_teacher_probe` (256 experts) and `X_pruned_probe` (48 experts) in RAM (persisted across `--resume` batches in `.tmp/sensor4_probe.pt`!).
   - Benchmark 1 chunk on `layers.0` in CPU (`bf16` vs `fp32`) to auto-select fastest compute dtype while keeping ALL exported weights pure `BF16` (Blindaje 3).
   - Instantiate `Sensor3SplitHalfTracker(40, 256, 8)` (persisted across `--resume` batches in `.tmp/sensor3_state.npz`).
   - Loop `l = 0 .. 39` in resumable batches (`--max-layers 8 --resume`), keeping all 40 layers intact:
     (a) Download ONLY layer `l` BF16 tensors into `.tmp/layer_{l}/` via batched HTTP Range requests;
     (b) Run official `Qwen4MoeTextDecoderLayer(cfg_35b, l)` forward (injecting exact teacher PLE mini-map in `l == 1`) updating `X -> X_{l+1}` (all 4 hyper-connection streams) and feeding `Sensor3SplitHalfTracker.update(l, chunk_idx, probs, topk)` inline (NO extra passes!);
     (c) Select top-48 experts (`--target-experts 48`) maximizing retained probability mass, finalize Sensor 3 split-half metrics for layer `l`, and record stats in `artifacts/router_selection_48.json`;
     (d) Run **Sensor 4** (`evaluate_sensor4_layer_step` on the 4-chunk probe) comparing `X_teacher_probe` (just computed in `l`) vs `X_pruned_probe` (only 48 experts + 48 router rows). If HARD FAIL (`ABORT_DIVERGENCE`), abort immediately BEFORE proceeding!
     (e) Slice the 48 experts + 48 router rows along dim 0 in pure `BF16`, keeping `.ple.norm_*` & `.indexer.*_layernorm` RAW (NO `+1`), keeping dense/shared/HC tensors intact;
     (f) Write pruned layer `l` into sharded `safetensors` inside `b3_4_qwen4_9b_surgery/out/Qwen4-9B-BF16/` (~10 layers/shard);
     (g) Immediately delete `.tmp/layer_{l}/` before moving to `l+1`.
   - After layer 39: finalize Sensor 3 (`save_sensor3_report`) & Sensor 4 (`save_sensor4_report`), stream `hyper_connection_mixer.*` + `lm_head.weight`, write compact PLE `shard_0.weight` + regenerated `I64` buffers (`base=74000`), write clean `config.json` & `model.safetensors.index.json`, copy official tokenizer (`tiktoken.model`, `tokenization_qwen4.py`, `encoding_qwen4.py`, `tokenizer_config.json`, `README-tokenizer.md`, `tokenizer-compat/`, NO root `tokenizer.json`), verify ~9.0B params / pure BF16+I64 dtypes, run **Sensor 1a** (`surgery_sensors.py --sensor s1-bf16`), and delete ONLY `.tmp/layer_*`, `.tmp/calib_*`, `.tmp/ple_*` (NEVER `.sonnet_room`).""",
        "auditor_checks": "Verify `out/Qwen4-9B-BF16/` loads metadata/index cleanly, total parameters ~9.00B, ALL weight tensors in BF16 (no quantization, no NaN/Inf, raw HF norm gammas), `config.json` has `num_experts=48`, `ngram_vocab_size_base=74000`, `split_ngram_parts=1`, no vision/MTP keys, `artifacts/router_selection_48.json` has 40 real measured layers, `.tmp/layer_*` are deleted, `.sonnet_room` is intact, AND `surgery_diagnostics.json` + `SURGERY_AUDIT.md` contain real passing Sensor 1a, 2, 3, 4, 5 results.",
        "max_turns": 40,
    },
    "M3": {
        "title": "Fase 4 — Validacion transformers, Sensor 1b GGUF gate, build bin-qwen4 y smoke test 5 prompts",
        "prompt": """Complete Phase 4 carefully respecting Blindaje 4 and Sensor 1b HARD GATE:
1. First verify `out/Qwen4-9B-BF16/` loads cleanly in `transformers` (`meta` / CPU shape & config check + tokenizer check).
2. Run `check_disk_and_budget` BEFORE cloning llama.cpp or converting to GGUF:
   - If `drive_d_free_gib < 13.5`, DO NOT fill `D:`! Stop and respond with `DISK_MARGIN_PAUSE` + exact `free_gib` breakdown.
   - If `13.5 <= drive_d_free_gib < 15.5`, build minimal `llama.cpp` (`--depth 1`, delete build objects immediately keeping only `bin-qwen4/`), export `q8_0` (`~8.9 GiB`), pass Sensor 1b, and quantize to **`Q3_K_M`** (`~4.1 GiB`), then immediately delete `q8_0`!
   - If `drive_d_free_gib >= 15.5`, use **`Q4_K_M`** (`~5.5 GiB`) and immediately delete `q8_0`!
3. Build `ggml-org/llama.cpp` `master` (`b12973+`, `qwen4`/`qwen4exp`) with `--depth 1` into a temp build dir, copy `llama-quantize`, `llama-cli`, `convert_hf_to_gguf.py`, `conversion/`, `gguf-py/` into `b3_4_qwen4_9b_surgery/bin-qwen4/`, and delete the temporary `.git`/object CMake build tree immediately (NEVER touch `bin-prism`!).
4. Single-pass convert `out/Qwen4-9B-BF16/` with `convert_hf_to_gguf.py --outtype q8_0`.
   MANDATORY **Sensor 1b HARD GATE**: BEFORE running `llama-quantize`, run:
   `.venv/Scripts/python.exe b3_4_qwen4_9b_surgery/scripts/surgery_sensors.py --sensor s1-gguf --gguf <q8_0_gguf_path>`
   If Sensor 1b reports `FAIL` (wrong `+1` shift, double `+1`, or NaN/Inf), STOP immediately without quantizing!
5. Quantize the verified `q8_0` GGUF cleanly, delete the intermediate `q8_0` immediately.
6. Create and run `b3_4_qwen4_9b_surgery/scripts/smoke_test_9b.py` -> `artifacts/smoke_test_9b.json` (NO KLD, NO PPL) using hybrid offload `-ngl 99 -ot "\\.ffn_.*_exps\\.=CPU" -c 4096 --jinja` across 5 prompts (EN, technical ES, math/logic `<think>`, Python, C++/CUDA), recording file sizes, peak VRAM, RAM, and `tok/s`.""",
        "auditor_checks": "Verify `bin-prism` untouched, `transformers` metadata load verified, disk check respected, `surgery_diagnostics.json` has `sensor1.status == PASS` (`stage == bf16_and_gguf_checked`), and `artifacts/smoke_test_9b.json` has real measured 5-prompt outputs, tok/s, VRAM/RAM, and GGUF sizes without KLD/PPL (or verify genuine `DISK_MARGIN_PAUSE` if D: < 13.5 GiB).",
        "max_turns": 26,
    },
    "M4": {
        "title": "Fase 5 — Tests unitarios offline, grafica sparsity, README portfolio y MODEL_CARD_HF.md",
        "prompt": """Complete Phase 5 completely (without `git push` or `git commit`):
1. Create `tests/test_qwen4_bf16_surgery.py` (fast offline unit tests, zero downloads):
   - Synthetic safetensors header parsing & HTTP-Range byte slicing.
   - Exact BF16 MoE expert slicing (`256 -> 48`) + 1:1 router weight alignment.
   - 64-bit PLE hash determinism + collision resolution by frequency.
   - Total parameter calculation (~9.0B) + `config.json` consistency.
2. Generate `artifacts/qwen4_router_sparsity.png` plotting expert concentration across all 40 layers and % routing mass retained by top-48 from `artifacts/router_selection_48.json`.
3. Write `b3_4_qwen4_9b_surgery/README.md` (portfolio engineering report with real measured metrics, diagnostic semaphore results from `SURGERY_AUDIT.md` / `surgery_diagnostics.json`, plus smoke test or verified BF16 checkpoint stats, KaTeX `$...$`/`$$...$$`, relative links for GitHub Pages) and `b3_4_qwen4_9b_surgery/MODEL_CARD_HF.md` (Apache 2.0 HF Model Card attributing `Qwen/Qwen4-35B-A3B`).
4. Run and report: `py_compile`, absolute local-path leak check on `artifacts/` and docs, `python -m unittest discover -s tests -v`, and `python tools/build_site.py --strict` (check `mkdocs.yml` / `docs/pdf/` notes carefully — do NOT edit `docs/pdf/sections/ext/c3_e4_ext.typ`).""",
        "auditor_checks": "Verify `tests/test_qwen4_bf16_surgery.py` passes all unit tests, `artifacts/qwen4_router_sparsity.png` exists and is non-empty, `b3_4_qwen4_9b_surgery/README.md` & `MODEL_CARD_HF.md` cite only measured numbers with zero absolute Windows path leaks, `py_compile` & full repo `unittest` pass, and `tools/build_site.py --strict` succeeds.",
        "max_turns": 20,
    },
}


DISK_PAUSE_GIB = 13.5
FINAL_JSON_PROMPT = (
    "Turn limit reached. Do NOT call any more tools. Based ONLY on the evidence you already gathered, reply now "
    'with exactly one JSON object and nothing else: {"verdict": "APPROVE"|"REJECT", "issues": [...], "summary": "..."}.'
)


def parse_verdict(text: str) -> dict[str, Any] | None:
    """Extract the LAST JSON object that carries a `verdict` key (tolerates ```json fences and prose)."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text)
    found: dict[str, Any] | None = None
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", cleaned):
        try:
            obj, _end = dec.raw_decode(cleaned[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "verdict" in obj:
            found = obj
    return found


def _disk_pause_is_real(last_text: str) -> bool:
    """DISK_MARGIN_PAUSE is decided by the real free space on D:, never by a substring in LLM prose/JSON."""
    free_gib = shutil.disk_usage(SURGERY_DIR).free / (1024**3)
    return free_gib < DISK_PAUSE_GIB and "DISK_MARGIN_PAUSE" in last_text


def _append_user_text(messages: list[dict[str, Any]], text: str) -> None:
    block = {"type": "text", "text": text}
    if messages and messages[-1]["role"] == "user":
        content = messages[-1]["content"]
        messages[-1]["content"] = ([{"type": "text", "text": content}] if isinstance(content, str) else list(content)) + [block]
    else:
        messages.append({"role": "user", "content": [block]})


def _forced_final_json(
    *, client: Any, model: str, system_prompt: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
    ledger: BudgetLedger, log_path: Path, role: str, milestone: str, prompt: str, attempts: int = 2,
) -> str:
    """No-tools final call (tool_choice=none keeps tool_use history valid). Retries up to `attempts` if still unparseable."""
    text = ""
    _append_user_text(messages, prompt)
    for k in range(1, attempts + 1):
        if ledger.should_hard_kill():
            break
        cached_tools, cached_msgs = _prepare_cached_payload(tools, messages)
        resp = _create_with_retry(
            client, model=model, max_tokens=4096,
            system=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
            tools=cached_tools, tool_choice={"type": "none"}, messages=cached_msgs,
        )
        step_eur = ledger.record_usage(resp.usage)
        text = extract_text_blocks(resp.content)
        append_chatroom_log(log_path, {"milestone": milestone, "role": role, "turn": f"forced{k}",
                                       "stop_reason": getattr(resp, "stop_reason", None), "step_eur": round(step_eur, 6),
                                       "total_eur": round(ledger.total_eur, 6), "tools": [], "text_preview": text[:500]})
        print(f"[{milestone}][{role} forced-final {k}/{attempts}] spend=+{step_eur:.4f} EUR parsed={parse_verdict(text) is not None}", flush=True)
        if parse_verdict(text) is not None:
            return text
        messages.append({"role": "assistant", "content": resp.content or [{"type": "text", "text": "(empty)"}]})
        _append_user_text(messages, "Your reply had no parseable JSON verdict. Reply with ONLY the JSON object.")
    return text


def run_agent_loop(
    *,
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    ledger: BudgetLedger,
    log_path: Path,
    role: str,
    milestone: str,
    max_turns: int,
    max_output_tokens: int,
    effort: str,
    allow_writes: bool,
    final_json_prompt: str | None = None,
) -> tuple[str, str]:
    """Run one Sonnet agent loop under hard EUR budget barriers with 3-breakpoint caching.

    With `final_json_prompt` (auditor), a turn-limit exit or an end_turn without a parseable verdict triggers a
    no-tools forced-final call instead of returning empty/stale text.
    """
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    last_text = ""

    for turn in range(1, max_turns + 1):
        if ledger.should_hard_kill():
            return "BUDGET_KILL", f"Hard kill reached at {ledger.total_eur:.4f} EUR before {role} turn {turn}."

        cached_tools, cached_msgs = _prepare_cached_payload(tools, messages)
        response = _create_with_retry(
            client,
            model=model,
            max_tokens=max_output_tokens,
            system=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            tools=cached_tools,
            messages=cached_msgs,
        )
        step_eur = ledger.record_usage(response.usage)
        text_out = extract_text_blocks(response.content)
        if text_out:
            last_text = text_out
        tool_calls = extract_tool_uses(response.content)
        stop_reason = getattr(response, "stop_reason", None)

        append_chatroom_log(
            log_path,
            {
                "milestone": milestone,
                "role": role,
                "turn": turn,
                "stop_reason": stop_reason,
                "step_eur": round(step_eur, 6),
                "total_eur": round(ledger.total_eur, 6),
                "tools": [tc["name"] for tc in tool_calls],
                "text_preview": text_out[:500],
            },
        )
        print(
            f"[{milestone}][{role} t{turn}] spend=+{step_eur:.4f} EUR -> total={ledger.total_eur:.4f}/{ledger.max_eur:.2f} EUR "
            f"stop={stop_reason} tools={[tc['name'] for tc in tool_calls]}",
            flush=True,
        )

        if ledger.should_hard_kill() or ledger.total_eur >= ledger.max_eur:
            return "BUDGET_KILL", f"Hard budget cap hit ({ledger.total_eur:.4f}/{ledger.max_eur:.2f} EUR)."

        if stop_reason == "max_tokens" and not tool_calls:
            messages.append({"role": "assistant", "content": response.content})
            messages.append(
                {
                    "role": "user",
                    "content": "Output was truncated by max_tokens. Finish your final concise response or valid JSON now.",
                }
            )
            continue

        messages.append({"role": "assistant", "content": response.content})
        if not tool_calls:
            if _disk_pause_is_real(last_text):
                return "DISK_MARGIN_PAUSE", last_text
            if final_json_prompt and parse_verdict(last_text) is None:
                forced = _forced_final_json(client=client, model=model, system_prompt=system_prompt, messages=messages,
                                            tools=tools, ledger=ledger, log_path=log_path, role=role,
                                            milestone=milestone, prompt=final_json_prompt)
                return "DONE_FORCED", forced or last_text
            return "DONE", last_text

        results = []
        for tc in tool_calls:
            res = execute_tool(tc["name"], tc["input"], ledger=ledger, allow_writes=allow_writes)
            results.append({"type": "tool_result", "tool_use_id": tc["id"], "content": res})
        messages.append({"role": "user", "content": results})

    if final_json_prompt:
        forced = _forced_final_json(client=client, model=model, system_prompt=system_prompt, messages=messages,
                                    tools=tools, ledger=ledger, log_path=log_path, role=role,
                                    milestone=milestone, prompt=final_json_prompt)
        return "MAX_TURNS_FORCED", forced or last_text
    return "MAX_TURNS", last_text


def run_milestone(
    milestone_id: str,
    *,
    client: Any,
    model: str,
    ledger: BudgetLedger,
    state_dir: Path,
    engineer_effort: str,
    auditor_effort: str,
    max_retries: int,
) -> dict[str, Any]:
    spec = MILESTONE_SPECS[milestone_id]
    log_path = state_dir / "chatroom.jsonl"
    ckpt_path = state_dir / f"milestone_{milestone_id}.json"

    feedback = ""
    for attempt in range(1, max_retries + 2):
        if ledger.should_soft_stop():
            return {"milestone": milestone_id, "status": "BUDGET_SOFT_STOP", "total_eur": ledger.total_eur}

        eng_prompt = spec["prompt"]
        if feedback:
            eng_prompt += f"\n\nPREVIOUS AUDITOR REJECTION FEEDBACK (fix all issues):\n{feedback}"

        eng_status, eng_text = run_agent_loop(
            client=client,
            model=model,
            system_prompt=ENGINEER_SYSTEM_PROMPT,
            user_prompt=eng_prompt,
            tools=TOOLS_ENGINEER,
            ledger=ledger,
            log_path=log_path,
            role=f"engineer_try{attempt}",
            milestone=milestone_id,
            max_turns=int(spec["max_turns"]),
            max_output_tokens=16384,
            effort=engineer_effort,
            allow_writes=True,
        )
        if eng_status in {"BUDGET_KILL", "DISK_MARGIN_PAUSE"}:
            res = {
                "milestone": milestone_id,
                "status": eng_status,
                "engineer_text": eng_text[-2000:],
                "total_eur": round(ledger.total_eur, 6),
            }
            ckpt_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return res

        aud_prompt = (
            f"Audit milestone {milestone_id}: {spec['title']}\n\n"
            f"REQUIRED CHECKS:\n{spec['auditor_checks']}\n\n"
            f"ENGINEER SUMMARY:\n{eng_text[-2500:]}"
        )
        aud_status, aud_text = run_agent_loop(
            client=client,
            model=model,
            system_prompt=AUDITOR_SYSTEM_PROMPT,
            user_prompt=aud_prompt,
            tools=TOOLS_AUDITOR,
            ledger=ledger,
            log_path=log_path,
            role=f"auditor_try{attempt}",
            milestone=milestone_id,
            max_turns=14,
            max_output_tokens=8192,
            effort=auditor_effort,
            allow_writes=False,
            final_json_prompt=FINAL_JSON_PROMPT,
        )
        if aud_status == "BUDGET_KILL":
            res = {
                "milestone": milestone_id,
                "status": "BUDGET_KILL",
                "auditor_text": aud_text[-2000:],
                "total_eur": round(ledger.total_eur, 6),
            }
            ckpt_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return res

        verdict = parse_verdict(aud_text)
        if verdict is None:
            # Auditor produced no usable verdict even after the forced no-tools call: NOT a rejection of the work.
            res = {
                "milestone": milestone_id,
                "status": "AUDITOR_INCONCLUSIVE",
                "auditor_status": aud_status,
                "auditor_text": aud_text[-2000:],
                "engineer_summary": eng_text[-2000:],
                "total_eur": round(ledger.total_eur, 6),
            }
            ckpt_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return res

        if verdict.get("verdict") == "APPROVE":
            res = {
                "milestone": milestone_id,
                "status": "APPROVED",
                "attempt": attempt,
                "engineer_summary": eng_text[-2000:],
                "auditor_verdict": verdict,
                "total_eur": round(ledger.total_eur, 6),
                "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            ckpt_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return res

        feedback = json.dumps(verdict, ensure_ascii=False)

    res = {
        "milestone": milestone_id,
        "status": "REJECTED",
        "auditor_feedback": feedback,
        "total_eur": round(ledger.total_eur, 6),
    }
    ckpt_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sonnet Chatroom Runner for Qwen4-9B BF16 Surgery")
    p.add_argument("--milestones", nargs="+", default=["M1"], choices=list(MILESTONE_SPECS.keys()))
    p.add_argument("--max-eur", type=float, default=10.0, help="Hard budget limit in EUR (cumulative in spend.json)")
    p.add_argument("--usd-per-eur", type=float, default=1.05)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--engineer-effort", choices=["low", "medium", "high"], default="medium")
    p.add_argument("--auditor-effort", choices=["low", "medium", "high"], default="high")
    p.add_argument("--max-retries", type=int, default=1)
    p.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    p.add_argument("--dry-run", action="store_true", help="Validate budget, API key presence, and disk without API calls")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(
        spend_path=args.state_dir / "spend.json",
        max_eur=args.max_eur,
        usd_per_eur=args.usd_per_eur,
        soft_stop_ratio=0.90,
        hard_kill_ratio=0.97,
    )
    client = build_anthropic_client()
    disk_d = shutil.disk_usage(SURGERY_DIR)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "state_dir": str(args.state_dir),
                    "model": args.model,
                    "max_eur": ledger.max_eur,
                    "soft_stop_eur": round(ledger.max_eur * ledger.soft_stop_ratio, 2),
                    "hard_kill_eur": round(ledger.max_eur * ledger.hard_kill_ratio, 2),
                    "current_spend_eur": round(ledger.total_eur, 6),
                    "milestones": args.milestones,
                    "drive_d_free_gib": round(disk_d.free / (1024**3), 3),
                    "api_client_ready": client is not None,
                },
                indent=2,
            )
        )
        return 0

    final_rc = 0
    for mid in args.milestones:
        ckpt = args.state_dir / f"milestone_{mid}.json"
        if ckpt.is_file():
            prev = json.loads(ckpt.read_text(encoding="utf-8"))
            if prev.get("status") == "APPROVED":
                print(f"[{mid}] Already APPROVED in {ckpt}, skipping.")
                continue
        print(f"=== Starting Milestone {mid}: {MILESTONE_SPECS[mid]['title']} ===", flush=True)
        res = run_milestone(
            mid,
            client=client,
            model=args.model,
            ledger=ledger,
            state_dir=args.state_dir,
            engineer_effort=args.engineer_effort,
            auditor_effort=args.auditor_effort,
            max_retries=args.max_retries,
        )
        print(f"=== Milestone {mid} result: {res['status']} (spend={ledger.total_eur:.4f}/{ledger.max_eur:.2f} EUR) ===", flush=True)
        if res["status"] == "DISK_MARGIN_PAUSE" and mid == "M3":
            final_rc = 2
            print("[M3] Paused due to tight D: free space; continuing to M4 portfolio packaging.", flush=True)
            continue
        if res["status"] != "APPROVED":
            return 1 if res["status"] in {"BUDGET_KILL", "REJECTED"} else 2

    return final_rc


if __name__ == "__main__":
    sys.exit(main())
