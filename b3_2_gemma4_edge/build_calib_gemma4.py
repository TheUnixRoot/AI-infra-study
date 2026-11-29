#!/usr/bin/env python3
"""Fase 1: Build and token-verify the Gemma 4 mixed calibration corpus (60% prose+code / 40% chat+think+tools)."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from gguf_io import kv_as_dict, read_gguf_header

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
DOCKER_IMAGE = os.environ.get("DOCKER_IMAGE", "ai-infra-study:llama-cuda12.6")

EXPECTED_SPECIAL_IDS: dict[str, int] = {
    "<eos>": 1,
    "<bos>": 2,
    "<|tool>": 46,
    "<tool|>": 47,
    "<|tool_call>": 48,
    "<tool_call|>": 49,
    "<|tool_response>": 50,
    "<tool_response|>": 51,
    '<|"|>': 52,
    "<|think|>": 98,
    "<|channel>": 100,
    "<channel|>": 101,
    "<|turn>": 105,
    "<turn|>": 106,
}

# Calibration chat+think+tool traces formatted strictly per Gemma 4 Canonical Chat Template (2026-07-09).
# Disjoint from eval/duel prompts and wikitext-2 test head (first 8 chunks).
THINK_CHAT_TRACES: list[tuple[str, str, str]] = [
    (
        "Implement a Python function `group_anagrams(words)` that preserves input order within each group.",
        "1. Canonical key per word: tuple(sorted(word)) or character frequency tuple.\n2. Use defaultdict(list) to collect words matching each key in O(N * L log L).\n3. Return list(groups.values()).",
        "```python\nfrom collections import defaultdict\n\ndef group_anagrams(words: list[str]) -> list[list[str]]:\n    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)\n    for w in words:\n        groups[tuple(sorted(w))].append(w)\n    return list(groups.values())\n```",
    ),
    (
        "Devuelve UNICAMENTE un JSON valido para un evento de escalado en Kubernetes con campos `component`, `replicas_from`, `replicas_to` y `reason`.",
        "El usuario pide solo JSON valido sin markdown alrededor.\nCampos requeridos: component, replicas_from, replicas_to, reason.",
        '{\n  "component": "inference-worker",\n  "replicas_from": 2,\n  "replicas_to": 5,\n  "reason": "p99_ttft_above_threshold"\n}',
    ),
    (
        "Write a SQL query using a CTE and `ROW_NUMBER()` to fetch the latest deployment status per service.",
        "1. Partition deployments by service_name ordered by deployed_at DESC.\n2. Filter row_num = 1 in the outer SELECT.",
        "```sql\nWITH ranked AS (\n    SELECT\n        service_name,\n        revision,\n        status,\n        deployed_at,\n        ROW_NUMBER() OVER (PARTITION BY service_name ORDER BY deployed_at DESC) AS rn\n    FROM deployments\n)\nSELECT service_name, revision, status, deployed_at\nFROM ranked\nWHERE rn = 1;\n```",
    ),
    (
        "Un modelo 2B en PQ2_0 ocupa 465 MiB en pesos lineales del decoder, 315 MiB en `token_embd` Q6_K y 49 MiB en capas PLE/normas. Si KV cache en FP16 consume 384 MiB a ctx=4096, cabe en 2048 MiB de VRAM?",
        "Sumamos los componentes residentes en GPU:\n465 + 315 + 49 + 384 = 1213 MiB.\nMargen libre para activaciones y workspace CUDA: 2048 - 1213 = 835 MiB.\nNota: `per_layer_token_embd` va en RAM host mediante TENSOR_READ_LAZY, no resta VRAM.",
        "Si, cabe con holgura: el total en GPU es **1.213 MiB** (dejando ~835 MiB de margen en una GPU de 2.048 MiB), porque `per_layer_token_embd.weight` reside en RAM del host con `TENSOR_READ_LAZY`.",
    ),
    (
        "Explain how per-group scale compression (`g=128`) in ternary sub-2-bit quantization interacts with Sylvester-Walsh-Hadamard preprocessing.",
        "1. Raw heavy-tailed weight outliers blow up per-group scale d and crush normal weights toward zero.\n2. Multiplying W by D @ H mixes coordinates orthogonally so group distributions concentrate around Gaussian/sub-Gaussian mass.\n3. Runtime applies identical D @ H to activations x, preserving exact matmul dot product.",
        "Rotating weights and activations with a randomized diagonal sign vector followed by a normalized Sylvester-Hadamard matrix spreads channel outliers across each 512-wide block. Within every 128-weight quantization group, maximum magnitudes drop cleanly, shrinking ternary rounding error while runtime FWHT recovers the exact inner product.",
    ),
    (
        "Write a thread-safe C++ ring buffer enqueue helper that returns `false` without blocking when full.",
        "Use modular index `(head + 1) % capacity == tail` under `std::lock_guard<std::mutex>` to check full state safely.",
        "```cpp\nbool try_push(int val) {\n    std::lock_guard<std::mutex> lock(mtx_);\n    size_t next = (head_ + 1) % cap_;\n    if (next == tail_) return false;\n    buf_[head_] = val;\n    head_ = next;\n    return true;\n}\n```",
    ),
    (
        "Si una secuencia de prefill tiene 1.024 tokens y el ancho de banda de memoria de la GTX 1050 es 112 GB/s mientras el pico FP32 es 1,86 TFLOP/s, cual es la intensidad aritmetica de equilibrio (ridge point)?",
        "Ridge point I* = Pico FLOP/s / Ancho de banda B/s = (1.86e12) / (112e9) = 16.61 FLOP/byte.\nEn decode con batch=1, una capa lineal de 2 bytes/parametro (FP16) tiene intensidad ~1 FLOP/byte (memory-bound); en PQ2_0 (~0.27 bytes/peso) sube a ~7.4x mayor eficiencia de bytes por peso.",
        "El punto de inflexion (*ridge point*) es **16,6 FLOP/byte** (`1.860 / 112`). El *decode* con `batch=1` queda claramente limitado por ancho de banda, por lo que comprimir pesos de 16 bits a ~2,13 bits acelera directamente la lectura de memoria.",
    ),
    (
        "Return ONLY valid JSON summarizing a SLO violation alert with `slo`, `target`, `observed`, and `mitigation`.",
        "Build minimal strict JSON object with numeric target/observed percentages and concise mitigation string.",
        '{\n  "slo": "availability_99_9",\n  "target": 99.9,\n  "observed": 99.42,\n  "mitigation": "shed_non_critical_batch_traffic"\n}',
    ),
]

Q = '<|"|>'

TOOL_TRACES: list[str] = [
    (
        "<bos><|turn>system\n<|think|>\n"
        "You are an edge systems assistant. Use declared tools before estimating hardware budgets."
        f"<|tool>declaration:check_vram_budget{{description:{Q}Compute GPU VRAM footprint excluding TENSOR_READ_LAZY host weights.{Q},parameters:{{properties:{{ctx_tokens:{{description:{Q}Context window length.{Q},type:{Q}INTEGER{Q}}},embd_quant:{{description:{Q}Quantization format for token_embd.{Q},type:{Q}STRING{Q}}},model_tag:{{description:{Q}Model identifier.{Q},type:{Q}STRING{Q}}}}},required:[{Q}model_tag{Q},{Q}embd_quant{Q},{Q}ctx_tokens{Q}],type:{Q}OBJECT{Q}}}}}<tool|><turn|>\n"
        "<|turn>user\nCheck whether gemma4_e2b fits on a 2048 MiB GPU with Q6_K embeddings and 2048 context.<turn|>\n"
        "<|turn>model\n<|channel>thought\nI should call `check_vram_budget` with model_tag=gemma4_e2b, embd_quant=Q6_K, and ctx_tokens=2048.\n<channel|>"
        f"<|tool_call>call:check_vram_budget{{ctx_tokens:2048,embd_quant:{Q}Q6_K{Q},model_tag:{Q}gemma4_e2b{Q}}}<tool_call|>"
        "<|tool_response>response:check_vram_budget{fits:true,host_ple_mib:1837.5,total_vram_mib:1021.0,weights_mib:828.9}<tool_response|>"
        "<|channel>thought\nThe tool confirms total VRAM usage is 1021.0 MiB (828.9 MiB weights + KV cache) while 1837.5 MiB stays on CPU RAM.\n<channel|>"
        "`gemma4_e2b` fits comfortably in 2048 MiB VRAM using **1021.0 MiB** total on GPU (828.9 MiB weights plus KV/runtime overhead), with 1837.5 MiB of per-layer embeddings offloaded lazily on host RAM.<turn|>\n<eos>"
    ),
    (
        "<bos><|turn>system\n<|think|>\n"
        "Eres un asistente tecnico de MLOps. Consulta la telemetria del nodo antes de aprobar un canary."
        f"<|tool>declaration:query_prometheus_slo{{description:{Q}Read tail latency and error rate for an inference deployment.{Q},parameters:{{properties:{{namespace:{{description:{Q}Kubernetes namespace.{Q},type:{Q}STRING{Q}}},service:{{description:{Q}Service name.{Q},type:{Q}STRING{Q}}}}},required:[{Q}namespace{Q},{Q}service{Q}],type:{Q}OBJECT{Q}}}}}<tool|><turn|>\n"
        "<|turn>user\nVerifica el estado del despliegue `gemma4-edge-canary` en el namespace `serving-edge`.<turn|>\n"
        "<|turn>model\n<|channel>thought\nDebo consultar `query_prometheus_slo` para obtener p99 y tasa de errores HTTP 5xx antes de responder.\n<channel|>"
        f"<|tool_call>call:query_prometheus_slo{{namespace:{Q}serving-edge{Q},service:{Q}gemma4-edge-canary{Q}}}<tool_call|>"
        f"<|tool_response>response:query_prometheus_slo{{error_rate_pct:0.0,p99_ms:41.8,status:{Q}healthy{Q}}}<tool_response|>"
        "<|channel>thought\nCon p99=41.8 ms y 0.0% de errores, el servicio cumple el SLO.\n<channel|>"
        "El servicio `gemma4-edge-canary` esta **healthy** en `serving-edge`: latencia `p99 = 41.8 ms` y `0.0%` de errores.<turn|>\n<eos>"
    ),
    (
        "<bos><|turn>system\n<|think|>\n"
        "Verify GGUF tensor quantization types before running inference benchmarks."
        f"<|tool>declaration:verify_pq2_layout{{description:{Q}Check that protected tensors did not collapse into PQ2_0.{Q},parameters:{{properties:{{gguf_file:{{description:{Q}Filename inside models directory.{Q},type:{Q}STRING{Q}}}}},required:[{Q}gguf_file{Q}],type:{Q}OBJECT{Q}}}}}<tool|><turn|>\n"
        "<|turn>user\nAudit `gemma4-e2b-qat-PQ2_0.gguf` to verify `inp_gate` and `proj` precision.<turn|>\n"
        "<|turn>model\n<|channel>thought\nCall `verify_pq2_layout` to inspect tensor types via GGUF header metadata.\n<channel|>"
        f"<|tool_call>call:verify_pq2_layout{{gguf_file:{Q}gemma4-e2b-qat-PQ2_0.gguf{Q}}}<tool_call|>"
        f"<|tool_response>response:verify_pq2_layout{{decoder_pq2_count:205,inp_gate_type:{Q}Q6_K{Q},leaked_non_decoder_pq2:0,proj_type:{Q}Q6_K{Q}}}<tool_response|>"
        "<|channel>thought\nAll 205 decoder tensors use PQ2_0 and both PLE projections retain Q6_K with zero leakage.\n<channel|>"
        "Audit passed cleanly: all **205** `DECODER_LINEAR` tensors use `PQ2_0`, while `inp_gate` and `proj` stay protected in `Q6_K` (`0` leaked tensors).<turn|>\n<eos>"
    ),
]


def wrap_gemma4_think_turn(user: str, think: str, ans: str, system: str | None = None) -> str:
    sys_msg = system or "Respond concisely and verify constraints step by step."
    return (
        "<bos><|turn>system\n<|think|>\n"
        f"{sys_msg}<turn|>\n"
        f"<|turn>user\n{user}<turn|>\n"
        f"<|turn>model\n<|channel>thought\n{think}\n<channel|>{ans}<turn|>\n<eos>"
    )


def build_repo_code_prose_and_chat() -> tuple[list[str], list[str]]:
    prose_blocks: list[str] = []
    chat_blocks: list[str] = []

    # 1. Tail of wiki.test.raw strictly past eval chunks (first 60,000 bytes reserved for 8-chunk PPL)
    wiki = REPO / "b3_1_hadamard_bonsai" / "data" / "wikitext-2-raw" / "wiki.test.raw"
    if not wiki.is_file():
        raise FileNotFoundError(f"Missing WikiText-2 test corpus at {wiki}")
    wiki_txt = wiki.read_text(encoding="utf-8", errors="replace")
    wiki_tail = wiki_txt[60000:].strip()
    if len(wiki_tail) < 100000:
        raise RuntimeError(f"Unexpectedly short wiki tail: {len(wiki_tail)} chars")
    for pos in range(0, len(wiki_tail), 3200):
        seg = wiki_tail[pos : pos + 3200].strip()
        if seg:
            prose_blocks.append(f"<bos>{seg}<eos>")

    # 2. Repo source code snippets (Python / CUDA C++ / Bash / Markdown docs) for prose/code + code chat
    code_targets = [
        ("Explain what this Python benchmarking utility measures and list its inputs:", REPO / "b1_1_strides/bench_strides.py"),
        ("Summarize the CUDA shared-memory tiling logic implemented in this kernel file:", REPO / "b1_2_cuda_gemm/sgemm.cu"),
        ("Inspect this KV-cache VRAM calculator script and explain the bottleneck formula:", REPO / "b2_1_kv_cache/kv_calc.py"),
        ("Review this profiling script and describe how it inspects GPU execution:", REPO / "b1_3_profiling/profile_trace.py"),
        ("Summarize this quantization helper and explain its GGUF metadata contract:", SCRIPT_DIR / "apply_hadamard_gemma4.py"),
    ]
    for prompt, path in code_targets:
        if not path.is_file():
            continue
        txt = path.read_text(encoding="utf-8", errors="replace")
        for i in range(0, min(len(txt), 14000), 1800):
            seg = txt[i : i + 1800].strip()
            if len(seg) < 200:
                continue
            prose_blocks.append(f"<bos>File: {path.name}\n{seg}<eos>")
            lines = [ln.strip() for ln in seg.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            syms = [ln[:80] for ln in lines[:4]]
            think = (
                f"1. Read snippet from `{path.name}` ({len(seg)} chars).\n"
                f"2. Key definitions/operations: {'; '.join(syms)}.\n"
                f"3. Summarize behavior concisely."
            )
            ans = "Key operations in this segment:\n" + "\n".join(f"- `{s}`" for s in syms[:3])
            chat_blocks.append(wrap_gemma4_think_turn(f"{prompt}\n\n```\n{seg}\n```", think, ans))

    # 3. Course playbooks (Spanish & English domain vocabulary)
    for rel in (
        "docs/temario/00-master-playbook.md",
        "docs/temario/01-agentic-mlops-playbook.md",
        "docs/temario/02-tronco-comun-y-itinerarios.md",
        "docs/temario/03-edge-ai-ternary-playbook.md",
    ):
        p = REPO / rel
        if not p.is_file():
            continue
        sections = re.split(r"(?=^##\s+)", p.read_text(encoding="utf-8", errors="replace"), flags=re.M)
        for sec in sections:
            sec = sec.strip()
            if len(sec) < 300 or len(sec) > 3500:
                continue
            prose_blocks.append(f"<bos>{sec}<eos>")
            first = sec.splitlines()[0].lstrip("# ").strip()
            preview = " ".join(ln.strip() for ln in sec.splitlines()[1:6] if ln.strip())[:320]
            chat_blocks.append(
                wrap_gemma4_think_turn(
                    f'Resume brevemente los objetivos tecnicos de "{first}":\n\n{sec[:1100]}',
                    f"1. Identificar la seccion `{first}`.\n2. Extraer metricas y requisitos clave.\n3. Redactar resumen tecnico.",
                    f"**{first}**: {preview}",
                )
            )

    return prose_blocks, chat_blocks


def build_dump_tokens_if_needed(build_bin_dir: Path) -> Path:
    src = SCRIPT_DIR / "dump_tokens_gemma4.cpp"
    src.write_text(
        """#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <input.txt> <out.i32> [add_special=0|1]\\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * text_path  = argv[2];
    const char * out_path   = argv[3];
    const bool add_special  = (argc >= 5) ? (std::atoi(argv[4]) != 0) : false;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load vocab from %s\\n", model_path);
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ifstream ifs(text_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "failed to open %s\\n", text_path);
        return 3;
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(sz), '\\0');
    if (sz > 0 && !ifs.read(&text[0], sz)) {
        std::fprintf(stderr, "failed to read %s\\n", text_path);
        return 4;
    }

    int n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, add_special, true);
    if (n < 0) n = -n;
    std::vector<llama_token> tokens(static_cast<size_t>(n));
    int rc = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(), n, add_special, true);
    if (rc < 0) {
        std::fprintf(stderr, "llama_tokenize error %d\\n", rc);
        return 5;
    }
    tokens.resize(static_cast<size_t>(rc));

    std::ofstream ofs(out_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
    std::printf("[ok] tokenized %zu bytes (add_special=%d) -> %zu tokens -> %s\\n", text.size(), add_special ? 1 : 0, tokens.size(), out_path);

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
""",
        encoding="utf-8",
    )

    host_bin = build_bin_dir / "dump_tokens_gemma4"
    prism_inc = "/work/b3_1_hadamard_bonsai/.build/tmp/prism-src/include"
    prism_ggml_inc = "/work/b3_1_hadamard_bonsai/.build/tmp/prism-src/ggml/include"
    prism_lib = "/work/b3_1_hadamard_bonsai/.build/bin-prism"
    src_c = f"/work/{src.relative_to(REPO).as_posix()}"
    out_c = f"/work/{host_bin.relative_to(REPO).as_posix()}"
    build_bin_dir.mkdir(parents=True, exist_ok=True)
    host_repo = str(REPO)
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",  # libggml-cuda.so needs libcuda (link + load time)
        "-v",
        f"{host_repo}:/work",
        DOCKER_IMAGE,
        "bash",
        "-lc",
        (
            f"g++ -O2 -std=c++17 -I{prism_inc} -I{prism_ggml_inc} "
            f"{src_c} -L{prism_lib} -Wl,-rpath,{prism_lib} -lllama -lggml -o {out_c}"
        ),
    ]
    subprocess.run(cmd, check=True)
    return host_bin


def run_dump_tokens(dump_bin: Path, model_path: Path, text_path: Path, out_i32: Path, add_special: int = 0) -> np.ndarray:
    host_repo = str(REPO)
    bin_c = f"/work/{dump_bin.relative_to(REPO).as_posix()}"
    mod_c = f"/work/{model_path.relative_to(REPO).as_posix()}"
    txt_c = f"/work/{text_path.relative_to(REPO).as_posix()}"
    out_c = f"/work/{out_i32.relative_to(REPO).as_posix()}"
    prism_lib = "/work/b3_1_hadamard_bonsai/.build/bin-prism"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",  # libggml-cuda.so needs libcuda (link + load time)
        "-v",
        f"{host_repo}:/work",
        "-e",
        f"LD_LIBRARY_PATH={prism_lib}",
        DOCKER_IMAGE,
        bin_c,
        mod_c,
        txt_c,
        out_c,
        str(add_special),
    ]
    subprocess.run(cmd, check=True)
    return np.fromfile(out_i32, dtype=np.int32)


def verify_special_tokens(dump_bin: Path, model_path: Path, work_tmp: Path) -> dict[str, int]:
    """Assert every Gemma 4 special marker tokenizes to its exact single vocabulary ID."""
    marker_txt = work_tmp / "special_probe.txt"
    marker_i32 = work_tmp / "special_probe.i32"
    observed: dict[str, int] = {}
    for tok_str, expected_id in EXPECTED_SPECIAL_IDS.items():
        marker_txt.write_text(tok_str, encoding="utf-8")
        arr = run_dump_tokens(dump_bin, model_path, marker_txt, marker_i32, add_special=0)
        assert arr.shape == (1,) and int(arr[0]) == expected_id, (
            f"Special token {tok_str!r} tokenized to {arr.tolist()} instead of [{expected_id}]!"
        )
        observed[tok_str] = int(arr[0])
    return observed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-tag", choices=("gemma4_e2b", "gemma4_e4b"), default="gemma4_e2b")
    parser.add_argument("--source-type", choices=("bf16", "qat"), default="qat")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--n-chunks", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--prose-frac", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-i32", type=Path, default=None)
    parser.add_argument("--manifest-out", type=Path, default=None)
    args = parser.parse_args()
    args.model_path = args.model_path.resolve()

    if not args.model_path.is_file():
        raise FileNotFoundError(f"Model GGUF not found: {args.model_path}")

    hdr = read_gguf_header(args.model_path)
    kv = kv_as_dict(hdr)
    add_bos_meta = kv.get("tokenizer.ggml.add_bos_token")
    eos_id_meta = kv.get("tokenizer.ggml.eos_token_id")
    bos_id_meta = kv.get("tokenizer.ggml.bos_token_id")
    print(f"[vocab] add_bos_token={add_bos_meta} bos_id={bos_id_meta} eos_id={eos_id_meta}")

    work_tmp = SCRIPT_DIR / ".build" / "tmp"
    work_bin = SCRIPT_DIR / ".build" / "bin"
    work_tmp.mkdir(parents=True, exist_ok=True)
    dump_bin = build_dump_tokens_if_needed(work_bin)

    verified_single_ids = verify_special_tokens(dump_bin, args.model_path, work_tmp)
    print(f"[ok] Single-ID assertion passed for all {len(verified_single_ids)} Gemma 4 special tokens.")

    prose_blocks, repo_chats = build_repo_code_prose_and_chat()
    chat_blocks = [wrap_gemma4_think_turn(u, th, a) for u, th, a in THINK_CHAT_TRACES] * 10
    chat_blocks.extend(TOOL_TRACES * 14)
    chat_blocks.extend(repo_chats * 3)

    rng = random.Random(args.seed)
    rng.shuffle(prose_blocks)
    rng.shuffle(chat_blocks)

    prose_txt = work_tmp / f"calib_{args.model_tag}_prose.txt"
    chat_txt = work_tmp / f"calib_{args.model_tag}_chat.txt"
    prose_i32 = work_tmp / f"calib_{args.model_tag}_prose.i32"
    chat_i32 = work_tmp / f"calib_{args.model_tag}_chat.i32"

    prose_txt.write_text("\n\n".join(prose_blocks), encoding="utf-8")
    chat_txt.write_text("\n".join(chat_blocks), encoding="utf-8")

    # Use add_special=0 because every document already starts with explicit <bos> and ends with <eos>.
    prose_toks = run_dump_tokens(dump_bin, args.model_path, prose_txt, prose_i32, add_special=0)
    chat_toks = run_dump_tokens(dump_bin, args.model_path, chat_txt, chat_i32, add_special=0)

    n_prose_chunks = round(args.n_chunks * args.prose_frac)
    n_chat_chunks = args.n_chunks - n_prose_chunks
    need_prose = n_prose_chunks * args.seq_len
    need_chat = n_chat_chunks * args.seq_len

    assert prose_toks.size >= need_prose, (
        f"Prose/code pool too small: {prose_toks.size} tokens < {need_prose} needed"
    )
    if chat_toks.size < need_chat:
        reps = (need_chat + chat_toks.size - 1) // chat_toks.size
        chat_toks = np.tile(chat_toks, reps)

    p_chunks = prose_toks[:need_prose].reshape(n_prose_chunks, args.seq_len)
    c_chunks = chat_toks[:need_chat].reshape(n_chat_chunks, args.seq_len)
    combined = np.concatenate([p_chunks, c_chunks], axis=0)

    perm = np.random.default_rng(args.seed).permutation(args.n_chunks)
    combined = np.ascontiguousarray(combined[perm], dtype=np.int32)

    out_i32 = args.out_i32 or (SCRIPT_DIR / ".build" / f"calib_{args.model_tag}_{args.source_type}_{args.n_chunks}c.i32")
    out_i32.parent.mkdir(parents=True, exist_ok=True)
    combined.reshape(-1).tofile(out_i32)

    # Strict audit on packed tokens: every critical Gemma 4 special token must appear with count > 0
    flat = combined.reshape(-1)
    special_counts = {tok: int(np.sum(flat == tid)) for tok, tid in EXPECTED_SPECIAL_IDS.items()}
    missing = [tok for tok, cnt in special_counts.items() if cnt <= 0]
    assert not missing, f"Missing Gemma 4 special tokens in final calib .i32: {missing} (counts={special_counts})"

    manifest = {
        "model_tag": args.model_tag,
        "source_type": args.source_type,
        "model_file": args.model_path.name,
        "add_bos_token_meta": add_bos_meta,
        "n_chunks": args.n_chunks,
        "seq_len": args.seq_len,
        "total_tokens": int(flat.size),
        "n_prose_chunks": n_prose_chunks,
        "n_chat_chunks": n_chat_chunks,
        "prose_pool_tokens": int(prose_toks.size),
        "chat_pool_tokens": int(chat_toks.size),
        "verified_single_token_ids": verified_single_ids,
        "calib_special_token_counts": special_counts,
        "out_i32_name": out_i32.name,
    }
    manifest_out = args.manifest_out or (SCRIPT_DIR / "artifacts" / f"calib_{args.model_tag}_{args.source_type}_manifest.json")
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Saved {args.n_chunks}x{args.seq_len}={flat.size} tokens to {out_i32.name}")
    print(f"[ok] Special token counts: {special_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
