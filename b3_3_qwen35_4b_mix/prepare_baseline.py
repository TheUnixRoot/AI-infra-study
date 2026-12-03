#!/usr/bin/env python3
"""Paso único previo (0 EUR API) para Qwen3.5-4B precisión mixta en D:.

1. Descarga `unsloth/Qwen3.5-4B-GGUF` (`Qwen3.5-4B-BF16.gguf`) en `models/` sin tocar `C:`.
2. Inspecciona todos los tensores con `GGUFReader` (o fallback puro) -> `anatomy_qwen35_4b.json`.
3. Compila herramientas CPU AVX2 (`llama-imatrix`, `llama-perplexity`) si faltan en `.bin/cpu/`.
4. Genera `imatrix_qwen35_4b.dat` (una sola vez) sobre corpus mixto (~96 chunks).
5. Calcula dos bases KLD disjuntas sobre el checkpoint BF16 en CPU:
   - `logits/dev_base.kld` (12 chunks x 512 tokens)
   - `logits/heldout_base.kld` (12 chunks x 512 tokens disjuntos)
6. Ejecuta `eval_sealed_mix.py` y `eval_heldout_mix.py` sobre la receta base y guarda `baseline_mix_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from b3_3_qwen35_4b_mix.mix_common import (  # noqa: E402
    CTX_KLD_EVAL,
    HF_FILE_DEFAULT,
    HF_REPO_DEFAULT,
    KLD_CHUNKS,
    resolve_repo_and_asset_dir,
    run_docker_cmd,
    to_work_path,
)

TECH_CODE_SNIPPETS = """\
# Mixed-precision calibration block: CUDA kernels, systems, C++ and Python
#include <cuda_runtime.h>
#include <stdint.h>

template <int R>
__global__ void grouped_dot_kernel(const uint32_t* w, const float* scales, const float* x, float* y, int M, int K) {
    int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= M) return;
    int lane = threadIdx.x & 31;
    for (int r = 0; r < R; ++r) {
        if (row0 + r < M && lane == 0) y[row0 + r] = scales[row0 + r] * x[0];
    }
}

def schedule_batches(items: list[dict], max_vram_mib: int = 1900) -> list[list[dict]]:
    batches, cur, used = [], [], 0
    for item in items:
        cost = int(item.get("size_mib", 64))
        if cur and used + cost > max_vram_mib:
            batches.append(cur)
            cur, used = [], 0
        cur.append(item)
        used += cost
    if cur:
        batches.append(cur)
    return batches
"""

CHAT_CALIB_SAMPLES = [
    '<|im_start|>system\nYou are a precise systems engineering assistant.<|im_end|>\n'
    '<|im_start|>user\nExplain why memory bandwidth limits batch=1 LLM decode on Pascal GPUs and return JSON with keys "bottleneck", "unit", "mitigation".<|im_end|>\n'
    '<|im_start|>assistant\n{"bottleneck": "global DRAM bandwidth", "unit": "GB/s", "mitigation": "2-bit/4-bit weight compression with group-wise scales and register reuse"}<|im_end|>\n',
    '<|im_start|>user\nExplica en tres puntos breves cómo afecta el KV cache en F16 frente a Q4_0 en modelos híbridos Gated DeltaNet + GQA.<|im_end|>\n'
    '<|im_start|>assistant\n1. Solo las capas de atención completa acumulan KV cache proporcional al contexto.\n2. Las capas Gated DeltaNet mantienen estado recurrente fijo independiente de L.\n3. En GPUs sin Tensor Cores, F16 evita el coste ALU de desquantizar bloques pequeños.<|im_end|>\n',
]


def _read_gguf_tensors_pure_python(gguf_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parser ligero de cabecera GGUF cuando la librería `gguf` no está instalada."""
    ggml_type_names = {
        0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
        10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16",
    }
    type_bpw = {"F32": 32.0, "F16": 16.0, "BF16": 16.0, "Q8_0": 8.5}

    with gguf_path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Archivo GGUF inválido: {gguf_path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver < 2:
            raise ValueError(f"Versión GGUF no soportada: {ver}")

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(vt: int) -> Any:
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            if vt in fmts:
                fmt = fmts[vt]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if vt == 8:
                return rstr()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [rval(et) for _ in range(cnt)]
            raise ValueError(f"Tipo KV GGUF desconocido: {vt}")

        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            val = rval(vt)
            if not isinstance(val, list) or len(val) <= 8:
                kv[k] = val

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, _offset = struct.unpack("<IQ", f.read(12))
            tname = ggml_type_names.get(ttype, f"TYPE_{ttype}")
            numel = 1
            for d in dims:
                numel *= int(d)
            bpw = type_bpw.get(tname, 16.0)
            tensors.append(
                {
                    "name": name,
                    "shape": dims,
                    "type": tname,
                    "numel": numel,
                    "size_mib": round(numel * (bpw / 8.0) / (1024.0 * 1024.0), 3),
                }
            )
    return kv, tensors


def inspect_gguf_anatomy(gguf_path: Path, out_json: Path) -> dict[str, Any]:
    """Inspecciona tensores del GGUF BF16/F16, separa GQA vs Gated DeltaNet y detecta embeddings atados."""
    kv_meta: dict[str, Any] = {}
    tensors: list[dict[str, Any]] = []

    try:
        from gguf import GGUFReader  # type: ignore

        reader = GGUFReader(str(gguf_path), "r")
        for key, field in reader.fields.items():
            try:
                val = field.parts[field.data[-1]].tolist() if len(field.data) == 1 else None
                if isinstance(val, list) and all(isinstance(x, int) for x in val):
                    kv_meta[key] = bytes(val).decode("utf-8", "replace")
                elif val is not None:
                    kv_meta[key] = val[0] if isinstance(val, list) and len(val) == 1 else val
            except Exception:
                continue
        for t in reader.tensors:
            shape = [int(x) for x in t.shape]
            numel = 1
            for d in shape:
                numel *= d
            tensors.append(
                {
                    "name": t.name,
                    "shape": shape,
                    "type": str(t.tensor_type.name),
                    "numel": numel,
                    "size_mib": round(float(t.n_bytes) / (1024.0 * 1024.0), 3),
                }
            )
    except ImportError:
        kv_meta, tensors = _read_gguf_tensors_pure_python(gguf_path)

    tensor_names = {t["name"] for t in tensors}
    tied_embeddings = "output.weight" not in tensor_names

    gqa_layers: set[int] = set()
    gdn_layers: set[int] = set()
    all_layers: set[int] = set()
    for t in tensors:
        m = re.match(r"blk\.(\d+)\.(.+)", t["name"])
        if not m:
            continue
        lid = int(m.group(1))
        all_layers.add(lid)
        suffix = m.group(2)
        if suffix.startswith("ssm_") or "qkv" in suffix:
            gdn_layers.add(lid)
        elif suffix.startswith("attn_q.") or suffix.startswith("attn_k.") or suffix.startswith("attn_v."):
            gqa_layers.add(lid)

    anatomy = {
        "model_path": str(gguf_path.name),
        "architecture": kv_meta.get("general.architecture", "qwen35"),
        "n_tensors": len(tensors),
        "total_params": sum(t["numel"] for t in tensors),
        "total_bf16_mib": round(sum(t["size_mib"] for t in tensors), 2),
        "tied_embeddings": tied_embeddings,
        "num_layers": len(all_layers),
        "gqa_layers": sorted(gqa_layers),
        "gated_deltanet_layers": sorted(gdn_layers - gqa_layers),
        "tensors": tensors,
    }
    out_json.write_text(json.dumps(anatomy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return anatomy


def ensure_cpu_tools(repo_root: Path, asset_dir: Path) -> Path:
    """Compila `llama-imatrix` y `llama-perplexity` en modo CPU-only AVX2 dentro de `.bin/cpu/`."""
    cpu_bin = asset_dir / ".bin" / "cpu"
    if (cpu_bin / "llama-imatrix").is_file() and (cpu_bin / "llama-perplexity").is_file():
        return cpu_bin

    src_candidates = [
        repo_root / "b3_1_hadamard_bonsai" / ".build" / "tmp" / "prism-pascal-src",
        repo_root / "b3_1_hadamard_bonsai" / ".build" / "tmp" / "prism-src",
    ]
    src_dir = next((p for p in src_candidates if (p / "CMakeLists.txt").is_file()), None)
    if src_dir is None:
        raise FileNotFoundError(
            "No se encontró fuente de llama.cpp en b3_1_hadamard_bonsai/.build/tmp/prism-src"
        )

    cpu_bin.mkdir(parents=True, exist_ok=True)
    src_work = to_work_path(src_dir, repo_root)
    out_work = to_work_path(cpu_bin, repo_root)
    cmd = (
        f"rm -rf /tmp/bld-cpu-tools && "
        f'cmake -S "{src_work}" -B /tmp/bld-cpu-tools -G Ninja '
        f"-DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=OFF "
        f"-DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON "
        f"-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF "
        f"-DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_UI=OFF "
        f"-DCMAKE_BUILD_RPATH='$ORIGIN' -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON && "
        f"cmake --build /tmp/bld-cpu-tools --target llama-imatrix llama-perplexity -j$(nproc) && "
        f'cp -a /tmp/bld-cpu-tools/bin/llama-imatrix /tmp/bld-cpu-tools/bin/llama-perplexity /tmp/bld-cpu-tools/bin/*.so* "{out_work}/" && '
        f"rm -rf /tmp/bld-cpu-tools"
    )
    print("[prepare] Compilando llama-imatrix + llama-perplexity CPU-only AVX2...", flush=True)
    proc = run_docker_cmd(repo_root, cmd, use_gpu=False, timeout_s=600)
    if proc.returncode != 0:
        raise RuntimeError(f"Error compilando herramientas CPU:\n{(proc.stdout + proc.stderr)[-2000:]}")
    return cpu_bin


def download_bf16_model(asset_dir: Path, repo_id: str, filename: str) -> Path:
    """Descarga el GGUF BF16/F16 directamente dentro de D:/.../b3_3_qwen35_4b_mix/models/."""
    models_dir = asset_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / filename
    if target.is_file() and target.stat().st_size > 1_000_000_000:
        print(f"[prepare] Checkpoint base ya existe: {target} ({target.stat().st_size / 1024**3:.2f} GiB)")
        return target

    cache_dir = asset_dir / "tmp" / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_dir)
    os.environ["TMP"] = str(asset_dir / "tmp")
    os.environ["TEMP"] = str(asset_dir / "tmp")
    os.environ["TMPDIR"] = str(asset_dir / "tmp")

    import shutil
    from huggingface_hub import hf_hub_download  # type: ignore

    print(f"[prepare] Descargando {repo_id}/{filename} hacia {models_dir} (sin tocar C:)...", flush=True)
    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(models_dir),
            cache_dir=str(cache_dir),
        )
    )
    if target.is_file() and target.stat().st_size > 1_000_000_000:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return downloaded


def prepare_text_splits(repo_root: Path, asset_dir: Path) -> tuple[Path, Path, Path]:
    """Prepara splits disjuntos `dev` (chunks 0..11) y `heldout` (muy por detrás del chunk 40) + `calib_imatrix.txt`."""
    wiki_path = repo_root / "b3_1_hadamard_bonsai" / "data" / "wikitext-2-raw" / "wiki.test.raw"
    if not wiki_path.is_file():
        raise FileNotFoundError(f"No existe WikiText-2 test raw en {wiki_path}")

    raw_text = wiki_path.read_text(encoding="utf-8", errors="replace")
    if len(raw_text) < 400_000:
        raise RuntimeError(f"WikiText-2 demasiado corto ({len(raw_text)} chars) para splits disjuntos")

    data_dir = asset_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 12 chunks x 512 tokens son ~28-35 KB de texto inglés; cogemos ~80 KB del principio para dev
    # y ~80 KB a partir del carácter 320.000 (claramente más allá del chunk 40+) para heldout.
    dev_txt = data_dir / "dev_wikitext.txt"
    heldout_txt = data_dir / "heldout_wikitext.txt"
    calib_txt = data_dir / "calib_imatrix.txt"

    dev_slice = raw_text[:90_000]
    tail_start = raw_text.find("\n\n", 320_000)
    if tail_start < 0:
        tail_start = 320_000
    heldout_slice = raw_text[tail_start : tail_start + 90_000]

    dev_txt.write_text(dev_slice, encoding="utf-8")
    heldout_txt.write_text(heldout_slice, encoding="utf-8")

    # Corpus mixto para imatrix: ~60% prosa técnica/wiki (zona media disjunta 120k..280k) + código + chat JSON
    mid_slice = raw_text[120_000:260_000]
    calib_parts = [mid_slice]
    for idx in range(25):
        calib_parts.append(f"\n\n// Block {idx}\n" + TECH_CODE_SNIPPETS)
        calib_parts.append("\n" + CHAT_CALIB_SAMPLES[idx % len(CHAT_CALIB_SAMPLES)])
    calib_txt.write_text("\n".join(calib_parts), encoding="utf-8")
    return calib_txt, dev_txt, heldout_txt


def generate_imatrix_and_logits(
    repo_root: Path,
    asset_dir: Path,
    cpu_bin: Path,
    bf16_path: Path,
    calib_txt: Path,
    dev_txt: Path,
    heldout_txt: Path,
    *,
    imatrix_chunks: int = 96,
    threads: int = 4,
) -> tuple[Path, Path, Path]:
    """Ejecuta `llama-imatrix` y genera `dev_base.kld` + `heldout_base.kld` sobre BF16 en CPU."""
    imatrix_dat = asset_dir / "imatrix_qwen35_4b.dat"
    logits_dir = asset_dir / "logits"
    logits_dir.mkdir(parents=True, exist_ok=True)
    dev_kld = logits_dir / "dev_base.kld"
    heldout_kld = logits_dir / "heldout_base.kld"

    cpu_ld = to_work_path(cpu_bin, repo_root)
    bf16_w = to_work_path(bf16_path, repo_root)

    if not imatrix_dat.is_file():
        print(f"[prepare] Generando {imatrix_dat.name} ({imatrix_chunks} chunks en CPU)...", flush=True)
        imatrix_bin = to_work_path(cpu_bin / "llama-imatrix", repo_root)
        calib_w = to_work_path(calib_txt, repo_root)
        out_w = to_work_path(imatrix_dat, repo_root)
        cmd = (
            f'export LD_LIBRARY_PATH="{cpu_ld}"; '
            f'"{imatrix_bin}" -m "{bf16_w}" -f "{calib_w}" -o "{out_w}" '
            f"-c {CTX_KLD_EVAL} --chunks {imatrix_chunks} -t {threads} -ngl 0"
        )
        proc = run_docker_cmd(repo_root, cmd, use_gpu=False, timeout_s=3600)
        if proc.returncode != 0 or not imatrix_dat.is_file():
            raise RuntimeError(f"Error generando imatrix:\n{(proc.stdout + proc.stderr)[-2000:]}")

    ppl_bin = to_work_path(cpu_bin / "llama-perplexity", repo_root)
    for label, txt_path, kld_path in (
        ("dev", dev_txt, dev_kld),
        ("heldout", heldout_txt, heldout_kld),
    ):
        if kld_path.is_file():
            print(f"[prepare] Logits {label} ya existen: {kld_path.name}")
            continue
        print(f"[prepare] Calculando {kld_path.name} ({KLD_CHUNKS}x{CTX_KLD_EVAL} en CPU BF16)...", flush=True)
        txt_w = to_work_path(txt_path, repo_root)
        kld_w = to_work_path(kld_path, repo_root)
        cmd = (
            f'export LD_LIBRARY_PATH="{cpu_ld}"; '
            f'"{ppl_bin}" -m "{bf16_w}" -f "{txt_w}" -c {CTX_KLD_EVAL} --chunks {KLD_CHUNKS} '
            f'-t {threads} -ngl 0 -b {CTX_KLD_EVAL} -ub {CTX_KLD_EVAL} --kl-divergence-base "{kld_w}"'
        )
        proc = run_docker_cmd(repo_root, cmd, use_gpu=False, timeout_s=3600)
        if proc.returncode != 0 or not kld_path.is_file():
            raise RuntimeError(f"Error generando {kld_path.name}:\n{(proc.stdout + proc.stderr)[-2000:]}")

    return imatrix_dat, dev_kld, heldout_kld


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepara baseline BF16, imatrix y logits dev/heldout para Qwen3.5-4B")
    parser.add_argument("--repo-id", default=HF_REPO_DEFAULT)
    parser.add_argument("--filename", default=HF_FILE_DEFAULT)
    parser.add_argument("--imatrix-chunks", type=int, default=96)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-baseline-eval", action="store_true")
    args = parser.parse_args()

    repo_root, asset_dir = resolve_repo_and_asset_dir()
    bf16_path = download_bf16_model(asset_dir, args.repo_id, args.filename)
    anatomy = inspect_gguf_anatomy(bf16_path, asset_dir / "anatomy_qwen35_4b.json")
    print(
        f"[prepare] Anatomía guardada: layers={anatomy['num_layers']} "
        f"(GQA={len(anatomy['gqa_layers'])}, GDN={len(anatomy['gated_deltanet_layers'])}), "
        f"tied={anatomy['tied_embeddings']}, bf16={anatomy['total_bf16_mib']} MiB"
    )

    cpu_bin = ensure_cpu_tools(repo_root, asset_dir)
    calib_txt, dev_txt, heldout_txt = prepare_text_splits(repo_root, asset_dir)
    generate_imatrix_and_logits(
        repo_root,
        asset_dir,
        cpu_bin,
        bf16_path,
        calib_txt,
        dev_txt,
        heldout_txt,
        imatrix_chunks=args.imatrix_chunks,
        threads=args.threads,
    )

    if not args.skip_baseline_eval:
        print("[prepare] Ejecutando evaluación inicial (receta base IQ2_S)...", flush=True)
        dev_proc = subprocess.run(
            [sys.executable, str(asset_dir / "eval_sealed_mix.py"), "--keep-on-pass"],
            cwd=str(repo_root),
            text=True,
            capture_output=True,
            check=False,
        )
        print(dev_proc.stdout)
        if dev_proc.returncode != 0:
            print(dev_proc.stderr, file=sys.stderr)
            return dev_proc.returncode

        held_proc = subprocess.run(
            [sys.executable, str(asset_dir / "eval_heldout_mix.py")],
            cwd=str(repo_root),
            text=True,
            capture_output=True,
            check=False,
        )
        print(held_proc.stdout)
        if held_proc.returncode != 0:
            print(held_proc.stderr, file=sys.stderr)
            return held_proc.returncode

        summary = {
            "dev_baseline": json.loads(dev_proc.stdout.strip().splitlines()[-1]),
            "heldout_baseline": json.loads(held_proc.stdout.strip().splitlines()[-1]),
        }
        (asset_dir / "baseline_mix_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[prepare] Baseline guardado en {asset_dir / 'baseline_mix_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
