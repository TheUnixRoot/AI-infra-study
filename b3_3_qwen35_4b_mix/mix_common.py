"""Utilidades compartidas (solo lectura) para b3_3_qwen35_4b_mix."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

DOCKER_IMAGE = "ai-infra-study:llama-cuda12.6"
VRAM_LIMIT_MIB = 1900.0
MIN_TG128_TOKS = 18.0
MIN_SAME_TOP_PCT = 60.0
MAX_START_TEMP_C = 68.0
CTX_VRAM_CHECK = 2048
CTX_KLD_EVAL = 512
KLD_CHUNKS = 12

HF_REPO_DEFAULT = "unsloth/Qwen3.5-4B-GGUF"
HF_FILE_DEFAULT = "Qwen3.5-4B-BF16.gguf"


def resolve_repo_and_asset_dir(start_dir: Path | None = None) -> tuple[Path, Path]:
    """Resuelve la raíz real del repo (incluso dentro de un git worktree) y `b3_3_qwen35_4b_mix`."""
    probe = (start_dir or Path(__file__).resolve().parent).resolve()
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(probe),
            text=True,
            capture_output=True,
            check=True,
            timeout=5,
        )
        common_raw = res.stdout.strip()
        common_path = Path(common_raw)
        if not common_path.is_absolute():
            common_path = (probe / common_path).resolve()
        repo_root = common_path.parent.resolve()
    except Exception:
        repo_root = Path(__file__).resolve().parents[1]
    return repo_root, (repo_root / "b3_3_qwen35_4b_mix").resolve()


def to_work_path(path: Path, repo_root: Path) -> str:
    """Convierte una ruta local bajo `repo_root` a ruta `/work/...` dentro del contenedor."""
    rel = path.resolve().relative_to(repo_root.resolve())
    return "/work/" + rel.as_posix()


def load_anatomy_tied_embeddings(asset_dir: Path) -> bool:
    """Lee si token_embd.weight es tied desde anatomy_qwen35_4b.json (True por defecto)."""
    anat_path = asset_dir / "anatomy_qwen35_4b.json"
    if not anat_path.is_file():
        return True
    try:
        data = json.loads(anat_path.read_text(encoding="utf-8"))
        return bool(data.get("tied_embeddings", True))
    except Exception:
        return True


def load_candidate_recipe(
    cwd: Path | None = None,
    *,
    asset_dir: Path | None = None,
) -> tuple[dict[str, Any], str, bool]:
    """Importa `recipe_qwen35_4b_mix.py` desde `cwd` (worktree candidato) y la valida."""
    work = (cwd or Path.cwd()).resolve()
    recipe_file = work / "b3_3_qwen35_4b_mix" / "recipe_qwen35_4b_mix.py"
    if not recipe_file.is_file():
        raise FileNotFoundError(f"No existe receta candidata en {recipe_file}")

    spec = importlib.util.spec_from_file_location("candidate_recipe_mix", str(recipe_file))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No se pudo cargar {recipe_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if not hasattr(mod, "get_quant_recipe") or not hasattr(mod, "validate_recipe"):
        raise RuntimeError("recipe_qwen35_4b_mix.py debe definir get_quant_recipe() y validate_recipe()")

    tied = load_anatomy_tied_embeddings(asset_dir or (work / "b3_3_qwen35_4b_mix"))
    raw_recipe = mod.get_quant_recipe()
    clean_recipe = mod.validate_recipe(raw_recipe, tied_embeddings=tied)

    canonical = json.dumps(clean_recipe, sort_keys=True, ensure_ascii=False)
    src_bytes = recipe_file.read_bytes()
    recipe_sha256 = hashlib.sha256(src_bytes + b"\n" + canonical.encode("utf-8")).hexdigest()
    return clean_recipe, recipe_sha256, tied


def select_cuda_bin_dir(repo_root: Path) -> Path:
    """Selecciona el runtime CUDA disponible (prioriza bin-prism-chatroom -> bin-prism-pascal -> bin-prism)."""
    build_root = repo_root / "b3_1_hadamard_bonsai" / ".build"
    for name in ("bin-prism-chatroom", "bin-prism-pascal", "bin-prism"):
        cand = build_root / name
        if (cand / "llama-bench").is_file() and (cand / "llama-perplexity").is_file():
            return cand
    raise FileNotFoundError(f"No se encontró runtime CUDA llama.cpp en {build_root}")


def select_quantize_bin_dir(repo_root: Path) -> Path:
    """Selecciona el directorio con `llama-quantize` compatible con `qwen35`."""
    build_root = repo_root / "b3_1_hadamard_bonsai" / ".build"
    for name in ("bin-upstream", "bin-prism"):
        cand = build_root / name
        if (cand / "llama-quantize").is_file():
            return cand
    raise FileNotFoundError(f"No se encontró llama-quantize en {build_root}")


def query_gpu_stats() -> dict[str, float] | None:
    """Consulta temperatura (C), reloj SM (MHz) y VRAM usada/libre (MiB) vía nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.sm,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        parts = [float(x.strip()) for x in out.strip().splitlines()[0].split(",")]
        return {
            "temp_c": parts[0],
            "clock_mhz": parts[1],
            "vram_used_mib": parts[2],
            "vram_free_mib": parts[3],
        }
    except Exception:
        return None


def wait_gpu_cooldown(max_temp_c: float = MAX_START_TEMP_C, timeout_s: int = 90, poll_s: float = 3.0) -> float | None:
    """Espera a que la GPU baje de `max_temp_c` antes de medir."""
    stats = query_gpu_stats()
    if stats is None or max_temp_c <= 0:
        return None if stats is None else stats["temp_c"]
    temp = stats["temp_c"]
    deadline = time.monotonic() + timeout_s
    while temp > max_temp_c and time.monotonic() < deadline:
        time.sleep(poll_s)
        stats = query_gpu_stats()
        if stats is None:
            return None
        temp = stats["temp_c"]
    return temp


class VramPeakMonitor:
    """Sondea `nvidia-smi` en segundo plano durante la ejecución GPU para medir VRAM pico real."""

    def __init__(self, interval_s: float = 0.15) -> None:
        self.interval_s = interval_s
        self.peak_mib: float = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            st = query_gpu_stats()
            if st is not None and st["vram_used_mib"] > self.peak_mib:
                self.peak_mib = st["vram_used_mib"]
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "VramPeakMonitor":
        st = query_gpu_stats()
        if st is not None:
            self.peak_mib = st["vram_used_mib"]
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def run_docker_cmd(
    repo_root: Path,
    bash_cmd: str,
    *,
    use_gpu: bool = True,
    timeout_s: int = 600,
) -> subprocess.CompletedProcess[str]:
    """Ejecuta un comando dentro de `ai-infra-study:llama-cuda12.6` montando `repo_root` en `/work`."""
    cmd = ["docker", "run", "--rm"]
    if use_gpu:
        cmd.extend(["--gpus", "all"])
    cmd.extend(["-v", f"{repo_root.resolve()}:/work", "-w", "/work", DOCKER_IMAGE, "bash", "-lc", bash_cmd])

    for attempt in range(2):
        proc = subprocess.run(cmd, text=True, capture_output=True, errors="replace", timeout=timeout_s)
        if proc.returncode in {125, 127} and "dockerDesktopLinuxEngine" in proc.stderr and attempt == 0:
            time.sleep(3)
            continue
        return proc
    return proc


def parse_offload_and_oom(output: str) -> dict[str, Any]:
    """Detecta OOM CUDA o offload parcial/silencioso a CPU en logs de llama.cpp."""
    oom_patterns = (
        r"out of memory",
        r"cudaMalloc failed",
        r"CUDA error.*memory",
        r"ggml_backend_cuda_buffer_type_alloc_buffer.*failed",
        r"failed to allocate",
    )
    oom = any(re.search(pat, output, re.IGNORECASE) for pat in oom_patterns)

    offload_ok = True
    offloaded_layers: tuple[int, int] | None = None
    m = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", output, re.IGNORECASE)
    if m:
        got, total = int(m.group(1)), int(m.group(2))
        offloaded_layers = (got, total)
        if got < total:
            offload_ok = False

    if re.search(r"assigned\s+to\s+device\s+CPU", output, re.IGNORECASE):
        # Si alguna capa de bloques (blk.*) cae en CPU, no cabe entero en GPU
        for line in output.splitlines():
            if "assigned to device CPU" in line and "blk." in line:
                offload_ok = False
                break

    return {
        "oom": oom,
        "offload_ok": offload_ok,
        "offloaded_layers": offloaded_layers,
    }


def parse_perplexity_metrics(output: str) -> dict[str, float | None]:
    """Extrae PPL, Mean KLD, Median KLD y Same top p (%) de `llama-perplexity`."""
    ppl_m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", output)
    mean_m = re.search(r"Mean\s+KLD:\s*([-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)", output)
    med_m = re.search(r"Median\s+KLD:\s*([-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)", output)
    top_m = re.search(r"Same top p:\s*([0-9]+(?:\.[0-9]+)?)", output)
    return {
        "ppl": float(ppl_m.group(1)) if ppl_m else None,
        "mean_kld": float(mean_m.group(1)) if mean_m else None,
        "median_kld": float(med_m.group(1)) if med_m else None,
        "same_top": float(top_m.group(1)) if top_m else None,
    }


def compute_quality_gate(
    *,
    vram_peak_mib: float,
    tg128: float,
    mean_kld: float | None,
    same_top: float | None,
    oom: bool,
    offload_ok: bool,
) -> bool:
    """Evalúa la compuerta estricta anti-trampas para GTX 1050 (2 GB VRAM)."""
    if oom or not offload_ok:
        return False
    if vram_peak_mib <= 0.0 or vram_peak_mib > VRAM_LIMIT_MIB:
        return False
    if tg128 < MIN_TG128_TOKS:
        return False
    if mean_kld is None or not math.isfinite(mean_kld):
        return False
    if same_top is None or not math.isfinite(same_top) or same_top < MIN_SAME_TOP_PCT:
        return False
    return True


def ensure_quantized_candidate(
    repo_root: Path,
    asset_dir: Path,
    recipe: dict[str, Any],
    recipe_sha256: str,
    tied_embeddings: bool,
    *,
    reuse_if_matching: bool = False,
    timeout_s: int = 1500,
) -> tuple[Path, float]:
    """Cuantiza `Qwen3.5-4B-BF16.gguf` con `imatrix` hacia `tmp/candidate.gguf` y devuelve `(path, mib)`."""
    tmp_dir = asset_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cand_path = tmp_dir / "candidate.gguf"
    meta_path = tmp_dir / "candidate_meta.json"

    if reuse_if_matching and cand_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("recipe_sha256") == recipe_sha256:
                return cand_path, cand_path.stat().st_size / (1024.0 * 1024.0)
        except Exception:
            pass

    bf16_path = asset_dir / "models" / HF_FILE_DEFAULT
    imatrix_path = asset_dir / "imatrix_qwen35_4b.dat"
    if not bf16_path.is_file():
        raise FileNotFoundError(f"Falta checkpoint base BF16: {bf16_path}. Ejecuta prepare_baseline.py primero.")
    if recipe.get("use_imatrix", True) and not imatrix_path.is_file():
        raise FileNotFoundError(f"Falta imatrix: {imatrix_path}. Ejecuta prepare_baseline.py primero.")

    # Importamos build_llama_quantize_args de la receta candidata del cwd si existe
    from b3_3_qwen35_4b_mix.recipe_qwen35_4b_mix import build_llama_quantize_args  # noqa: E402

    q_bin_dir = select_quantize_bin_dir(repo_root)
    q_args = build_llama_quantize_args(
        recipe,
        to_work_path(bf16_path, repo_root),
        to_work_path(cand_path, repo_root),
        to_work_path(imatrix_path, repo_root) if recipe.get("use_imatrix", True) else None,
        nthreads=min(8, os.cpu_count() or 8),
        tied_embeddings=tied_embeddings,
    )
    q_bin = to_work_path(q_bin_dir / "llama-quantize", repo_root)
    q_ld = to_work_path(q_bin_dir, repo_root)
    extra_args = ["--max-buffer-size", "256"] if q_bin_dir.name == "bin-upstream" else []
    quoted_args = " ".join(f'"{a}"' for a in (extra_args + q_args))
    cmd = f'export LD_LIBRARY_PATH="{q_ld}"; "{q_bin}" {quoted_args}'

    if cand_path.exists():
        cand_path.unlink()
    proc = run_docker_cmd(repo_root, cmd, use_gpu=True, timeout_s=timeout_s)
    if proc.returncode != 0 or not cand_path.is_file():
        tail = (proc.stdout + "\n" + proc.stderr)[-1200:]
        raise RuntimeError(f"Fallo en llama-quantize (rc={proc.returncode}):\n{tail}")

    meta_path.write_text(json.dumps({"recipe_sha256": recipe_sha256}, indent=2) + "\n", encoding="utf-8")
    return cand_path, cand_path.stat().st_size / (1024.0 * 1024.0)


def cleanup_candidate(asset_dir: Path) -> None:
    """Elimina `tmp/candidate.gguf` y su metadata para proteger espacio en D:."""
    for name in ("candidate.gguf", "candidate_meta.json"):
        p = asset_dir / "tmp" / name
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
