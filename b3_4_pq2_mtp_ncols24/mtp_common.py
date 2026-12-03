"""Utilidades compartidas (solo lectura) para la evaluación MTP ncols=2..4 en Pascal sm_61."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

DOCKER_IMAGE = "ai-infra-study:llama-cuda12.6"
CUDA_ARCH = "61"
MAX_START_TEMP_C = 65.0

MIN_TG128_TOKS = 48.0
MIN_PP512_TOKS = 295.0
MIN_MTP_ACCEPT_PCT = 68.0
MAX_KLD_UB = 5.0e-4
MIN_SAME_TOP_PCT = 99.0

WINDOWS_DESKTOP_GUI_ALLOWLIST: frozenset[str] = frozenset(
    {
        "antigravity.exe",
        "chrome.exe",
        "docker desktop.exe",
        "dwm.exe",
        "eosoverlayrenderer-win64-shipping.exe",
        "epicgameslauncher.exe",
        "explorer.exe",
        "lockapp.exe",
        "searchapp.exe",
        "searchhost.exe",
        "shellexperiencehost.exe",
        "startmenuexperiencehost.exe",
        "textinputhost.exe",
    }
)


def resolve_repo_and_asset_dir(start_dir: Path | None = None) -> tuple[Path, Path]:
    """Resuelve la raíz real del repo (compatible con git worktrees) y `b3_4_pq2_mtp_ncols24`."""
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
    return repo_root, (repo_root / "b3_4_pq2_mtp_ncols24").resolve()


def to_work_path(path: Path, repo_root: Path) -> str:
    """Convierte una ruta local dentro de `repo_root` a `/work/...` en el contenedor."""
    rel = path.resolve().relative_to(repo_root.resolve())
    return "/work/" + rel.as_posix()


def parse_active_gpu_processes(csv_text: str) -> list[dict[str, str]]:
    """Detecta procesos CUDA activos en `nvidia-smi`, filtrando procesos GUI WDDM sin VRAM CUDA."""
    active: list[dict[str, str]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        pid = parts[0]
        if len(parts) == 1:
            active.append({"pid": pid, "process_name": "unknown", "used_memory": "unknown"})
            continue

        proc_name = parts[1] if len(parts) >= 2 else "unknown"
        used_mem = parts[2] if len(parts) >= 3 else ""
        exe_name = Path(proc_name.replace("\\", "/")).name.lower()
        mem_is_na = used_mem.upper() in {"", "[N/A]", "N/A"}
        wddm_system_compositor = proc_name.strip().lower() == "[insufficient permissions]" and mem_is_na

        if (not mem_is_na) or ((exe_name not in WINDOWS_DESKTOP_GUI_ALLOWLIST) and (not wddm_system_compositor)):
            active.append({"pid": pid, "process_name": proc_name, "used_memory": used_mem})
    return active


def check_gpu_exclusive() -> tuple[bool, list[dict[str, str]]]:
    """Consulta `nvidia-smi --query-compute-apps` y bloquea si otro proceso CUDA usa la GPU."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        )
    except FileNotFoundError:
        return False, [{"pid": "0", "process_name": "nvidia-smi_missing", "used_memory": "unknown"}]
    except Exception as exc:
        return False, [{"pid": "0", "process_name": f"nvidia-smi_error:{exc}", "used_memory": "unknown"}]

    active = parse_active_gpu_processes(out)
    return len(active) == 0, active


def query_gpu_temp_c() -> int | None:
    """Devuelve la temperatura actual de la GPU en °C."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return int(float(out.strip().splitlines()[0].strip()))
    except Exception:
        return None


def wait_for_gpu_temp(max_temp_c: float = MAX_START_TEMP_C, timeout_s: int = 120, poll_s: float = 3.0) -> int | None:
    """Espera hasta que la temperatura sea `<= max_temp_c`."""
    temp = query_gpu_temp_c()
    if temp is None or max_temp_c <= 0:
        return temp
    deadline = time.monotonic() + timeout_s
    while temp > max_temp_c and time.monotonic() < deadline:
        time.sleep(poll_s)
        temp = query_gpu_temp_c()
        if temp is None:
            return None
    return temp


def resolve_libggml_cuda_path(bin_dir: Path) -> Path:
    """Encuentra el binario real `libggml-cuda.so*` evitando reparse-points WSL en Windows."""
    candidates = sorted(
        list(bin_dir.glob("libggml-cuda.so.*")) + [bin_dir / "libggml-cuda.so"],
        key=lambda p: len(p.name),
        reverse=True,
    )
    for cand in candidates:
        try:
            with cand.open("rb") as fh:
                fh.read(4)
            return cand
        except OSError:
            continue
    raise FileNotFoundError(f"No se encontró fichero real libggml-cuda.so* en {bin_dir}")


def parse_ptxas_stats(log_text: str, kernel_filter: str = "mul_mat_vec_pq2_0_mtp") -> dict[str, Any]:
    """Extrae registros máximos y bytes de spill (`stores + loads`) del log `-Xptxas=-v`."""
    per_kernel: dict[str, dict[str, int]] = {}
    current_fn = ""
    pending_spills = 0

    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            current_fn = m_fn.group(1)
            pending_spills = 0
            continue
        m_prop = re.search(r"Function properties for\s+(\S+)", line)
        if m_prop:
            current_fn = m_prop.group(1)
            pending_spills = 0
            continue
        m_spill = re.search(r"(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads", line)
        if m_spill:
            pending_spills = int(m_spill.group(1)) + int(m_spill.group(2))
            if current_fn:
                entry = per_kernel.setdefault(current_fn, {"regs": 0, "spills": 0})
                entry["spills"] = max(entry["spills"], pending_spills)
            continue
        m_regs = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_regs:
            regs = int(m_regs.group(1))
            key = current_fn or f"kernel_{len(per_kernel)}"
            entry = per_kernel.setdefault(key, {"regs": 0, "spills": 0})
            entry["regs"] = max(entry["regs"], regs)
            entry["spills"] = max(entry["spills"], pending_spills)
            pending_spills = 0

    matched = {k: v for k, v in per_kernel.items() if (not kernel_filter) or (kernel_filter in k)}
    # Prioriza instanciaciones activas de MTP ncols=2..4 (evita que plantillas muertas <5..8> inflen ptxas_regs)
    mtp_24 = {k: v for k, v in matched.items() if re.search(r"ILi[234]EE", k)}
    target_map = mtp_24 if mtp_24 else (matched if matched else per_kernel)
    max_regs = max((v["regs"] for v in target_map.values()), default=0)
    total_spills = sum(v["spills"] for v in target_map.values())

    regs_by_ncols: dict[str, int] = {}
    for col in (2, 3, 4):
        col_hits = [v["regs"] for k, v in matched.items() if f"ILi{col}EE" in k]
        if col_hits:
            regs_by_ncols[f"c{col}"] = max(col_hits)

    return {
        "ptxas_regs": max_regs,
        "ptxas_spills": total_spills,
        "regs_by_ncols": regs_by_ncols,
        "per_kernel": target_map,
    }


def compute_sha256(path: Path) -> str:
    """Calcula el SHA-256 real de un binario o librería compilada."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_docker_cmd(
    repo_root: Path,
    target_dir: Path,
    bash_cmd: str,
    *,
    use_gpu: bool = True,
    timeout_s: int = 1200,
) -> subprocess.CompletedProcess[str]:
    """Ejecuta un comando dentro de `ai-infra-study:llama-cuda12.6` montando repo y `--target`."""
    cmd = [
        "docker",
        "run",
        "--rm",
        *(["--gpus", "all"] if use_gpu else []),
        "-v",
        f"{repo_root.resolve()}:/work",
        "-v",
        f"{target_dir.resolve()}:/target:ro",
        "-w",
        "/work",
        DOCKER_IMAGE,
        "bash",
        "-lc",
        bash_cmd,
    ]
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout_s, errors="replace")


def rebuild_mtp_binaries(
    repo_root: Path,
    asset_dir: Path,
    target_dir: Path,
    *,
    timeout_s: int = 1500,
) -> dict[str, Any]:
    """Recompila limpiamente `ggml-cuda.cu` (+ harness standalone) con `-Xptxas=-v`."""
    src_dir = repo_root / "b3_1_hadamard_bonsai" / ".build" / "tmp" / "prism-pascal-src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Falta fuente prism-pascal-src en {src_dir}")

    build_dir = asset_dir / ".build_mtp"
    build_dir.mkdir(parents=True, exist_ok=True)
    src_w = to_work_path(src_dir, repo_root)
    bld_w = to_work_path(build_dir, repo_root)

    # Compilamos primero el microbenchmark standalone con -Xptxas=-v para extraer registros y spills exactos.
    build_script = f"""set -euo pipefail
nvcc -O3 -arch=sm_{CUDA_ARCH} -Xptxas=-v -I/target /work/b3_4_pq2_mtp_ncols24/eval_pq2_mtp_harness.cu -o /tmp/pq2_mtp_bench 2>&1
if [ ! -f "{bld_w}/build.ninja" ]; then
  cmake -S "{src_w}" -B "{bld_w}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES={CUDA_ARCH} \
    -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_UI=OFF \
    -DCMAKE_CUDA_FLAGS="-I/target -Xptxas=-v" \
    -DCMAKE_BUILD_RPATH='$ORIGIN' \
    -DCMAKE_INSTALL_RPATH='$ORIGIN' \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs"
fi
find "{bld_w}/ggml/src/ggml-cuda" -name "*ggml-cuda.cu.o*" -delete
rm -f "{bld_w}/bin/libggml-cuda.so"*
cmake --build "{bld_w}" --target llama-server llama-bench llama-perplexity -j"$(nproc)" 2>&1
LIB_REAL="$(readlink -f "{bld_w}/bin/libggml-cuda.so")"
echo "LIB_SHA256:$(sha256sum "$LIB_REAL" | awk '{{print $1}}')"
/tmp/pq2_mtp_bench
"""
    proc = run_docker_cmd(repo_root, target_dir, build_script, use_gpu=True, timeout_s=timeout_s)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ptxas = parse_ptxas_stats(combined, kernel_filter="mul_mat_vec_pq2_0_mtp")

    lib_sha = ""
    harness_json: dict[str, Any] = {}
    for line in combined.splitlines():
        s = line.strip()
        if s.startswith("LIB_SHA256:"):
            lib_sha = s.split(":", 1)[1].strip()
        elif s.startswith("{") and "microbench_ncols2_gflops" in s:
            try:
                harness_json = json.loads(s)
            except Exception:
                pass

    return {
        "returncode": proc.returncode,
        "build_dir": build_dir,
        "bin_dir": build_dir / "bin",
        "binary_sha256": lib_sha,
        "ptxas_regs": ptxas["ptxas_regs"],
        "ptxas_spills": ptxas["ptxas_spills"],
        "ptxas_regs_by_ncols": ptxas.get("regs_by_ncols", {}),
        "harness": harness_json,
        "log_tail": combined[-2000:],
    }


def has_cuda_or_numeric_error(text: str) -> bool:
    """Detecta errores CUDA, asserts o valores NaN/Inf en salidas de runtime."""
    low = text.lower()
    if any(tok in low for tok in ("cuda error", "cudaerror", "an illegal memory access", "device-side assert", "ggml_abort")):
        return True
    # En llama-perplexity --kl-divergence chunk 1 con KLD==0 exacto, sqrt(-0.0) imprime `-0.00000 ± -nan` en std-dev.
    sanitized = re.sub(r"(-?0\.0+\s+±\s+)-?nan\b", r"\g<1>0", low)
    if re.search(r"\b(nan|inf|-inf)\b", sanitized):
        return True
    return False


def compute_mtp_quality_gate(
    *,
    tg128: float,
    pp512: float,
    mtp_accept_pct: float,
    kld_ub3: float | None,
    same_top_ub3: float | None,
    harness_ok: bool,
    error_detected: bool,
) -> bool:
    """Evalúa todos los gates duros de no-regresión y corrección para ncols = 2..4."""
    if error_detected or not harness_ok:
        return False
    if tg128 < MIN_TG128_TOKS or pp512 < MIN_PP512_TOKS or mtp_accept_pct < MIN_MTP_ACCEPT_PCT:
        return False
    if kld_ub3 is None or same_top_ub3 is None:
        return False
    if kld_ub3 > MAX_KLD_UB or same_top_ub3 < MIN_SAME_TOP_PCT:
        return False
    return True
