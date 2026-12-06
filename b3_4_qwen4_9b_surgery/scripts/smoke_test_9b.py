"""Smoke test for Qwen4-9B Q4_K_M GGUF (NO KLD, NO PPL). 5 prompts, hybrid offload flags."""
import json, os, re, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
CLI = ROOT / "bin-qwen4" / "llama-cli.exe"
GGUF_DIR = ROOT / "out" / "gguf"
GGUF = GGUF_DIR / "Qwen4-9B-Q4_K_M.gguf"
OUT = ROOT / "artifacts" / "smoke_test_9b.json"
N_PREDICT = int(os.environ.get("SMOKE_N", "160"))
TIMEOUT = int(os.environ.get("SMOKE_TIMEOUT", "1500"))

PROMPTS = [
    ("en_general", "Explain in three sentences why the sky is blue."),
    ("es_technical", "Explica de forma tecnica la diferencia entre latencia y throughput en un pipeline de inferencia de LLMs."),
    ("math_think", "Think step by step inside <think></think> tags, then answer: if 3 machines make 3 widgets in 3 minutes, how long do 100 machines take to make 100 widgets?"),
    ("python", "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring."),
    ("cpp_cuda", "Write a minimal CUDA kernel in C++ that adds two float vectors, plus the host launch code."),
]


def vram_mib():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        return int(o[0])
    except Exception:
        return None


def peak_ws(pid):
    import ctypes
    from ctypes import wintypes
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k = ctypes.WinDLL("kernel32", use_last_error=True); ps = ctypes.WinDLL("psapi", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    h = k.OpenProcess(0x1000 | 0x0010, False, pid)
    if not h:
        return 0
    pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
    ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    ok = ps.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
    k.CloseHandle(h)
    return pmc.PeakWorkingSetSize if ok else 0


def run_one(name, prompt):
    env = dict(os.environ)
    tmp = str(ROOT / ".tmp")
    env.update(TMP=tmp, TEMP=tmp, TMPDIR=tmp)
    cmd = [str(CLI), "-m", str(GGUF), "-ngl", "99", "-ot", r"\.ffn_.*_exps\.=CPU", "-c", "4096", "--jinja",
           "-p", prompt, "-n", str(N_PREDICT), "-st", "--no-display-prompt", "--simple-io", "--perf", "-no-cnv"
           ] if False else [str(CLI), "-m", str(GGUF), "-ngl", "99", "-ot", r"\.ffn_.*_exps\.=CPU", "-c", "4096",
                            "--jinja", "-p", prompt, "-n", str(N_PREDICT), "-st", "--no-display-prompt",
                            "--simple-io", "--perf"]
    base_v = vram_mib() or 0
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace", env=env, cwd=str(REPO))
    peak = {"rss": 0, "vram": base_v}
    stop = threading.Event()

    def mon():
        while not stop.is_set():
            try:
                peak["rss"] = max(peak["rss"], peak_ws(p.pid))
            except Exception:
                pass
            v = vram_mib()
            if v is not None:
                peak["vram"] = max(peak["vram"], v)
            time.sleep(0.5)

    th = threading.Thread(target=mon, daemon=True); th.start()
    try:
        so, se = p.communicate(timeout=TIMEOUT)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        p.kill(); so, se = p.communicate(); rc = -9
    stop.set(); th.join(timeout=2)
    txt = se + "\n" + so
    m_eval = re.search(r"eval time =.*?\(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second\)", txt)
    m_pp = re.search(r"prompt eval time =.*?([\d.]+) tokens per second", txt)
    evals = re.findall(r"^\S*\s*eval time =.*?([\d.]+) tokens per second", txt, re.M)
    m_gen = re.findall(r"(?<!prompt )eval time\s*=.*?/\s*(\d+) runs.*?([\d.]+) tokens per second", txt)
    m_pe = re.findall(r"prompt eval time\s*=.*?/\s*(\d+) tokens.*?([\d.]+) tokens per second", txt)
    m_g2 = re.search(r"\[ Prompt: ([\d.]+) t/s \| Generation: ([\d.]+) t/s \]", txt)
    gen_tps = float(m_gen[-1][1]) if m_gen else (float(m_g2.group(2)) if m_g2 else None)
    pp_tps = float(m_pe[-1][1]) if m_pe else (float(m_g2.group(1)) if m_g2 else None)
    i = so.find("\n> ")
    j = so.rfind("[ Prompt:")
    out_text = (so[so.find("\n", i + 3):j] if i >= 0 and j > i else so).strip()
    gpu_used = "no usable GPU found" not in se
    return {
        "name": name, "prompt": prompt, "returncode": rc, "wall_s": round(time.time() - t0, 1),
        "gen_tok_s": gen_tps, "prompt_tok_s": pp_tps,
        "peak_ram_gib": round(peak["rss"] / 2**30, 3),
        "gpu_backend_active": gpu_used, "peak_vram_mib": peak["vram"], "baseline_vram_mib": base_v,
        "output_chars": len(out_text), "output_head": out_text[:900],
        "has_think_tag": "<think>" in out_text if name == "math_think" else None,
        "nan_or_empty": (len(out_text) < 10),
        "stderr_tail": "\n".join(se.strip().splitlines()[-3:])[:400],
    }


def main():
    OUT.parent.mkdir(exist_ok=True)
    res = {
        "model": "Qwen4-9B-Q4_K_M", "gguf": str(GGUF.relative_to(REPO)),
        "file_sizes_bytes": {p.name: p.stat().st_size for p in GGUF_DIR.glob("*.gguf")},
        "file_sizes_gib": {p.name: round(p.stat().st_size / 2**30, 3) for p in GGUF_DIR.glob("*.gguf")},
        "flags": '-ngl 99 -ot "\\.ffn_.*_exps\\.=CPU" -c 4096 --jinja', "n_predict": N_PREDICT,
        "no_kld": True, "no_ppl": True, "prompts": [],
    }
    for name, pr in PROMPTS:
        print("running", name, flush=True)
        r = run_one(name, pr)
        res["prompts"].append(r)
        OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(name, r["returncode"], r["gen_tok_s"], r["peak_ram_gib"], r["peak_vram_mib"], flush=True)
    ok = all(r["returncode"] == 0 and not r["nan_or_empty"] for r in res["prompts"])
    res["all_passed"] = ok
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

