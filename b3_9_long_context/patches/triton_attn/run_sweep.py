"""Corre el test del kernel Triton (SWEEP=1) y vuelca registros/smem/spills de cada variante compilada."""
import os, sys, json, runpy
os.environ.setdefault("SWEEP", "1")
rc = 0
try:
    runpy.run_path("/root/test_sm89_fp8_triton_prefill.py", run_name="__main__")
except SystemExit as e:
    rc = int(e.code or 0)
from vllm.v1.attention.backends import flashinfer as fi
k = fi._sm89_fp8kv_paged_prefill_kernel
stats = []
for dev_cache in getattr(k, "device_caches", {}).values():
    cache = dev_cache[0] if isinstance(dev_cache, tuple) else dev_cache
    for key, ck in cache.items():
        md = getattr(ck, "metadata", None)
        stats.append({"key": str(key)[-200:], "n_regs": getattr(ck, "n_regs", None), "n_spills": getattr(ck, "n_spills", None),
                      "shared": getattr(md, "shared", None), "num_warps": getattr(md, "num_warps", None),
                      "num_stages": getattr(md, "num_stages", None)})
print("KERNEL_STATS " + json.dumps(stats))
sys.exit(rc)
