"""Corre el test del kernel Triton (SWEEP=1: barrido 80k/128k con BEST_CFG) y vuelca
registros/smem/spills de cada variante compilada (KERNEL_STATS)."""
import json
import os
import runpy
import sys

os.environ.setdefault("SWEEP", "1")
here = os.path.dirname(os.path.abspath(__file__))
test = os.environ.get("SM89_TEST", "/root/test_sm89_fp8_triton_prefill.py")
if not os.path.exists(test):
    test = os.path.join(here, "test_sm89_fp8_triton_prefill.py")
rc = 0
try:
    runpy.run_path(test, run_name="__main__")
except SystemExit as e:
    rc = int(e.code or 0)
from vllm.v1.attention.backends import flashinfer as fi  # noqa: E402

k = fi._sm89_fp8kv_paged_prefill_kernel
stats = []
for dev_cache in getattr(k, "device_caches", {}).values():
    cache = dev_cache[0] if isinstance(dev_cache, tuple) else dev_cache
    for key, ck in cache.items():
        md = getattr(ck, "metadata", None)
        stats.append({"key": str(key)[-240:], "n_regs": getattr(ck, "n_regs", None),
                      "n_spills": getattr(ck, "n_spills", None),
                      "shared": getattr(md, "shared", None),
                      "num_warps": getattr(md, "num_warps", None),
                      "num_stages": getattr(md, "num_stages", None)})
print("KERNEL_STATS " + json.dumps(stats))
print("DEFAULT_CFG=" + ",".join(map(str, fi.sm89_fp8kv_resolve_cfg())))
sys.exit(rc)
