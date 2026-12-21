"""CPU test for the VLLM_GDN_CKPT_INTERVAL patch (no vLLM install needed).

Extracts `_gdn_ckpt_interval` and `Scheduler._mamba_block_aligned_split` from
the patched scheduler.py via ast and simulates the populating request (alone,
so the long-prefill threshold is 0, as at scheduler.py ~788-797).

Criteria fixed before running (fp8 geometry: block 1088, budget 4352,
retention 2176, prompt 79728, P = 77680):
  NOTE: stub has no internal tail checkpoint (FLA exporter off), so every
  case gets one extra tail stop at 79424 (+1 step vs. production).
  C0 env unset: chunk ends identical to original -> multiples of 4352, last
     state <= P = 73984, 20 steps.
  C1 env=-1 (retention 2176): every non-final chunk end is a multiple of 2176,
     last state <= P = 76160, 38 steps.
  C2 env=1088: last state <= P = 77248 (= junction floor), 74 steps.
  C3 every non-final chunk end is block aligned (Mamba invariant).
"""
import ast
import os
import sys
from types import SimpleNamespace

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "vllm", "v1", "core", "sched", "scheduler.py")


def cdiv(a, b):
    return -(-a // b)


def get_reusable_prefix_length(num_tokens, num_hash_lookahead_tokens,
                               alignment_tokens=1):
    lim = max(0, num_tokens - max(1, num_hash_lookahead_tokens))
    return lim // alignment_tokens * alignment_tokens


def load():
    src = open(PATH, encoding="utf-8").read()
    tree = ast.parse(src)
    ns = {"os": os, "cdiv": cdiv, "Request": object,
          "get_reusable_prefix_length": get_reusable_prefix_length,
          "is_mamba_prefill_checkpoint_valid": lambda **k: False}
    nodes = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(
                getattr(t, "id", "") == "_GDN_CKPT_INTERVAL_ENV" for t in n.targets):
            nodes.append(n)
        if isinstance(n, ast.FunctionDef) and n.name == "_gdn_ckpt_interval":
            nodes.append(n)
        if isinstance(n, ast.ClassDef) and n.name == "Scheduler":
            for m in n.body:
                if isinstance(m, ast.FunctionDef) and m.name == "_mamba_block_aligned_split":
                    nodes.append(m)
    assert len(nodes) == 3, nodes
    exec(compile(ast.Module(body=nodes, type_ignores=[]), PATH, "exec"), ns)
    return ns


def simulate(ns, env):
    if env is None:
        os.environ.pop("VLLM_GDN_CKPT_INTERVAL", None)
    else:
        os.environ["VLLM_GDN_CKPT_INTERVAL"] = env
    bs, budget, ret, prompt = 1088, 4352, 2176, 79728
    self = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=bs,
                                     prefix_cache_retention_interval=ret),
        hash_block_size=bs, block_size=bs, mamba_partial_cache_hit=False,
        num_hash_lookahead_tokens=0, mamba_has_prefill_checkpoint_blocks=False,
        mamba_prefill_checkpoint_alignment=None, max_num_scheduled_tokens=budget,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        mamba_shared_prefix_checkpoint=False,
    )
    self._gdn_ckpt_interval = ns["_gdn_ckpt_interval"](ret, bs)
    req = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=prompt,
                          num_tokens=prompt, shared_prefix_boundary=0)
    ends = []
    while req.num_computed_tokens < prompt:
        n = min(budget, prompt - req.num_computed_tokens)
        n = ns["_mamba_block_aligned_split"](self, req, n)
        assert n > 0
        req.num_computed_tokens += n
        ends.append(req.num_computed_tokens)
    return ends


def main():
    ns = load()
    P = 77680
    ok = True
    for env, mult, last, steps in ((None, 4352, 73984, 20), ("-1", 2176, 76160, 38),
                                   ("1088", 1088, 77248, 74)):
        ends = simulate(ns, env)
        inner = ends[:-1]
        got_last = max(e for e in inner if e <= P)
        r = (all(e % mult == 0 for e in inner[:-1]) and all(e % 1088 == 0 for e in inner)
             and got_last == last and len(ends) == steps and ends[-1] == 79728)
        ok &= r
        print(f"env={env}: steps={len(ends)} last_state<=P={got_last} "
              f"recompute_1st_sister~{79728 - got_last} -> {'PASS' if r else 'FAIL'}")
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
