"""CPU test for the GDN checkpoint split patch v2 (no vLLM install needed).

Extracts the [fork] helpers and `Scheduler._mamba_block_aligned_split` from the
patched scheduler.py via ast and simulates single requests (alone, so the
long-prefill threshold is 0, scheduler.py ~860).

Geometry (fp8 L4): block 1088, budget 4352, retention 2176.
Populator prompt 79728 (P = 77680 shared prefix + 2048), cold 128k = 131072.
Sibling: prompt 79728, prefix hit h, fresh request (num_computed_tokens = 0).
Stub uses the real is_mamba_prefill_checkpoint_valid (copied from
v1/kv_cache_interface.py:603-623) with checkpoint_alignment=64, i.e. the
FLA internal tail checkpoint is ON as in production.
REVISION (after 1st run, stub had the checkpoint OFF): T0 128k was mis-
computed (31, not 32: 30*4352=130560 is the tail stop); T3/T5 failed only
because the stub forced a stop at 79424 that production skips; T6 bound was
wrong (INTERVAL=-1 doubles steps everywhere) -> T6 is informational only.

Criteria fixed BEFORE running:
  T0 no env: chunk ends multiples of 4352, last state <= P = 73984, 19 steps;
     cold 128k = 31 steps (baseline).
  T1 INTERVAL=1088, ONESHOT=0: exactly v1 behaviour: 74 steps, last 77248 (interval cut at 79424 precedes the internal-ckpt test).
  T2 TAIL=8704 (INTERVAL unset): last state <= P = 77248; populator 80k
     <= 26 steps; cold 128k <= baseline + 9 steps; all non-final ends
     block-aligned.
  T3 TAIL=8704: sibling with hit 77248 (2480 left) scheduled in ONE step.
  T4 TAIL=8704: sibling with hit 73984 (5744 left > budget) still split, and
     every non-final end is block aligned.
  T5 INTERVAL=1088 (ONESHOT default on): sibling hit 77248 in ONE step.
  T6 (info) TAIL=16320 + INTERVAL=-1: last 77248; report 128k steps.
"""
import ast
import os
import sys
from types import SimpleNamespace

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "vllm", "v1", "core", "sched", "scheduler.py")
ENVS = ("VLLM_GDN_CKPT_INTERVAL", "VLLM_GDN_CKPT_TAIL",
        "VLLM_GDN_CKPT_TAIL_INTERVAL", "VLLM_GDN_CKPT_ONESHOT")
BS, BUDGET, RET = 1088, 4352, 2176
PROMPT, P, COLD = 79728, 77680, 131072


def cdiv(a, b):
    return -(-a // b)


def get_reusable_prefix_length(num_tokens, num_hash_lookahead_tokens,
                               alignment_tokens=1):
    lim = max(0, num_tokens - max(1, num_hash_lookahead_tokens))
    return lim // alignment_tokens * alignment_tokens


def ckpt_valid(query_start, query_end, checkpoint_position, hash_block_size,
               mamba_block_size, checkpoint_alignment):
    if checkpoint_alignment is None:
        return False
    col = cdiv(query_end, mamba_block_size) - 2
    return (query_start % hash_block_size == 0
            and col >= query_start // mamba_block_size
            and query_start + hash_block_size <= checkpoint_position
            and query_start < checkpoint_position < query_end
            and (checkpoint_position - query_start) % checkpoint_alignment == 0)


HELPERS = {"_gdn_ckpt_interval", "_gdn_env_int", "_gdn_ckpt_tail", "_gdn_ckpt_cut"}


def load():
    tree = ast.parse(open(PATH, encoding="utf-8").read())
    ns = {"os": os, "cdiv": cdiv, "Request": object,
          "get_reusable_prefix_length": get_reusable_prefix_length,
          "is_mamba_prefill_checkpoint_valid": ckpt_valid}
    nodes = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(
                getattr(t, "id", "").startswith("_GDN_CKPT_") for t in n.targets):
            nodes.append(n)
        if isinstance(n, ast.FunctionDef) and n.name in HELPERS:
            nodes.append(n)
        if isinstance(n, ast.ClassDef) and n.name == "Scheduler":
            nodes += [m for m in n.body if isinstance(m, ast.FunctionDef)
                      and m.name == "_mamba_block_aligned_split"]
    assert len(nodes) == 4 + len(HELPERS) + 1, len(nodes)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), PATH, "exec"), ns)
    return ns


def make_self(ns, env):
    for k in ENVS:
        os.environ.pop(k, None)
    os.environ.update(env)
    s = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=BS,
                                     prefix_cache_retention_interval=RET),
        hash_block_size=BS, block_size=BS, mamba_partial_cache_hit=False,
        num_hash_lookahead_tokens=0, mamba_has_prefill_checkpoint_blocks=True,
        mamba_prefill_checkpoint_alignment=64, max_num_scheduled_tokens=BUDGET,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        mamba_shared_prefix_checkpoint=False)
    # Mirrors Scheduler.__init__ (scheduler.py ~552-559).
    s._gdn_ckpt_interval = ns["_gdn_ckpt_interval"](RET, BS)
    s._gdn_ckpt_tail, s._gdn_ckpt_tail_interval = ns["_gdn_ckpt_tail"](BS)
    s._gdn_ckpt_oneshot = ns["_gdn_env_int"]("VLLM_GDN_CKPT_ONESHOT", 1) != 0
    return s


def run(ns, env, prompt, hit=0):
    s = make_self(ns, env)
    req = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=prompt,
                          num_tokens=prompt, shared_prefix_boundary=0)
    ends, first = [], True
    while (hit if first else req.num_computed_tokens) < prompt:
        if first:  # waiting path: local hit passed separately
            n = min(BUDGET, prompt - hit)
            n = ns["_mamba_block_aligned_split"](s, req, n, hit, 0)
            req.num_computed_tokens = hit + n
            first = False
        else:
            n = min(BUDGET, prompt - req.num_computed_tokens)
            n = ns["_mamba_block_aligned_split"](s, req, n)
            req.num_computed_tokens += n
        assert n > 0
        ends.append(req.num_computed_tokens)
    return ends


def last_le(ends, p):
    return max((e for e in ends[:-1] if e <= p), default=0)


def aligned(ends):
    return all(e % BS == 0 for e in ends[:-1])


def main():
    ns = load()
    ok = True

    def check(name, cond, info):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {info} -> {'PASS' if cond else 'FAIL'}")

    e = run(ns, {}, PROMPT)
    base128 = len(run(ns, {}, COLD))
    check("T0", all(x % 4352 == 0 for x in e[:-1]) and last_le(e, P) == 73984
          and len(e) == 19 and base128 == 31,
          f"steps80k={len(e)} last={last_le(e, P)} steps128k={base128}")

    e = run(ns, {"VLLM_GDN_CKPT_INTERVAL": "1088", "VLLM_GDN_CKPT_ONESHOT": "0"}, PROMPT)
    check("T1", len(e) == 74 and last_le(e, P) == 77248,
          f"steps80k={len(e)} last={last_le(e, P)}")

    t = {"VLLM_GDN_CKPT_TAIL": "8704"}
    e = run(ns, t, PROMPT)
    c = run(ns, t, COLD)
    check("T2", last_le(e, P) == 77248 and len(e) <= 26 and len(c) <= base128 + 9
          and aligned(e) and aligned(c),
          f"steps80k={len(e)} last={last_le(e, P)} steps128k={len(c)} "
          f"(+{len(c) - base128}) ends80k_tail={e[-10:]}")

    e = run(ns, t, PROMPT, hit=77248)
    check("T3", e == [PROMPT], f"sibling(hit 77248) ends={e}")

    e = run(ns, t, PROMPT, hit=73984)
    check("T4", len(e) >= 2 and aligned(e), f"sibling(hit 73984) ends={e}")

    e = run(ns, {"VLLM_GDN_CKPT_INTERVAL": "1088"}, PROMPT, hit=77248)
    check("T5", e == [PROMPT], f"interval1088 sibling ends={e}")

    t6 = {"VLLM_GDN_CKPT_TAIL": "16320", "VLLM_GDN_CKPT_INTERVAL": "-1"}
    e = run(ns, t6, PROMPT)
    c = run(ns, t6, COLD)
    check("T6", last_le(e, P) == 77248,
          f"steps80k={len(e)} steps128k={len(c)} (+{len(c) - base128})")

    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
