# AUDIT_HANDOFF — A1 (N3A-1 2B/4B)

Executed and passed (this session): py_compile (rc=0); `python -m unittest tests.test_n3a1_qat_handoff` -> 29 tests OK; `n3a1_head_equiv.py` -> identical to git HEAD (6/6).

NOT EXECUTED: every step of `RUN_N3A1_2B_4B.md` (download, convert, GPTQ on real weights, llama-quantize, PPL/leak/VRAM, special-token check on a real GGUF).
Reason: hard rules forbid Docker/GPU/weights downloads in this phase. Exact commands are in that file.

Orchestrator must verify (TARGETs, not claims): 2B ~493.3 MiB, PPL ~53.12, leak < 0.15; 4B `qwen3.5-4b-N3A1-gptq-PQ2_0.gguf`, peak VRAM <= 1.90 GiB at `-c 2048`
(offline ESTIMATE is 2.01 GiB: likely fails without mitigation), leak < 0.15.

Not covered by this package (QAT/healing: `StopController`, Gate 0 abort at minute 2, fla/Scaleway staging): out of this milestone's deliverables; not implemented here.
Working-tree changes outside A1 are listed in `artifacts/qat_handoff_2b_4b/A1_REPORT.md`.
