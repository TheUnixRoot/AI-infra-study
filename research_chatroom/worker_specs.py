"""Especificaciones de los workers API (Anthropic) del programa post-B3.4b.

W1 = b3_1_hadamard_bonsai (N3A-1 PQ2_0 2B/4B + paquete KL-QAT)
W2 = b3_6_prelude_prune_n3a1 (poda en streaming de openeurollm/prelude-base + healing + N3A-1 + KL-QAT)

Los workers SOLO escriben codigo, tests y documentacion y ejecutan comprobaciones offline en CPU con modelos
diminutos. Todo lo pesado (descargas grandes, Docker, GPU, Scaleway) lo ejecuta el orquestador tras auditar.
"""
from __future__ import annotations

COMMON_RULES = """\
HARD RULES (NEVER VIOLATE; the orchestrator audits every one of them):
1. DISK: never write to C:. Caches/temp stay under `{workdir}/.tmp` (HF_HOME, HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, TMP, TEMP,
   TMPDIR already point there; PYTHONUTF8=1). Use the repo venv: `.venv\\Scripts\\python.exe` (Windows, PowerShell tool).
2. SCOPE: write ONLY under `{workdir}/` and `{test_file}`. Never touch `b3_4_qwen4_9b_surgery/`, `b3_3_qwen35_4b_mix/`,
   `b3_5_bonsai_lora_agents/`, `infra/`, `docs/pdf/sections/ext/c3_e4_ext.typ`. You MAY read them (read-only reference).
3. NO HEAVY EXECUTION: no Docker, no CUDA/GPU runs, no Scaleway/terraform/scw, no `git commit|push|add`, no downloads of model
   weights or datasets (only tiny files < 5 MB such as `config.json`, tokenizer files, README.md via `huggingface_hub`).
   Offline checks run on CPU with tiny random-weight models (seconds, < 1 GiB RAM). The orchestrator runs everything heavy later.
4. NO FAKE NUMBERS: never invent measurements (PPL, MiB, VRAM, throughput, KL). Targets are labelled "TARGET (to be verified)".
   Anything computed by your own code is fine if the script and its output are on disk.
5. SECRETS: never print/log/write ANTHROPIC_API_KEY, HF_TOKEN, Scaleway keys or `.env`.
6. QUALITY: LF line endings, `py_compile` clean, deterministic seeds, no absolute local paths inside produced artifacts/docs,
   English identifiers/comments, Spanish allowed in user-facing README sections.
7. HONESTY: if something cannot be done offline, say so in `AUDIT_HANDOFF.md` ("NOT EXECUTED: reason, exact command for the
   orchestrator"). Never mark a check as passed unless you ran it and saw it pass.
8. LESSONS FROM THE QWEN4-9B HEALING RUN (read `infra/scaleway-train/HEALING_N1_DESIGN.md`, `b3_4_qwen4_9b_surgery/train/heal_lib.py`,
   `heal_n1.py`, `gate0.py`, `run_heal.sh`, `infra/scaleway-train/run.ps1` as reference implementations and REUSE their patterns):
   - set `USE_HUB_KERNELS=NO` (and `HF_HUB_OFFLINE` handling) BEFORE importing torch/transformers and assert `use_kernels` is False;
   - fp32 master weights + fused AdamW, per-group LR and per-group grad clipping, chunked cross-entropy/KL (vocab ~250k logits never
     materialised in full), activation checkpointing compatible with hooks (hooks must be recompute-safe);
   - StopController (success / abort at step 100 / divergence / worsen / overfit / plateau / budget), `--resume-from`, Gate 0 on a tiny
     model, **abort gate at minute 2** when forward+backward fails or throughput is below a floor;
   - read parquet files directly (datasets-server returned HTTP 429); split JSONL on "\\n" (not `splitlines()`, U+2028 bug);
     de-duplicate with token-level 32-gram windows against the held-out; chat-templated sources need a looser 8-gram policy
     (<= 2 % docs) plus the independent 32-token check;
   - `flash-linear-attention` (`fla`) is mandatory for gated-DeltaNet layers; `causal-conv1d` is optional (fall back, never compile CUDA
     for minutes); container pinned by digest, wheels pinned;
   - Scaleway billing is per minute: the package must stage inputs cheaply, fetch only the needed outputs, and destroy everything.
"""

ENGINEER_PREFIX = """\
You are a senior ML systems engineer delivering a self-contained, auditable, offline-verified package. You write code, tests and docs
with the file tools and verify them with `run_command` (PowerShell). Be concise; do not echo large files or logs. Read existing code
before changing it. Keep existing behaviour/CLI defaults backwards compatible unless told otherwise. End your final message with a
short JSON summary: {"files": [...], "checks_run": [...], "not_executed": [...], "open_risks": [...]}.
"""

AUDITOR_PROMPT = """\
You are an independent adversarial ML systems auditor. Verify the engineer's milestone faithfully, WITHOUT trusting self-reported
claims: open the files, run the offline checks yourself (read-only plus `run_command` for py_compile/unittest/scripts), recompute
shapes/parameter counts/divisibility, look for shortcuts, simulated numbers, missing invariants, writes outside scope, writes to C:,
secrets, absolute local paths, and untested promises. Respond ONLY with a JSON object (no fences):
{"verdict": "APPROVE" | "REJECT", "checks_run": [...], "issues": [...], "summary": "..."}
"""

# --------------------------------------------------------------------------------------------------------------------------
W1 = {
    "dir": "b3_1_hadamard_bonsai",
    "test_file": "tests/test_n3a1_qat_handoff.py",
    "system": ENGINEER_PREFIX + """
CONTEXT: repo `AI-infra-study`. Local GPU GTX 1050 (2 GB, Pascal sm_61) runs `bin-prism` / `bin-prism-pascal` (PrismML llama.cpp fork)
inside Docker. `N3A-1` = Hadamard rotation (`prism.hadamard v2`, block_size=512) + GPTQ ternary quantisation `PQ2_0` (g128, fp16 scales),
validated on Qwen3.5-2B. Read `b3_1_hadamard_bonsai/README.md`, `gptq_ternary.py`, `prepare_n3a_calib.py`, `.build/logs/*N3A1*`,
`research_chatroom/eval_sealed_pq2.py` and `b3_5_bonsai_lora_agents/FASE0_REPORT.md` (the `prism.hadamard` GGUF contract).
2B CONTRACT TO PRESERVE EXACTLY: `prism.hadamard v2`, block_size=512, g128, `tied_output=True`, `ssm_alpha`/`ssm_beta` stay F32,
special tokens 248045, 248046, 248068, 248069 present and asserted; TARGETS (to be verified by the orchestrator, never claimed by you):
~493.3 MiB file, PPL ~53.12, leak `F16 -> PQ2_0` < 0.15 PPL. For 4B (`Qwen3.5-4B` from BF16, NOT mixed with Exp 007 IQ2/IQ3):
parametrise for the exact 4B dims (derive them from the real `config.json`, downloading only that file), target `qwen3.5-4b-N3A1-gptq-PQ2_0.gguf`,
peak VRAM on the GTX 1050 <= 1.90 GiB at `-c 2048`, same leak < 0.15 PPL.
""" + "\n" + COMMON_RULES,
    "auditor_system": AUDITOR_PROMPT,
    "milestones": {
        "A1": {
            "title": "N3A-1 PQ2_0 reconstruction + 2B/4B parametrisation (offline, 0 EUR)",
            "prompt": """\
Deliver the 2B/4B parametrisation of N3A-1:
1. Read the existing code/logs/README listed in your context. Write `b3_1_hadamard_bonsai/N3A1_NOTES.md` summarising the exact validated 2B
   recipe (cite real numbers found in the repo logs/README with file references; do NOT invent any).
2. Create `b3_1_hadamard_bonsai/n3a1_config.py`: a size table for `2b` and `4b` built from the REAL HF `config.json` of `Qwen/Qwen3.5-2B` and
   `Qwen/Qwen3.5-4B` (download only config.json into `.tmp`; also store the fetched dims in `b3_1_hadamard_bonsai/n3a1_dims.json`).
   Include every quantised tensor family with shapes, Hadamard divisibility (B=512 -> report any dim that is not a multiple of 512 and
   how the contract handles it, never silently), g128 grouping, which tensors stay F32/F16, tied output, special tokens, and an analytic
   `PQ2_0` file-size estimator (MiB) validated against the repo's known 2B GGUF size/target.
3. Parametrise `gptq_ternary.py` and `prepare_n3a_calib.py` with `--model-size 2b|4b` (default `2b` = unchanged behaviour). Keep a
   regression test proving the 2B path is byte-for-byte unchanged on a synthetic tensor. Add a pure function `leak_gate(f16_ppl, pq2_ppl, max_leak=0.15)`
   and a VRAM estimator (weights + KV at `-c 2048` + compute buffer, assumptions written explicitly) with the 1.90 GiB check for 4B.
4. Create `b3_1_hadamard_bonsai/RUN_N3A1_2B_4B.md`: exact Docker/`bin-prism` commands for the orchestrator to (a) download BF16 sources into D:,
   (b) convert to F16 GGUF, (c) calibrate + GPTQ, (d) `llama-quantize` to PQ2_0, (e) measure PPL, leak and peak VRAM on the GTX 1050,
   (f) verify special tokens. Mark every step "NOT EXECUTED". Respect: never two CUDA containers at once, GPU <= 68 C.
5. Create `tests/test_n3a1_qat_handoff.py` (offline, < 30 s, CPU): config table sanity for 2B and 4B, divisibility report, g128 grouping,
   size estimator, leak gate, special-token assertion helper, 2B regression. Run `py_compile` and `unittest`; report real output.
Write `b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/A1_REPORT.md` (what was done, what is NOT executed, risks).""",
            "auditor_checks": "Re-run py_compile and the unittest module; recompute 2B/4B tensor shapes from n3a1_dims.json and check Hadamard B=512 divisibility and g128 grouping independently; check the 2B path is unchanged (diff vs git HEAD via `git diff --stat` read-only); check no invented measurements, no writes outside b3_1_hadamard_bonsai/ and the test file, no C: writes, no secrets, no absolute paths in produced docs.",
            "max_turns": 30,
        },
        "A2": {
            "title": "KL-QAT (STE) handoff package for Scaleway H100 (offline, 0 EUR)",
            "prompt": """\
Deliver the self-contained handoff folder `b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/` (A1 must be APPROVED; reuse `n3a1_config.py`). FIRST read `b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/ORCHESTRATOR_PASS_A1.md` and follow its binding amendments (4B VRAM unproven, 4B V-head order tiled/grouped in the QAT forward, layer counts):
- `klqat_train.py`: warm start from the N3A-1 GPTQ weights (Hadamard B=512, g128) with a STE that is bit-exact to PQ2_0 levels {-d_g, 0, +d_g};
  trainable: group scales `d_g`, fp16 projections, RMSNorm, `ssm_alpha`/`ssm_beta`, tied `token_embd`. Loss `0.85*T^2*KL(student||teacher) + 0.15*CE`,
  frozen BF16 teacher on the same GPU, chunked KL/CE over the ~248k vocab (Liger optional), packing, `adamw_torch_fused`, per-group LR and clipping,
  `--resume-from`, StopController, Gate 0 (tiny model) and the **minute-2 abort gate**; `fla` required, `causal-conv1d` optional.
- `klqat_data.py`: 100 % free HF streaming (parquet, no datasets-server): balanced mix of technical text + code (FineWeb-Edu + permissive code) and
  reasoning/chat (open sources), exact Qwen3.5 chat template, `assert` of special tokens 248045/248046/248068/248069, token-level 32-gram de-dup vs the held-out,
  separate clean OOD split. No API data costs.
- `klqat_eval.py` (held-out + OOD PPL, KL to teacher), `klqat_export.py` (zero-leak exporter: project `d_g` to exact fp16, levels {-d_g_fp16,0,+d_g_fp16},
  preserve `prism.hadamard.*`, ready for `llama-quantize PQ2_0`; include a leak self-check).
- `verify_offline.py`: offline unit tests on a tiny model: STE exactness, g128 fp16 scales, special tokens, GGUF metadata round-trip (use gguf-py available in
  the repo, read-only), `--resume-from` determinism, hook/checkpoint recompute safety, chunked-KL equals full-KL on a small vocab, StopController branches.
- `manifest.json` (file list + SHA-256 + parameters), `AUDIT_HANDOFF.md` (what is verified, what is NOT EXECUTED, risks, estimated H100 VRAM/time for 2B and 4B with
  stated assumptions), `RUN_ON_SCALEWAY.md` (exact commands for the orchestrator; micro-tandas with `--resume-from`; destroy compute after each tanda).
Run `py_compile` and `verify_offline.py`; report real output.

CONTINUATION (previous A2 attempts were REJECTED for incompleteness; the modules `klqat_*.py` and `verify_offline*.py` already exist and mostly work: 20/21 tests pass, STE exactness, chunked KL, special tokens, V-head layout and exporter zero-leak all pass). DO NOT rewrite working modules. In THIS order (the docs first, so an exhausted turn budget cannot leave them missing):
 (1) write `AUDIT_HANDOFF.md`, `RUN_ON_SCALEWAY.md` and `A2_REPORT.md` (honest: what is verified, what is NOT EXECUTED, `fla` path untestable on CPU, 4B GTX-1050 VRAM target unproven with the measurement plan -ub 128/256, q8_0 KV, tied-output dequant buffer; H100 VRAM/time estimates for 2B and 4B with formulas and stated assumptions; micro-tandas with `--resume-from` and the cost of staging the optimiser state vs `--resume-lite`);
 (2) write `make_manifest.py` that emits `manifest.json` with SHA-256 of every package file (excluding `__pycache__` and the manifest itself) plus a `--check` mode; run it;
 (3) fix the ONE failing test `cli_resume_from_is_deterministic_micro_tandas`: `resume.pt model state differs: ['token_embd.weight']` after a 2+2 resume vs an uninterrupted 4-step run, although final pack and per-step losses match. Diagnose before editing: is it a real bug (tied embedding master/alias, optimiser param ordering/ids when `load_state_dict` is applied to a tied parameter, RNG/data cursor, fp32-master vs low-precision param rounding, step counter off-by-one in the LR schedule or Adam `step`) or a test defect (comparison before/after tie sync)? A real bug must be fixed in the trainer; never loosen the test to hide it;
 (4) regenerate `verify_offline_report.json` from a live run (the saved one is stale), rerun `manifest.json --check`.
Report the real rc and counts.""",
            "auditor_checks": "Run py_compile and verify_offline.py yourself; independently test STE exactness against the PQ2_0 level definition, chunked-KL vs full KL, resume determinism, special-token asserts; verify manifest SHA-256 match; check the exporter is zero-leak by construction; check no heavy execution, no invented numbers, no writes outside scope or on C:.",
            "max_turns": 36,
        },
    },
}

# --------------------------------------------------------------------------------------------------------------------------
W2 = {
    "dir": "b3_6_prelude_prune_n3a1",
    "test_file": "tests/test_prelude_prune.py",
    "system": ENGINEER_PREFIX + """
CONTEXT: `openeurollm/prelude-base` (Apache-2.0): dense 9B, `Qwen3ForCausalLM`, 36 layers, hidden 4096, ffn 12288, GQA 32:8, head_dim 128,
vocab 262145 (padded 262272), UNTIED embeddings (config `tie_word_embeddings=False`), single `model.safetensors` of ~16.94 GiB BF16, 35 languages incl. Spanish.
Goal: prune it STREAMING (never `from_pretrained` the full model; ~368 MiB per layer, ~2 GiB embed + ~2 GiB lm_head) to `prelude-2b` (~1.98B total) and a ~4B variant
for a GTX 1050 (2 GB, `bin-prism`), then heal with KL distillation from the frozen 9B using the SAME data mix family as OpenEuroLLM, then N3A-1 (PQ2_0) and KL-QAT.
HARD ARCHITECTURE CONSTRAINTS (the orchestrator audits these first): vocabulary intact (262272), TIED embeddings in the student (`tie_word_embeddings=True`),
`hidden_size`, `ffn` and `n_kv_heads*head_dim` multiples of 512 (zero fallbacks), prelude-2b: L=30, d=2048, ffn=6144, Q=16, KV=4, head_dim=128 (~1.98B; ~508 MiB PQ2_0 TARGET,
<= 1.35 GiB peak VRAM at -c 2048 TARGET); 4B candidates: A) L=36,d=2560,ffn=9216,Q=20,KV=4 (~3.78B) vs B) L=30,d=3072,ffn=9216,Q=24,KV=4 (~4.01B), KV=4 (kv_dim 512),
<= 1.85 GiB peak VRAM TARGET. All figures are claims to be RECOMPUTED by code, not trusted.
H100 side: only `pruning_plan.json` (KB) is uploaded; the H100 downloads `prelude-base` itself (also the KL teacher), applies the plan in RAM in seconds and must reproduce
the local pass-2 result exactly (parity check).
""" + "\n" + COMMON_RULES,
    "auditor_system": AUDITOR_PROMPT,
    "milestones": {
        "B1": {
            "title": "PRUNING_BLUEPRINT.md only (no pruning scripts yet) — recomputed by code",
            "prompt": """\
Deliver ONLY the blueprint; do NOT write pruning/streaming scripts in this milestone.
1. Fetch (tiny files only) `config.json` and `README.md` of `openeurollm/prelude-base` and, from the safetensors header (HTTP Range of the first bytes, never the weights),
   the tensor names/shapes/dtypes into `b3_6_prelude_prune_n3a1/prelude_base_tensors.json`. From the README extract the REAL training data mix (names and proportions)
   into `b3_6_prelude_prune_n3a1/datamix_reference.json`; if the real mix differs from the catalogue in the task statement (DCLM, Nemotron-CC, FinePDFs, HPLT 3.0, FinePDFs-edu,
   Starcoder, Olmo-mix, MegaMath, FineMath; ~80 % EN/math/code + ~20 % European languages incl. Spanish), say so explicitly and use the README as source of truth.
2. Write `scripts/blueprint_check.py` (pure Python, no torch) that, from dict configs, computes EXACT parameter counts (embeddings tied/untied, attention q/k/v/o, SwiGLU, norms, q/k-norm
   if present in Qwen3) for prelude-9b, prelude-2b and 4B candidates A and B; Hadamard B=512 divisibility of every quantised tensor dim; PQ2_0 size in MiB (state the bits/weight
   assumption and what stays higher precision); GTX 1050 peak VRAM at -c 2048 (weights + KV cache + compute buffer, assumptions written); H100 VRAM for training (student fp32 master
   + AdamW state + BF16 teacher + chunked vocab-262k KL, activation checkpointing; assumptions written). Output `blueprint.json`. Add tests in `tests/test_prelude_prune.py`
   (offline, < 20 s) that assert the counts above (1.98B, 3.78B, 4.01B within 0.5 %) and the divisibility rules.
3. Write `PRUNING_BLUEPRINT.md`: (a) verified parameter/shape tables, (b) pruning method: Minitron-style importance (activation-based) for residual channels (4096->2048 for 2B),
   SwiGLU neurons (12288->6144), attention heads (Q 32->16, KV 8->4: how groups are kept), and layer importance (which 30 of 36 layers; method and its risk), including how the
   SAME residual-channel index must be applied to embeddings, every norm, q/k/v/o inputs/outputs and the tied head; (c) tied-embedding initialisation from `embed_tokens` (and why/how
   `lm_head` information is merged or dropped) and the KL 1:1 token-level distillation consequence; (d) streaming pass design (pass 1 importance with bounded RAM/VRAM on GTX 1050 or CPU,
   `pruning_plan.json` schema, pass 2 materialisation, GGUF compatibility check for `bin-prism`), with disk/RAM budgets for D:; (e) H100 plan (plan applied in RAM, parity check, teacher
   in the same GPU) and the checklist of lessons from the Qwen4 healing; (f) data plan (streaming parquet from HF to D:, held-out EN/ES/code, de-dup); (g) risks and what is NOT validated;
   (h) a recommendation between 4B candidates A and B with numbers from `blueprint.json`.
4. Write `AUDIT_HANDOFF_B1.md` listing every check you ran and every NOT EXECUTED item. Run py_compile + unittest and report real output.""",
            "auditor_checks": "Recompute independently (own arithmetic or script) the parameter counts of prelude-9b/2b/4b-A/4b-B from the fetched config, the Hadamard divisibility, the PQ2_0 MiB estimate and VRAM assumptions; verify prelude_base_tensors.json against the actual safetensors header via Range; verify datamix_reference.json comes from the README (not from memory); check that no pruning scripts were written, no weights downloaded, no writes outside scope or on C:, no invented measurements.",
            "max_turns": 30,
        },
        "B2": {
            "title": "Streaming pruning scripts (pass 1 importance, pass 2 materialise, in-RAM plan apply) — run only after orchestrator PASS of B1",
            "prompt": """\
B1 must be APPROVED and the orchestrator's PASS recorded in `b3_6_prelude_prune_n3a1/ORCHESTRATOR_PASS_B1.md` (read it; if absent STOP and say so).
Implement exactly the blueprint: `scripts/prune_pass1_importance.py` (layer-by-layer streaming from the safetensors file by byte ranges or a local mirror in D:, bounded RAM, `--resume`,
`pruning_plan.json` deterministic and tiny), `scripts/prune_pass2_materialize.py` (applies the plan layer by layer to write `prelude-2b-pruned-BF16` safetensors + config with tied embeddings),
`scripts/apply_plan_in_ram.py` (H100 side: applies the same plan to an in-RAM 9B and must produce identical tensors), `scripts/check_pruned_model.py` (norms, 0 NaN/Inf, initial PPL on a tiny
held-out, GGUF-convertibility checks). Tests with a TINY random Qwen3 model (e.g. 4 layers, d=64 scaled analog keeping the same ratios) proving: plan determinism, parity between pass 2 and
in-RAM apply, tied-embedding shapes, divisibility analog, resume correctness. Do NOT run on the real 9B; write `RUN_PRUNE.md` with the exact commands for the orchestrator.
Write `AUDIT_HANDOFF_B2.md`. Run py_compile + unittest and report real output.""",
            "auditor_checks": "Re-run tests; verify determinism and parity on the tiny model with your own seeds; inspect the streaming code for full-model loads (from_pretrained, torch.load of the whole file), unbounded RAM, writes outside scope or on C:; verify the plan schema is KB-sized and that every residual-channel index is applied consistently to embeddings, norms and projections.",
            "max_turns": 36,
        },
        "B3": {
            "title": "Healing package for prelude-2b: KL+CE from the frozen 9B on the real OpenEuroLLM data mix (offline, 0 EUR)",
            "prompt": """B1 and B2 are APPROVED (read `ORCHESTRATOR_PASS_B1.md` and `ORCHESTRATOR_PASS_B2.md` and follow their amendments). Deliver the healing package for **prelude-2b only** (4B stays parametrised but unrequested):
1. `scripts/check_datamix_availability.py` (+ `datamix_availability.json`): for every dataset of the ANNEALING mix in `datamix_charts_orchestrator.json` (hplt-4.0, nemotron-cc, common-pile stackv2, mixture-vitae nuggets, megamath, dclm, ...)
   find the real public HF dataset id/config/parquet layout using ONLY the HF API (dataset_info / file listing; no data downloads), its licence, whether it is streamable as parquet, and what substitute (if any) you propose. Never silently drop or invent a dataset: unresolved ones are listed as UNRESOLVED.
2. `scripts/heal_data.py`: streaming parquet -> tokenised, packed uint32 shards on D: (bounded cache), proportions from the annealing mix renormalised over the available subset, Spanish and code guaranteed present, held-out EN/ES/code/multilingual split fixed by seed with sha256, token-level 32-gram de-dup vs held-out, separate clean OOD split. Offline-tested on small synthetic parquet files.
3. `scripts/heal_train.py` (+ `heal_lib.py` reuse of patterns from `b3_4_qwen4_9b_surgery/train/heal_lib.py` copied/adapted INTO this folder; do not import from b3_4): student built from `pruning_plan.json` via `apply_plan_in_ram` (parity check before step 0, abort otherwise), frozen BF16 9B teacher on the same GPU, loss `a*T^2*KL(teacher||student) + (1-a)*CE` with the KL chunked over tokens on the FIRST 262145 vocab columns only, tied embeddings in ONE param group, fp32 master + fused AdamW, per-group LR/clip, packing, activation checkpointing, `--resume-from`, StopController, Gate 0 on a tiny teacher/student pair, minute-2 abort gate (fwd+bwd failure or throughput floor), step-0 evaluation of KL/PPL for the candidate plan variants from `eval_step0_kl.py`.
4. `scripts/heal_eval.py` (held-out + OOD PPL and KL to the teacher, per domain) and `scripts/export_hf.py` (student BF16 safetensors + config, tied, ready for GGUF conversion).
5. `verify_offline.py`: tiny-model tests (loss equals full-vocab KL on a small vocab, extra-row masking, resume determinism, parity abort, Gate 0, StopController branches, data de-dup, shard determinism). Run py_compile + verify_offline and report real output.
6. `RUN_HEAL.md` (exact orchestrator commands, micro-tandas with `--resume-from`, destroy compute after each), `HEAL_BUDGET.md` (token budget scenarios for 2B: VRAM and tokens/s are ASSUMPTIONS with the formula shown; cost per 1B tokens at the H100 per-minute price used in `infra/scaleway-train/run.ps1`; never claim measured throughput) and `AUDIT_HANDOFF_B3.md`.""",
            "auditor_checks": "Run py_compile and verify_offline.py yourself; check the KL is restricted to 262145 columns and chunked (no full 262k logits tensor), the tied embedding is a single param group, parity abort works, the data mix follows the annealing proportions or documents every deviation, no dataset downloads happened, no writes outside scope or on C:, no invented numbers.",
            "max_turns": 40,
        },
    },
}

WORKERS = {"w1": W1, "w2": W2}
