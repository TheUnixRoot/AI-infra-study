#!/usr/bin/env python3
"""Monta build_src/ con los ficheros del repo (misma estructura, para que los enlaces relativos
de los README funcionen) y compila el sitio con MkDocs en site/.   Uso: python tools/build_site.py"""
import re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "build_src"
SKIP_FILES = {"CLAUDE.md", "GEMINI.md", "mkdocs.yml", ".gitattributes", ".gitignore", ".dockerignore",
              "ai_infra_bootcamp/.gym_state.json"}
# 99_solutions_locked/ no se publica como ficheros sueltos: el Coding Gym web sirve pistas/solución desde
# un JSON generado por tools/gym_web.py y solo cuando se desbloquean tras varios intentos fallidos.
SKIP_PREFIX = ("tools/", ".github/", "ai_infra_bootcamp/99_solutions_locked/", ".tmp/")  # .tmp: pesos y temporales sin versionar
# Documentos internos del laboratorio: no están en `nav` y no se publican en el campus.
# Son los .md fuera de `nav` que ninguna página publicada enlaza; los que sí se enlazan (README, AGENTS, etc.) deben seguir copiándose
# o `--strict` falla por enlaces rotos. Si uno entra en `nav` o lo enlaza una página publicada, quítalo de aquí.
NOT_IN_NAV = {
    "b2_2_vllm_vs_sglang/TEARDOWN_CHECKLIST.md",
    "b3_1_hadamard_bonsai/AUDIT_HANDOFF.md",
    "b3_1_hadamard_bonsai/N3A1_NOTES.md",
    "b3_1_hadamard_bonsai/RUN_N3A1_2B_4B.md",
    "b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/A1_REPORT.md",
    "b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/A2_REPORT.md",
    "b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/AUDIT_HANDOFF.md",
    "b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/ORCHESTRATOR_PASS_A1.md",
    "b3_1_hadamard_bonsai/artifacts/qat_handoff_2b_4b/RUN_ON_SCALEWAY.md",
    "b3_2_gemma4_edge/KLQAT_DESIGN.md",
    "b3_3_qwen35_4b_mix/program_qwen35_4b_mix.md",
    "b3_4_qwen4_9b_surgery/bench/artifacts/reddit_post_draft.md",
    "b3_5_qwen4_ladder/HANDOVER.md",
    "b3_7_gemma4_moe_prune/DESIGN.md",
    "b3_8_gemma4_26b_moe_prune/ops/informe_para_validador_t0.md",
    "biblio/README.md",
    "docs/launch_pack/hf_cards/Qwen3.5-2B-KLQAT-PQ2_0.README.md",
    "docs/launch_pack/hf_cards/Qwen3.5-4B-Exp007-GTX1050-GGUF.README.md",
    "docs/launch_pack/hf_cards/Qwen4-9B-A3B.README.md",
    "docs/pdf/sections/ext/BRIEF.md",
    "playbook/RUBRICA.md",
    "playbook/RUBRICA_ANEXO_A.md",
    "playbook/reevaluaciones/baseline_qwen35_2b_unsloth.md",
    "playbook/reevaluaciones/control_4b_unsloth.md",
    "playbook/reevaluaciones/exp_prelude.md",
    "playbook/reevaluaciones/exp_nemochonk_NO_SE_HARA.md",
    "playbook/reevaluaciones/exp002_prelude_4b_poda_spec.md",
    "playbook/reevaluaciones/exp002_prelude_4b_autopsia.md",
    "b3_10_prelude_merge/README.md",
    "playbook/reevaluaciones/reranking_retro_v1_0.md",
    "playbook/reevaluaciones/calibracion_kld_qwen35_2b.md",
    "playbook/reevaluaciones/control_c_q8_0_qwen35_2b.md",
    "playbook/reevaluaciones/grados_de_uso.md",
    "research_chatroom/OFFLINE_PROGRAM.md",
    "research_chatroom/program.md",
    "research_chatroom/room_state/fable_worker/fix4b_r2_spec.md",
    "research_chatroom/room_state/fable_worker/fix4b_r3_spec.md",
    "research_chatroom/room_state/fable_worker/fix4b_r4_spec.md",
    "research_chatroom/room_state/fable_worker/fix4b_spec.md",
    "research_chatroom/room_state/fable_worker/review2_spec.md",
    "research_chatroom/room_state/fable_worker/review_spec.md",
}


DISPLAY = re.compile(r"^(\s*)\$\$(.+?)\$\$\s*$")


def isolate_display_math(text: str) -> str:
    """`$$...$$` escrito en una sola línea (típico dentro de listas) se convierte en un bloque
    independiente con líneas en blanco, que es lo que arithmatex reconoce como fórmula en bloque.
    Solo afecta a la copia de build_src/; el documento original no se modifica."""
    out, in_fence = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else DISPLAY.match(line)
        if m:
            ind = m.group(1)
            out += ["", f"{ind}$$", f"{ind}{m.group(2).strip()}", f"{ind}$$", ""]
        else:
            out.append(line)
    return "\n".join(out)


if SRC.exists():
    shutil.rmtree(SRC)
files = subprocess.check_output(
    ["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, text=True
).splitlines()
n = 0
for rel in files:
    if rel in SKIP_FILES or rel in NOT_IN_NAV or rel.startswith(SKIP_PREFIX) or not (ROOT / rel).is_file():
        continue
    dst = SRC / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if rel.endswith(".md"):
        dst.write_text(isolate_display_math((ROOT / rel).read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    else:
        shutil.copy2(ROOT / rel, dst)
    n += 1
print(f"[site] {n} ficheros copiados a {SRC.name}/")
sys.path.insert(0, str(ROOT / "tools"))
import gym_web  # noqa: E402
import typst_web  # noqa: E402

try:  # temario (páginas y PDF) desde la fuente única Typst; falla si hay divergencia
    typst_web.build(ROOT, SRC)
except typst_web.TypstError as exc:
    sys.exit(f"[site] {exc}")
gym_web.build(ROOT, SRC)
sys.exit(subprocess.call([sys.executable, "-m", "mkdocs", "build", "--strict" if "--strict" in sys.argv else "-q"], cwd=ROOT))
