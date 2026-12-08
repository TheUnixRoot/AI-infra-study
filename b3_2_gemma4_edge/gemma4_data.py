#!/usr/bin/env python3
"""DATA del KL-QAT de Gemma 4 (Fase B). Reutiliza `klqat_data` (fuentes, dedupe de n-gramas, scrub, verificacion) con el PERFIL de Gemma; el paquete de Qwen NO se toca.

El perfil cambia solo lo especifico del modelo: tokens especiales (`<bos>`=2, `<eos>`=1, `<|turn>`=105, `<turn|>`=106), separador de documentos (`<eos>`),
plantilla de chat oficial de Gemma 4 (vendida: gemma4_chat_template.jinja, de `google/gemma-4-E2B-it`), `<bos>` al principio de cada documento (la plantilla lo
pone en los de chat; aqui se anade a los de texto y codigo) y los marcadores de razonamiento de Gemma que se rechazan en el texto crudo.
    python b3_2_gemma4_edge/gemma4_data.py build --tokenizer-json <tokenizer.json de google/gemma-4-E2B-it> --out <DATA> [...los mismos flags que klqat_data.py]
El tokenizador es el MISMO (262.144) en E2B, E4B y 26B-A4B: estos datos sirven a las tres.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"))

from klqat_paths import ensure_paths  # noqa: E402

ensure_paths()
import klqat_data as D  # noqa: E402
import n3a1_config as N  # noqa: E402

BOS_ID, BOS_TEXT = 2, "<bos>"
EOS_ID, EOS_TEXT = 1, "<eos>"
SPECIAL = {BOS_ID: BOS_TEXT, EOS_ID: EOS_TEXT, 105: "<|turn>", 106: "<turn|>"}      # los que DEBEN aparecer en los datos (98 `<|think|>` solo con razonamiento activado)
TEMPLATE = HERE / "gemma4_chat_template.jinja"
_applied = False
_saved: dict = {}


def reset_profile() -> None:
    """Restaura las constantes de Qwen (para que un proceso que mezcle ambos perfiles, p. ej. unittest discover, no quede contaminado)."""
    global _applied
    if not _applied:
        return
    D.EOT_ID, D.EOT_TEXT, D.SPECIAL_STRINGS, D.THINK_STRINGS, D.TEMPLATE_PATH = _saved["consts"]
    D.load_template.__defaults__, D.pack_rows.__defaults__ = _saved["defaults"]
    N.SPECIAL_TOKENS = _saved["special"]
    D.ChatRenderer.render, D.iter_docs = _saved["render"], _saved["iter_docs"]
    _applied = False


def apply_profile() -> None:
    """Reemplaza las constantes de Qwen de klqat_data por las de Gemma (idempotente; `reset_profile` las restaura)."""
    global _applied
    if _applied:
        return
    _saved.update(consts=(D.EOT_ID, D.EOT_TEXT, D.SPECIAL_STRINGS, D.THINK_STRINGS, D.TEMPLATE_PATH),
                  defaults=(D.load_template.__defaults__, D.pack_rows.__defaults__), special=N.SPECIAL_TOKENS,
                  render=D.ChatRenderer.render, iter_docs=D.iter_docs)
    D.EOT_ID, D.EOT_TEXT = EOS_ID, EOS_TEXT
    D.SPECIAL_STRINGS = ("<|turn>", "<turn|>", EOS_TEXT, BOS_TEXT)
    D.THINK_STRINGS = ("<|think|>", "<|channel>", "<channel|>")
    D.TEMPLATE_PATH = TEMPLATE
    D.load_template.__defaults__ = (TEMPLATE,)               # el valor por defecto de `path` se fijo al definir la funcion
    D.pack_rows.__defaults__ = (EOS_ID,)                      # idem `sep`
    N.SPECIAL_TOKENS = dict(SPECIAL)

    def render(self, messages, add_generation_prompt: bool = False):
        return self.tpl.render(messages=messages, add_generation_prompt=add_generation_prompt, tools=None, enable_thinking=False, bos_token=BOS_TEXT)
    D.ChatRenderer.render = render

    orig_iter_docs = D.iter_docs

    def iter_docs(src, path, local_root, renderer):
        for d in orig_iter_docs(src, path, local_root, renderer):
            yield (BOS_TEXT + d) if src.kind in ("text", "code") else d         # chat/qa: el BOS lo pone la plantilla
    D.iter_docs = iter_docs
    _applied = True


def main(argv=None) -> int:
    apply_profile()
    return D.main(argv)


if __name__ == "__main__":
    sys.exit(main())
