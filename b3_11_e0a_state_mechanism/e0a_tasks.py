"""B3.11 · E0a: prompts de passkey con relleno repetitivo (R) o natural (N), clave en d = 0.0.

El generador original de las tandas (`eval_suite.py`) no se publicó. Este reconstruye la plantilla estándar de passkey
(Mohtashami y Jaggi, 2023, arXiv:2305.16300) con claves de 5 cifras, que es el formato que muestran los artefactos
(`forensics_32k_v1.json`: " 22507", " 93743"). Es una desviación declarada en PREREGISTRATION_E0a.md §3.

Las longitudes cortas se miden como PREFIJOS de la secuencia larga (misma clave en d = 0.0 y mismo relleno): el contexto de
4K y 16K es exactamente el prefijo de 24K. Solo la secuencia completa lleva pregunta y respuesta (para el margen).
"""
from __future__ import annotations

import random

INTRO = ("There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. "
         "I will quiz you about the important information there.\n")
REPEAT = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
QUESTION = "\nWhat is the pass key? The pass key is"


def passkey_value(seed: int) -> int:
    return random.Random(10_000 + seed).randint(10_000, 99_999)


def needle(key: int) -> str:
    return f"The pass key is {key}. Remember it. {key} is the pass key. "


def build(tokenizer, filler: str, length: int, seed: int, natural_text: str | None = None):
    """Devuelve (context_ids, question_ids, answer_ids, key).

    context_ids tiene exactamente `length` tokens: INTRO + aguja (d = 0.0) + relleno. La pregunta y la respuesta van aparte.
    filler: "R" (frase periódica) o "N" (texto natural desde un desplazamiento que depende de la semilla).
    """
    key = passkey_value(seed)
    enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    head = enc(INTRO + needle(key))
    need = length - len(head)
    if need <= 0:
        raise ValueError("longitud demasiado corta para la plantilla")
    if filler == "R":
        unit = enc(REPEAT)
        body = (unit * (need // len(unit) + 1))[:need]
    elif filler == "N":
        if not natural_text:
            raise ValueError("el relleno N necesita --natural-text")
        toks = enc(natural_text)
        if len(toks) < need + 1:
            raise ValueError(f"texto natural insuficiente: {len(toks)} tokens < {need}")
        off = random.Random(20_000 + seed).randint(0, len(toks) - need)
        body = toks[off: off + need]
    else:
        raise ValueError("filler debe ser R o N")
    return head + body, enc(QUESTION), enc(f" {key}"), key


# --------------------------------------------------------------------------------------------- E0c (aditivo)
# Tres frases periódicas distintas (sin cifras, para no confundirse con la clave) y de periodo distinto. R1 es la de E0a.
R_TEXTS = {
    "R1": REPEAT,
    "R2": "The cat sat on the mat and looked at the door. The dog slept by the warm fire. ",
    "R3": ("Rivers run to the sea while clouds drift over quiet hills, and the old road winds past fields of wheat "
           "toward a small town where bells ring at noon. "),
}


def build_depth(tokenizer, filler: str, length: int, seed: int, depth: float, natural_text: str | None = None):
    """Como `build`, pero con la aguja a la profundidad `depth` del relleno (0 = justo tras la introducción, 1 = al final).

    context_ids tiene exactamente `length` tokens: INTRO + relleno[:pos] + aguja + relleno[pos:], con
    pos = round(depth * len(relleno)). filler: "R1", "R2", "R3" (R_TEXTS) o "N" (mismo desplazamiento por semilla que
    `build`). No admite prefijos: cada (longitud, profundidad) es una secuencia propia.
    """
    if not 0.0 <= depth <= 1.0:
        raise ValueError("depth debe estar en [0, 1]")
    key = passkey_value(seed)
    enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    head, nd = enc(INTRO), enc(needle(key))
    need = length - len(head) - len(nd)
    if need <= 0:
        raise ValueError("longitud demasiado corta para la plantilla")
    if filler in R_TEXTS:
        unit = enc(R_TEXTS[filler])
        body = (unit * (need // len(unit) + 1))[:need]
    elif filler == "N":
        if not natural_text:
            raise ValueError("el relleno N necesita --natural-text")
        toks = enc(natural_text)
        if len(toks) < need + 1:
            raise ValueError(f"texto natural insuficiente: {len(toks)} tokens < {need}")
        off = random.Random(20_000 + seed).randint(0, len(toks) - need)
        body = toks[off: off + need]
    else:
        raise ValueError("filler debe ser R1, R2, R3 o N")
    pos = int(round(depth * need))
    return head + body[:pos] + nd + body[pos:], enc(QUESTION), enc(f" {key}"), key

